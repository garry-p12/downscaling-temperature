"""What does a trained model extract from the day-varying fine structure?

This is one side of a comparison whose other side is already measured. The
weather-modulated terrain channels can supply, at best, a day-varying field
R^2 of 0.044 on Tmin (0.021 on Tmean) - the ceiling from predicting per-day
terrain coefficients out of coarse weather.

On Tmean the interactions lost because a plain model already extracted
r^2 ~ 0.09 from the raw channels, four times their ceiling, so they could only
add noise. Whether that repeats on Tmin depends entirely on the number this
script measures.

    baseline day-varying r^2 BELOW 0.044   the interactions have room; build
                                           the 25-channel store and test them
    baseline day-varying r^2 ABOVE 0.044   they lose again, and we have saved
                                           the build

Usage:
    python scripts/tmin_model_skill.py --arms tmin_s1337 tmin_s7 tmin_s42
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation.fields import (Store, cellwise_corr,            # noqa: E402
                               highpass, predict_all)

# Weather-modulated terrain ceiling (day-varying field R^2) and the sd of the
# day-varying fine-scale component it applies to, both measured by
# scripts/terrain_response_predictability.py and terrain_ceiling.py.
CEILING = {"tmin": 0.044, "tmean": 0.021}
VARY_SD = {"tmin": 0.2327, "tmean": 0.1390}
NOISE = 0.0097          # between-seed RMSE floor


def main(arms, zarr, cfg, label):
    st = Store(zarr, cfg_name=cfg)
    te, land = st.i_test, st.land
    sigma = st.sigma_cells(60.0)
    rim = max(2, int(np.ceil(3 * sigma)))
    fine = land.copy()
    fine[:rim] = False
    fine[-rim:] = False
    fine[:, :rim] = False
    fine[:, -rim:] = False
    m = st.m_hold & fine & land

    def fill(F):
        g = F[te].copy()
        return np.where(np.isfinite(g), g,
                        np.nanmean(np.where(land, g, np.nan),
                                   axis=(1, 2))[:, None, None])

    T = highpass(fill(st.to_absolute(st.truth())), sigma)
    Ts = T.mean(0)
    Tv = T - Ts

    rows = []
    for a in arms:
        if not (REPO / "checkpoints" / a / "last.pt").exists():
            print(f"  {a}: no checkpoint, skipping")
            continue
        P = highpass(fill(st.to_absolute(predict_all(st, a, "last",
                                                     device="cuda"))), sigma)
        Ps = P.mean(0)
        Pv = P - Ps
        r_static = float(np.corrcoef(Ps[m], Ts[m])[0, 1])
        r_vary = float(np.nanmean(cellwise_corr(Pv, Tv, m)[m]))
        rows.append(dict(arm=a, static_r=r_static, static_ratio=float(Ps[m].std() / Ts[m].std()),
                         vary_r=r_vary, vary_r2=r_vary ** 2,
                         vary_ratio=float(Pv[:, m].std() / Tv[:, m].std())))
        print(f"  {a:<14} static r {r_static:.3f}  varying r {r_vary:.3f} "
              f"(r^2 {r_vary ** 2:.3f})  varying amp {rows[-1]['vary_ratio']:.3f}")

    if not rows:
        raise SystemExit("no checkpoints found")
    r2 = float(np.mean([r["vary_r2"] for r in rows]))
    sd = float(np.std([r["vary_r2"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0
    ceil = CEILING[label]
    print(f"\nday-varying r^2 = {r2:.4f} +/- {sd:.4f} over {len(rows)} seeds")
    print(f"interaction ceiling for {label} = {ceil:.3f}")
    # "Below the ceiling" is necessary but nowhere near sufficient. The
    # question that decides whether to build anything is what the HEADROOM is
    # worth, and r^2 on a small component converts to a very small RMSE.
    sd = VARY_SD[label]
    gain_var = max(ceil - r2, 0.0) * sd ** 2
    # Convert to RMSE at a representative total error; the result is
    # insensitive to the total, since gain_var is tiny next to it.
    total = 1.2
    gain_rmse = total - (total ** 2 - gain_var) ** 0.5
    print(f"headroom {ceil - r2:+.4f} in r^2 = {gain_var:.6f} degC^2 "
          f"= {gain_rmse:.5f} degC of RMSE")
    print(f"between-seed noise floor = {NOISE} degC "
          f"({gain_rmse / NOISE:.3f}x)")
    if r2 >= ceil:
        print(f"=> ABOVE the ceiling by {r2 / ceil:.1f}x. The model already "
              f"extracts more than those channels could supply; they would add "
              f"noise, as they did on Tmean.")
    elif gain_rmse < NOISE:
        print(f"=> Below the ceiling, but the headroom is "
              f"{NOISE / gain_rmse:.0f}x SMALLER than the noise floor. "
              f"Not worth building a store for: the best possible outcome is "
              f"unmeasurable.")
    else:
        print(f"=> BELOW the ceiling and the headroom exceeds the noise "
              f"floor. Worth building the 25-channel store and testing.")

    out = REPO / "outputs" / f"{label}_model_skill.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"arms": rows, "vary_r2": r2, "sd": sd,
                               "ceiling": ceil}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--zarr", default=os.environ.get(
        "TC_ZARR", "data_store_sc/tmin/dataset.zarr"))
    ap.add_argument("--cfg", default=os.environ.get(
        "TC_CFG", "configs/data_sc_tmin.yaml"))
    ap.add_argument("--label", default="tmin", choices=list(CEILING))
    a = ap.parse_args()
    main(a.arms, a.zarr, a.cfg, a.label)
