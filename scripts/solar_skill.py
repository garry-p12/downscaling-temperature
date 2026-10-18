"""Does the temperature model's skill carry over to solar radiation?

The proposal states there is "no unique model that will be best for all the
parameters of interest". scripts/terrain_ceiling.py already answers half of
that for solar, and the answer is stark: terrain explains 0.438 of Tmean's
STATIC fine-scale pattern and only 0.043 of solar's, barely above the 0.007
that nine coefficients buy on shuffled noise. The structure the temperature
model exploits - the terrain-locked half, which it reproduces at r = 0.906 -
essentially does not exist for downward shortwave, whose spatial pattern is
set by cloud fields.

This asks the other half: given that, how does the SAME architecture on the
SAME grid actually score? Reported as ratios and as skill against the
interpolation baseline rather than in absolute units, because W/m^2 and degC
cannot be compared and the interesting question is how much of the available
structure each model captures.

Usage:
    python scripts/solar_skill.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation.fields import Store, highpass, predict_all        # noqa: E402
from evaluation.spectral import radial_spectrum                   # noqa: E402

CUT_KM = 60.0
OUT = REPO / "outputs" / "solar"

CASES = [
    # tag, config, store, checkpoint prefix, units
    ("solar", "configs/data_sc_solar.yaml", "data_store_sc/solar/dataset.zarr",
     "solar", "W/m2"),
    ("Tmean", "configs/data_sc_aorc.yaml", "data_store_sc/aorc/dataset.zarr",
     "aorc", "degC"),
]
SEEDS = (1337, 7, 42)


def one(tag, cfg, store_path, prefix, units):
    if not (REPO / store_path).exists():
        print(f"  {tag}: {store_path} absent, skipping")
        return None
    arms = [f"{prefix}_s{s}" for s in SEEDS]
    arms = [a for a in arms if (REPO / "checkpoints" / a / "last.pt").exists()]
    if not arms:
        print(f"  {tag}: no checkpoints matching {prefix}_s*, skipping")
        return None

    st = Store(store_path, cfg_name=cfg)
    te, land, hold = st.i_test, st.land, st.m_hold
    i0, i1, j0, j1 = st.box
    sigma = st.sigma_cells(CUT_KM)
    rim = max(2, int(np.ceil(3 * sigma)))
    fine = land.copy()
    fine[:rim] = False; fine[-rim:] = False
    fine[:, :rim] = False; fine[:, -rim:] = False
    m = hold & fine & land

    truth = st.to_absolute(st.truth())
    fill = lambda F: np.where(
        np.isfinite(F[te]), F[te],
        np.nanmean(np.where(land, F[te], np.nan), axis=(1, 2))[:, None, None])
    T = fill(truth)
    coarse = fill(st.coarse(absolute=True))
    pred = np.mean([st.to_absolute(predict_all(st, a, "last")) for a in arms],
                   axis=0)
    P = fill(pred)

    crop = lambda F: F[:, i0:i1, j0:j1] - F[:, i0:i1, j0:j1].mean(
        (1, 2))[:, None, None]
    spec = radial_spectrum(crop(P), crop(T), dx_km=st.dx_km)
    band = [r for r in spec if r["wavelength_km"] <= CUT_KM]
    # Split the band. A single mean over everything below 60 km hides the
    # thing that matters here: for solar the amplitude ratio climbs from 1.4
    # at 26 km to 6.6 at 15 km while coherence falls to zero and goes
    # negative, so the mean (1.55) reads as "somewhat too much texture" when
    # the truth is "the short scales are noise". The amplitude ratio is a
    # PER-BAND ratio, so bands holding almost no power count as much as the
    # ones holding it all - which is also why it can exceed 1 while the
    # variance-weighted sd ratio sits below 1. Both are right; neither alone
    # is the story.
    sub = lambda lo, hi: [r for r in spec if lo < r["wavelength_km"] <= hi]
    coarse_band, fine_band = sub(30.0, CUT_KM), sub(0.0, 20.0)
    agg = lambda rs, k: (float(np.mean([r[k] for r in rs])) if rs
                         else float("nan"))

    rms = lambda e: float(np.sqrt(np.nanmean(e[:, m] ** 2)))
    r_model, r_coarse = rms(P - T), rms(coarse - T)
    hp = lambda F: float(highpass(F, sigma).std(0)[m].mean())

    return dict(
        tag=tag, units=units, seeds=len(arms), shape=list(st.shape),
        rmse_model=r_model, rmse_interp=r_coarse,
        # The comparable quantity across variables: how much of the
        # interpolation baseline's error the model removes.
        skill_vs_interp=float(1.0 - r_model / r_coarse),
        amp=float(np.mean([r["amplitude_ratio"] for r in band])),
        coh=float(np.mean([r["coherence"] for r in band])),
        amp_30_60=agg(coarse_band, "amplitude_ratio"),
        coh_30_60=agg(coarse_band, "coherence"),
        amp_sub20=agg(fine_band, "amplitude_ratio"),
        coh_sub20=agg(fine_band, "coherence"),
        sd_ratio=float(hp(P) / hp(T)),
        fine_sd_truth=hp(T),
        spectrum=[{k: float(r[k]) for k in
                   ("wavelength_km", "amplitude_ratio", "coherence")}
                  for r in spec])


def main():
    rows = []
    for c in CASES:
        print(f"=== {c[0]}")
        r = one(*c)
        if r:
            rows.append(r)
    if not rows:
        print("nothing to report"); return

    print(f"\n{'variable':<9}{'skill vs':>9}{'30-60 km':>19}"
          f"{'below 20 km':>19}{'sd ratio':>10}")
    print(f"{'':<9}{'interp':>9}{'amp':>10}{'coh':>9}{'amp':>10}{'coh':>9}"
          f"{'':>10}")
    for r in rows:
        print(f"{r['tag']:<9}{r['skill_vs_interp']:>9.4f}"
              f"{r['amp_30_60']:>10.3f}{r['coh_30_60']:>9.3f}"
              f"{r['amp_sub20']:>10.3f}{r['coh_sub20']:>9.3f}"
              f"{r['sd_ratio']:>10.3f}")

    print(f"\nRMSE in native units, NOT comparable between rows:")
    for r in rows:
        print(f"  {r['tag']:<8}model {r['rmse_model']:.4f} vs "
              f"interpolation {r['rmse_interp']:.4f} {r['units']}")
    print(f"\n'skill vs interp' is 1 - RMSE_model/RMSE_interp, which IS")
    print(f"comparable: the fraction of the baseline's error each model")
    print(f"removes. amp/coh/sd ratio are ratios against each variable's own")
    print(f"truth, so they are comparable too.")
    print(f"\nRead the two bands against each other. An amplitude ratio that")
    print(f"RISES as the wavelength falls while coherence goes to zero is a")
    print(f"model generating noise at those scales, not texture - and an RMSE")
    print(f"that looks good anyway means the skill lives at larger scales.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "solar_skill.json").write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {OUT / 'solar_skill.json'}")


if __name__ == "__main__":
    main()
