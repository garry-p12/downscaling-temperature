"""KL divergence and SSIM, completing the proposal's stated metric set.

SubTask 2.1E lists MAE, RMSE, SSIM and extreme event capture, plus "ensemble
spread analysis, KL divergence, and power spectral density comparisons". Of
those, RMSE/MAE, ensemble spread and PSD (as amplitude and coherence against
wavelength) were already measured, and extreme capture is in
scripts/extreme_events.py. This adds the two that were missing.

WHAT EACH ONE ACTUALLY TESTS, SINCE THEY ARE NOT INTERCHANGEABLE

  KL      a DISTRIBUTION test with no spatial content. It asks whether the
          downscaled values occur with the right frequencies, pooled over the
          box and the year. A field with every value in the wrong place can
          still score perfectly, so KL alone cannot support a claim about
          structure - which is why it is reported beside, not instead of,
          the amplitude/coherence curves.

  SSIM    a STRUCTURAL test, per day, over an 11-cell window. It is sensitive
          to local mean, contrast and pattern together. Note it is NOT
          resolution-invariant: an 11-cell window is 110 km at 10 km and 55 km
          at 5 km, so SSIM values are not comparable across grids even though
          both are "SSIM".

Usage:
    python scripts/distribution_metrics.py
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

from evaluation.baselines import BCSD, LapseRateBaseline       # noqa: E402
from evaluation.fields import Store, predict_all               # noqa: E402
from evaluation.offset_correction import (ridge_fit_predict,   # noqa: E402
                                          subregion_means)
from training.metrics import ssim as ssim_fn                   # noqa: E402

ARM = "aorc_s1337"
OUT = REPO / "outputs" / "distribution"


def kl(p_vals, q_vals, bins=80):
    """KL(truth || method), nats, on a shared binning.

    Both are smoothed by a count of 1 per bin before normalising: an empty
    bin in the method where the truth has mass sends KL to infinity, which
    reports "this method never produced a value in that range" as an
    uninformative inf rather than a large finite number.
    """
    lo = float(min(np.nanmin(p_vals), np.nanmin(q_vals)))
    hi = float(max(np.nanmax(p_vals), np.nanmax(q_vals)))
    edges = np.linspace(lo, hi, bins + 1)
    p, _ = np.histogram(p_vals, edges)
    q, _ = np.histogram(q_vals, edges)
    p = (p + 1) / (p + 1).sum()
    q = (q + 1) / (q + 1).sum()
    return float(np.sum(p * np.log(p / q)))


def main():
    st = Store("data_store_sc/aorc/dataset.zarr", cfg_name="configs/data_sc_aorc.yaml")
    tr, te, hold = st.i_train, st.i_test, st.m_hold
    i0, i1, j0, j1 = st.box
    truth = st.to_absolute(st.truth())
    coarse = st.coarse(absolute=True)

    anom = st.truth() - predict_all(st, ARM, "last")
    X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=st.dx_km)
    est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
    model = st.to_absolute(predict_all(st, ARM, "last")) + est[:, None, None]

    bcsd = BCSD().fit(st.ds, "coarse_tmp", "tmp").predict(st.ds, "coarse_tmp") \
        + st.clim[st.doy]
    try:
        lapse = LapseRateBaseline().fit(st.ds, "coarse_tmp", "tmp") \
            .predict(st.ds, "coarse_tmp") + st.clim[st.doy]
    except Exception as e:                                      # noqa: BLE001
        print(f"[lapse] unavailable ({e})")
        lapse = None

    METHODS = [("interpolated POWER", coarse), ("BCSD (quantile map)", bcsd)]
    if lapse is not None:
        METHODS.append(("lapse rate", lapse))
    METHODS.append(("DeepSD + offset", model))

    tv = truth[te][:, hold].ravel()
    print(f"{len(te)} test days, {int(hold.sum())} held-out cells\n")
    print(f"{'method':<24}{'KL(truth||m)':>14}{'SSIM':>10}{'RMSE':>9}")
    rep = {}
    for name, F in METHODS:
        k = kl(tv, F[te][:, hold].ravel())
        # SSIM over the box crop; the implementation takes an (N, H, W)
        # stack and averages across days itself.
        s = float(ssim_fn(F[te][:, i0:i1, j0:j1], truth[te][:, i0:i1, j0:j1]))
        r = float(np.sqrt(np.nanmean((F[te] - truth[te])[:, hold] ** 2)))
        rep[name] = {"kl": k, "ssim": s, "rmse": r}
        print(f"{name:<24}{k:>14.5f}{s:>10.4f}{r:>9.4f}")

    print(f"\nKL is a distribution test with NO spatial content: a field with")
    print(f"every value in the wrong place can still score 0. Read it beside")
    print(f"the amplitude/coherence curves, never instead of them.")
    print(f"SSIM uses an 11-cell window = 110 km at 10 km, so it is not")
    print(f"comparable across grid resolutions.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "distribution.json").write_text(json.dumps(rep, indent=1))
    print(f"\nwrote {OUT / 'distribution.json'}")


if __name__ == "__main__":
    main()
