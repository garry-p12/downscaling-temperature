"""Why the diffusion ensemble mean is less accurate than the field it corrects.

The ensemble mean came out at RMSE 0.8852 degC against 0.7047 for the
deterministic field the model is supposed to be perturbing. That cannot be
sampling noise: with 25 members and the measured member spread, the mean's
RMSE should land near 0.720. So the model's CONDITIONAL MEAN is displaced -
it is not centred on a zero residual.

This asks what kind of displacement it is, because the answer changes the
conclusion. A static per-cell offset is a calibration artefact and subtracts
out in one line, leaving the member texture (which beat the cheap baseline on
amplitude, coherence and sd ratio) at no cost in accuracy. A space-time
remainder is the model genuinely putting mass in the wrong place, and there is
nothing to recover.

Usage:
    python scripts/diffusion_bias.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation.fields import Store, decompose, predict_all     # noqa: E402
from evaluation.offset_correction import (ridge_fit_predict,    # noqa: E402
                                          subregion_means)

ARM = "aorc_s1337"
ENS = REPO / "outputs" / "diffusion" / "ensemble_test.npy"


def main():
    st = Store("data_store_sc/aorc/dataset.zarr", cfg_name="configs/data_sc_aorc.yaml")
    tr, te, hold = st.i_train, st.i_test, st.m_hold

    # The same deterministic field train_diffusion.py conditioned on, rebuilt
    # here so the comparison is against the exact object, not a re-fit.
    det_anom = predict_all(st, ARM, "last")
    anom = st.truth() - det_anom
    X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=st.dx_km)
    est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
    det = det_anom + est[:, None, None]                 # anomaly space
    truth = st.truth()                                  # anomaly space

    ens = np.load(ENS)                                  # anomaly space as saved
    emean = ens.mean(0)

    # ens was sampled on the test split only, so det/truth are cropped to it
    # rather than the ensemble being indexed.
    detT, truthT = det[te], truth[te]
    rms = lambda e: float(np.sqrt(np.nanmean(e[:, hold] ** 2)))
    e_det = detT - truthT
    e_ens = emean - truthT
    print(f"{'field':<34}{'RMSE':>9}")
    print(f"{'deterministic':<34}{rms(e_det):>9.4f}")
    print(f"{'diffusion ensemble mean':<34}{rms(e_ens):>9.4f}")

    # What the mean's extra error is made of. decompose() splits a residual
    # stack into a uniform daily offset, a static per-cell pattern and the
    # space-time remainder; only the first two are removable after the fact.
    print(f"\nerror budget of the ensemble mean (% of variance)")
    print(f"{'':<32}{'ens mean':>10}{'det':>10}")
    _, _, _, d = decompose(e_ens, hold)
    _, _, _, b = decompose(e_det, hold)
    for k in ("offset", "static", "remainder"):
        print(f"  {k:<30}{100*d[k]:>10.1f}{100*b[k]:>10.1f}")

    # The residual the model actually drew, as a field: mean over members of
    # (sample - det). If this is a static map it is a bias; if it is noise in
    # time it is misplacement.
    r = emean - detT
    static = np.nanmean(r, axis=0)
    print(f"\nmean sampled residual, held-out cells")
    print(f"  domain mean                   {float(np.nanmean(r[:, hold])):>8.4f} degC")
    print(f"  static map sd                 {float(np.nanstd(static[hold])):>8.4f} degC")
    print(f"  sd about that map             "
          f"{float(np.nanstd((r - static[None])[:, hold])):>8.4f} degC")

    # The one-line correction: subtract the static map, measured on the
    # VALIDATION split so it is not fitted on the test year.
    va = np.where(st.split == "val")[0]
    print(f"\n[note] the static map above is measured on test; refitting it on "
          f"val needs a val ensemble,\n       which was not sampled. Reported "
          f"here as the ceiling such a correction could reach.")
    corr = emean - static[None]
    print(f"\n{'diffusion mean - static map (test-fit ceiling)':<46}"
          f"{rms(corr - truthT):>9.4f}")


if __name__ == "__main__":
    main()
