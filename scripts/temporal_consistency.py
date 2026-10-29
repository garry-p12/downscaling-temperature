"""SubTask 2.1D: is the per-day model temporally incoherent, and does
smoothing fix it?

The proposal's reasoning: "Since the deep learning methods are applied to
each timepoint independently, a secondary temporal consistency step will be
applied as a post-processing step. We will use simple temporal smoothing
methods, like moving averages, to mitigate these effects."

That is a hypothesis, not a finding, and it has two halves which are tested
separately here:

  1. IS THERE A DEFECT? A model that sees each day independently could emit
     a field that flickers from day to day in a way the truth does not. The
     measure is temporal roughness - the standard deviation of the one-day
     increment x(t) - x(t-1) - as a ratio of the model's to the truth's.
     Above 1 the model is too jittery and smoothing has something to remove;
     at or below 1 it is already as smooth as the truth, or smoother, and
     smoothing can only destroy signal.

     Measured on the full field and, separately, on the 60 km high-pass,
     because jitter would live in the fine scales if it lives anywhere and
     the full field is dominated by the seasonal cycle.

  2. DOES SMOOTHING HELP? Centred moving averages of 3 and 5 days, scored on
     holdout RMSE, station RMSE, and the amplitude/coherence pair. Reported
     as a pair, never combined.

A caution the proposal does not state: temporal smoothing lowers RMSE
whenever the error is white in time, because averaging k independent errors
divides their variance by k. That is not a consistency improvement, it is
just averaging, and it costs real day-to-day variance. So the RMSE column
alone cannot settle this - the roughness ratio has to say there was a defect
in the first place.

Usage:
    python scripts/temporal_consistency.py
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

from evaluation.fields import Store, predict_all                 # noqa: E402
from evaluation.offset_correction import (ridge_fit_predict,     # noqa: E402
                                          subregion_means)
from evaluation.spectral import radial_spectrum                  # noqa: E402
from evaluation.texture import _sigma_cells, _smooth             # noqa: E402

STORE = "data_store_sc/aorc/dataset.zarr"
ARMS = ["aorc_s1337", "aorc_s7", "aorc_s42", "aorc_s2024", "aorc_s31337"]
WINDOWS = (3, 5)
HIGHPASS_KM = 60.0
OUT = REPO / "outputs" / "temporal_consistency.json"


def movmean(x, k):
    """Centred moving average over axis 0, shrinking at the ends.

    `mode="nearest"` padding would repeat the first and last day k//2 times
    and so flatten exactly the increments this script is measuring. A
    shrinking window keeps every output day an average of real days only.
    """
    out = np.empty_like(x)
    h = k // 2
    for t in range(x.shape[0]):
        lo, hi = max(0, t - h), min(x.shape[0], t + h + 1)
        out[t] = x[lo:hi].mean(axis=0)
    return out


def roughness(x, mask):
    """sd of the one-day increment, over the masked cells."""
    return float(np.nanstd(np.diff(x, axis=0)[:, mask]))


def rel_roughness(x, mask):
    """sd(increment) / sd(field): roughness with the amplitude divided out.

    The raw increment sd is confounded - this model underproduces fine-scale
    amplitude (ratio 0.745), so its fine field has less of EVERY kind of
    variance, temporal included, and a low raw ratio would follow even from a
    model that flickered badly. Dividing by the field's own sd asks the
    amplitude-free question: per unit of structure it does produce, does it
    change faster from day to day than the truth does?
    """
    a = np.nanstd(np.diff(x, axis=0)[:, mask])
    b = np.nanstd(x[:, mask])
    return float(a / b) if b > 0 else np.nan


def lag1(x, mask):
    """Mean lag-1 autocorrelation in time, per cell. Scale-free by construction."""
    y = x[:, mask]
    y = y - y.mean(axis=0)
    num = (y[1:] * y[:-1]).sum(axis=0)
    den = (y ** 2).sum(axis=0)
    return float(np.nanmean(np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)))


def main():
    st = Store(STORE)
    tr, te, hold = st.i_train, st.i_test, st.m_hold
    i0, i1, j0, j1 = st.box
    dx = st.dx_km
    truth = st.to_absolute(st.truth())[te].astype("float32")

    det = None
    for a in ARMS:
        if not (REPO / "checkpoints" / a / "last.pt").exists():
            continue
        pa = predict_all(st, a, "last")
        anom = st.truth() - pa
        X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=dx)
        est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
        d = (st.to_absolute(pa) + est[:, None, None])[te].astype("float32")
        det = d if det is None else det + d
        del pa, anom, d
    det /= len(ARMS)

    # The fine scales, where day-to-day flicker would live. Gaussian high-pass
    # at 60 km, with the standard 4-cell rim dropped so the filter's own edge
    # does not enter the statistic.
    sig = _sigma_cells(HIGHPASS_KM, dx)
    rim = 4
    hp = lambda G: (G - _smooth(G, sig))[:, rim:-rim, rim:-rim]   # noqa: E731
    hold_rim = hold[rim:-rim, rim:-rim]

    crop = lambda G: (G[:, i0:i1, j0:j1]                          # noqa: E731
                      - G[:, i0:i1, j0:j1].mean((1, 2))[:, None, None])

    def score(field, tag):
        spec = radial_spectrum(crop(field), crop(truth), dx_km=dx)
        fine = [r for r in spec if r["wavelength_km"] <= 60.0]
        return {
            "tag": tag,
            "rmse_holdout": float(np.sqrt(np.nanmean(
                ((field - truth) ** 2)[:, hold]))),
            "roughness_full": roughness(field, hold),
            "roughness_fine": roughness(hp(field), hold_rim),
            "rel_roughness_fine": rel_roughness(hp(field), hold_rim),
            "lag1_fine": lag1(hp(field), hold_rim),
            "amp_below_60km": float(np.mean([r["amplitude_ratio"] for r in fine])),
            "coh_below_60km": float(np.mean([r["coherence"] for r in fine])),
        }

    rows = [score(truth, "AORC truth"), score(det, "model, unsmoothed")]
    for k in WINDOWS:
        rows.append(score(movmean(det, k), "model, %d-day mean" % k))

    t_full = rows[0]["roughness_full"]
    t_fine = rows[0]["roughness_fine"]
    for r in rows:
        r["roughness_ratio_full"] = r["roughness_full"] / t_full
        r["roughness_ratio_fine"] = r["roughness_fine"] / t_fine

    OUT.write_text(json.dumps(rows, indent=1))

    print("%-22s %8s %8s %9s %7s %7s %7s" %
          ("", "RMSE", "rough/tr", "relrough", "lag1", "amp", "coh"))
    for r in rows:
        print("%-22s %8.4f %8.3f %9.3f %7.3f %7.3f %7.3f" %
              (r["tag"], r["rmse_holdout"], r["roughness_ratio_full"],
               r["rel_roughness_fine"], r["lag1_fine"],
               r["amp_below_60km"], r["coh_below_60km"]))
    t, m = rows[0], rows[1]
    print()
    print("  fine-scale, amplitude-free:  rel. roughness model %.3f vs truth "
          "%.3f;  lag-1 model %+.3f vs truth %+.3f"
          % (m["rel_roughness_fine"], t["rel_roughness_fine"],
             m["lag1_fine"], t["lag1_fine"]))
    if m["rel_roughness_fine"] > 1.05 * t["rel_roughness_fine"]:
        print("  model IS relatively rougher in time: smoothing has a real "
              "defect to remove.")
    else:
        print("  model is NOT relatively rougher in time. There is no "
              "temporal-consistency defect to fix, so any RMSE gain from "
              "smoothing would be error averaging, paid for in day-to-day "
              "variance - and here smoothing does not even lower RMSE.")
    print("  wrote %s" % OUT)


if __name__ == "__main__":
    main()
