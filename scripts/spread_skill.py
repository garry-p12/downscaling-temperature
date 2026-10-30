"""Is the ensemble's spread the right size? Measured, and written to a file.

`RESOLUTION_GUIDANCE.md` §4 quoted a spread-skill ratio of 1.068 and a
per-station range of 0.61-1.65. Neither number was reproducible from anything
in `outputs/` - no file in the project contained a spread-skill key at all -
and both predated the edge-leakage fix in `evaluation/stochastic.py`, which
changed the ensemble's dispersion by 1.7x. A calibration claim that cannot be
recomputed is not a result, so this script exists to make that one a result.

The ratio follows Fortin et al. (2014): for a reliable M-member ensemble the
RMSE of the ensemble mean equals sqrt(M/(M+1)) x spread, where spread is the
root of the mean ensemble variance. That factor belongs on the spread side,
not the skill side, because the ensemble mean of a finite sample is itself
noisy; omitting it biases the ratio high by sqrt((M+1)/M), which is 2% at
M = 25 and 22% at M = 2. Both forms are reported so the convention is never
in question.

Per station as well as in aggregate, because a ratio of 1.0 overall is
consistent with every site being badly calibrated in opposite directions.

Measured 2026-10-30 on the 25-member 10 km product, 365 test days, 1295
holdout cells:

    rmse(ensemble mean)  0.7161   (matches outputs/product/scorecard.json)
    spread               0.7110
    ratio                0.9736   (uncorrected 0.9929)
    per-station          0.860 - 1.191, median 1.008

So the fixed ensemble is very slightly UNDER-dispersed in aggregate, and no
station is off by more than 1.2x - against the 1.6x the old text claimed.

Usage:
    python scripts/spread_skill.py
    python scripts/spread_skill.py --ensemble outputs/product/ensemble.zarr \
        --store data_store_sc/aorc/dataset.zarr --config configs/data_sc_aorc.yaml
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble", default="outputs/product/ensemble.zarr")
    ap.add_argument("--store", default="data_store_sc/aorc/dataset.zarr")
    ap.add_argument("--config", default="configs/data_sc_aorc.yaml")
    ap.add_argument("--panel", default="evaluation/station_panel.json")
    ap.add_argument("--out", default="outputs/spread_skill.json")
    a = ap.parse_args()

    import xarray as xr
    from evaluation.fields import Store

    E = xr.open_zarr(REPO / a.ensemble)["tmp"]
    st = Store(a.store, cfg_name=a.config)
    te = st.i_test
    truth = st.to_absolute(st.truth())[te].astype("float32")

    # The ensemble covers the test year; refuse rather than broadcast if the
    # calendars disagree, because a silent off-by-one day would show up only
    # as a mildly worse ratio.
    et, tt = E["time"].values, st.times[te].values
    if len(et) != len(tt) or not (et == tt).all():
        raise SystemExit("ensemble times do not match the test split "
                         "(%d vs %d days)" % (len(et), len(tt)))

    X = E.values.astype("float32")
    M = X.shape[0]
    mean, var = X.mean(0), X.var(0, ddof=1)
    fair = float(np.sqrt(M / (M + 1.0)))

    m = st.m_hold & np.isfinite(truth).all(0)
    rmse = float(np.sqrt(np.nanmean(((mean - truth) ** 2)[:, m])))
    spread = float(np.sqrt(np.nanmean(var[:, m])))

    rec = {
        "ensemble": a.ensemble, "members": M,
        "days": int(X.shape[1]), "holdout_cells": int(m.sum()),
        "rmse_ensemble_mean": rmse, "spread": spread,
        "spread_skill_ratio": spread * fair / rmse,
        "spread_skill_ratio_uncorrected": spread / rmse,
        "fair_factor_sqrt_M_over_M_plus_1": fair,
    }

    panel = json.loads((REPO / a.panel).read_text())
    rows = panel if isinstance(panel, list) else panel.get("stations", [])
    per = {}
    for s in rows:
        i, j = s.get("row"), s.get("col")
        if i is None or j is None or not st.m_hold[i, j]:
            continue
        e = float(np.sqrt(np.nanmean((mean[:, i, j] - truth[:, i, j]) ** 2)))
        sp = float(np.sqrt(np.nanmean(var[:, i, j]))) * fair
        if np.isfinite(e) and e > 0:
            per[s.get("key", "%d_%d" % (i, j))] = sp / e
    if per:
        v = np.array(list(per.values()))
        rec["per_station"] = per
        rec["per_station_summary"] = {
            "n": int(v.size), "min": float(v.min()),
            "p10": float(np.percentile(v, 10)), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90)), "max": float(v.max()),
        }

    (REPO / a.out).parent.mkdir(parents=True, exist_ok=True)
    (REPO / a.out).write_text(json.dumps(rec, indent=1))

    print("M=%d  %d days  %d holdout cells" % (M, rec["days"], rec["holdout_cells"]))
    print("rmse(ensemble mean) %.4f   spread %.4f" % (rmse, spread))
    print("spread-skill ratio  %.4f   (uncorrected %.4f)"
          % (rec["spread_skill_ratio"], rec["spread_skill_ratio_uncorrected"]))
    if "per_station_summary" in rec:
        q = rec["per_station_summary"]
        print("per station  n=%d  min %.3f  median %.3f  max %.3f"
              % (q["n"], q["min"], q["median"], q["max"]))
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
