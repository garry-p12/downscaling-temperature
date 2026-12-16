"""Does the downscaling help on the days the grid actually fails?

The proposal's own motivating story is the February 2021 blackout and the 2023
ice storm, and SubTask 3.1B asks for heat wave and cold snap capture
explicitly. Nothing in this project had ever been evaluated on extremes - every
number so far is an average over all days, and an average is exactly the
statistic that hides what happens in the tail.

Two things are measured, and they are different questions:

  ACCURACY ON EXTREMES   is the error larger on extreme days than on ordinary
                         ones, for each method?
  TAIL PRESERVATION      does the downscaled field reproduce the SPATIAL
                         SPREAD on those days, or flatten it? A method can
                         have good RMSE and still erase the hot and cold
                         corners of the domain, which is what a grid operator
                         is looking for.

Methods compared, which is the proposal's question (ii) - AI against
traditional:

  interpolated POWER   the no-model floor
  BCSD                 quantile mapping fitted per calendar month on train
  lapse rate           elevation-based correction
  DeepSD + offset      this project's product

A NOTE ON SPLITS THAT MATTERS. The test split is 2023, so the summer 2023 heat
wave is fully out of sample. February 2021 (Uri) falls in the TRAIN years - but
the Austin box is a SPATIAL holdout, masked out of the loss on every day, so
the model never saw those cells at any time. Uri is therefore out of sample in
space and in sample in time, and is labelled that way rather than quietly
pooled with 2023.

Usage:
    python scripts/extreme_events.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation.baselines import BCSD, LapseRateBaseline        # noqa: E402
from evaluation.fields import Store, predict_all                # noqa: E402
from evaluation.offset_correction import (ridge_fit_predict,    # noqa: E402
                                          subregion_means)

ARM = "aorc_s1337"
OUT = REPO / "outputs" / "extremes"


def rmse(x):
    return float(np.sqrt(np.nanmean(np.asarray(x) ** 2)))


def main():
    st = Store("data_store_sc/aorc/dataset.zarr", cfg_name="configs/data_sc_aorc.yaml")
    tr, hold, land = st.i_train, st.m_hold, st.land
    times = st.times
    truth = st.to_absolute(st.truth())
    coarse = st.coarse(absolute=True)

    anom = st.truth() - predict_all(st, ARM, "last")
    X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=st.dx_km)
    est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
    model = st.to_absolute(predict_all(st, ARM, "last")) + est[:, None, None]

    bc = BCSD().fit(st.ds, "coarse_tmp", "tmp")
    bcsd = bc.predict(st.ds, "coarse_tmp") + st.clim[st.doy]
    try:
        lp = LapseRateBaseline().fit(st.ds, "coarse_tmp", "tmp")
        lapse = lp.predict(st.ds, "coarse_tmp") + st.clim[st.doy]
    except Exception as e:                                  # noqa: BLE001
        print(f"[lapse] unavailable ({e}); continuing without it")
        lapse = None

    METHODS = [("interpolated POWER", coarse), ("BCSD (quantile map)", bcsd)]
    if lapse is not None:
        METHODS.append(("lapse rate", lapse))
    METHODS.append(("DeepSD + offset", model))

    # ---- define the events ------------------------------------------------ #
    dm = np.array([np.nanmean(np.where(hold, truth[k], np.nan))
                   for k in range(truth.shape[0])])
    te = st.i_test
    hot = te[dm[te] >= np.percentile(dm[te], 95)]
    cold = te[dm[te] <= np.percentile(dm[te], 5)]
    ordinary = te[(dm[te] > np.percentile(dm[te], 25))
                  & (dm[te] < np.percentile(dm[te], 75))]
    uri = np.where((times >= "2021-02-10") & (times <= "2021-02-20"))[0]

    groups = [("all test days (2023)", te, "out of sample"),
              ("ordinary days (IQR)", ordinary, "out of sample"),
              ("hottest 5% (2023)", hot, "out of sample"),
              ("coldest 5% (2023)", cold, "out of sample"),
              ("Uri, 10-20 Feb 2021", uri, "spatial holdout, train year")]

    print(f"domain-mean temperature over the Austin box")
    print(f"  2023 hottest 5%  >= {np.percentile(dm[te], 95):.1f} degC "
          f"({len(hot)} days)")
    print(f"  2023 coldest 5%  <= {np.percentile(dm[te], 5):.1f} degC "
          f"({len(cold)} days)")
    print(f"  Uri window       {dm[uri].min():.1f} to {dm[uri].max():.1f} degC "
          f"({len(uri)} days)")

    print(f"\n=== RMSE over the held-out box (degC) ===")
    hdr = f"{'group':<26}" + "".join(f"{n[:17]:>19}" for n, _ in METHODS)
    print(hdr)
    report = {}
    for gname, idx, prov in groups:
        row = {}
        line = f"{gname:<26}"
        for mname, F in METHODS:
            r = rmse((F[idx] - truth[idx])[:, hold])
            row[mname] = r
            line += f"{r:>19.4f}"
        report[gname] = {"provenance": prov, "n_days": int(len(idx)), "rmse": row}
        print(line)

    # ---- tail preservation ------------------------------------------------ #
    # Spatial spread across the box on each day: does the method keep the hot
    # and cold corners, or flatten them toward the mean?
    print(f"\n=== spatial spread within the box, ratio to AORC truth ===")
    print(f"(1.00 = preserves the within-domain contrast; <1 = flattened)")
    print(hdr)
    for gname, idx, prov in groups:
        t_sd = np.nanstd(truth[idx][:, hold], axis=1).mean()
        line = f"{gname:<26}"
        for mname, F in METHODS:
            ratio = float(np.nanstd(F[idx][:, hold], axis=1).mean() / t_sd)
            report[gname].setdefault("spread_ratio", {})[mname] = ratio
            line += f"{ratio:>19.3f}"
        print(line)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "extremes.json").write_text(json.dumps(report, indent=1))
    print(f"\nwrote {OUT / 'extremes.json'}")


if __name__ == "__main__":
    main()
