"""Export the deterministic inference fields at 25 / 10 / 5 km.

`scripts/resolution_skill.py` builds these fields, scores them and then
throws them away - it writes a JSON summary and nothing else, which is why
the project has 5 km NUMBERS but has never had a 5 km MAP. This script runs
the same construction and persists enough to draw one:

  per grid   lat, lon, land, holdout, box, dx_km
             rmse      per-cell RMSE of the seed-mean over the test year
             truth / det / coarse   for a handful of named days

The day set is chosen ONCE, on the coarsest grid available, and reused by
date on every other grid, so the panels of a figure are the same days and
not merely the same number of days.

Small by construction: 5 km is 185 x 200, so one field-day is 148 kB and the
whole export is a few MB - it is meant to be pulled back from Vista over a
login session.

Usage (on Vista, where the stores and the 5 km checkpoints live):
    python scripts/export_resolution_fields.py --out outputs/resolution/fields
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

from common.config import load_config                            # noqa: E402
from evaluation.fields import Store, predict_all                 # noqa: E402
from evaluation.offset_correction import (ridge_fit_predict,     # noqa: E402
                                          subregion_means)

SEEDS = (1337, 7, 42)
GRIDS = [
    ("25 km", "configs/data_sc_25km.yaml", "data_store_sc/km25/dataset.zarr", "25km"),
    ("10 km", "configs/data_sc_aorc.yaml", "data_store_sc/aorc/dataset.zarr", "aorc"),
    ("5 km", "configs/data_sc_5km.yaml", "data_store_sc/km5/dataset.zarr", "5km"),
    ("1 km", "configs/data_sc_1km.yaml", "data_store_sc/km1/dataset.zarr", "1km"),
]


def one_grid(tag, cfg, store_path, prefix, want_dates):
    if not (REPO / store_path).exists():
        print("  %s: %s not built, skipping" % (tag, store_path))
        return None, want_dates
    arms = ["%s_s%d" % (prefix, s) for s in SEEDS]
    arms = [a for a in arms if (REPO / "checkpoints" / a / "last.pt").exists()]
    if not arms:
        print("  %s: no checkpoints matching %s_s*, skipping" % (tag, prefix))
        return None, want_dates

    st = Store(store_path, cfg_name=cfg)
    tr, te, hold, land = st.i_train, st.i_test, st.m_hold, st.land
    dx, box = st.dx_km, st.box
    truth = st.to_absolute(st.truth())[te].astype("float32")
    coarse = st.coarse(absolute=True)[te].astype("float32")

    # Identical to resolution_skill.one_grid: per-seed prediction, per-seed
    # offset ridge, then the seed mean. Sliced to the test split immediately
    # so no seed is ever held full-period.
    det = None
    for a in arms:
        pa = predict_all(st, a, "last")
        anom = st.truth() - pa
        X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=dx)
        est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
        d = (st.to_absolute(pa) + est[:, None, None])[te].astype("float32")
        det = d if det is None else det + d
        del pa, anom, d
    det /= len(arms)

    times = st.times[te]
    dates = [str(d)[:10] for d in times.values]

    if want_dates is None:
        box_mean = np.nanmean(np.where(hold, truth, np.nan), axis=(1, 2))
        err = np.sqrt(np.nanmean(((det - truth) ** 2)[:, hold], axis=1))
        want_dates = {
            "hottest": dates[int(np.nanargmax(box_mean))],
            "coldest": dates[int(np.nanargmin(box_mean))],
            "worst_error": dates[int(np.nanargmax(err))],
            "median": dates[int(np.argsort(box_mean)[len(box_mean) // 2])],
        }
        print("  days chosen on %s: %s" % (tag, json.dumps(want_dates)))

    idx = {k: dates.index(v) for k, v in want_dates.items() if v in dates}
    if len(idx) != len(want_dates):
        print("  %s: missing %s" % (tag, set(want_dates) - set(idx)))

    rec = {
        "tag": tag, "dx_km": dx, "box": np.array(box),
        "lat": st.LAT.astype("float32"), "lon": st.LON.astype("float32"),
        "land": land, "hold": hold,
        "rmse": np.sqrt(np.nanmean((det - truth) ** 2, axis=0)).astype("float32"),
        "day_names": np.array(list(idx)),
        "day_dates": np.array([want_dates[k] for k in idx]),
    }
    for k, i in idx.items():
        rec["truth_%s" % k] = truth[i]
        rec["det_%s" % k] = det[i]
        rec["coarse_%s" % k] = coarse[i]
    print("  %s  shape %s  holdout rmse %.4f"
          % (tag, land.shape,
             float(np.sqrt(np.nanmean((det - truth)[:, hold] ** 2)))))
    return rec, want_dates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/resolution/fields")
    ap.add_argument("--only", nargs="+", metavar="PREFIX", default=None,
                    help="export only these grids, by checkpoint prefix. The "
                         "others keep whatever npz they already have.")
    a = ap.parse_args()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)

    want = set(a.only or [])
    for w in want:
        if w not in {g[3] for g in GRIDS}:
            ap.error("unknown grid prefix %r; expected from %s"
                     % (w, sorted(g[3] for g in GRIDS)))

    # THE DAY SET IS INHERITED, NOT RECHOSEN. It is picked once on the first
    # grid that succeeds and then reused BY DATE, so the rows of the figure
    # are the same four days rather than merely four days each. A partial
    # rerun does not reach that first grid, so without this the days would be
    # chosen on whichever grid ran - and the new row would silently show
    # different days from the rows beside it, on a figure whose entire claim
    # is that its rows differ only in resolution.
    days = None
    dj = out / "days.json"
    if dj.exists():
        days = json.loads(dj.read_text())
        print("  day set inherited from %s: %s" % (dj.name, json.dumps(days)))

    for tag, cfg, store, prefix in GRIDS:
        if want and prefix not in want:
            print("  %s: not selected, keeping the existing npz" % tag)
            continue
        rec, days = one_grid(tag, cfg, store, prefix, days)
        if rec is None:
            continue
        f = out / ("%s.npz" % tag.replace(" ", ""))
        np.savez_compressed(f, **rec)
        print("    wrote %s  (%.1f MB)" % (f, f.stat().st_size / 1e6))
    if days:
        dj.write_text(json.dumps(days, indent=1))


if __name__ == "__main__":
    main()
