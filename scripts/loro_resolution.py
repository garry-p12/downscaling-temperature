"""Does the refinement penalty reproduce outside Austin?

§9 found that refining 10 km -> 5 km makes station accuracy significantly
worse, and §13 found that the structural constraints reproduce in three other
regions. The refinement result itself is still a single-region claim. This
pairs the two: the SAME region held out at both resolutions, so the station
comparison is within-region and the paired test is like for like.

Austin is included as the reference and must reproduce the published +0.0196.

A note on panels. A station panel's contents depend on the holdout box, not
only on the grid, so there is one per (region, resolution) and the comparison
uses the intersection of the two panels for a region. Scoring a region's 5 km
model on Austin's panel would compare different thermometers and call the
difference resolution.

Usage:
    python scripts/loro_resolution.py
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation.fields import Store, predict_all                  # noqa: E402
from evaluation.offset_correction import (ridge_fit_predict,      # noqa: E402
                                          subregion_means)
from evaluation.station_panel import (CACHE, MIN_HOURS,           # noqa: E402
                                      load_panel)

OUT = REPO / "outputs" / "loro"
SEEDS = (1337, 7)

# region -> (10 km config, 10 km prefix, 5 km config, 5 km prefix)
REGIONS = [
    ("austin", "configs/data_sc_aorc.yaml", "aorc",
     "configs/data_sc_5km.yaml", "5km"),
    ("west", "configs/data_sc_aorc_west.yaml", "loro_west",
     "configs/data_sc_5km_west.yaml", "loro5_west"),
    ("coast", "configs/data_sc_aorc_coast.yaml", "loro_coast",
     "configs/data_sc_5km_coast.yaml", "loro5_coast"),
    ("north", "configs/data_sc_aorc_north.yaml", "loro_north",
     "configs/data_sc_5km_north.yaml", "loro5_north"),
]
STORES = {"10": "data_store_sc/aorc/dataset.zarr",
          "5": "data_store_sc/km5/dataset.zarr"}


def station_obs(usaf, wban, year):
    f = CACHE / f"{usaf}-{wban}-{year}.gz"
    if not f.exists():
        return None
    with gzip.open(f, "rt") as fh:
        d = pd.read_fwf(fh, header=None,
                        colspecs=[(0, 4), (5, 7), (8, 11), (11, 13), (13, 19)],
                        names=["y", "m", "d", "h", "tmp"])
    d = d[d.tmp > -9000]
    if d.empty:
        return None
    t = pd.to_datetime(dict(year=d.y, month=d.m, day=d.d), errors="coerce")
    d = d.assign(t=t).dropna(subset=["t"])
    g = (d.tmp / 10.0).groupby(d.t)
    return g.mean()[g.count() >= MIN_HOURS]


def per_station(store_path, cfg, prefix, keep=None):
    arms = [f"{prefix}_s{s}" for s in SEEDS]
    arms = [a for a in arms if (REPO / "checkpoints" / a / "last.pt").exists()]
    if not arms:
        return None, None
    st = Store(store_path, cfg_name=cfg)
    tr, te, hold, land = st.i_train, st.i_test, st.m_hold, st.land
    fill = lambda G: np.where(
        np.isfinite(G), G,
        np.nanmean(np.where(land, G, np.nan), axis=(1, 2))[:, None, None])
    det = None
    for a in arms:
        pa = predict_all(st, a, "last")
        anom = st.truth() - pa
        X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=st.dx_km)
        est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
        d = (st.to_absolute(pa) + est[:, None, None])[te].astype("float32")
        det = d if det is None else det + d
        del pa, anom, d
    det = fill(det / len(arms))
    times = st.times[te]
    out = {}
    for s in load_panel(st):
        if keep is not None and s["key"] not in keep:
            continue
        o = station_obs(s["usaf"], s["wban"], 2023)
        if o is None:
            continue
        common = o.index.intersection(times)
        if len(common) < 100:
            continue
        ig = times.get_indexer(common)
        e = det[ig, s["row"], s["col"]] - o.reindex(common).values
        out[s["key"]] = float(np.sqrt(np.nanmean(e ** 2)))
    return out, {s["key"] for s in load_panel(st)}


def paired(a, b, rng, n=5000):
    keys = sorted(set(a) & set(b))
    d = np.array([b[k] - a[k] for k in keys])
    bs = np.array([rng.choice(d, d.size).mean() for _ in range(n)])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(keys)


def main():
    rng = np.random.default_rng(31)
    rows = []
    for region, c10, p10, c5, p5 in REGIONS:
        a, ka = per_station(STORES["10"], c10, p10)
        if a is None:
            print(f"  {region}: no 10 km checkpoints, skipping"); continue
        b, kb = per_station(STORES["5"], c5, p5, keep=set(a))
        if b is None:
            print(f"  {region}: no 5 km checkpoints, skipping"); continue
        a = {k: v for k, v in a.items() if k in b}
        # An empty intersection is a missing-data condition, not a result.
        # Building a panel lists stations; it does not fetch their
        # observations, and without them station_obs returns None for every
        # site and the paired test quietly produces nan with a "Mean of empty
        # slice" warning. Run scripts/fetch_region_obs.py first.
        if not a:
            print(f"  {region}: NO station observations cached for this "
                  f"region's panel ({len(ka)} stations listed). Run "
                  f"scripts/fetch_region_obs.py, then retry.")
            continue
        m, lo, hi, n = paired(a, b, rng)
        sig = lo > 0 or hi < 0
        rows.append(dict(region=region, n=n, rmse10=float(
            np.sqrt(np.mean([v ** 2 for v in a.values()]))),
            rmse5=float(np.sqrt(np.mean([v ** 2 for v in b.values()]))),
            delta=float(m), lo=float(lo), hi=float(hi), significant=bool(sig)))
        print(f"  {region}: {n} shared stations")

    if not rows:
        print("nothing to report"); return
    print(f"\n{'region':<8}{'stn':>5}{'10 km':>9}{'5 km':>9}"
          f"{'change on refining':>20}{'95% CI':>22}")
    for r in rows:
        # Built first, not nested inside the f-string: nested same-type quotes
        # inside an f-string are a 3.12 feature and Vista runs 3.11, so the
        # nested form parses locally and is a SyntaxError on the cluster.
        ci = "[%+.4f, %+.4f]" % (r["lo"], r["hi"])
        star = "  *" if r["significant"] else ""
        print(f"{r['region']:<8}{r['n']:>5}{r['rmse10']:>9.4f}"
              f"{r['rmse5']:>9.4f}{r['delta']:>20.4f}{ci:>22}{star}")
    print(f"  POSITIVE means refining to 5 km made that region WORSE.")
    print(f"  * marks an interval excluding zero.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "loro_resolution.json").write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {OUT / 'loro_resolution.json'}")


if __name__ == "__main__":
    main()
