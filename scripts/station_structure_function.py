"""Validate spatial texture against thermometers, which individually cannot.

A single station is a point and says nothing about spatial structure. A PAIR of
stations at separation d does: the variance over time of their difference is a
direct observational measure of how much the field varies across distance d.
Collect that over all pairs and you have a structure function - the same
quantity the amplitude ratio measures, built entirely from instruments, with no
gridded product involved.

This is the answer to "how would we know the texture is right".

Two versions, because they separate the halves we already know behave
differently:
  total  mean squared difference, includes the static offset between sites
         (elevation, siting) - so it is contaminated by representativeness
  vary   variance of the difference time series, which removes any constant
         offset and isolates the DAY-TO-DAY structure, the half the model is
         bad at

A product with too little fine-scale variance shows too small a structure
function at short separations. Representativeness error inflates every curve by
roughly a constant, so compare SHAPES across separations, and read the gap
between products at a given d rather than the absolute level.
"""
import os, sys, gzip
sys.path.insert(0, ".")
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")
import numpy as np, pandas as pd
from evaluation.fields import Store, predict_all
from evaluation.station_panel import CACHE, MIN_HOURS, load_panel
from evaluation.texture import apply_gains, fit_gains

YEAR = 2023
BINS = [(0, 30), (30, 60), (60, 90), (90, 130), (130, 180), (180, 250), (250, 400)]

def obs(usaf, wban, year):
    f = CACHE / f"{usaf}-{wban}-{year}.gz"
    if not f.exists():
        return None
    with gzip.open(f, "rt") as fh:
        df = pd.read_fwf(fh, header=None,
                         colspecs=[(0, 4), (5, 7), (8, 11), (11, 13), (13, 19)],
                         names=["y", "m", "d", "h", "tmp"])
    df = df[df.tmp > -9000]
    if df.empty:
        return None
    t = pd.to_datetime(dict(year=df.y, month=df.m, day=df.d), errors="coerce")
    df = df.assign(t=t).dropna(subset=["t"])
    g = (df.tmp / 10.0).groupby(df.t)
    return g.mean()[g.count() >= MIN_HOURS]

def haversine(a, b, c, d):
    R = 6371.0
    p1, p2 = np.radians(a), np.radians(c)
    dp, dl = p2 - p1, np.radians(d - b)
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(h))

st_a = Store("data_store_sc/aorc/dataset.zarr", cfg_name="configs/data_sc_aorc.yaml")
st_e = Store("data_store_sc/super/dataset.zarr", cfg_name="configs/data_sc_super.yaml")
times = st_a.times
aorc = st_a.to_absolute(st_a.truth())
era = st_e.to_absolute(st_e.truth())
pred = st_a.to_absolute(predict_all(st_a, "aorc_s1337", "last"))
coarse = st_a.coarse(absolute=True)

land = st_a.land
def fill(F, idx):
    g = F[idx].copy()
    return np.where(np.isfinite(g), g,
                    np.nanmean(np.where(land, g, np.nan), axis=(1, 2))[:, None, None])
tr, te = st_a.i_train, st_a.i_test
gains = fit_gains(fill(pred, tr), fill(aorc, tr), st_a.m_hold, st_a.dx_km)
corr_full = pred.copy()
corr_full[te] = apply_gains(fill(pred, te), gains, st_a.dx_km)

panel = [s for s in load_panel(st_a) if obs(s["usaf"], s["wban"], YEAR) is not None]
O = {s["key"]: obs(s["usaf"], s["wban"], YEAR) for s in panel}
print(f"{len(panel)} stations with {YEAR} data\n")

FIELDS = [("stations", None), ("AORC", aorc), ("ERA5-Land", era),
          ("interp POWER", coarse), ("model", pred), ("model+corr", corr_full)]
acc = {n: {b: [] for b in BINS} for n, _ in FIELDS}
acc_v = {n: {b: [] for b in BINS} for n, _ in FIELDS}
npair = {b: 0 for b in BINS}

for a in range(len(panel)):
    for b in range(a + 1, len(panel)):
        s1, s2 = panel[a], panel[b]
        d = haversine(s1["lat"], s1["lon"], s2["lat"], s2["lon"])
        bin_ = next((x for x in BINS if x[0] <= d < x[1]), None)
        if bin_ is None:
            continue
        o1, o2 = O[s1["key"]], O[s2["key"]]
        common = o1.index.intersection(o2.index).intersection(times)
        if len(common) < 150:
            continue
        npair[bin_] += 1
        ig = times.get_indexer(common)
        do = o1.reindex(common).values - o2.reindex(common).values
        acc["stations"][bin_].append(np.nanmean(do ** 2))
        acc_v["stations"][bin_].append(np.nanvar(do))
        for name, F in FIELDS[1:]:
            df_ = F[ig, s1["row"], s1["col"]] - F[ig, s2["row"], s2["col"]]
            acc[name][bin_].append(np.nanmean(df_ ** 2))
            acc_v[name][bin_].append(np.nanvar(df_))

for title, A in (("TOTAL mean squared difference (degC^2)", acc),
                 ("DAY-VARYING variance of the difference (degC^2)", acc_v)):
    print(f"=== {title}")
    print(f"{'separation':>12}{'pairs':>7}" + "".join(f"{n:>13}" for n, _ in FIELDS))
    for bn in BINS:
        if npair[bn] == 0:
            continue
        row = "".join(f"{np.mean(A[n][bn]):>13.3f}" if A[n][bn] else f"{'-':>13}"
                      for n, _ in FIELDS)
        print(f"{f'{bn[0]}-{bn[1]} km':>12}{npair[bn]:>7}{row}")
    print()
