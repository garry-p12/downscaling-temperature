"""Can terrain explain the DAY-VARYING fine structure, even in principle?

Terrain explains 44% of Tmean's STATIC fine-scale pattern - the half the model
already reproduces at r = 0.906. The unexplained half is the day-varying one,
stuck at r ~ 0.30 through every intervention tried.

The weather-modulated interaction channels were built on the premise that
terrain's effect on a given day depends on that day's weather. They came out
null on RMSE and harmful on texture placement. This asks whether the premise
had a ceiling above zero at all: fit, FOR EACH DAY SEPARATELY, a spatial
regression of that day's fine-scale anomaly on the terrain channels, and look
at the R^2.

Per-day fitting is deliberately generous - far more freedom than any
weather-modulated channel set gives a model, since each day gets its own
coefficients with no need to predict them from weather. It is therefore an
upper bound. If this ceiling is near zero, no interaction scheme could have
worked and the nulls were inevitable.
"""
import os, sys
from pathlib import Path

# Resolved from this file, never hardcoded. An absolute developer path works
# on the one machine it was written on and fails everywhere else - and here it
# failed INSIDE a slurm step guarded by `|| true`, so the job exited 0 and the
# missing result looked like a result that had nothing to say.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")
import numpy as np
from evaluation.fields import Store, highpass

TERRAIN = ["elev_std", "tpi", "slope_mean", "northness", "eastness",
           "dem", "coastal_dist", "urban_frac"]
ZARR = os.environ.get("TC_ZARR", "data_store_sc/aorc/dataset.zarr")
CFG = os.environ.get("TC_CFG", "configs/data_sc_aorc.yaml")
print(f"store: {ZARR}")
st = Store(ZARR, cfg_name=CFG)
te, land = st.i_test, st.land
sigma = st.sigma_cells(60.0)
rim = max(2, int(np.ceil(3 * sigma)))
f = land.copy(); f[:rim] = False; f[-rim:] = False
f[:, :rim] = False; f[:, -rim:] = False
m = st.m_hold & f & land

T = st.to_absolute(st.truth())[te]
T = np.where(np.isfinite(T), T,
             np.nanmean(np.where(land, T, np.nan), axis=(1, 2))[:, None, None])
hp = highpass(T, sigma)
static = hp.mean(0)
V = hp - static                      # the day-varying half

cols, used = [], []
for n in TERRAIN:
    if n not in st.stored:
        continue
    v = st.ds["input"].isel(time=0, channel_in=st.stored.index(n)).values[m]
    if not np.isfinite(v).all() or v.std() == 0:
        continue
    cols.append((v - v.mean()) / (v.std() + 1e-9)); used.append(n)
A = np.c_[np.column_stack(cols), np.ones(int(m.sum()))]
pinv = np.linalg.pinv(A)
print(f"{len(used)} terrain channels, {int(m.sum())} cells, {V.shape[0]} days")

def r2(y):
    y = y - y.mean()
    p = A @ (pinv @ y)
    return 1.0 - float(((y - p) ** 2).sum()) / float((y ** 2).sum() + 1e-12)

r_static = r2(static[m])
rs = np.array([r2(V[k][m]) for k in range(V.shape[0])])
print(f"\nstatic pattern        R^2 = {r_static:.3f}")
print(f"day-varying, per day  R^2 = {rs.mean():.3f} mean, {np.median(rs):.3f} median")
print(f"                      range {rs.min():.3f} - {rs.max():.3f}")
for q in (50, 75, 90, 99):
    print(f"                      {q}th pct {np.percentile(rs, q):.3f}")
print(f"  days above R^2 0.2: {(rs > 0.2).sum()}/{len(rs)}")

# A null: the same fit against shuffled days tells us what R^2 this many
# free coefficients buys on noise.
rng = np.random.default_rng(0)
null = np.array([r2(rng.permutation(V[k][m])) for k in range(0, V.shape[0], 5)])
print(f"\nshuffled-cell null    R^2 = {null.mean():.3f} "
      f"(what {len(used)+1} coefficients buy on noise)")
print(f"signal above null     {rs.mean() - null.mean():+.3f}")
