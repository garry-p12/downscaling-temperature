"""Is the day's terrain RESPONSE predictable from the day's weather?

Per-day spatial regressions of the day-varying fine structure on terrain give
R^2 = 0.188 on average and up to 0.725 - so terrain does shape the daily
anomaly, and the amount varies enormously by day. That is exactly the premise
of the weather-modulated interaction channels, which came out null.

The premise has two halves and only the first is now established:
  1. terrain response varies by day            - YES, 0.017 to 0.725
  2. that variation is predictable from weather - UNTESTED

This tests the second. Fit per-day coefficients beta(t) on every day, then try
to predict beta(t) from coarse daily weather, fitting on TRAIN days and
scoring on TEST. If beta is predictable the interaction idea was sound and the
implementations were at fault; if not, the nulls were inevitable and no
channel set could have worked.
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
land, tr, te = st.land, st.i_train, st.i_test
sigma = st.sigma_cells(60.0)
rim = max(2, int(np.ceil(3 * sigma)))
f = land.copy(); f[:rim] = False; f[-rim:] = False
f[:, :rim] = False; f[:, -rim:] = False
m = st.m_hold & f & land

T = st.to_absolute(st.truth())
T = np.where(np.isfinite(T), T,
             np.nanmean(np.where(land, T, np.nan), axis=(1, 2))[:, None, None])
hp = highpass(T, sigma)
V = hp - hp[tr].mean(0)                 # static removed using TRAIN days only

cols, used = [], []
for n in TERRAIN:
    if n not in st.stored:
        continue
    v = st.ds["input"].isel(time=0, channel_in=st.stored.index(n)).values[m]
    if np.isfinite(v).all() and v.std() > 0:
        cols.append((v - v.mean()) / (v.std() + 1e-9)); used.append(n)
A = np.c_[np.column_stack(cols), np.ones(int(m.sum()))]
pinv = np.linalg.pinv(A)
B = np.stack([pinv @ (V[k][m] - V[k][m].mean()) for k in range(V.shape[0])])
print(f"beta: {B.shape}  ({len(used)} terrain channels + intercept)")

# Daily weather predictors, all available at inference time.
c = st.coarse(absolute=True)
prev = c[np.maximum(np.arange(c.shape[0]) - 1, 0)]
doy = st.doy
W = np.column_stack([
    c[:, land].mean(1),                       # domain mean temperature
    c[:, land].std(1),                        # spatial spread
    (c - prev)[:, land].mean(1),              # day-to-day change
    np.abs(np.gradient(c, axis=1))[:, land].mean(1),
    np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
])
W = (W - W[tr].mean(0)) / (W[tr].std(0) + 1e-9)
W = np.c_[W, np.ones(len(W))]

print(f"\n{'coefficient':<14}{'sd(beta)':>10}{'train R^2':>11}{'TEST R^2':>10}")
tot_tr = tot_te = 0.0
for j, name in enumerate(used + ["intercept"]):
    y = B[:, j]
    w, *_ = np.linalg.lstsq(W[tr], y[tr], rcond=None)
    def r2(idx):
        p = W[idx] @ w
        yy = y[idx] - y[idx].mean()
        return 1 - float(((y[idx] - p) ** 2).sum()) / float((yy ** 2).sum() + 1e-12)
    a, b = r2(tr), r2(te)
    tot_tr += a; tot_te += b
    print(f"{name:<14}{y.std():>10.4f}{a:>11.3f}{b:>10.3f}")
print(f"{'mean':<14}{'':>10}{tot_tr/len(used+['i']):>11.3f}"
      f"{tot_te/len(used+['i']):>10.3f}")

# What does that buy in field terms? Reconstruct test-day fields from
# weather-predicted betas and compare with the per-day oracle fit.
Bhat = np.column_stack([W @ np.linalg.lstsq(W[tr], B[:, j][tr], rcond=None)[0]
                        for j in range(B.shape[1])])
def field_r2(beta_src, idx):
    out = []
    for k in idx:
        y = V[k][m] - V[k][m].mean()
        p = A @ beta_src[k]
        out.append(1 - float(((y - p) ** 2).sum()) / float((y ** 2).sum() + 1e-12))
    return float(np.mean(out))
print(f"\nday-varying field R^2 on TEST days")
print(f"  per-day oracle betas       {field_r2(B, te):.3f}")
print(f"  weather-predicted betas    {field_r2(Bhat, te):.3f}")
print(f"  train-mean betas (static)  {field_r2(np.repeat(B[tr].mean(0)[None], len(V), 0), te):.3f}")
