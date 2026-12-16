"""Shared field loading for the map figures.

Every map figure in the repo needs the same four things: the store, the target
grid's lat/lon, the land/holdout masks, and the model's output on EVERY day
(not just the test split — the offset estimator is fit on the train days). That
last one is the expensive part, so it is cached to disk keyed by checkpoint
mtime: a figure script re-run after a tweak to its layout should not re-run
1826 forward passes.

Everything returned is in DEGREES C. The store holds anomalies relative to a
day-of-year climatology fitted on the training years, and mixing the two spaces
silently changes every number on a figure, so the conversion happens once here.
"""
from __future__ import annotations

import hashlib
import os
import sys
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from common import load_config  # noqa: E402
from common.grid import build_target_grid  # noqa: E402
from common.normalize import Normalizer  # noqa: E402
from data.build_dataset import NO_NORMALIZE  # noqa: E402
from models.model import load_checkpoint  # noqa: E402
from training.dataset import holdout_bounds  # noqa: E402

CACHE = REPO / ".field_cache"

# TACC login nodes cap how many threads a user may start. zarr v3 opens an
# unbounded I/O pool and xarray hands reads to dask, whose default scheduler
# opens another — together they trip the cap before a single field is read.
# This module is the door every figure and report goes through, so the limit is
# applied here rather than remembered at each call site; it has been forgotten
# five times already. Unset the variable and behaviour is unchanged.
if os.environ.get("DOWNSCALE_MAX_WORKERS"):
    import dask
    import zarr
    zarr.config.set({"threading.max_workers": int(os.environ["DOWNSCALE_MAX_WORKERS"])})
    dask.config.set(scheduler="synchronous")


class Store:
    """The store plus the geography every figure draws on top of it."""

    def __init__(self, zarr: str, cfg_name: str | None = None,
                 holdout: dict | None = None):
        self.path = Path(zarr)
        # load_config("data") resolves to the Colorado prototype unless
        # DOWNSCALE_CONFIG_data is exported. Every map figure is South-Central,
        # so name that config directly rather than depending on the caller's
        # environment — a figure drawn on the wrong domain is not obviously
        # wrong to look at.
        # SIM112 wants this upper-cased; it cannot be. common/config.py builds
        # the variable name as DOWNSCALE_CONFIG_<config stem>, and the stem is
        # "data".
        self.cfg = load_config(cfg_name or os.environ.get(
            "DOWNSCALE_CONFIG_data", "configs/data_sc_super.yaml"))  # noqa: SIM112
        self.ds = xr.open_zarr(zarr, consolidated=True)
        self.nz = Normalizer.load(str(self.path.parent / "norm_stats.json"))
        self.stored = self.ds["channel_in"].values.tolist()
        self.LAT, self.LON = build_target_grid(self.cfg["domain"], self.cfg["grid"]).latlon()

        self.box = holdout_bounds(self.ds, holdout or self.cfg["holdout"])
        i0, i1, j0, j1 = self.box
        # .isel(...).values, NOT .values[0, i]. The latter materialises the
        # whole (1826, C, 93, 100) input array — 2.15 GB on a 34-channel store
        # — just to read one 93x100 slice, and dies with an ArrayMemoryError
        # before the first field is ever plotted.
        self.land = self.ds["input"].isel(
            time=0, channel_in=self.stored.index("land_mask")).values > 0.5
        hold = np.zeros_like(self.land)
        hold[i0:i1, j0:j1] = True
        self.m_hold = hold & self.land
        self.m_train = (~hold) & self.land          # disjoint by construction

        self.split = self.ds["split"].values
        self.i_train = np.where(self.split == "train")[0]
        self.i_test = np.where(self.split == "test")[0]
        self.times = pd.DatetimeIndex(self.ds["time"].values)
        self.doy = self.times.dayofyear.values - 1

    # LAZY, and that is not a micro-optimisation. Each climatology is
    # (366, y, x) float32: 13 MB at 10 km but 1.35 GB at 1 km, and loading
    # both in __init__ cost 2.7 GB before any caller asked for them. A login
    # node caps ulimit -v at 8 GB, so `station_panel --build-panel`, which
    # only ever touches land and box, died in zstd decompression on the 1 km
    # store. Nothing else changes: every call site reads these as attributes.
    @cached_property
    def clim(self) -> np.ndarray:
        """Day-of-year climatology of the target, degC, fitted on train years."""
        return self.ds["clim_tmp"].values

    @cached_property
    def clim_coarse(self) -> np.ndarray:
        """The same for the interpolated coarse input."""
        return self.ds["clim_coarse_tmp"].values

    @property
    def shape(self):
        return self.land.shape

    @property
    def res_m(self) -> float:
        """Target cell size in metres, from the config this store was built with."""
        return float(self.cfg["grid"]["target_res_m"])

    @property
    def dx_km(self) -> float:
        """Target cell size in km.

        Every spectral and high-pass quantity in this repo is a distance, and
        a distance only becomes a number of cells once you know this. Pass it
        explicitly rather than letting a 10.0 default stand in: at 5 km the
        default silently reports every wavelength 2x too coarse, and the curve
        keeps its shape, so nothing looks wrong.
        """
        return self.res_m / 1000.0

    def sigma_cells(self, cutoff_km: float) -> float:
        """Gaussian sigma, in CELLS, whose high-pass half-amplitude is cutoff_km.

        Half-AMPLITUDE, not half-power: the filter is applied to the field, and
        the figures quote the sd of what it leaves behind.
        """
        import math
        return (math.sqrt(math.log(2)) / (math.pi * math.sqrt(2))
                * cutoff_km / self.dx_km)

    @cached_property
    def _zarr(self):
        """The store's arrays, read WITHOUT xarray's dask graph.

        Measured on the 1 km store: the same 16 days of `target` take 2.0 ms
        per chunk through xarray with dask's synchronous scheduler and 0.3 ms
        through zarr directly - 7x on a login node, and far worse on a compute
        node, where `store open + truth` took 86.6 min against the 3.9 min the
        synchronous rate predicts. The threaded scheduler issuing 107,735
        independent chunk reads at once appears to contend on Lustre rather
        than overlap, though that part is inferred, not measured.

        zarr's own reader fetches a slice's chunks concurrently through
        asyncio and reached 219 MB/s cold here. The bytes are the same ones:
        verified on target and input, at 1 km and 10 km, that a direct read
        equals xarray's to the bit including the NaN mask. That check is the
        whole licence for this - xarray also applies CF decoding, which is a
        no-op on these float32-with-NaN arrays and would not be on a store
        with _FillValue or scale_factor.
        """
        import zarr
        return zarr.open(str(self.path), mode="r")

    def zread(self, name: str, tsl: slice | None = None) -> np.ndarray:
        """`name`, optionally sliced on time, straight from zarr."""
        a = self._zarr[name]
        return a[:] if tsl is None else a[tsl]

    def truth(self, absolute: bool = False) -> np.ndarray:
        """(T, H, W) target field. Anomaly unless absolute=True."""
        t = np.nan_to_num(self.zread("target")[:, 0]).astype("float32")
        return t + self.clim[self.doy] if absolute else t

    def coarse(self, absolute: bool = False) -> np.ndarray:
        """(T, H, W) the interpolated POWER input — the no-model baseline."""
        # Same reason: select the channel lazily, then materialise 68 MB
        # rather than the whole 2.15 GB stack.
        c = self.ds["input"].isel(
            channel_in=self.stored.index("coarse_tmp")).values.astype("float32")
        return c + self.clim_coarse[self.doy] if absolute else c

    def to_absolute(self, anom: np.ndarray) -> np.ndarray:
        return anom + self.clim[self.doy]


def predict_all(store: Store, arch: str, ckpt: str = "last",
                device: str | None = None, use_cache: bool = True) -> np.ndarray:
    """(T, H, W) model output in ANOMALY degC for every day in the store.

    Cached on (checkpoint bytes-mtime, store path, ckpt tag). The estimator in
    5.7 is fit on the train split, so the train days are needed too — this is
    deliberately the whole store, not the test split.

    DEVICE DEFAULTS TO CPU AND THAT IS NOT AN OVERSIGHT HERE, though it was
    one everywhere else: no call site in the repo has ever passed a device, so
    every field in .field_cache was produced on one CPU core at batch size 1.
    That is unnoticeable at 10 km (9,300 cells) and survivable at 5 km
    (37,000), but 1 km is 918,081 cells, and resolution_skill.py timed out at
    2 h on a GPU node without finishing the first of three seeds while the
    GPU was idle.

    So the device is now selectable, and selectable ONLY, via
    DOWNSCALE_DEVICE. It is not auto-detected, because the cache key does not
    include the device: conv fp32 differs in the last bits between CPU and
    GPU, so auto-selecting cuda would mean any future cache purge silently
    recomputes the published 10 km fields on different hardware than the ones
    they were published from. Keeping cpu as the default makes every existing
    cached array a hit and every existing number reproducible; set
    DOWNSCALE_DEVICE=cuda for a grid whose fields do not exist yet.
    """
    device = device or os.environ.get("DOWNSCALE_DEVICE", "cpu")
    path = REPO / "checkpoints" / arch / f"{ckpt}.pt"
    if not path.exists():
        raise FileNotFoundError(path)

    # Grid shape is part of the key. Without it, rebuilding a store at a
    # different resolution under the same path with the same day count returns
    # the previous resolution's cached array — the right dtype, the right
    # length, and entirely the wrong field.
    key = hashlib.sha1(
        f"{path}:{path.stat().st_mtime_ns}:{store.path}:"
        f"{store.ds.sizes['time']}:{store.shape[0]}x{store.shape[1]}"
        .encode()).hexdigest()[:16]
    cached = CACHE / f"{arch}_{ckpt}_{key}.npy"
    if use_cache and cached.exists():
        return np.load(cached)

    model, mcfg = load_checkpoint(path, device, load_config("model"))
    names = list(mcfg.get("use_channels") or store.stored)
    idx = [store.stored.index(n) for n in names]
    n = store.ds.sizes["time"]
    out = np.empty((n, *store.shape), "float32")

    # READ IN TIME BLOCKS, one day at a time through the model.
    #
    # Measured on the 1 km store (job 1117041, a GH200 node): a cold
    # single-day read took 2975 ms against a 10 ms forward pass - the read is
    # 300x the compute, so this loop's cost is I/O and nothing else. 77 MB in
    # 2.975 s is 26 MB/s, far below what Lustre gives, because the store is
    # chunked {time: 1, y: 128, x: 128}: one day is ceil(919/128) x
    # ceil(999/128) x 21 = 1,344 separate ~57 KB chunk reads. That is
    # small-read latency, not bandwidth, and the fix is to ask for many days
    # in one call so zarr can fetch their chunks together.
    #
    # The arithmetic is UNCHANGED and deliberately so: the same bytes are
    # read, the same channels indexed out of them, and the model still sees
    # one day at a time at batch size 1. Batching the forward pass as well
    # would be faster still and is not done here, because it would alter the
    # numbers if any layer is batch-dependent, and this function's output
    # feeds published results.
    #
    # Block size is in DAYS, so its memory cost scales with the grid: 77 MB
    # per day at 1 km means 32 days is 2.5 GB, against 0.8 MB per day at
    # 10 km. Override with DOWNSCALE_PREDICT_BLOCK on a grid finer than 1 km.
    block = max(1, int(os.environ.get("DOWNSCALE_PREDICT_BLOCK", "32")))
    for a0 in range(0, n, block):
        a1 = min(a0 + block, n)
        blk = store.zread("input", slice(a0, a1))
        for k in range(a0, a1):
            x = blk[k - a0][idx].copy()
            for c, nm in enumerate(names):
                if nm not in NO_NORMALIZE:
                    x[c] = store.nz.transform(f"in::{nm}", x[c])
            np.nan_to_num(x, copy=False)
            with torch.no_grad():
                y = model(torch.from_numpy(x).unsqueeze(0).to(device),
                          {"temp"})["temp"][0, 0].cpu().numpy()
            out[k] = store.nz.inverse("out::tmp", y)
        del blk

    if use_cache:
        CACHE.mkdir(exist_ok=True)
        # Write then rename, never write in place. np.save straight to `cached`
        # leaves a truncated .npy if the process dies mid-write - a slurm
        # timeout, a scancel, an OOM kill - and the next run finds a file where
        # it expects one. np.load at least raises on a truncated header rather
        # than returning short data, but the failure then points at the cache
        # instead of at whatever actually died. os.replace is atomic within a
        # filesystem, so the cache only ever holds complete arrays.
        tmp = cached.with_suffix(f".{os.getpid()}.tmp.npy")
        try:
            np.save(tmp, out)
            os.replace(tmp, cached)
        finally:
            tmp.unlink(missing_ok=True)
    return out


def decompose(resid: np.ndarray, mask: np.ndarray):
    """Split a residual stack into the three terms of the 5.4 error budget.

    resid : (T, H, W) truth - prediction
    mask  : (H, W) the cells the budget is quoted over

    Returns (mu, s, eps, shares) where mu is (T,) the spatially-uniform daily
    offset, s is (H, W) the static spatial pattern, eps is (T, H, W) the
    space-time remainder, and shares are the three variance fractions. The
    terms are orthogonal by construction — mu is removed before s is measured
    and both are removed before eps — so the fractions sum to 1 and nothing is
    double counted.
    """
    mu = resid[:, mask].mean(1)                              # (T,)
    dm = resid - mu[:, None, None]
    s = np.where(mask, dm.mean(0), np.nan)                   # (H, W)
    eps = dm - np.nan_to_num(s)[None]

    v_mu = float(np.var(mu))
    v_s = float(np.var(s[mask]))
    v_eps = float(np.var(eps[:, mask]))
    tot = v_mu + v_s + v_eps
    return mu, s, eps, dict(offset=v_mu / tot, static=v_s / tot,
                            remainder=v_eps / tot, total_var=tot)


def highpass(field: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Field minus its Gaussian-smoothed self: the sub-(2 pi sigma) detail.

    Applied per time step. 'nearest' at the edges rather than zero-padding, so
    the domain rim does not manufacture a rim of spurious high-pass amplitude.
    """
    from scipy.ndimage import gaussian_filter

    f = np.asarray(field, "float32")
    if f.ndim == 2:
        return f - gaussian_filter(f, sigma_cells, mode="nearest")
    sm = np.empty_like(f)
    for k in range(f.shape[0]):
        sm[k] = gaussian_filter(f[k], sigma_cells, mode="nearest")
    return f - sm


def cellwise_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-cell Pearson r over time between two (T, H, W) stacks."""
    az = a - a.mean(0)
    bz = b - b.mean(0)
    num = (az * bz).sum(0)
    den = np.sqrt((az ** 2).sum(0) * (bz ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    return np.where(mask & np.isfinite(r), r, np.nan)
