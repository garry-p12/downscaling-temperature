"""Build the paired, chunked Zarr training dataset.

Aligns coarse predictors + static covariates -> high-res truth on the target
grid, one sample per timestep, and writes a single Zarr store plus a
normalization-stats JSON fit on the *train* split only.

Variables written:
  input   (time, channel, y, x)  float32  -- channel order = data.input_channels
  target  (time, channel, y, x)  float32  -- channel order = data.target_channels
  split   (time,)                <U5      -- 'train' | 'val' | 'test'

Real build:
    python -m data.build_dataset

Synthetic smoke build (no downloads; exercises model+train end-to-end):
    python -m data.build_dataset --synthetic --n 64 --size 100
"""
from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# TACC login nodes cap how many threads a user may start. zarr v3 opens an
# unbounded I/O pool and xarray hands reads to dask, whose default scheduler
# opens another; together they trip the cap and the build dies with
# "RuntimeError: can't start new thread" after the download and coarse-field
# steps have already succeeded.
#
# evaluation/fields.py, data/check_store.py, data/make_context_store.py and
# data/make_interaction_store.py all carry this guard. build_dataset - the one
# module that reads every source in the project - did not, so exporting
# DOWNSCALE_MAX_WORKERS appeared to work and silently did nothing here.
if os.environ.get("DOWNSCALE_MAX_WORKERS"):
    import dask
    import zarr
    zarr.config.set({"threading.max_workers":
                     int(os.environ["DOWNSCALE_MAX_WORKERS"])})
    dask.config.set(scheduler="synchronous")

from common import Normalizer, build_target_grid, load_config
from common.grid import TargetGrid
from data.covariates import LANDCOVER_CHANNELS


# --------------------------------------------------------------------------- #
# Split assignment
# --------------------------------------------------------------------------- #
def assign_splits(times: pd.DatetimeIndex, time_cfg: dict) -> np.ndarray:
    split = np.full(len(times), "none", dtype="<U5")
    for name in ("train", "val", "test"):
        lo, hi = time_cfg[name]
        m = (times >= pd.Timestamp(lo)) & (times <= pd.Timestamp(hi))
        split[m] = name
    return split


# --------------------------------------------------------------------------- #
# Real source loaders (daily aggregation on the target grid)
# --------------------------------------------------------------------------- #
# POWER serves one parameter per request. These are the DYNAMIC predictors —
# every covariate tested in README 5.2 is static, which structurally caps it at
# the 2.8% slice of the error budget (5.4). A same-day field that varies with
# the weather is the only channel class that could reach the 46.4% space-time
# remainder, or inform the daily bias INSIDE the held-out region rather than
# interpolating it from outside (5.7).
# T2M_MIN and T2M_MAX deliberately alias to the SAME channel name as T2M.
# The channel is "the coarse temperature predictor matching this target", so a
# Tmin store feeds the model a coarse minimum under the name coarse_tmp and
# every downstream script, model config and figure works unchanged. Only one
# of the three is ever present in a given store, because the target fixes
# which one is the right predictor - pairing a daily minimum target with a
# daily mean predictor would confound the question with a definitional offset.
# Names for POWER parameters used as AUXILIARY channels, i.e. selected through
# the plural `parameters` form. A parameter selected through the singular
# `parameter` form is the store's target predictor and is always named
# coarse_tmp instead - see load_coarse.
#
# Both roles exist and they need different names, which is why this cannot be
# one lookup. The interaction stores carry coarse_tmp AND coarse_swdown
# together, so shortwave must have its own name there; a solar-target store
# has shortwave as its only coarse field, and training/train.py:91 does
# ds.in_names.index("coarse_tmp"), so there it must be coarse_tmp.
POWER_CHANNELS = {
    "T2M": "coarse_tmp",                 # degC, the existing predictor
    "T2M_MIN": "coarse_tmp",             # for a daily-minimum target
    "T2M_MAX": "coarse_tmp",             # for a daily-maximum target
    "WS2M": "coarse_wind",               # m/s at 2 m
    "RH2M": "coarse_rh",                 # %
    "T2MDEW": "coarse_dewpt",            # degC dewpoint
    "ALLSKY_SFC_SW_DWN": "coarse_swdown",  # downward shortwave
}


def load_coarse(cfg, tgrid: TargetGrid) -> xr.Dataset:
    """NASA POWER daily fields (0.5 deg, ~50 km) -> bilinear onto the 10 km grid.

    POWER already publishes a daily value, so there is no temporal aggregation
    here; the only transform is the horizontal interpolation that turns each
    coarse field into an input channel.

    `sources.power.parameters` (a list) selects which to build. It defaults to
    the single `parameter` for backward compatibility, so an existing config
    builds exactly the store it built before.

    THE TWO FORMS MEAN DIFFERENT THINGS, and the channel name follows from
    which was used:

      parameter   (singular)  the one coarse field matching this store's
                              target. Named coarse_tmp whatever it physically
                              is, because that is the name the model config,
                              the inherited input_channels list and
                              training/train.py all refer to. A solar store
                              therefore feeds shortwave as coarse_tmp.
      parameters  (plural)    auxiliary predictors alongside the target's own.
                              Named from POWER_CHANNELS, because several are
                              present at once and they must be distinguishable
                              - the interaction stores hold coarse_tmp,
                              coarse_wind, coarse_rh, coarse_dewpt and
                              coarse_swdown together.

    Getting this wrong is quiet. A solar store built with the shortwave field
    named coarse_swdown raises `input channel 'coarse_tmp' not found in
    sources` only at assemble(), after the whole build has run.
    """
    from data.download_power import open_power
    from data.regrid import field_to_target

    src = cfg["sources"]["power"]
    plural = src.get("parameters")
    params = plural or [src["parameter"]]
    method = cfg["dataset"].get("coarse_interp", "bilinear")

    out = []
    for param in params:
        name = ("coarse_tmp" if not plural
                else POWER_CHANNELS.get(param, f"coarse_{param.lower()}"))
        ds = open_power(cfg, param)
        if param not in ds:
            raise KeyError(f"'{param}' not in POWER files (have {list(ds.data_vars)})")
        f = ds[param]
        if param in ("T2M", "T2MDEW") and float(f.max()) > 200:
            f = f - 273.15                 # defensive: POWER serves these in degC
        # POWER marks missing as -999; left in place it would dominate the
        # normalizer and silently poison every downstream statistic.
        f = f.where(f > -900)
        out.append(field_to_target(f, tgrid, method).rename(name))
        print(f"[power] {param} -> {name}  "
              f"range {float(out[-1].min()):.2f}..{float(out[-1].max()):.2f}")
    return xr.merge(out)


def load_truth(cfg, tgrid: TargetGrid) -> xr.Dataset:
    """High-res daily mean temperature on the 10 km target grid."""
    which = cfg.get("truth_source", "aorc")
    if which == "era5_land":
        return _truth_era5_land(cfg, tgrid)
    if which == "aorc":
        return _truth_aorc(cfg, tgrid)
    if which == "prism":
        return _truth_prism(cfg, tgrid)
    raise ValueError(
        f"truth_source must be 'era5_land', 'aorc' or 'prism', got {which!r}")


def _truth_era5_land(cfg, tgrid: TargetGrid) -> xr.Dataset:
    """ERA5-Land 0.1 deg daily mean -> 10 km target grid.

    Bilinear, not conservative: ERA5-Land's native 0.1 deg is already at the
    target scale (~11 km lat / 8.7 km lon at 39N), so this is a reprojection
    between comparable grids, not an aggregation across a resolution gap.
    Area-weighted averaging here would smooth the truth below its own native
    resolution and quietly make the task easier.
    """
    from data.download_era5_land import open_era5_land
    from data.regrid import field_to_target

    ds = open_era5_land(cfg)
    var = "t2m" if "t2m" in ds else cfg["sources"]["era5_land"]["variable"]
    if var not in ds:
        raise KeyError(f"'{var}' not in ERA5-Land files "
                       f"(have {list(ds.data_vars)})")
    tmp = ds[var]
    if float(tmp.max()) > 200:                 # ERA5-Land ships Kelvin
        tmp = tmp - 273.15
    tmp_t = field_to_target(tmp, tgrid, "bilinear").rename("tmp")
    return xr.merge([tmp_t])


def _truth_aorc(cfg, tgrid: TargetGrid) -> xr.Dataset:
    """AORC hourly 1 km -> daily mean degC, conservatively aggregated to 10 km.

    Daily MEAN of the hourly field is the same statistic POWER reports as T2M,
    so coarse and truth are directly comparable (no definitional offset).
    """
    from data.regrid import field_to_target

    src = cfg["sources"]["aorc"]
    # *_daily.zarr, not aorc_*.zarr. download_aorc --keep-hourly writes
    # aorc_<domain>_<year>_hourly.zarr into this same directory, and the old
    # glob swept those up too: open_mfdataset would then combine an hourly and
    # a daily store covering the same days, and the resample below would
    # silently average a mixture. A truth field quietly wrong for one month is
    # exactly the kind of error nothing downstream detects.
    # The daily statistic is part of the target's definition, not a detail.
    # Tmin is a different downscaling problem from Tmean - it carries 1.7x the
    # sub-10 km structure and is driven by nocturnal drainage rather than by
    # the mixed-layer mean - so it gets its own stores and its own config.
    stat = src.get("daily_stat", "mean")
    tag = "daily" if stat == "mean" else f"daily{stat}"
    # The year must sit immediately before the tag. `aorc_*_{tag}.zarr` also
    # matches aorc_<domain>_<year>_dswrf_{tag}.zarr, the shortwave stores the
    # solar work added on 2026-10-17, so the glob found TEN "year stores" for
    # a five-year record. That one is benign by luck rather than design -
    # combine="by_coords" merges on the variable NAME, so time stays 1826 and
    # `variables[0]` still selects temperature; the values were verified
    # identical with and without them. But it opens and decompresses twice the
    # data for nothing, which is enough to OOM a shared login node, and a
    # future per-variable store that happened to reuse TMP_2maboveground would
    # concatenate instead of merge and corrupt the target silently.
    stores = sorted(Path(src["out_dir"]).glob(f"aorc_*_[0-9][0-9][0-9][0-9]_{tag}.zarr"))
    if not stores:
        raise FileNotFoundError(
            f"No aorc_*_{tag}.zarr in {src['out_dir']}. Build them with "
            f"python -m data.download_aorc --stat {stat} "
            f"(hourly stores are deliberately not matched)")
    print(f"[aorc] truth statistic: daily {stat}, {len(stores)} year stores")
    ds = xr.open_mfdataset([str(s) for s in stores], engine="zarr",
                           combine="by_coords")
    tvar = src["variables"][0]
    # One step per day, or the glob let something unexpected in.
    t = pd.DatetimeIndex(ds["time"].values)
    if len(t) and t.to_series().groupby(t.normalize()).size().max() > 1:
        raise ValueError(
            f"AORC stores in {src['out_dir']} have more than one step on some "
            f"day; a sub-daily store is mixed in. Stores read: "
            f"{[s.name for s in stores]}")
    tmp = ds[tvar].resample(time="1D").mean()
    if float(tmp.max()) > 200:  # Kelvin
        tmp = tmp - 273.15
    tmp_t = field_to_target(tmp, tgrid, "conservative").rename("tmp")
    return xr.merge([tmp_t])


def _truth_prism(cfg, tgrid: TargetGrid) -> xr.Dataset:
    """PRISM daily 4 km tmean grids -> area-averaged onto the target grid.

    TWO WAYS THIS PRODUCT IS NOT ON THE SAME FOOTING AS THE OTHERS, both
    measured, both large enough to invalidate a naive comparison:

    1. THE CLOCK. A PRISM daily grid covers the 24 h ENDING AT 12 UTC, while
       POWER, AORC and a station daily mean all cover the calendar day. This
       function labels PRISM day D with calendar day D, which is what the file
       is named and the only thing it can do -- but the fields are then offset
       by twelve hours, and no integer-day shift repairs a half-day offset.
       Measured against 44 thermometers in 2023:

           PRISM vs calendar-day mean       1.9963 degC
           PRISM vs 12 UTC-window mean      0.9337
           PRISM vs 12 UTC-window midrange  0.5467   <- its real skill
           (AORC vs calendar-day mean       0.5736)

       The same offset shows up in the domain daily mean, which disagrees with
       AORC by 1.46 degC RMS at daily resolution and only 0.51 at monthly,
       exactly as a window offset must.

    2. THE STATISTIC. PRISM tmean is (tmin + tmax) / 2, not the mean of the
       diurnal cycle. That is the difference between the second and third rows
       above -- another 0.39 degC.

    So a store built from this function is fine for CLIMATOLOGY and for
    monthly or longer aggregates, and is NOT day-matched to the other
    products. Do not score a day-matched model against it, and do not read a
    daily PRISM-vs-AORC difference as either one's error.
    """
    import pandas as pd

    from data.regrid import raster_to_target

    src = cfg["sources"]["prism"]
    var = src["variables"][0]
    res = src["resolution"]
    # Downloads are kept one directory per resolution: 4 km and 800 m are
    # different products and silently mixing a few days of one into the other
    # would be invisible in the built store.
    root = Path(src["out_dir"]) / res / var
    legacy = Path(src["out_dir"]) / var          # pre-split layout
    if not root.exists() and legacy.exists():
        root = legacy
    day_dirs = sorted(d for d in root.glob("[0-9]" * 8) if d.is_dir())
    if not day_dirs:
        raise FileNotFoundError(
            f"No PRISM {var} day folders in {root}. Run: "
            f"python -m data.download_prism --start ... --end ... --res {res}")

    fields, times, skipped = [], [], 0
    for d in day_dirs:
        # .tif FIRST: the NACSE service now ships GeoTIFF, and the old .bil-only
        # glob silently skipped every day of a current download, leaving an
        # empty list for xr.concat to fail on with nothing naming the cause.
        # .bil is kept so archives downloaded before the switch still build.
        rasters = sorted(d.glob("*.tif")) or sorted(d.glob("*.bil"))
        if not rasters:
            skipped += 1
            continue
        # 'average' = area-weighted aggregation of the 4 km source.
        fields.append(raster_to_target(str(rasters[0]), tgrid, "average"))
        times.append(pd.Timestamp(d.name))
    if not fields:
        raise FileNotFoundError(
            f"{len(day_dirs)} PRISM day folders under {root} but none held a "
            f".tif or .bil raster")
    if skipped:
        print(f"[prism] {skipped}/{len(day_dirs)} day folders had no raster")
    print("[prism] WARNING: PRISM days end at 12 UTC and tmean is "
          "(tmin+tmax)/2; this store is NOT day-matched to POWER/AORC. "
          "See _truth_prism.__doc__ before comparing at daily resolution.")
    da = xr.concat(fields, dim=pd.DatetimeIndex(times, name="time")).rename("tmp")
    return xr.merge([da])


def _fill_nan_nearest(da: xr.DataArray, name: str) -> xr.DataArray:
    """Nearest-neighbour fill for any residual NaN in a static field.

    Statics are fetched with a margin (see COV_PAD in download_covariates.py),
    but if a raster still does not cover every target cell, a single NaN in an
    input channel propagates through the network and makes the loss NaN. Fill
    from the closest valid cell and say how many were touched.
    """
    from scipy.ndimage import distance_transform_edt

    v = np.asarray(da.values, dtype="float32")
    mask = np.isnan(v)
    n = int(mask.sum())
    if n == 0:
        return da
    idx = distance_transform_edt(mask, return_distances=False,
                                 return_indices=True)
    da = da.copy(data=v[tuple(idx)])
    warnings.warn(
        f"[statics] {name}: filled {n} NaN cell(s) "
        f"({100 * n / v.size:.1f}%) by nearest neighbour — the source raster "
        f"does not fully cover the target grid; raise COV_PAD and re-fetch.",
        RuntimeWarning)
    return da


def _urban_fraction(lc_path: Path, tgrid: TargetGrid) -> xr.DataArray:
    """Fraction of each 10 km cell that is developed land (NLCD 21-24).

    The `landcover` channel is a MAJORITY class per cell, which discards the
    urban signal wherever a city does not dominate its whole 10 km cell — i.e.
    almost everywhere, since Austin's built-up core is a few cells across.
    A continuous developed-fraction channel keeps the urban heat island
    visible, which matters in a flat domain where terrain explains little.
    """
    import rasterio
    from rasterio.enums import Resampling

    from data.regrid import _affine

    with rasterio.open(lc_path) as src:
        codes = src.read(1)
        profile = src.profile
    urban = np.isin(codes, (21, 22, 23, 24)).astype("float32")

    tmp = lc_path.parent / "_urban_frac_src.tif"
    profile.update(dtype="float32", count=1, nodata=None, compress="deflate")
    profile.pop("photometric", None)
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(urban, 1)

    import rioxarray  # noqa: F401

    da = xr.open_dataarray(str(tmp), engine="rasterio").squeeze()
    da = da.rio.reproject(tgrid.crs, transform=_affine(tgrid),
                          shape=tgrid.shape, resampling=Resampling.average)
    da = da.assign_coords(y=("y", tgrid.y), x=("x", tgrid.x))
    tmp.unlink(missing_ok=True)
    return da.rename("urban_frac")


def land_mask_from_regridded(truth: xr.Dataset, var: str = "tmp") -> xr.DataArray:
    """1 where the REGRIDDED truth is usable at every timestep, else 0.

    Derived from the target-grid truth, not the native grid. ERA5-Land's own
    land-sea mask is static, but the truth is interpolated onto the target grid
    and interpolation SMEARS NaN: a coastal cell with any ocean neighbour comes
    out NaN even though a nearest-resampled native mask calls it land. Deriving
    the mask from the regridded field makes mask, target and climatology
    consistent by construction rather than by coincidence.
    """
    finite = np.isfinite(truth[var].values).all(axis=0).astype("float32")
    mask = xr.DataArray(finite, dims=("y", "x"),
                        coords={"y": truth["y"], "x": truth["x"]},
                        name="land_mask")
    frac = float(finite.mean())
    print(f"[land_mask] {100 * frac:.1f}% of target cells have usable truth "
          f"({int((1 - frac) * finite.size)} cells excluded from loss)")
    return mask


def land_mask_from_truth(cfg, tgrid: TargetGrid) -> xr.DataArray:
    """1 where ERA5-Land reports land, 0 over ocean.

    ERA5-Land is a LAND reanalysis: every ocean cell is NaN. Two things follow.

    First, the mask must be built from the NATIVE grid BEFORE any interpolation
    — bilinear or cubic regridding of a field containing NaN smears the NaN
    across neighbouring cells, so a mask derived afterwards would be both wrong
    and larger than the true ocean.

    Second, the mask is regridded with NEAREST (a coastline is categorical, not
    something to average) and is used to exclude ocean from the loss and the
    metrics, not merely to inform the network. Without that, ocean NaNs
    propagate into the gradient and training dies on the first batch.
    """
    from data.download_era5_land import open_era5_land
    from data.regrid import field_to_target

    if cfg.get("truth_source") != "era5_land":
        warnings.warn(
            "land_mask is derived from ERA5-Land ocean NaNs; with "
            f"truth_source={cfg.get('truth_source')!r} it will be all-land.",
            RuntimeWarning)

    ds = open_era5_land(cfg)
    var = "t2m" if "t2m" in ds else cfg["sources"]["era5_land"]["variable"]
    # A cell counts as land only if truth exists at EVERY timestep. "finite at
    # any time" is too permissive: coastal cells that are NaN on some days pass
    # it, then produce a NaN climatology and a target the loss cannot use.
    # Requiring all-time coverage keeps mask, target and climatology consistent.
    finite = np.isfinite(ds[var].values).all(axis=0).astype("float32")
    native = xr.DataArray(finite, dims=("lat", "lon"),
                          coords={"lat": ds["lat"].values,
                                  "lon": ds["lon"].values}, name="land_mask")
    mask = field_to_target(native, tgrid, "nearest_s2d")
    mask = (mask > 0.5).astype("float32").rename("land_mask")
    frac = float(np.asarray(mask.values).mean())
    print(f"[land_mask] {100 * frac:.1f}% of target cells are land "
          f"({int((1 - frac) * mask.size)} ocean cells excluded from loss)")
    return mask


def load_statics(cfg, tgrid: TargetGrid,
                 truth: xr.Dataset | None = None) -> xr.Dataset:
    from data.covariates import (
        LANDCOVER_CHANNELS,
        TERRAIN_CHANNELS,
        landcover_fractions,
        terrain_features,
    )
    from data.regrid import coastal_distance, raster_to_target

    wanted = set(cfg["dataset"]["input_channels"])
    dem_p = Path(cfg["sources"]["dem"]["out_dir"]) / "dem.tif"
    lc_p = Path(cfg["sources"]["landcover"]["out_dir"]) / "landcover.tif"
    # 'average' not 'bilinear': the DEM is ~90 m and the target cells are
    # 10 km, so bilinear would point-sample one ridge or valley per cell.
    # 'mode' not 'nearest' for land cover, for the same reason on a
    # categorical field — the majority class beats whatever pixel the cell
    # center happens to land on.
    dem = _fill_nan_nearest(
        raster_to_target(str(dem_p), tgrid, "average"), "dem").rename("dem")
    lc = _fill_nan_nearest(
        raster_to_target(str(lc_p), tgrid, "mode"), "landcover").rename("landcover")
    coast_cfg = cfg["sources"].get("coastline") or {}
    cdist = coastal_distance(tgrid, coast_cfg.get("path"))
    urban = _fill_nan_nearest(_urban_fraction(lc_p, tgrid), "urban_frac") \
        .rename("urban_frac")
    fields = [dem, lc, cdist, urban]

    # Derived channels are built only when a config actually asks for them:
    # terrain_features reads the full-resolution DEM (630 MB here), which is
    # not worth paying for on a config that does not use the output.
    terrain = sorted(wanted & set(TERRAIN_CHANNELS))
    if terrain:
        fields += [_fill_nan_nearest(d, d.name) for d in
                   terrain_features(dem_p, tgrid, terrain,
                                    dem_10km=dem.values)]
    lc_frac = sorted(wanted & set(LANDCOVER_CHANNELS))
    if lc_frac:
        fields += [_fill_nan_nearest(d, d.name) for d in
                   landcover_fractions(lc_p, tgrid, lc_frac)]

    if "land_mask" in cfg["dataset"]["input_channels"]:
        fields.append(land_mask_from_regridded(truth) if truth is not None
                      else land_mask_from_truth(cfg, tgrid))
    return xr.merge(fields)


def doy_climatology(field: np.ndarray, times: pd.DatetimeIndex,
                    train_mask: np.ndarray, smooth_days: int = 15
                    ) -> np.ndarray:
    """Per-cell day-of-year climatology, fit on TRAIN days only.

    Returns (366, ny, nx). Feb 29 is included so leap days index cleanly.

    Fit on the training split alone — a climatology computed over all years
    would carry val/test information into the training target, which is exactly
    the leakage the temporal split exists to prevent.

    Smoothed with a WRAPPED centred rolling mean: with only ~3 training years,
    a raw per-DOY mean is 3 samples deep and very noisy, and day 365 must be
    adjacent to day 0 or the climatology has a discontinuity at New Year that
    the anomalies would inherit.
    """
    ny, nx = field.shape[1:]
    doy = times.dayofyear.values
    clim = np.full((366, ny, nx), np.nan, dtype="float32")
    for d in range(1, 367):
        sel = train_mask & (doy == d)
        if sel.any():
            clim[d - 1] = np.nanmean(field[sel], axis=0)

    # Fill any DOY with no training sample (Feb 29 in a non-leap train window)
    # from the nearest DOY that does have one.
    missing = np.isnan(clim).all(axis=(1, 2))
    if missing.any():
        idx = np.arange(366)
        good = idx[~missing]
        for d in idx[missing]:
            clim[d] = clim[good[np.abs(good - d).argmin()]]

    if smooth_days and smooth_days > 1:
        k = int(smooth_days)
        pad = k // 2
        wrapped = np.concatenate([clim[-pad:], clim, clim[:pad]], axis=0)
        kernel = np.ones(k, dtype="float32") / k
        clim = np.apply_along_axis(
            lambda m: np.convolve(m, kernel, mode="valid"), 0, wrapped
        ).astype("float32")
    return clim


def time_channels(times: pd.DatetimeIndex, names: list[str], shape) -> dict:
    """Time-varying, spatially-constant channels broadcast to the grid.

    Day-of-year is encoded as sin/cos so December and January are adjacent
    rather than maximally distant. The tree baselines put 35% of their feature
    importance on day-of-year while the networks had no time input at all —
    this closes that gap.
    """
    ny, nx = shape
    out = {}
    if not ({"doy_sin", "doy_cos"} & set(names)):
        return out
    ang = 2 * np.pi * times.dayofyear.values.astype("float32") / 365.25
    for name, vals in (("doy_sin", np.sin(ang)), ("doy_cos", np.cos(ang))):
        if name in names:
            out[name] = np.broadcast_to(
                vals.astype("float32")[:, None, None], (len(times), ny, nx))
    return out


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def assemble(coarse: xr.Dataset, truth: xr.Dataset, statics: xr.Dataset,
             cfg, tgrid: TargetGrid) -> xr.Dataset:
    # Align time across coarse & truth.
    coarse, truth = xr.align(coarse, truth, join="inner")
    times = pd.DatetimeIndex(coarse["time"].values)
    T = len(times)
    ny, nx = tgrid.shape

    in_names = cfg["dataset"]["input_channels"]
    tg_names = cfg["dataset"]["target_channels"]

    def broadcast_static(name):
        return np.broadcast_to(statics[name].values.astype("float32"),
                               (T, ny, nx))

    tchan = time_channels(times, in_names, (ny, nx))

    in_stack = []
    for name in in_names:
        if name in coarse:
            in_stack.append(coarse[name].values.astype("float32"))
        elif name in statics:
            in_stack.append(broadcast_static(name))
        elif name in tchan:
            in_stack.append(tchan[name])
        else:
            raise KeyError(f"input channel '{name}' not found in sources")
    inp = np.stack(in_stack, axis=1)                     # (T, C, y, x)
    tgt = np.stack([truth[n].values.astype("float32") for n in tg_names], axis=1)

    split = assign_splits(times, cfg["time"])

    # --- Anomalies -------------------------------------------------------- #
    # Subtract a smoothed day-of-year climatology from BOTH the coarse input
    # and the target, so the network predicts the fine-scale residual rather
    # than relearning the seasonal cycle. Climatologies are fit on train days
    # only and stored in the dataset so predictions convert back to degC.
    anom = cfg.get("anomaly", {}) or {}
    clim_vars = {}
    if anom.get("enabled", False):
        train = split == "train"
        if not train.any():
            raise ValueError("anomaly.enabled but the train split is empty")
        smooth = int(anom.get("smooth_days", 15))
        ci = in_names.index("coarse_tmp")
        ti = tg_names.index("tmp")
        doy0 = times.dayofyear.values - 1

        clim_in = doy_climatology(inp[:, ci], times, train, smooth)
        clim_out = doy_climatology(tgt[:, ti], times, train, smooth)
        inp[:, ci] -= clim_in[doy0]
        tgt[:, ti] -= clim_out[doy0]
        clim_vars = {"clim_coarse_tmp": clim_in, "clim_tmp": clim_out}
        print(f"[anomaly] subtracted {smooth}-day-smoothed DOY climatology "
              f"(fit on {int(train.sum())} train days); "
              f"coarse anomaly sd {inp[:, ci].std():.2f} degC, "
              f"target anomaly sd {np.nanstd(tgt[:, ti]):.2f} degC")

        # Every OTHER dynamic POWER channel gets the same treatment. Humidity,
        # wind and radiation have seasonal cycles at least as strong as
        # temperature's; left in, they would re-encode the season the model
        # already gets from doy_sin/doy_cos, and the useful signal — "today is
        # unusually humid for the date" — would sit on top of a much larger
        # climatological swing. Predicting anomalies from anomalies keeps the
        # whole pipeline in one space.
        for nm in in_names:
            if nm == "coarse_tmp" or not nm.startswith("coarse_"):
                continue
            k = in_names.index(nm)
            c = doy_climatology(inp[:, k], times, train, smooth)
            inp[:, k] -= c[doy0]
            clim_vars[f"clim_{nm}"] = c
            print(f"[anomaly] {nm}: anomaly sd {np.nanstd(inp[:, k]):.3f}")

    return _to_dataset(inp, tgt, times, split, in_names, tg_names, tgrid,
                       clim_vars)


def _to_dataset(inp, tgt, times, split, in_names, tg_names, tgrid,
                clim_vars: dict | None = None):
    data_vars = dict(
        input=(("time", "channel_in", "y", "x"), inp),
        target=(("time", "channel_out", "y", "x"), tgt),
        split=(("time",), split),
    )
    coords = dict(time=times, channel_in=in_names, channel_out=tg_names,
                  y=tgrid.y, x=tgrid.x)
    # Climatologies travel WITH the dataset: every metric must be reported in
    # degC, which means adding the climatology back to the predicted anomaly.
    # Keeping them in a side file would let the two drift apart.
    for name, arr in (clim_vars or {}).items():
        data_vars[name] = (("doy", "y", "x"), arr)
    if clim_vars:
        coords["doy"] = np.arange(1, 367)
    return xr.Dataset(
        data_vars=data_vars, coords=coords,
        attrs=dict(crs=tgrid.crs, res_m=tgrid.res_m,
                   anomaly=int(bool(clim_vars))),
    )


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #
# Channels that must NOT be z-scored. land_mask is a 0/1 indicator used to
# exclude ocean from the loss; standardizing it would turn it into two
# arbitrary real values and break that use.
# Channels left on their natural scale. land_mask is a 0/1 indicator; the
# land-cover fractions are already bounded [0, 1] and compositional, and
# z-scoring a near-absent class (barren averages 0.003) would amplify its
# rounding noise into an apparently strong signal.
NO_NORMALIZE = {"land_mask"} | set(LANDCOVER_CHANNELS)


def fit_normalizer(ds: xr.Dataset, cfg) -> Normalizer:
    nz = Normalizer()
    train = ds.sel(time=ds["split"] == "train")
    for i, name in enumerate(ds["channel_in"].values.tolist()):
        if name in NO_NORMALIZE:
            continue
        nz.fit(f"in::{name}", train["input"].isel(channel_in=i).values)
    for i, name in enumerate(ds["channel_out"].values.tolist()):
        nz.fit(f"out::{name}", train["target"].isel(channel_out=i).values)
    return nz


# --------------------------------------------------------------------------- #
# Synthetic mode
# --------------------------------------------------------------------------- #
def build_synthetic(n: int, size: int, cfg, block: int = 5
                    ) -> tuple[xr.Dataset, TargetGrid]:
    """Deterministic fake data posing a *real* downscaling task (not denoising).

    The coarse predictor is a BLOCK-AVERAGE of the truth (over ``block`` cells,
    default 5 == the real 50 km -> 10 km factor) re-expanded to the target
    grid: it retains the large-scale field but the
    sub-block, DEM-driven fine structure is withheld. That structure lives only
    in the full-resolution ``dem`` input, so:
      * bilinear (== the coarse channel) cannot recover it — by construction;
      * a model that uses the DEM can.
    This is what makes "beats bilinear" and rising resid_corr meaningful. If the
    model still can't beat bilinear here, that's a model/harness problem, not a
    rigged floor.
    """
    from scipy.ndimage import zoom

    rng = np.random.RandomState(0)
    ny = nx = size
    assert size % block == 0, f"synthetic size must be divisible by {block}"
    # Spacing comes from res_m, not a literal. With a hardcoded 10 km the
    # coordinates and the declared res_m disagree the moment the config moves
    # off 10 km, and nothing raises: regrid._affine derives its transform from
    # res_m while _block_mean_to_target derives spacing from the coord diff, so
    # the two silently differ by the ratio.
    res_m = float(cfg["grid"]["target_res_m"])
    y = np.arange(ny, dtype="float64") * res_m
    x = np.arange(nx, dtype="float64") * res_m
    tgrid = TargetGrid(crs=cfg["grid"]["target_crs"], res_m=res_m, x=x, y=y)
    in_names = cfg["dataset"]["input_channels"]
    tg_names = cfg["dataset"]["target_channels"]

    # Static DEM: broad terrain (survives block-averaging) + fine ridges
    # (period ~2*block cells, so block-averaging attenuates them -> withheld).
    yy, xx = np.meshgrid(np.linspace(0, 1, ny), np.linspace(0, 1, nx), indexing="ij")
    dem = (0.6 * np.sin(3 * np.pi * yy) * np.cos(3 * np.pi * xx)
           + 0.4 * np.sin(12 * np.pi * yy) * np.cos(11 * np.pi * xx)).astype("float32")
    landcover = np.floor((dem + 1) * 2).astype("float32")
    coastal = xx.astype("float32")
    # A couple of built-up blobs, on the same 0-1 fractional scale the real
    # NLCD-derived channel uses.
    urban = np.exp(-((yy - 0.3) ** 2 + (xx - 0.7) ** 2) / 0.01).astype("float32")
    # All land: the synthetic domain is inland, like Colorado and the Austin
    # crop. Ocean handling is exercised against the real store, not here.
    land_mask = np.ones((ny, nx), "float32")
    lat_g = np.linspace(0, 2, ny)[:, None]
    lon_g = np.linspace(0, 2, nx)[None, :]
    lapse = -6.0                                    # °C per DEM unit

    def block_upsample(field):
        small = field.reshape(ny // block, block, nx // block, block).mean((1, 3))
        return zoom(small, (block, block), order=1).astype("float32")

    # Built before the loop: doy_sin/doy_cos are per-DAY channels, so the
    # calendar has to exist while the samples are generated.
    times = pd.date_range("2019-01-01", periods=n, freq="D")
    doy = times.dayofyear.values

    inp = np.zeros((n, len(in_names), ny, nx), "float32")
    tgt = np.zeros((n, len(tg_names), ny, nx), "float32")
    for t in range(n):
        phase = t / 6.0
        weather = 1.5 * rng.randn()                 # large-scale daily offset (recoverable)
        large_t = 15 + 8 * np.sin(lat_g + phase) + 2 * np.cos(lon_g - 0.3 * phase)
        truth_tmp = (large_t + lapse * dem + weather).astype("float32")
        ang = 2 * np.pi * doy[t] / 365.25
        fields = {"coarse_tmp": block_upsample(truth_tmp),   # fine structure gone
                  "dem": dem, "landcover": landcover, "coastal_dist": coastal,
                  "urban_frac": urban, "land_mask": land_mask,
                  "doy_sin": np.full((ny, nx), np.sin(ang), "float32"),
                  "doy_cos": np.full((ny, nx), np.cos(ang), "float32"),
                  "tmp": truth_tmp}
        missing = [nm for nm in (*in_names, *tg_names) if nm not in fields]
        if missing:
            raise KeyError(
                f"synthetic mode cannot produce {missing}; either add them here "
                f"or point --synthetic at a config whose channels it covers")
        for c, name in enumerate(in_names):
            inp[t, c] = fields[name]
        for c, name in enumerate(tg_names):
            tgt[t, c] = fields[name]

    split = assign_splits(times, {
        "train": ["2019-01-01", times[int(n * 0.7)].strftime("%Y-%m-%d")],
        "val": [times[int(n * 0.7) + 1].strftime("%Y-%m-%d"),
                times[int(n * 0.85)].strftime("%Y-%m-%d")],
        "test": [times[int(n * 0.85) + 1].strftime("%Y-%m-%d"),
                 times[-1].strftime("%Y-%m-%d")],
    })
    return _to_dataset(inp, tgt, times, split, in_names, tg_names, tgrid), tgrid


# --------------------------------------------------------------------------- #
# land_mask is legitimately constant on an all-land domain (Colorado), so it is
# the one channel allowed to carry no variance.
MAY_BE_CONSTANT = {"land_mask"}


def check_no_dead_channels(ds: xr.Dataset) -> None:
    """Fail the build if any input channel is constant everywhere and always.

    A dead channel is silent: training succeeds, metrics look plausible, and an
    ablation on that channel reports "no effect" because there was nothing
    there to remove. This has already happened once — coastal_dist degrades to
    all-zero when geopandas is missing, and only a warning marked it.
    """
    names = ds["channel_in"].values.tolist()
    dead = []
    for i, name in enumerate(names):
        if name in MAY_BE_CONSTANT:
            continue
        v = ds["input"].isel(channel_in=i).values
        finite = v[np.isfinite(v)]
        if finite.size == 0 or float(finite.max() - finite.min()) == 0.0:
            dead.append(name)
    if dead:
        raise ValueError(
            f"input channel(s) {dead} are constant over the whole domain and "
            f"every timestep — they carry no information. Usual causes: a "
            f"missing optional dependency (coastal_dist needs geopandas and "
            f"shapely), or a source raster that does not cover the domain. "
            f"Fix the source or drop the channel from dataset.input_channels.")


def _zarr_version() -> str:
    import zarr
    return getattr(zarr, "__version__", "?")


def assemble_streaming(coarse: xr.Dataset, truth: xr.Dataset,
                       statics: xr.Dataset, cfg, tgrid: TargetGrid,
                       out_zarr: str, chunks: dict,
                       time_chunk: int = 64) -> Normalizer:
    """assemble() + write(), without ever holding (T, C, y, x) in memory.

    WHY THIS EXISTS. assemble() materialises the whole input stack with one
    np.stack. That is 1.4 GB at 10 km and 5.7 GB at 5 km, both fine. At 1 km
    the grid is 919 x 999 = 918,081 cells and the same array is 140.8 GB, with
    a second copy live during the stack - so the 1 km question is not a config
    change, it is this function.

    Nothing else about the build is large. Only ONE input channel is dynamic
    (coarse_tmp); the other twenty are statics broadcast over time and two
    day-of-year channels. Resident cost before the stack is the single coarse
    channel plus the truth, ~13 GB at 1 km. So the stack and the write are
    streamed in time blocks and everything else is left exactly as it was.

    EXACTNESS. This path must produce the same store as assemble() + write(),
    or the 10 km results stop being reproducible from a clean checkout. Two
    choices make that automatic rather than hoped for:

      - climatologies come from `doy_climatology` called on the SAME
        single-channel arrays, not from a streamed re-derivation, so there is
        no change of summation order;
      - the normaliser is fitted by `Normalizer.fit` reading the channels back
        out of the finished store, so it sees byte-for-byte the values that
        were written.

    Subtracting the climatology per block is elementwise and so is identical
    to subtracting it once over the full array.

    tests/test_streaming_build.py pins the equality on a synthetic store.
    """
    coarse, truth = xr.align(coarse, truth, join="inner")
    times = pd.DatetimeIndex(coarse["time"].values)
    T = len(times)
    ny, nx = tgrid.shape
    in_names = cfg["dataset"]["input_channels"]
    tg_names = cfg["dataset"]["target_channels"]
    tchan = time_channels(times, in_names, (ny, nx))
    split = assign_splits(times, cfg["time"])
    doy0 = times.dayofyear.values - 1

    # Materialise each source ONCE. `coarse[name].values` rebuilds the whole
    # array on every access, so slicing it inside the block loop would pay the
    # full cost per block instead of once.
    dyn = {n: coarse[n].values.astype("float32") for n in in_names if n in coarse}
    tru = {n: truth[n].values.astype("float32") for n in tg_names}
    stat = {n: statics[n].values.astype("float32") for n in in_names
            if n in statics}

    anom = cfg.get("anomaly", {}) or {}
    clim_vars: dict = {}
    clim_in_for: dict = {}
    clim_out_for: dict = {}
    if anom.get("enabled", False):
        train = split == "train"
        if not train.any():
            raise ValueError("anomaly.enabled but the train split is empty")
        smooth = int(anom.get("smooth_days", 15))
        c_in = doy_climatology(dyn["coarse_tmp"], times, train, smooth)
        c_out = doy_climatology(tru["tmp"], times, train, smooth)
        clim_in_for["coarse_tmp"] = c_in
        clim_out_for["tmp"] = c_out
        clim_vars = {"clim_coarse_tmp": c_in, "clim_tmp": c_out}
        print(f"[anomaly] subtracted {smooth}-day-smoothed DOY climatology "
              f"(fit on {int(train.sum())} train days)")
        for nm in in_names:
            if nm == "coarse_tmp" or not nm.startswith("coarse_"):
                continue
            c = doy_climatology(dyn[nm], times, train, smooth)
            clim_in_for[nm] = c
            clim_vars[f"clim_{nm}"] = c

    # Dead-channel detection needs the global range, so it is accumulated over
    # the blocks and asserted at the end rather than skipped.
    lo = np.full(len(in_names), np.inf)
    hi = np.full(len(in_names), -np.inf)
    nfin = np.zeros(len(in_names), dtype="int64")

    out = Path(out_zarr)
    tstep = int(chunks.get("time", 32))
    # Blocks must be a whole number of zarr chunks, or an append starts
    # mid-chunk and every later write has to read-modify-write a partial
    # chunk. Rounding down to a multiple keeps every append chunk-aligned.
    time_chunk = max(tstep, (int(time_chunk) // tstep) * tstep)
    first = True
    for s in range(0, T, time_chunk):
        e = min(s + time_chunk, T)
        sl = slice(s, e)
        n = e - s
        d0 = doy0[sl]

        inp = np.empty((n, len(in_names), ny, nx), dtype="float32")
        for k, name in enumerate(in_names):
            if name in dyn:
                a = dyn[name][sl]
            elif name in stat:
                a = np.broadcast_to(stat[name], (n, ny, nx))
            elif name in tchan:
                a = tchan[name][sl]
            else:
                raise KeyError(f"input channel '{name}' not found in sources")
            if name in clim_in_for:
                a = a - clim_in_for[name][d0]
            inp[:, k] = a
            f = inp[:, k][np.isfinite(inp[:, k])]
            if f.size:
                lo[k] = min(lo[k], float(f.min()))
                hi[k] = max(hi[k], float(f.max()))
                nfin[k] += f.size

        tgt = np.empty((n, len(tg_names), ny, nx), dtype="float32")
        for k, name in enumerate(tg_names):
            a = tru[name][sl]
            if name in clim_out_for:
                a = a - clim_out_for[name][d0]
            tgt[:, k] = a

        ds_c = _to_dataset(inp, tgt, times[sl], split[sl], in_names, tg_names,
                           tgrid, clim_vars if first else None)
        for v in ds_c.variables:
            ds_c[v].encoding = {}
        ds_c = ds_c.chunk({"time": tstep})
        if first:
            # Spatial chunking is OPTIONAL and defaults to the full extent, so
            # every existing store keeps the layout it was built with. It
            # matters only where a day is too big to decompress per training
            # sample: at 1 km one day of input is 21 x 919 x 999 x 4 = 77 MB,
            # and training draws 4 patches per day, so a full-extent chunk
            # would decompress ~338 GB per epoch to use 48x48 windows of it.
            # training/dataset.py reads only the patch window; that read is
            # only cheap if the chunks are smaller than the window's
            # neighbourhood, so the two changes are useless apart.
            cy = int(chunks.get("y", ny)) or ny
            cx = int(chunks.get("x", nx)) or nx
            enc = {"input": {"chunks": (tstep, len(in_names), cy, cx)},
                   "target": {"chunks": (tstep, len(tg_names), cy, cx)}}
            # BOTH mechanisms, because neither is reliable on its own across
            # versions. `write()` sets the layout by dask-chunking the dataset
            # and that is what produced the shipped stores, so it is matched
            # here; `encoding` is passed as well because it is the explicit
            # request. zarr 3.1.6 (Vista) ignored encoding alone and wrote
            # one-day chunks where zarr 3.2.1 (laptop) honoured it - a
            # 32x difference in read amplification that no test caught,
            # because the test only ran where it happened to work.
            ds_c.to_zarr(out, mode="w", consolidated=False, encoding=enc)
            first = False
            got = xr.open_zarr(out)["input"].encoding.get("chunks")
            if got is None or tuple(got) != tuple(enc["input"]["chunks"]):
                raise RuntimeError(
                    "zarr wrote chunks %s where %s was requested (zarr %s). "
                    "The store would have the wrong read amplification, so "
                    "this fails here rather than silently."
                    % (got, enc["input"]["chunks"], _zarr_version()))
        else:
            ds_c.to_zarr(out, append_dim="time", consolidated=False)
        print(f"[stream] {e}/{T} days", flush=True)

    dead = [n for k, n in enumerate(in_names)
            if n not in MAY_BE_CONSTANT and (nfin[k] == 0 or hi[k] - lo[k] == 0.0)]
    if dead:
        raise ValueError(
            f"input channel(s) {dead} are constant over the whole domain and "
            f"every timestep - they carry no information. Usual causes: a "
            f"missing optional dependency (coastal_dist needs geopandas and "
            f"shapely), or a source raster that does not cover the domain.")

    import zarr as _zarr
    _zarr.consolidate_metadata(str(out))

    # Fitted from the finished store, channel by channel, so Normalizer.fit
    # sees exactly the written values and the stats match fit_normalizer's.
    nz = Normalizer()
    dsz = xr.open_zarr(out)
    tr = np.where(dsz["split"].values == "train")[0]
    for i, name in enumerate(in_names):
        if name in NO_NORMALIZE:
            continue
        nz.fit(f"in::{name}",
               dsz["input"].isel(channel_in=i, time=tr).values)
    for i, name in enumerate(tg_names):
        nz.fit(f"out::{name}",
               dsz["target"].isel(channel_out=i, time=tr).values)
    nz.save(out.parent / "norm_stats.json")
    print(f"[dataset] streamed {out} ({T} steps) and "
          f"{out.parent / 'norm_stats.json'}")
    return nz


def write(ds: xr.Dataset, nz: Normalizer, out_zarr: str, chunks: dict) -> None:
    out = Path(out_zarr)
    ds = ds.chunk({"time": chunks.get("time", 32)})
    for v in ds.variables:                      # drop source encoding
        ds[v].encoding = {}
    ds.to_zarr(out, mode="w", consolidated=True)
    nz.save(out.parent / "norm_stats.json")
    print(f"[dataset] wrote {out} ({ds.sizes['time']} steps) "
          f"and {out.parent / 'norm_stats.json'}")


def main(synthetic: bool, n: int, size: int, norm_from: str | None = None,
         out_zarr: str | None = None, stream: bool = False,
         time_chunk: int = 64) -> None:
    cfg = load_config("data")
    if synthetic:
        ds, _ = build_synthetic(n, size, cfg)
    else:
        tgrid = build_target_grid(cfg["domain"], cfg["grid"])
        coarse = load_coarse(cfg, tgrid)
        truth = load_truth(cfg, tgrid)
        statics = load_statics(cfg, tgrid, truth)
        if stream:
            # The streaming path writes as it goes, so there is no in-memory
            # dataset left to normalise or check afterwards - it does both
            # itself and returns. --norm-from is refused rather than ignored,
            # because silently refitting would break a zero-shot transfer.
            if norm_from:
                raise SystemExit("--stream does not support --norm-from yet; "
                                 "the streaming normaliser always refits")
            assemble_streaming(coarse, truth, statics, cfg, tgrid,
                               out_zarr or cfg["dataset"]["out_zarr"],
                               cfg["dataset"].get("chunks", {}), time_chunk)
            return
        ds = assemble(coarse, truth, statics, cfg, tgrid)

    if not synthetic:
        check_no_dead_channels(ds)

    if norm_from:
        # Zero-shot transfer: the model must see inputs standardized EXACTLY as
        # in training. Re-fitting on the new domain would rescale every channel
        # to local statistics — a 200 m Texas DEM would be normalized to the
        # same range as a 2100 m Colorado one, hiding the distribution shift
        # from the model and silently invalidating the transfer test.
        nz = Normalizer.load(norm_from)
        print(f"[dataset] reusing normalization from {norm_from} "
              f"(zero-shot: do NOT refit on the target domain)")
    else:
        nz = fit_normalizer(ds, cfg)
    write(ds, nz, out_zarr or cfg["dataset"]["out_zarr"],
          cfg["dataset"].get("chunks", {}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=64, help="synthetic timesteps")
    ap.add_argument("--size", type=int, default=100,
                    help="synthetic grid size (must divide by the block factor 5)")
    ap.add_argument("--out-zarr", default=None,
                    help="override dataset.out_zarr (keeps an existing store intact)")
    ap.add_argument("--norm-from", default=None,
                    help="reuse an existing norm_stats.json instead of fitting "
                         "(required for zero-shot transfer to a new domain)")
    ap.add_argument("--stream", action="store_true",
                    help="write the store in time blocks instead of stacking "
                         "the whole (T, C, y, x) array; required at 1 km, "
                         "where that array is 140.8 GB")
    ap.add_argument("--time-chunk", type=int, default=64,
                    help="days per streamed block (default 64)")
    args = ap.parse_args()
    main(args.synthetic, args.n, args.size, args.norm_from, args.out_zarr,
         args.stream, args.time_chunk)
