"""How much temperature structure lives below each grid? The 1 km question,
answered without training anything.

The plan's kill criterion, applied one octave finer. Before committing a
builder rewrite and days of GPU to a 1 km model, measure the PRIZE: how many
degrees of real structure exist between one grid and the next. No model can
add more than this, so if the number is at or below the noise floor, a finer
grid buys pixels rather than resolution.

Method: AORC is native 0.00833 deg (~0.93 km here), so it is the only
dataset in this project that can see below 5 km at all. Block-average it to
each target resolution over the Austin holdout box, then take the DETAIL at
each octave as the finer field minus the coarser field upsampled back. The
standard deviation of that detail is the structure the coarser grid cannot
represent and the finer one can.

Two honest caveats, both stated rather than engineered around:

  - This is the ceiling for a PERFECT model, not a forecast of skill. The
    project's measured day-varying correlation at fine scales is r ~ 0.30,
    so a real model captures a fraction of any octave shown here.
  - AORC at ~0.93 km against a 1 km target is barely an aggregation (~1.1
    source cells per target cell), so the finest octave reported here is
    close to AORC's own pixel noise and should be read as an upper bound
    with the least headroom of any row.
  - Every available year is used. Run against 2023 alone the finest two
    octaves came out 0.1540 and 0.1455; a single year is enough to get the
    shape right but not the decimal.

Usage:
    python scripts/subgrid_information.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation.fields import Store                              # noqa: E402

STORE = "data_store_sc/aorc/dataset.zarr"
RAW_GLOB = "data_store_sc/raw/aorc/aorc_*_[0-9][0-9][0-9][0-9]_daily.zarr"
OUT = REPO / "outputs" / "subgrid_information.json"
TARGETS_KM = (1.0, 5.0, 10.0, 25.0)


def block_mean(a, fy, fx):
    """Average over fy x fx blocks, trimming the remainder."""
    ny, nx = a.shape[-2:]
    ny, nx = (ny // fy) * fy, (nx // fx) * fx
    b = a[..., :ny, :nx]
    return b.reshape(*b.shape[:-2], ny // fy, fy, nx // fx, fx).mean((-3, -1))


def upsample(a, fy, fx):
    return np.repeat(np.repeat(a, fy, axis=-2), fx, axis=-1)


def main():
    import xarray as xr

    st = Store(STORE)
    i0, i1, j0, j1 = st.box
    lat0 = float(np.nanmin(st.LAT[i0:i1, j0:j1]))
    lat1 = float(np.nanmax(st.LAT[i0:i1, j0:j1]))
    lon0 = float(np.nanmin(st.LON[i0:i1, j0:j1]))
    lon1 = float(np.nanmax(st.LON[i0:i1, j0:j1]))
    print("  Austin box  %.2f-%.2f N  %.2f-%.2f E" % (lat0, lat1, lon0, lon1))

    # EVERY year available, not one. The four-digit year must sit immediately
    # before the tag or the glob also sweeps in the _dswrf_ radiation stores.
    files = sorted(glob.glob(str(REPO / RAW_GLOB)))
    if not files:
        print("  no raw AORC here; this needs the native-resolution daily means")
        return
    ds = (xr.open_mfdataset(files, engine="zarr", combine="by_coords")
          if len(files) > 1 else xr.open_zarr(files[0]))
    f = Path(files[-1])
    print("  %d year store(s): %s" % (len(files),
                                      ", ".join(Path(x).name[-20:-11] for x in files)))
    var = [v for v in ds.data_vars][0]
    lat = ds["lat"].values
    lon = ds["lon"].values
    dlat = abs(float(lat[1] - lat[0]))
    # Native cell size in km at this latitude: lat is ~111 km/deg, lon shrinks
    # by cos(lat). The grid is in degrees, so the two are not equal and the
    # block factors have to be computed separately.
    km_lat = dlat * 111.32
    km_lon = abs(float(lon[1] - lon[0])) * 111.32 * np.cos(np.deg2rad((lat0 + lat1) / 2))
    print("  AORC native  %.3f km lat x %.3f km lon  (%s)" % (km_lat, km_lon, f.name))

    iy = np.where((lat >= lat0) & (lat <= lat1))[0]
    ix = np.where((lon >= lon0) & (lon <= lon1))[0]
    A = ds[var].isel(lat=slice(iy[0], iy[-1] + 1),
                     lon=slice(ix[0], ix[-1] + 1)).values.astype("float32")
    if A.ndim == 2:
        A = A[None]
    print("  box at native resolution: %d days x %d x %d" % A.shape)

    # Per target resolution, the integer block factor from native.
    levels = []
    for t in TARGETS_KM:
        fy, fx = max(1, int(round(t / km_lat))), max(1, int(round(t / km_lon)))
        c = block_mean(A, fy, fx)
        levels.append({"km": t, "fy": fy, "fx": fx, "field": c,
                       "shape": c.shape[-2:]})
        print("  %5.1f km  blocks %dx%d  ->  %d x %d"
              % (t, fy, fx, *c.shape[-2:]))

    # Block-wise over time. Holding the native field, its coarsened copy, the
    # upsampled version and the difference at once is four full-record arrays
    # - 1.26 GB each over five years - and it failed to allocate on a shared
    # login node. Only three accumulators are actually needed: the running
    # sum and sum of squares for the overall sd, and the per-cell time sum for
    # the static part. None of them depends on holding the record.
    rows = []
    TBLK = 256
    for k in range(len(levels) - 1):
        fine, coarse = levels[k], levels[k + 1]
        ry = coarse["fy"] // fine["fy"]
        rx = coarse["fx"] // fine["fx"]
        F = fine["field"]
        T = F.shape[0]
        tot = tot2 = n = 0.0
        csum = None
        ccnt = None
        for s0 in range(0, T, TBLK):
            # Re-derive the coarse field FROM the fine one so the two are
            # exactly nested; block factors that do not divide evenly would
            # otherwise make the difference a resampling artefact rather than
            # a detail band.
            blk = F[s0:s0 + TBLK]
            back = upsample(block_mean(blk, ry, rx), ry, rx)
            g = blk[..., :back.shape[-2], :back.shape[-1]]
            d = g - back
            fin = np.isfinite(d)
            tot += float(np.nansum(d))
            tot2 += float(np.nansum(d * d))
            n += float(fin.sum())
            if csum is None:
                csum = np.zeros(d.shape[1:], dtype="float64")
                ccnt = np.zeros(d.shape[1:], dtype="int64")
            csum += np.nansum(np.where(fin, d, 0.0), axis=0)
            ccnt += fin.sum(axis=0)
            del blk, back, g, d, fin
        mean = tot / n
        sd = float(np.sqrt(max(tot2 / n - mean * mean, 0.0)))
        with np.errstate(invalid="ignore", divide="ignore"):
            per_cell = np.where(ccnt > 0, csum / np.maximum(ccnt, 1), np.nan)
        # Static vs day-varying, the split this project always makes: how much
        # of the detail is the same every day (terrain) and how much moves?
        stat = float(np.nanstd(per_cell))
        rows.append({
            "octave": "%g km detail below %g km" % (fine["km"], coarse["km"]),
            "fine_km": fine["km"], "coarse_km": coarse["km"],
            "days": int(T),
            "sd_degC": sd, "static_sd_degC": stat,
            "day_varying_sd_degC": float(np.sqrt(max(sd ** 2 - stat ** 2, 0.0))),
        })
        del csum, ccnt, per_cell

    OUT.write_text(json.dumps(rows, indent=1))
    print()
    print("%-34s %9s %9s %9s" % ("octave", "sd", "static", "varying"))
    for r in rows:
        print("%-34s %9.4f %9.4f %9.4f"
              % (r["octave"], r["sd_degC"], r["static_sd_degC"],
                 r["day_varying_sd_degC"]))
    print()
    print("  Read against the project's noise floor: the between-seed spread")
    print("  on the architecture sweep is 0.0191 degC, and a real model")
    print("  captures day-varying fine structure at only r ~ 0.30.")
    print("  wrote %s" % OUT)


if __name__ == "__main__":
    main()
