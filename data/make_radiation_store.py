"""Add FINE-SCALE radiation channels to an existing store, for the coupling test.

WHY
    The dynamic POWER fields gave the largest predictor effect in the project
    (README 5.x, PAPER_OUTLINE 4.4), and shortwave is one of them. But POWER's
    shortwave is CERES at 1 deg, bilinearly spread over the 10 km grid: it says
    whether a day was cloudy over a ~100 km box, not where the clouds were.
    The radiation project (downscaling-radiation) downscales the same POWER
    field to this exact grid with GOES-16 cloud optical depth as an input, so
    its output does carry where the clouds were.

    That makes a clean question for the multi-variable paper: does a better
    radiation field make a better temperature field? Three arms, identical
    except for the shortwave channel:

        coarse_swdown   POWER, bilinear (the existing dyn arm)
        fine_swdown     downscaled radiation (radiation repo, Swin B+cod)
        nsrdb_swdown    NSRDB itself — the radiation the downscaler aims at,
                        i.e. the ceiling of what better radiation can buy

LEAKAGE
    fine_swdown must come from a radiation model that never trained on this
    store's val or test years. The radiation export used here was trained on
    2018-01 .. 2019-06 only (radiation repo, evaluation/export_fields.py), so
    2022 and 2023 are out of sample for it. NSRDB is an observation-based
    product, not a model of temperature, so nsrdb_swdown leaks no temperature
    information; it is an oracle for radiation, labelled as such.

TRANSFORM
    Both channels are turned into anomalies from a train-split, 15-day smoothed
    day-of-year climatology — the treatment build_dataset.assemble gives every
    other dynamic channel — so all three arms see shortwave in the same space.
    Non-land cells are zeroed as in make_interaction_store; land cells where the
    export has no value (none expected: both grids are built identically) are
    set to 0, the climatological anomaly, and counted.

Usage:
    python -m data.make_radiation_store \\
        --src data_store_sc/ix_aorc/dataset.zarr \\
        --rad /scratch/11755/gurup12/downscaling-radiation/exports/rad10_swin_B_cod_2019_2023.zarr \\
        --out data_store_sc/rad_aorc/dataset.zarr
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

if os.environ.get("DOWNSCALE_MAX_WORKERS"):
    import dask
    import zarr
    zarr.config.set({"threading.max_workers": int(os.environ["DOWNSCALE_MAX_WORKERS"])})
    dask.config.set(scheduler="synchronous")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from common.normalize import Normalizer                # noqa: E402
from data.build_dataset import doy_climatology          # noqa: E402

# new channel -> variable in the radiation export
CHANNELS = {"fine_swdown": "ghi", "nsrdb_swdown": "nsrdb_ghi"}


def main(src, rad, out, tchunk, smooth_days=15):
    src_p, out_p = Path(src), Path(out)
    ds = xr.open_zarr(src, consolidated=True)
    names = ds["channel_in"].values.tolist()
    times = pd.DatetimeIndex(ds["time"].values)
    split = ds["split"].values
    is_train = split == "train"
    ny, nx = ds.sizes["y"], ds.sizes["x"]
    land = ds["input"].values[0, names.index("land_mask")] > 0.5

    r = xr.open_zarr(rad)
    if not (np.allclose(r.y.values, ds.y.values) and np.allclose(r.x.values, ds.x.values)):
        raise SystemExit("radiation export is not on this store's grid")
    r = r.reindex(time=times)
    new = {}
    for ch, var in CHANNELS.items():
        v = r[var].values.astype("float32")
        gap = np.isnan(v)[:, land]
        clim = doy_climatology(v, times, is_train, smooth_days)
        a = v - clim[times.dayofyear.values - 1]
        a[np.isnan(a)] = 0.0
        a[:, ~land] = 0.0
        new[ch] = a
        print(f"[rad] {ch:<13} from {var}: land gaps {100 * gap.mean():.3f}% "
              f"(missing days {int(gap.all(1).sum())}), "
              f"anomaly sd {a[is_train][:, land].std():.3f}", flush=True)

    all_names = names + list(new)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    nt = ds.sizes["time"]
    for k0 in range(0, nt, tchunk):
        k1 = min(nt, k0 + tchunk)
        base = ds["input"][k0:k1].values.astype("float32")
        block = np.concatenate([base, np.stack([new[c][k0:k1] for c in new], 1)], 1)
        chunk = xr.Dataset(
            {"input": (("time", "channel_in", "y", "x"), block),
             "target": (("time", "channel_out", "y", "x"),
                        ds["target"][k0:k1].values.astype("float32"))},
            coords={"time": ds["time"].values[k0:k1], "channel_in": all_names,
                    "channel_out": ds["channel_out"].values,
                    "y": ds["y"].values, "x": ds["x"].values})
        if k0 == 0:
            chunk.to_zarr(out, mode="w", consolidated=False, encoding={
                "input": {"chunks": (1, len(all_names), ny, nx)},
                "target": {"chunks": (1, ds.sizes["channel_out"], ny, nx)}})
        else:
            chunk.to_zarr(out, mode="a", append_dim="time", consolidated=False)
        print(f"[rad] days {k0:5d}-{k1:5d}", flush=True)

    side = xr.Dataset(
        {"clim_tmp": (("doy", "y", "x"), ds["clim_tmp"].values),
         "clim_coarse_tmp": (("doy", "y", "x"), ds["clim_coarse_tmp"].values),
         "split": (("time",), split)},
        coords={"doy": ds["doy"].values, "time": ds["time"].values,
                "y": ds["y"].values, "x": ds["x"].values})
    side.to_zarr(out, mode="a", consolidated=True)

    # Original channels keep their statistics, so an arm that selects only
    # those is bit-identical to the source store; the new ones are fitted on
    # the train split over land.
    nz = Normalizer.load(str(src_p.parent / "norm_stats.json"))
    for c, a in new.items():
        nz.fit(f"in::{c}", a[is_train][:, land])
    nz.save(out_p.parent / "norm_stats.json")
    print(f"[rad] wrote {out}: {len(names)} -> {len(all_names)} channels")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="data_store_sc/ix_aorc/dataset.zarr")
    ap.add_argument("--rad", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tchunk", type=int, default=256)
    a = ap.parse_args()
    main(a.src, a.rad, a.out, a.tchunk)
