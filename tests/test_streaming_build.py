"""The streamed store must equal the stacked one, exactly.

`assemble_streaming` exists because `assemble` materialises the whole
(T, C, y, x) input stack in one np.stack: 1.4 GB at 10 km, 5.7 GB at 5 km,
and 140.8 GB at 1 km on a 919 x 999 grid. The 1 km question is therefore this
function, not a config value.

A streaming rewrite of a builder is only safe if it is a pure refactor, so
this compares the two paths element for element on a store small enough to
build both ways. If this ever fails, every 10 km result stops being
reproducible from a clean checkout, which is a worse outcome than not having
1 km at all.

The comparison is deliberately strict: exact equality on input, target,
split and the climatologies, not np.allclose. The streaming path was written
to make that achievable - climatologies come from `doy_climatology` called on
the same single-channel arrays, and the normaliser is fitted by reading the
finished store back - so an approximate match would mean something unintended
changed, not that floating point drifted.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.grid import build_target_grid                          # noqa: E402
from data.build_dataset import (assemble, assemble_streaming,      # noqa: E402
                                fit_normalizer, write)

NY, NX, T = 12, 14, 80


@pytest.fixture(scope="module")
def pieces():
    """A small but structurally honest build: one dynamic channel, several
    statics, both day-of-year channels, and anomaly subtraction on."""
    cfg = {
        "domain": {"lon_min": -99.0, "lon_max": -97.0,
                   "lat_min": 29.0, "lat_max": 31.0},
        "grid": {"target_crs": "EPSG:5070", "target_res_m": 20000},
        "time": {"train": ["2019-01-01", "2019-02-20"],
                 "val": ["2019-02-21", "2019-03-05"],
                 "test": ["2019-03-06", "2019-03-21"]},
        "anomaly": {"enabled": True, "smooth_days": 5},
        "dataset": {
            "input_channels": ["coarse_tmp", "dem", "land_mask",
                               "doy_sin", "doy_cos"],
            "target_channels": ["tmp"],
            "chunks": {"time": 4},
        },
    }
    tgrid = build_target_grid(cfg["domain"], cfg["grid"])
    ny, nx = tgrid.shape
    times = pd.date_range("2019-01-01", periods=T, freq="D")
    rng = np.random.default_rng(0)

    season = np.sin(2 * np.pi * times.dayofyear.values / 365.25)[:, None, None]
    base = rng.standard_normal((T, ny, nx)).astype("float32")
    coarse = xr.Dataset(
        {"coarse_tmp": (("time", "y", "x"),
                        (15 + 10 * season + base).astype("float32"))},
        coords={"time": times, "y": tgrid.y, "x": tgrid.x})
    truth = xr.Dataset(
        {"tmp": (("time", "y", "x"),
                 (15 + 10 * season + 1.3 * base
                  + 0.4 * rng.standard_normal((T, ny, nx))).astype("float32"))},
        coords={"time": times, "y": tgrid.y, "x": tgrid.x})
    statics = xr.Dataset(
        {"dem": (("y", "x"), rng.uniform(100, 900, (ny, nx)).astype("float32")),
         "land_mask": (("y", "x"), np.ones((ny, nx), dtype="float32"))},
        coords={"y": tgrid.y, "x": tgrid.x})
    return cfg, tgrid, coarse, truth, statics


def _build_both(tmp_path, pieces, time_chunk):
    cfg, tgrid, coarse, truth, statics = pieces
    a = tmp_path / "stacked" / "d.zarr"
    b = tmp_path / "streamed" / "d.zarr"
    a.parent.mkdir(parents=True, exist_ok=True)
    b.parent.mkdir(parents=True, exist_ok=True)

    ds = assemble(coarse, truth, statics, cfg, tgrid)
    write(ds, fit_normalizer(ds, cfg), str(a), cfg["dataset"]["chunks"])
    assemble_streaming(coarse, truth, statics, cfg, tgrid, str(b),
                       cfg["dataset"]["chunks"], time_chunk)
    return xr.open_zarr(a), xr.open_zarr(b), a, b


@pytest.mark.parametrize("time_chunk", [7, 64, 1000])
def test_streamed_store_matches_the_stacked_one(tmp_path, pieces, time_chunk):
    """Exact equality, and at block sizes that divide T unevenly, exceed it,
    and land on a boundary - the off-by-one in the last block is the obvious
    way to get this wrong."""
    A, B, _, _ = _build_both(tmp_path / str(time_chunk), pieces, time_chunk)

    assert A.sizes == B.sizes
    assert list(A["channel_in"].values) == list(B["channel_in"].values)
    np.testing.assert_array_equal(A["split"].values, B["split"].values)
    np.testing.assert_array_equal(A["time"].values, B["time"].values)
    np.testing.assert_array_equal(A["input"].values, B["input"].values)
    np.testing.assert_array_equal(A["target"].values, B["target"].values)
    for v in A.data_vars:
        if v.startswith("clim_"):
            np.testing.assert_array_equal(A[v].values, B[v].values,
                                          err_msg="climatology %s drifted" % v)


def test_streamed_normaliser_matches(tmp_path, pieces):
    """The stats are fitted from the finished store, so they must agree to
    the bit - not merely to a tolerance that would hide a changed subset."""
    _, _, a, b = _build_both(tmp_path, pieces, 7)
    sa = json.loads((a.parent / "norm_stats.json").read_text())
    sb = json.loads((b.parent / "norm_stats.json").read_text())
    assert set(sa) == set(sb)
    for k in sa:
        assert sa[k] == sb[k], "norm stats differ for %s: %s vs %s" % (
            k, sa[k], sb[k])


def test_streaming_keeps_the_configured_time_chunking(tmp_path, pieces):
    """Chunking is load-bearing: the 5 km and 1 km configs set time: 1
    because training reads with shuffle=True and decompresses a whole chunk
    per sample. Appending must not silently re-chunk to the block size."""
    cfg = pieces[0]
    _, B, _, b = _build_both(tmp_path, pieces, 7)
    assert B["input"].encoding["chunks"][0] == cfg["dataset"]["chunks"]["time"]
