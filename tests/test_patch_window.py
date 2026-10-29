"""Reading the patch window must give exactly what read-then-crop gave.

`DownscaleDataset.__getitem__` used to load a whole day, normalise it, build
the loss mask over the whole field, and only then crop out a 48x48 patch.
That is free at 10 km, where one day of input is 0.78 MB. At 1 km it is
21 x 919 x 999 x 4 = 77 MB per sample, and with 4 patches per day over ~1100
training days it is ~338 GB decompressed per epoch to use 48x48 corners of
it. So the window is now chosen first and only the window is read.

That is a change to the path every training run in this project has gone
through, so it is pinned against the old implementation rather than argued
about. The legacy body is reproduced here verbatim and both are driven from
datasets built with the same seed; the RNG is consumed identically (one
`_sample_origin` call per __getitem__), so a given seed must draw the same
patches it always did.

The mask is checked as carefully as the data. The spatial holdout is the
whole basis of the reported result - if a training patch can contribute an
Austin cell to the loss, the numbers mean nothing - and the holdout grid now
has to be windowed alongside the sample rather than multiplied in at full
size.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import Normalizer                                     # noqa: E402

CH = ("coarse_tmp", "dem", "land_mask")
T, H, W = 6, 20, 24


def _store(tmp_path):
    rng = np.random.default_rng(0)
    inp = rng.normal(size=(T, len(CH), H, W)).astype("float32")
    inp[:, CH.index("land_mask")] = (rng.random((T, H, W)) > 0.2).astype("float32")
    ds = xr.Dataset(
        {"input": (("time", "channel_in", "y", "x"), inp),
         "target": (("time", "channel_out", "y", "x"),
                    rng.normal(size=(T, 1, H, W)).astype("float32")),
         "split": ("time", np.array(["train"] * T, dtype="<U5"))},
        coords={"time": np.arange(T), "channel_in": list(CH),
                "channel_out": ["tmp"], "y": np.arange(H, dtype="float64"),
                "x": np.arange(W, dtype="float64")})
    store = tmp_path / "s.zarr"
    ds.to_zarr(store, mode="w", consolidated=True)
    nz = Normalizer()
    for c in CH:
        nz.fit(f"in::{c}", inp[:, CH.index(c)])
    nz.fit("out::tmp", ds["target"].values)
    norm = tmp_path / "norm_stats.json"
    norm.write_text(json.dumps(nz.stats))
    return str(store), str(norm)


def _legacy_getitem(self, k):
    """__getitem__ exactly as it was before the windowed read."""
    from training.dataset import NO_NORMALIZE

    t = int(self.index[k % len(self.index)])
    sample = self.ds.isel(time=t)
    x = sample["input"].values[self.chan_idx].astype("float32")
    y = sample["target"].values.astype("float32")
    for c, name in enumerate(self.in_names):
        if name in NO_NORMALIZE:
            continue
        x[c] = self.nz.transform(f"in::{name}", x[c])
    for c, name in enumerate(self.out_names):
        y[c] = self.nz.transform(f"out::{name}", y[c])
    np.nan_to_num(x, copy=False)
    np.nan_to_num(y, copy=False)

    mi = self.mask_index()
    m = x[mi:mi + 1].copy() if mi is not None \
        else np.ones((1, self.H, self.W), dtype="float32")
    if self.holdout_grid is not None:
        m = m * self.holdout_grid[None]

    # the old _crop, inlined
    if self.holdout_mode == "only" and self.box is not None:
        i0, i1, j0, j1 = self.box
        crop = lambda a: a[:, i0:i1, j0:j1]            # noqa: E731
    elif self.patch is None or (self.patch >= self.H and self.patch >= self.W):
        crop = lambda a: a                             # noqa: E731
    else:
        i, j = self._sample_origin()
        crop = lambda a: a[:, i:i + self.patch, j:j + self.patch]  # noqa: E731
    both = crop(np.concatenate([x, y, m], axis=0))
    nx, ny = x.shape[0], y.shape[0]
    x, y, m = both[:nx], both[nx:nx + ny], both[nx + ny:]
    tt = lambda a: torch.from_numpy(np.ascontiguousarray(a))       # noqa: E731
    return tt(x), tt(y), tt(m)


def _pair(tmp_path, **kw):
    """Two datasets over the same store with the same seed."""
    from training.dataset import DownscaleDataset

    store, norm = _store(tmp_path)
    a = DownscaleDataset(store, norm, "train", seed=1337, **kw)
    b = DownscaleDataset(store, norm, "train", seed=1337, **kw)
    return a, b


@pytest.mark.parametrize("patch", [5, 8, 64, None])
def test_windowed_read_equals_read_then_crop(tmp_path, patch):
    """Patch smaller than the grid, larger than it, and disabled entirely."""
    a, b = _pair(tmp_path / str(patch), patch_size=patch,
                 patches_per_sample=3)
    assert len(a) == len(b)
    for k in range(len(a)):
        xa, ya, ma = a[k]
        xb, yb, mb = _legacy_getitem(b, k)
        assert xa.shape == xb.shape, "shape changed at k=%d" % k
        np.testing.assert_array_equal(xa.numpy(), xb.numpy())
        np.testing.assert_array_equal(ya.numpy(), yb.numpy())
        np.testing.assert_array_equal(ma.numpy(), mb.numpy())


def test_the_holdout_mask_still_lines_up_with_the_patch(tmp_path):
    """The mask must be windowed WITH the sample, not at full size.

    A mask that is not re-windowed would be silently misaligned - the loss
    would exclude the wrong cells, and the spatial holdout is the whole basis
    of the reported result.
    """
    from training.dataset import DownscaleDataset

    store, norm = _store(tmp_path)
    hold = {"name": "eval", "lon_min": 0, "lon_max": 1,
            "lat_min": 0, "lat_max": 1, "buffer_deg": 0.0}
    a = DownscaleDataset(store, norm, "train", seed=7, patch_size=6,
                         patches_per_sample=2)
    # Impose a holdout grid directly: a band of zeros the loss must never see.
    g = np.ones((H, W), dtype="float32")
    g[5:12, 6:15] = 0.0
    a.holdout_grid = g
    b = DownscaleDataset(store, norm, "train", seed=7, patch_size=6,
                         patches_per_sample=2)
    b.holdout_grid = g.copy()
    for k in range(len(a)):
        ma = a[k][2].numpy()
        mb = _legacy_getitem(b, k)[2].numpy()
        np.testing.assert_array_equal(ma, mb)
    assert float(g.min()) == 0.0, "the fixture must actually hold something out"


def test_full_field_mode_reads_the_whole_grid(tmp_path):
    """patch_size=None must still return the full field, not a window."""
    from training.dataset import DownscaleDataset

    store, norm = _store(tmp_path)
    d = DownscaleDataset(store, norm, "train", patch_size=None)
    x, y, m = d[0]
    assert x.shape[-2:] == (H, W)
    assert m.shape[-2:] == (H, W)
