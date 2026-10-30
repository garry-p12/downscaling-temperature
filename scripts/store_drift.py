"""Compare two dataset stores, separating structural drift from float noise.

Built for one question the 10 km regression gate raised and could not answer:
`slurm/vista_gate10.sh` reported that a store rebuilt today DIFFERS from the
shipped 10 km store, with `target` and `clim_tmp` showing `maxabs=inf`. An
`inf` is not a large error - it is what subtracting NaN patterns produces - so
a flat elementwise comparison cannot tell a changed coastline from changed
temperatures. Those have completely different consequences, and the gate
reported them as one verdict.

The split that matters is NOT three-way by field, it is two-way by KIND:

  STRUCTURAL   a NaN pattern changed, or a 0/1 mask flipped. Categorical, so
               zero tolerance: these change which cells are valid, which are
               scored, and what `land_mask` feeds the model.
  NUMERIC      a float moved. Rebuilding on different library versions moves
               the last bits of every regridded field, so this is only drift
               above a tolerance; below it, it is the arithmetic being
               different, not the data.

Getting that boundary wrong inverts the verdict. A first version of this
script accumulated any nonzero float difference and reported 6381 drifted
cells with 1018 inside the scored holdout - a recall-grade result produced
entirely by 6.0e-08 on `northness`. The numbers below are the same comparison
read correctly.

Measured on 2026-10-29, shipped `data_store_sc/aorc` against a rebuild from the
same code in the current environment:

  land_mask   175 of 9300 cells flipped, ALL ocean -> land, rows 60-92 /
              cols 63-99 (the Gulf corner). 0 inside the holdout box, 0 in the
              scored holdout mask.
  target      NaN count 1449 -> 1262, pattern differs on 187 cells;
              where both are finite, maxabs is EXACTLY 0.
  numeric     coarse_tmp 3.8e-06  slope_mean 1.9e-06  northness 6.0e-08
              eastness 1.8e-07, every other channel exactly 0. All below
              tolerance - sub-ulp regrid noise from library versions.

Read that as: the truth values did not move at all, the land/water threshold
moved in the corner, and no 10 km result is affected. The shipped store is no
longer bit-reproducible from a clean checkout; it is still correct.

Usage:
    python scripts/store_drift.py A.zarr B.zarr
    python scripts/store_drift.py A.zarr B.zarr --config configs/data_sc_aorc.yaml
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "2")

# One time slice of a 2D field, not the record: this has to run on a login
# node, where ulimit -v is 8 GB per process.
TIME_INDEX = 0

# float32 has an eps of 1.19e-07, and a conservative recompute accumulates
# tens of ulps through a regrid. Anything inside this is the arithmetic
# differing; anything outside it is the data differing.
RTOL, ATOL = 1e-5, 1e-6


def is_binary(a):
    """A 0/1 channel, where a difference is a flip rather than a rounding."""
    u = np.unique(a[np.isfinite(a)])
    return u.size <= 2 and set(u.tolist()) <= {0.0, 1.0}


def compare(a, b, label, indent="  "):
    """Classify this field's difference. Returns (structural_mask, numeric_mask)."""
    na, nb = ~np.isfinite(a), ~np.isfinite(b)
    pattern = na != nb
    both = ~na & ~nb

    numeric = np.zeros(a.shape, dtype=bool)
    maxabs = 0.0
    if both.any():
        d = np.abs(a[both] - b[both])
        maxabs = float(d.max())
        numeric[both] = ~np.isclose(a[both], b[both], rtol=RTOL, atol=ATOL)

    if is_binary(a) and is_binary(b):
        # Flips are structural whatever their magnitude; do not let a 0->1
        # change be excused by a tolerance meant for floats.
        flip = both & (a != b)
        structural = pattern | flip
        numeric[:] = False
        lo = int(((a > 0.5) & (b <= 0.5)).sum())
        hi = int(((a <= 0.5) & (b > 0.5)).sum())
        if structural.any():
            print("%s%-16s MASK  1->0 %d   0->1 %d   nan pattern %d"
                  % (indent, label, lo, hi, int(pattern.sum())))
        else:
            print("%s%-16s MASK  identical" % (indent, label))
        return structural, numeric

    n_num = int(numeric.sum())
    verdict = ("exact" if maxabs == 0.0
               else "noise" if n_num == 0 else "DRIFT %d cells" % n_num)
    print("%s%-16s nan %d -> %d (pattern %d)   maxabs %.3e   %s"
          % (indent, label, int(na.sum()), int(nb.sum()), int(pattern.sum()),
             maxabs, verdict))
    return pattern, numeric


def extent(m, name):
    if not m.any():
        return
    ii, jj = np.where(m)
    print("   %s extent rows %d-%d  cols %d-%d"
          % (name, ii.min(), ii.max(), jj.min(), jj.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="reference store (the shipped one)")
    ap.add_argument("b", help="store to compare against it")
    ap.add_argument("--config", default=None,
                    help="config for the holdout mask; without it the holdout "
                         "question is skipped, not assumed answered")
    args = ap.parse_args()

    import xarray as xr

    A = xr.open_zarr(args.a)
    B = xr.open_zarr(args.b)
    print("A = %s" % args.a)
    print("B = %s" % args.b)
    if A.sizes != B.sizes:
        print("  sizes differ: %s vs %s" % (dict(A.sizes), dict(B.sizes)))

    chans = [str(c) for c in A["channel_in"].values]
    if chans != [str(c) for c in B["channel_in"].values]:
        print("  CHANNEL LISTS DIFFER - nothing below is comparable")
        return 1

    S = np.zeros(A["input"].shape[-2:], dtype=bool)   # structural
    N = np.zeros(A["input"].shape[-2:], dtype=bool)   # numeric, above tolerance

    print("input channels")
    for k, name in enumerate(chans):
        s, n = compare(A["input"].isel(time=TIME_INDEX, channel_in=k).values,
                       B["input"].isel(time=TIME_INDEX, channel_in=k).values,
                       name)
        S |= s
        N |= n

    print("target")
    for k in range(A.sizes["channel_out"]):
        s, n = compare(A["target"].isel(time=TIME_INDEX, channel_out=k).values,
                       B["target"].isel(time=TIME_INDEX, channel_out=k).values,
                       str(A["channel_out"].values[k]))
        S |= s
        N |= n

    print("structural cells: %d of %d (%.2f%%)"
          % (int(S.sum()), S.size, 100.0 * S.sum() / S.size))
    extent(S, "structural")
    print("numeric cells above rtol %g / atol %g: %d" % (RTOL, ATOL, int(N.sum())))
    extent(N, "numeric")

    # The verdict. A bounding box that overlaps the holdout is not a cell
    # inside it, so this counts cells and never infers from extents.
    if args.config is None:
        print("holdout: SKIPPED (pass --config to decide whether results move)")
        return 0
    from evaluation.fields import Store
    st = Store(args.a, cfg_name=args.config)
    i0, i1, j0, j1 = st.box
    print("holdout box rows %d:%d cols %d:%d" % (i0, i1, j0, j1))
    for name, m in (("structural", S), ("numeric", N)):
        print("   %-10s in box %5d   in scored mask %5d"
              % (name, int(m[i0:i1, j0:j1].sum()), int((m & st.m_hold).sum())))
    bad = int((S & st.m_hold).sum()) + int((N & st.m_hold).sum())
    print("VERDICT: %s" % ("no published number is affected" if bad == 0
                           else "RESULTS MOVE - %d scored cells drifted" % bad))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
