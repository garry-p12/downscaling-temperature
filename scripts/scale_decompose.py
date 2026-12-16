"""Which scales does the 5 km model actually lose at, at the thermometers?

§9.5 left the mechanism of the refinement penalty open. The low-pass sweep
already contains the answer in a form nobody read: sweeping the cutoff is a
PROGRESSIVE RECONSTRUCTION, so the change in station RMSE between consecutive
cutoffs is the marginal contribution of the band between them.

    band [c2, c1]  contributes  RMSE(cutoff c1) - RMSE(cutoff c2)

Negative means adding that band helped. The question the table answers is
whether the 5 km model's extra error is concentrated in the fine bands only it
can represent - which is what "generated structure it cannot place" predicts -
or spread across all scales, which would point somewhere else entirely.

Usage:
    python scripts/scale_decompose.py [path/to/lowpass_increment.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "outputs" / "resolution" / "lowpass_increment.json"


def main(src=None):
    rows = json.loads(Path(src or SRC).read_text())
    by = {r["tag"]: r for r in rows}

    print("marginal contribution of each band to station RMSE (degC)")
    print("negative = adding this band helped\n")
    for r in rows:
        seq = sorted((x for x in r["rows"] if x["cutoff_km"] is not None),
                     key=lambda x: -x["cutoff_km"])
        full = next(x for x in r["rows"] if x["cutoff_km"] is None)
        print(f"  {r['tag']}")
        prev = seq[0]
        print(f"    coarser than {prev['cutoff_km']:.0f} km"
              f"{'':>12}RMSE {prev['rmse']:.4f}")
        for cur in seq[1:]:
            d = cur["rmse"] - prev["rmse"]
            print(f"    + band {cur['cutoff_km']:.0f}-{prev['cutoff_km']:.0f}"
                  f" km{'':>13}{d:+.4f}   -> {cur['rmse']:.4f}")
            prev = cur
        d = full["rmse"] - prev["rmse"]
        print(f"    + everything below {prev['cutoff_km']:.0f} km"
              f"{'':>6}{d:+.4f}   -> {full['rmse']:.4f}\n")

    if not {"10 km", "5 km"} <= set(by):
        return
    a, b = by["10 km"], by["5 km"]
    ra = {x["cutoff_km"]: x["rmse"] for x in a["rows"]}
    rb = {x["cutoff_km"]: x["rmse"] for x in b["rows"]}
    shared = [c for c in ra if c in rb]
    shared.sort(key=lambda c: (c is None, -(c or 0)))

    print("the 5 km minus 10 km gap, as a function of how much fine")
    print("structure is retained:\n")
    print(f"    {'retained':<22}{'10 km':>9}{'5 km':>9}{'gap':>9}")
    for c in shared:
        lab = "coarser than %.0f km" % c if c is not None else "everything"
        print(f"    {lab:<22}{ra[c]:>9.4f}{rb[c]:>9.4f}{rb[c]-ra[c]:>+9.4f}")

    coarse = [c for c in shared if c is not None and c >= 80]
    if coarse:
        g0 = sum(rb[c] - ra[c] for c in coarse) / len(coarse)
        gfull = rb[None] - ra[None]
        print(f"\n  At the coarsest cutoffs, where both grids represent the")
        print(f"  same scales and the fields should nearly agree, the gap is")
        print(f"  already {g0:+.4f}. With everything retained it is {gfull:+.4f}.")
        print(f"  The fine bands account for {gfull - g0:+.4f} of it; the rest")
        print(f"  is present at scales BOTH grids resolve.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
