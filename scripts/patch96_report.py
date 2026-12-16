"""Is the refinement penalty an artefact of patch_size held fixed in CELLS?

configs/train.yaml sets patch_size: 48, which is 480 km at 10 km and 240 km at
5 km. The scale decomposition put the 5 km penalty entirely at large scales -
the 5 km minus 10 km station gap is +0.0201 at a 100 km low-pass against
+0.0198 with everything retained - and halving the receptive field in PHYSICAL
units is the obvious way to damage large-scale structure.

km5p96_* is the 5 km model retrained at patch_size 96, restoring 480 km of
physical context with everything else held fixed. Three arms are compared on
the same Austin thermometers:

    10 km, patch 48      480 km of context   the reference
     5 km, patch 48      240 km of context   the penalised model
     5 km, patch 96      480 km of context   the test

If the 10 km -> 5 km gap closes at patch 96, the refinement penalty is an
artefact of a hyperparameter held fixed in the wrong units rather than a
property of refinement, and the operating-point recommendation needs
rewriting. If it does not, patch_size is eliminated and the mechanism is still
open.

Usage:
    python scripts/patch96_report.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
# scripts/ too, so loro_resolution imports without needing the CWD to be
# scripts/ - which would break every relative store path in it.
sys.path.insert(0, str(REPO / "scripts"))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from loro_resolution import STORES, paired, per_station           # noqa: E402

OUT = REPO / "outputs" / "resolution"

ARMS = [
    ("10 km, patch 48", STORES["10"], "configs/data_sc_aorc.yaml", "aorc"),
    ("5 km, patch 48", STORES["5"], "configs/data_sc_5km.yaml", "5km"),
    ("5 km, patch 96", STORES["5"], "configs/data_sc_5km.yaml", "km5p96"),
]


def main():
    rng = np.random.default_rng(37)
    per = {}
    for tag, store, cfg, prefix in ARMS:
        d, _ = per_station(store, cfg, prefix)
        if d is None:
            print("  %s: no checkpoints matching %s_s*, skipping" % (tag, prefix))
            continue
        per[tag] = d
        print("  %-16s %d stations" % (tag, len(d)))
    if len(per) < 2:
        print("need at least two arms"); return

    # One shared station set across every arm present.
    keys = set.intersection(*(set(v) for v in per.values()))
    per = {k: {s: v[s] for s in keys} for k, v in per.items()}
    print("\nscored on the %d stations all arms share\n" % len(keys))

    print("%-18s%10s" % ("arm", "RMSE"))
    for tag in per:
        pooled = np.sqrt(np.mean([v ** 2 for v in per[tag].values()]))
        print("%-18s%10.4f" % (tag, pooled))

    pairs = [("10 km, patch 48", "5 km, patch 48"),
             ("10 km, patch 48", "5 km, patch 96"),
             ("5 km, patch 48", "5 km, patch 96")]
    print("\n%-38s%10s%24s" % ("paired comparison", "change", "95% CI"))
    rows = []
    for a, b in pairs:
        if a not in per or b not in per:
            continue
        m, lo, hi, n = paired(per[a], per[b], rng)
        sig = lo > 0 or hi < 0
        ci = "[%+.4f, %+.4f]" % (lo, hi)
        print("%-38s%10.4f%24s%s" % ("%s  ->  %s" % (a, b), m, ci,
                                     "  *" if sig else ""))
        rows.append(dict(frm=a, to=b, delta=float(m), lo=float(lo),
                         hi=float(hi), significant=bool(sig), n=n))
    print("  POSITIVE means the second arm is WORSE. * marks an interval")
    print("  excluding zero.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "patch96.json").write_text(json.dumps(
        {"pooled": {k: float(np.sqrt(np.mean([v ** 2 for v in d.values()])))
                    for k, d in per.items()},
         "stations": len(keys), "pairs": rows}, indent=1))
    print("\nwrote %s" % (OUT / "patch96.json"))


if __name__ == "__main__":
    main()
