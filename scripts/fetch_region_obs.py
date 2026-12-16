"""Download ISD observations for every station in the region panels.

Building a panel LISTS stations; it does not retrieve their data. The
observation cache held only the Austin-area station-years fetched for the
original panel, so station_obs() returned None for every west, coast and north
station and their per-station dictionaries came back empty - which surfaced as
a "Mean of empty slice" warning and a nan, not as an error.

Run this after building a panel for a new region, before scoring it.

Usage:
    python scripts/fetch_region_obs.py [year]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation.station_panel import CACHE, fetch                 # noqa: E402

PANELS = sorted((REPO / "evaluation").glob("station_panel*.json"))


def main(year=2023):
    seen, got, missing = set(), 0, 0
    for p in PANELS:
        doc = json.loads(p.read_text())
        rows = doc["stations"] if isinstance(doc, dict) else doc
        new = [r for r in rows if (r["usaf"], r["wban"]) not in seen]
        for r in rows:
            seen.add((r["usaf"], r["wban"]))
        if not new:
            print(f"  {p.name:<34} {len(rows):>3} stations, none new")
            continue
        n_ok = 0
        for r in new:
            dest = CACHE / f"{r['usaf']}-{r['wban']}-{year}.gz"
            had = dest.exists()
            s = fetch(r["usaf"], r["wban"], year)
            if s is not None and len(s):
                n_ok += 1
                got += 0 if had else 1
            else:
                missing += 1
        print(f"  {p.name:<34} {len(rows):>3} stations, {len(new):>3} new, "
              f"{n_ok:>3} with {year} data")
    print(f"\ndownloaded {got} new station-year file(s); "
          f"{missing} station(s) had no usable {year} data")
    print(f"cache now holds "
          f"{len(list(CACHE.glob('*.gz')))} file(s) at {CACHE}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2023)
