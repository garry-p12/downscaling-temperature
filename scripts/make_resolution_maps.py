"""F14: the inference maps at 25, 10 and 5 km.

The project has had 5 km numbers since October and no 5 km picture, because
`resolution_skill.py` scores its fields and discards them. This reads the
npz files `scripts/export_resolution_fields.py` leaves behind and draws the
thing the numbers were always standing in for.

One row per grid, so the rows differ ONLY in resolution: the same day, the
same colour scale, the same crop in km. Columns are the chain the model sits
in - what it was given, what it produced, what it was aiming at, and where it
missed.

Reading the figure: the coarse column barely changes down the rows, because
NASA POWER is ~55 km whatever grid you interpolate it onto. The truth column
gains real detail. The question the project exists to answer is how much of
that gained detail the model column reproduces, and the answer is visible as
the model column staying smoother than the truth column at every row.

Usage:
    python scripts/make_resolution_maps.py [--day hottest] [--in DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

import matplotlib.pyplot as plt                                   # noqa: E402

from evaluation import paperstyle as ps                           # noqa: E402

OUT = REPO / "image_outputs" / "paper"
PAD_KM = 60.0          # context around the holdout box, in km not cells


def load(d):
    out = []
    for tag in ("25km", "10km", "5km"):
        f = d / ("%s.npz" % tag)
        if f.exists():
            out.append((tag, np.load(f, allow_pickle=False)))
        else:
            print("  %s missing" % f.name)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="hottest")
    ap.add_argument("--in", dest="indir", default="outputs/resolution/fields")
    a = ap.parse_args()
    d = REPO / a.indir
    grids = load(d)
    if not grids:
        print("no exported fields; run scripts/export_resolution_fields.py "
              "on Vista and copy %s back" % d)
        return
    ps.use()
    day = a.day
    dates = json.loads((d / "days.json").read_text())
    print("  day %s = %s" % (day, dates.get(day, "?")))

    # One colour scale across every grid, or the rows cannot be compared.
    lo = min(np.nanpercentile(z["truth_%s" % day][z["land"]], 1) for _, z in grids)
    hi = max(np.nanpercentile(z["truth_%s" % day][z["land"]], 99) for _, z in grids)
    elim = max(float(np.nanpercentile(
        np.abs(z["det_%s" % day] - z["truth_%s" % day])[z["hold"]], 99))
        for _, z in grids)

    cols = ["coarse_%s" % day, "det_%s" % day, "truth_%s" % day, None]
    titles = ["NASA POWER, interpolated", "model", "AORC truth", "|model − truth|"]

    fig, ax = plt.subplots(len(grids), 4,
                           figsize=(ps.WIDE, 1.95 * len(grids)))
    ax = np.atleast_2d(ax)
    fig.subplots_adjust(wspace=0.06, hspace=0.10)

    for r, (tag, z) in enumerate(grids):
        dx = float(z["dx_km"])
        i0, i1, j0, j1 = [int(v) for v in z["box"]]
        pad = int(round(PAD_KM / dx))
        sl = (slice(max(i0 - pad, 0), min(i1 + pad, z["land"].shape[0])),
              slice(max(j0 - pad, 0), min(j1 + pad, z["land"].shape[1])))
        land = z["land"][sl]
        show = lambda f: np.ma.masked_invalid(                    # noqa: E731
            np.where(land, f[sl], np.nan))
        err = np.abs(z["det_%s" % day] - z["truth_%s" % day])

        for c in range(4):
            A = ax[r, c]
            if cols[c] is None:
                im = A.imshow(show(err), cmap=ps.ramp(ps.SEQUENTIAL),
                              vmin=0, vmax=elim)
            else:
                im = A.imshow(show(z[cols[c]]), cmap=ps.ramp(ps.DIVERGING),
                              vmin=lo, vmax=hi)
            A.set_xticks([]); A.set_yticks([])
            A.add_patch(plt.Rectangle(
                (j0 - sl[1].start - .5, i0 - sl[0].start - .5),
                j1 - j0, i1 - i0, fill=False, ec=ps.BLACK, lw=0.8))
            if r == 0:
                A.set_title(titles[c], fontsize=6.6, pad=4)
            if c == 0:
                A.set_ylabel("%s\n%d × %d" % (tag.replace("km", " km"),
                                                   *z["land"].shape),
                             fontsize=6.4, labelpad=2)
            if c == 3:
                cb = fig.colorbar(im, ax=A, fraction=.046, pad=.03)
                cb.ax.tick_params(labelsize=5.2, length=1.4)
                if r == 0:
                    cb.set_label("°C", fontsize=6.0)
            elif c == 2:
                cb = fig.colorbar(im, ax=A, fraction=.046, pad=.03)
                cb.ax.tick_params(labelsize=5.2, length=1.4)
                if r == 0:
                    cb.set_label("°C", fontsize=6.0)

    fig.text(0.5, 0.055,
             "%s, %s. Black box: the Austin holdout. One colour scale across "
             "all rows; rows differ only in grid. The coarse column hardly "
             "changes - NASA POWER is ~55 km however it is interpolated - "
             "while the truth column gains detail the model column does not "
             "follow." % (day, dates.get(day, "")),
             ha="center", fontsize=5.4, color=ps.GREY)

    ps.save(fig, OUT, "F14_resolution_inference_maps")
    plt.close(fig)

    print("%-8s %10s %12s" % ("grid", "cells", "holdout RMSE"))
    for tag, z in grids:
        print("%-8s %10d %12.4f"
              % (tag, int(z["land"].sum()),
                 float(np.sqrt(np.nanmean(z["rmse"][z["hold"]] ** 2)))))


if __name__ == "__main__":
    main()
