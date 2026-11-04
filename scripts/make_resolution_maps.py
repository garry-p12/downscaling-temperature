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
NASA POWER is ~55 km whatever grid you interpolate it onto. Both the truth
and the model columns gain real detail - the 5 km model emits fine structure
that looks, by eye, much like the truth's.

That is exactly the trap this project exists to document. The error column
does not shrink, and holdout RMSE goes the WRONG way down the rows:
0.6937 -> 0.7083 -> 0.7515. The texture is of the right character and in the
wrong place, which is why amplitude and coherence are always reported as a
pair and never combined into one "resolution" number. A reader shown only
the model column would conclude the 5 km model is the best of the three. It
is the worst.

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
    for tag in ("25km", "10km", "5km", "1km"):
        f = d / ("%s.npz" % tag)
        if f.exists():
            out.append((tag, np.load(f, allow_pickle=False)))
        else:
            # Not an error: the figure is drawn from whichever grids have been
            # exported, so it works before the 1 km arm exists and gains a row
            # when it does.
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
    # From the npz, not days.json: each export is self-describing, and
    # days.json is written only after the last grid finishes, so requiring it
    # makes a partial export unusable for no reason.
    z0 = grids[0][1]
    dates = dict(zip([str(x) for x in z0["day_names"]],
                     [str(x) for x in z0["day_dates"]]))
    if day not in dates:
        print("  no day %r; have %s" % (day, sorted(dates)))
        return
    print("  day %s = %s" % (day, dates[day]))

    # One colour scale across every grid, or the rows cannot be compared.
    # Taken over the CROP that is actually drawn: domain-wide percentiles
    # include country the figure never shows and flatten the panel's range.
    def crop_of(z):
        dx = float(z["dx_km"]); i0, i1, j0, j1 = [int(v) for v in z["box"]]
        pad = int(round(PAD_KM / dx))
        return (slice(max(i0 - pad, 0), min(i1 + pad, z["land"].shape[0])),
                slice(max(j0 - pad, 0), min(j1 + pad, z["land"].shape[1])))

    def vals(z, k):
        sl = crop_of(z)
        return z[k][sl][z["land"][sl]]

    # ANOMALY from the crop's own land mean, not absolute temperature. On a
    # single August day the whole crop spans a couple of degrees, so an
    # absolute scale renders every panel one flat colour and hides the only
    # thing the figure is about - spatial structure. Removing the daily
    # offset is also what the spectrum does before measuring amplitude and
    # coherence, so this is the same view those numbers are computed on.
    # With a mean removed, zero IS a meaningful midpoint, so a diverging
    # ramp is now the right choice rather than the wrong one.
    def anom(z, k):
        sl = crop_of(z)
        f = np.array(z[k][sl], dtype="float32")
        m = z["land"][sl]
        f[~m] = np.nan
        return f - np.nanmean(f)

    alim = max(float(np.nanpercentile(np.abs(anom(z, "truth_%s" % day)), 99))
               for _, z in grids)
    elim = max(float(np.nanpercentile(
        np.abs(z["det_%s" % day] - z["truth_%s" % day])[z["hold"]], 99))
        for _, z in grids)

    cols = ["coarse_%s" % day, "det_%s" % day, "truth_%s" % day, None]
    titles = ["NASA POWER, interpolated", "model", "AORC truth", "|model − truth|"]

    fig, ax = plt.subplots(len(grids), 4,
                           figsize=(ps.WIDE, 2.05 * len(grids)))
    ax = np.atleast_2d(ax)
    fig.subplots_adjust(wspace=0.30, hspace=0.05, bottom=0.085)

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
                im = A.imshow(np.ma.masked_invalid(anom(z, cols[c])),
                              cmap=ps.ramp(ps.DIVERGING),
                              vmin=-alim, vmax=alim)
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

    # Built from the rows actually drawn, not typed. The sequence was
    # hardcoded as three values and silently kept saying three after the
    # 1 km row was added - a caption that contradicts the figure above it.
    seq = " \u2192 ".join(
        "%.3f" % float(np.sqrt(np.nanmean(z["rmse"][z["hold"]] ** 2)))
        for _, z in grids)
    finest = grids[-1][0].replace("km", " km")
    cap = (
        "%s, %s. Black box: the Austin holdout. One colour scale across all "
        "rows; rows differ only in grid.\n"
        "Columns 1\u20133 are anomalies from each crop's own mean \u2014 the view "
        "the amplitude and coherence numbers are measured on.\n"
        "The coarse column hardly changes, NASA POWER being ~55 km however it "
        "is interpolated. The truth AND model columns both gain\n"
        "detail \u2014 and that is the point: the %s model's texture looks "
        "right while holdout RMSE rises %s. "
        "Structure of the right character, not in the right place."
    ) % (day, dates[day], finest, seq)
    fig.text(0.5, 0.062, cap, ha="center", va="top", fontsize=5.4,
             color=ps.GREY, linespacing=1.5)

    ps.save(fig, OUT, "F14_resolution_inference_maps")
    plt.close(fig)

    print("%-8s %10s %12s" % ("grid", "cells", "holdout RMSE"))
    for tag, z in grids:
        print("%-8s %10d %12.4f"
              % (tag, int(z["land"].sum()),
                 float(np.sqrt(np.nanmean(z["rmse"][z["hold"]] ** 2)))))


if __name__ == "__main__":
    main()
