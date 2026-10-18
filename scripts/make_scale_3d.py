"""P5: the amplitude-coherence plane, with scale as the third axis.

WHY 3D HERE, GIVEN P4's ARGUMENT THAT IT IS USUALLY WRONG
    scripts/make_terrain_3d.py argues 3D earns its place only where the claim
    is about a spatial relationship with topography, because perspective and
    occlusion corrupt numbers meant to be read off an axis. That argument
    stands, and this is the one other case that passes it.

    F11 shows the amplitude-coherence plane in two bands, 30-60 km and below
    20 km, because a flat figure can only show snapshots. The object those
    snapshots sample is a TRAJECTORY: each model traces a path through
    (wavelength, coherence, amplitude) as the scale falls, and the shape of
    that path is the result. Solar's path climbs in amplitude while collapsing
    in coherence; temperature's barely moves. Two snapshots assert that; the
    path shows it, including where the departure begins, which is at about
    25 km and is visible in neither band mean.

    Panel (b) is the same argument for the grids. Each native resolution
    reaches a different distance down the wavelength axis before its coherence
    crosses 0.5, and the three ribbons laid against each other show the reach
    extending with refinement - the measurement behind "effective resolution
    tracks the grid at about 2.2x cell size".

WHAT IS DELIBERATELY NOT HERE
    No 3D bar charts of RMSE, no surface over (grid, variable). Those are
    numbers to be read off an axis and 3D would only cost accuracy.

Usage:
    python scripts/make_scale_3d.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation import paperstyle as ps                           # noqa: E402

OUT = REPO / "image_outputs" / "paper"
RES = REPO / "outputs" / "resolution" / "resolution_skill.json"
SOL = REPO / "outputs" / "solar" / "solar_skill.json"
DIF = REPO / "outputs" / "diffusion" / "scorecard.json"

WMIN, WMAX = 14.0, 120.0        # the band every grid can represent something in
# Panel (a) stops short of the finest bands. Shortwave reaches 6.6x truth at
# 15 km, and a z-axis tall enough for that compresses the 0.5-1.2 region where
# the other two trajectories live into a line. The departure is already
# unambiguous by 18 km (0.65 -> 3.46) and the rest is stated in the annotation.
AMIN = 18.0


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def curve(spec, wmin=WMIN, wmax=WMAX):
    """(wavelength, coherence, amplitude), coarse to fine, clipped to a band."""
    r = sorted((x for x in spec if wmin <= x["wavelength_km"] <= wmax),
               key=lambda x: -x["wavelength_km"])
    return (np.array([x["wavelength_km"] for x in r]),
            np.array([x["coherence"] for x in r]),
            np.array([x["amplitude_ratio"] for x in r]))


def main():
    ps.use()
    import matplotlib.pyplot as plt

    res, sol, dif = load(RES), load(SOL), load(DIF)
    if not res:
        print("no resolution_skill.json; run scripts/resolution_skill.py")
        return

    fig = plt.figure(figsize=(ps.WIDE, 2.9))
    fig.subplots_adjust(left=0.0, right=0.96, wspace=0.16,
                        bottom=0.14, top=0.95)

    # ---- (a) one trajectory per model class ------------------------------ #
    by = {r["tag"]: r for r in (sol or [])}
    ten = next(r for r in res if abs(r["dx_km"] - 10.0) < .5)
    tracks = [("T$_{mean}$, 10 km", ten["spectrum"], ps.BLUE)]
    if "solar" in by:
        tracks.append(("shortwave, 10 km", by["solar"]["spectrum"], ps.ORANGE))
    if dif:
        tracks.append(("diffusion member", dif["spectrum"]["member"], ps.GREEN))

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for label, spec, c in tracks:
        w, coh, amp = curve(spec, wmin=AMIN)
        ax.plot(np.log10(w), coh, amp, "-", color=c, lw=1.5, label=label)
        ax.scatter(np.log10(w), coh, amp, s=7, color=c, depthshade=False)
        # A dropline at the fine end marks where each path ends up.
        ax.plot([np.log10(w[-1])] * 2, [coh[-1]] * 2, [amp[-1], 0.0],
                ":", color=c, lw=.7)
    # The plane a perfectly-placed, correctly-scaled field would lie in.
    wg = np.log10(np.array([WMAX, AMIN]))
    cg = np.array([0.0, 1.0])
    WG, CG = np.meshgrid(wg, cg)
    ax.plot_surface(WG, CG, np.ones_like(WG), color=ps.GREY, alpha=.16,
                    linewidth=0, shade=False)
    ax.set_zlim(0, 4.0)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(np.log10([100, 50, 35, 25, 20]))
    ax.set_xticklabels(["100", "50", "35", "25", "20"], fontsize=5.6)
    ax.set_xlim(np.log10(WMAX), np.log10(AMIN))
    ax.tick_params(axis="y", labelsize=5.6)
    ax.tick_params(axis="z", labelsize=5.6)
    ax.set_xlabel("wavelength (km)", fontsize=6.4, labelpad=-4)
    ax.set_ylabel("coherence", fontsize=6.4, labelpad=-4)
    ax.set_zlabel("amplitude ratio", fontsize=6.4, labelpad=-4)
    ax.view_init(elev=20, azim=-62)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_alpha(0.0)
    ax.grid(True)
    ax.legend(fontsize=5.8, frameon=False, loc="upper left",
              bbox_to_anchor=(0.00, 0.95), handlelength=1.4)
    ax.text2D(0.02, 0.95, "(a)", transform=ax.transAxes,
              fontweight="bold", fontsize=9)
    ax.text2D(0.46, 0.94, "grey plane: amplitude = truth",
              transform=ax.transAxes, fontsize=5.5, color=ps.GREY)
    ax.text2D(0.47, 0.84, "shortwave continues to\n6.6$\\times$ at 15 km, "
              "beyond this axis",
              transform=ax.transAxes, fontsize=5.5, color=ps.ORANGE)

    # ---- (b) the grids, FLAT, because 3D made this one worse ------------- #
    # Drawn as three ribbons at different depths first. It was harder to read
    # than three lines: a log wavelength axis in perspective, three curves
    # occluding each other, and a reach comparison that the eye has to make
    # across depth rather than along a shared axis. P4's argument applies to
    # our own figure, so this panel is flat and (a) keeps the third dimension
    # it actually uses.
    ax2 = fig.add_subplot(1, 2, 2)
    grids = sorted(res, key=lambda r: -r["dx_km"])
    cols = [ps.SKY, ps.BLUE, ps.PURPLE]
    for k, r in enumerate(grids):
        w, coh, _ = curve(r["spectrum"], wmin=WMIN, wmax=WMAX)
        if not len(w):
            continue
        c = cols[k % len(cols)]
        ax2.plot(w, coh, "o-", color=c, ms=2.8, lw=1.2,
                 label=f"{r['dx_km']:.0f} km grid")
        eff = r["eff_res_km"]
        if eff:
            ax2.plot([eff, eff], [0.5, 0.5 + 0.055 + 0.045 * k], "-",
                     color=c, lw=1.1)
            ax2.annotate(f"{eff:.0f}", xy=(eff, 0.5 + 0.055 + 0.045 * k),
                         xytext=(0, 1.5), textcoords="offset points",
                         fontsize=5.8, color=c, ha="center")
    ax2.axhline(0.5, color=ps.BLACK, lw=.8)
    ax2.annotate("coherence 0.5: the effective-resolution floor",
                 xy=(0.03, 0.055), xycoords="axes fraction", fontsize=5.8,
                 color=ps.BLACK)
    # The 5 km curve never crosses the floor inside the measurable band, so it
    # has no marker: its 10 km effective resolution is the 2*dx limit, set by
    # the grid rather than by where its skill runs out.
    ax2.annotate("5 km never crosses the floor here:\nits 10 km figure is the "
                 "2$\\Delta x$ limit,\nnot where its skill ends",
                 xy=(0.035, 0.80), xycoords="axes fraction", fontsize=5.8,
                 color=ps.PURPLE)
    from matplotlib.ticker import NullFormatter, NullLocator
    ax2.set_xscale("log")
    ax2.set_xticks([100, 70, 50, 35, 25, 20, 15])
    ax2.set_xticklabels(["100", "70", "50", "35", "25", "20", "15"],
                        fontsize=6.4)
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlim(WMAX, WMIN)
    ax2.set_ylim(0.30, 1.0)
    ax2.set_xlabel("wavelength (km)", fontsize=7.5)
    ax2.set_ylabel("coherence with truth", fontsize=7.5)
    ax2.tick_params(labelsize=6.6)
    ax2.legend(fontsize=6.2, frameon=False, loc="lower left",
               bbox_to_anchor=(0.02, 0.12), handlelength=1.5)
    ax2.set_title("each grid's reach, flat", fontsize=7, pad=3)
    ps.panel(ax2, "b", dx=-0.16)

    ps.save(fig, OUT, "P5_scale_3d")
    plt.close(fig)


if __name__ == "__main__":
    main()
