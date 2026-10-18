"""P5a as a rotating animation, for a talk rather than the manuscript.

A still 3D projection forces one viewing angle, and the reader has to take on
trust that the trajectories are separated in depth rather than merely drawn
that way. Rotation removes that doubt: shortwave's climb out of the
amplitude = 1 plane is visible from every azimuth, and the near-overlap of
T_mean and the diffusion member resolves into two distinct paths as the view
swings. That is worth a few seconds of a talk and is not worth a figure in a
paper, which is why this writes a GIF and not a PDF.

Reuses the trajectory construction in make_scale_3d.py rather than
reimplementing it, so the animation cannot drift from the figure.

Usage:
    python scripts/make_scale_rotation.py
    python scripts/make_scale_rotation.py --frames 36 --fps 12
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation import paperstyle as ps                           # noqa: E402
from make_scale_3d import AMIN, DIF, RES, SOL, WMAX, curve, load  # noqa: E402

OUT = REPO / "image_outputs" / "paper"


def main(a):
    ps.use()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    res, sol, dif = load(RES), load(SOL), load(DIF)
    if not res:
        print("no resolution_skill.json; run scripts/resolution_skill.py")
        return
    by = {r["tag"]: r for r in (sol or [])}
    ten = next(r for r in res if abs(r["dx_km"] - 10.0) < .5)
    tracks = [("T$_{mean}$, 10 km", ten["spectrum"], ps.BLUE)]
    if "solar" in by:
        tracks.append(("shortwave, 10 km", by["solar"]["spectrum"], ps.ORANGE))
    if dif:
        tracks.append(("diffusion member", dif["spectrum"]["member"], ps.GREEN))

    fig = plt.figure(figsize=(3.9, 3.4))
    # Generous margins: the axis labels swing with the azimuth, and anything
    # tight enough for the opening frame clips a quarter-turn later.
    fig.subplots_adjust(left=0.08, right=0.94, bottom=0.08, top=0.98)
    ax = fig.add_subplot(111, projection="3d")

    for label, spec, c in tracks:
        w, coh, amp = curve(spec, wmin=AMIN)
        ax.plot(np.log10(w), coh, amp, "-", color=c, lw=1.8, label=label)
        ax.scatter(np.log10(w), coh, amp, s=11, color=c, depthshade=False)
        ax.plot([np.log10(w[-1])] * 2, [coh[-1]] * 2, [amp[-1], 0.0],
                ":", color=c, lw=.8)
    wg = np.log10(np.array([WMAX, AMIN]))
    WG, CG = np.meshgrid(wg, np.array([0.0, 1.0]))
    ax.plot_surface(WG, CG, np.ones_like(WG), color=ps.GREY, alpha=.16,
                    linewidth=0, shade=False)

    ax.set_zlim(0, 4.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(np.log10(WMAX), np.log10(AMIN))
    ax.set_xticks(np.log10([100, 50, 35, 25, 20]))
    ax.set_xticklabels(["100", "50", "35", "25", "20"], fontsize=6.4)
    ax.tick_params(axis="y", labelsize=6.4)
    ax.tick_params(axis="z", labelsize=6.4)
    ax.set_xlabel("wavelength (km)", fontsize=7.2, labelpad=-3)
    ax.set_ylabel("coherence", fontsize=7.2, labelpad=-3)
    ax.set_zlabel("amplitude ratio", fontsize=7.2, labelpad=-3)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_alpha(0.0)
    ax.legend(fontsize=6.6, frameon=False, loc="upper left",
              bbox_to_anchor=(-0.02, 0.98), handlelength=1.4)
    ax.text2D(0.42, 0.95, "grey plane: amplitude = truth",
              transform=ax.transAxes, fontsize=6.0, color=ps.GREY)

    # A full turn, with elevation easing so the viewer sees both the plane
    # edge-on (where the departure reads as height) and from above (where it
    # reads as the coherence collapse).
    def frame(i):
        t = i / a.frames
        ax.view_init(elev=16 + 16 * (1 - np.cos(2 * np.pi * t)) / 2,
                     azim=-62 - 360 * t)
        return ()

    anim = FuncAnimation(fig, frame, frames=a.frames, blit=False)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "P5a_scale_rotation.gif"
    anim.save(out, writer=PillowWriter(fps=a.fps), dpi=a.dpi)
    plt.close(fig)
    mb = out.stat().st_size / 1e6
    print(f"  {out.name:<28} {a.frames} frames, {a.fps} fps, {mb:.1f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=int, default=72)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--dpi", type=int, default=110)
    main(p.parse_args())
