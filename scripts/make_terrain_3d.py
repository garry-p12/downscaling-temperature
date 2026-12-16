"""Terrain and the temperature structure it does - and does not - explain.

WHY 3D HERE AND NOWHERE ELSE IN THIS REPO
    The quantitative panels (P1-P3, F1-F9) are all better flat: 3D adds
    occlusion and perspective distortion to numbers meant to be read off an
    axis. Terrain is the exception. The project's central structural result is
    that fine-scale temperature splits into

        a STATIC, terrain-locked half the model reproduces at r = 0.906
        a DAY-VARYING half it reproduces at r ~ 0.20

    and that claim is about a spatial relationship with topography. Draping
    each component over the actual elevation surface shows it rather than
    asserting it: the static pattern follows the Hill Country escarpment, and
    the day-varying one visibly does not.

Austin holdout box, 10 km grid, AORC truth and the AORC-trained model.

Usage:
    python scripts/make_terrain_3d.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation import paperstyle as ps                         # noqa: E402
from evaluation.fields import Store, highpass, predict_all      # noqa: E402

OUT = REPO / "image_outputs" / "proposal"
ARM = "aorc_s1337"
CUT_KM = 60.0


def main():
    ps.use()
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import Normalize

    st = Store("data_store_sc/aorc/dataset.zarr", cfg_name="configs/data_sc_aorc.yaml")
    te, land = st.i_test, st.land
    i0, i1, j0, j1 = st.box
    sigma = st.sigma_cells(CUT_KM)

    dem = st.ds["input"].isel(time=0, channel_in=st.stored.index("dem")).values

    def fill(F):
        g = F[te].copy()
        return np.where(np.isfinite(g), g,
                        np.nanmean(np.where(land, g, np.nan),
                                   axis=(1, 2))[:, None, None])

    T = highpass(fill(st.to_absolute(st.truth())), sigma)
    P = highpass(fill(st.to_absolute(predict_all(st, ARM, "last"))), sigma)
    sl = (slice(i0, i1), slice(j0, j1))

    Z = dem[sl]
    panels = [
        ("AORC truth\nstatic pattern", T.mean(0)[sl], ps.DIVERGING, None),
        ("model\nstatic pattern", P.mean(0)[sl], ps.DIVERGING, None),
        ("AORC truth\nday-to-day variability", (T - T.mean(0)).std(0)[sl],
         ps.SEQUENTIAL, "sd"),
    ]
    # Shared scale across the two static panels so "the model reproduces it"
    # is a visual fact rather than an artefact of independent colour limits.
    lim = float(np.nanpercentile(np.abs(panels[0][1]), 98))

    ny, nx = Z.shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    fig = plt.figure(figsize=(ps.WIDE, 2.5))
    fig.subplots_adjust(wspace=0.02, left=0.01, right=0.97)
    for k, (title, F, stops, kind) in enumerate(panels):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        cmap = ps.ramp(stops)
        norm = (Normalize(0, float(np.nanpercentile(F, 98))) if kind == "sd"
                else Normalize(-lim, lim))
        ax.plot_surface(X, Y, Z, rstride=1, cstride=1,
                        facecolors=cmap(norm(F)), shade=False,
                        linewidth=0, antialiased=False)
        ax.view_init(elev=46, azim=-118)
        ax.set_box_aspect((nx, ny, 0.42 * max(nx, ny)))
        ax.set_title(title, fontsize=6.8, pad=-2)
        ax.set_xticks([]); ax.set_yticks([])
        # No z-axis label: it collided with the colour bar, and the tick
        # values plus one note in the caption carry the same information.
        ax.set_zticks([0, 300, 600])
        ax.tick_params(axis="z", labelsize=5.2, pad=-2)
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.pane.set_alpha(0.0)
        ax.grid(False)
        m = cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(m, ax=ax, orientation="horizontal",
                          fraction=.030, pad=.02, shrink=.62, aspect=26)
        cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1)
        cb.set_label("°C" + (" sd" if kind == "sd" else ""),
                     fontsize=6.0, labelpad=1)
        # ps.panel uses ax.text, which on an Axes3D demands a z coordinate.
        # text2D is the axes-fraction equivalent.
        ax.text2D(0.02, 0.92, f"({'abc'[k]})", transform=ax.transAxes,
                  fontweight="bold", fontsize=9)

    r_static = np.corrcoef(T.mean(0)[sl].ravel(), P.mean(0)[sl].ravel())[0, 1]
    print(f"static pattern, truth vs model over the box: r = {r_static:.3f}")
    print(f"elevation range in box: {np.nanmin(Z):.0f} - {np.nanmax(Z):.0f} m")
    ps.save(fig, OUT, "P4_terrain_3d")
    plt.close(fig)


if __name__ == "__main__":
    main()
