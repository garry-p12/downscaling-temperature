"""U5-U6: the two parts of the uncertainty analysis that are genuinely 3D.

make_terrain_3d.py argues 3D earns its place only where the claim is about a
spatial relationship, or where the object really is a function of two
variables, because otherwise perspective and occlusion corrupt numbers meant
to be read off an axis. U1-U4 are flat for that reason. These two are not.

  U5  sigma_rep is a claim about SITING - that the point-versus-cell error
      belongs to where a thermometer was put rather than to how big the cell
      is. That is a spatial claim, so the terrain has to be in the picture,
      and the question "do the badly-representative sites cluster anywhere"
      cannot be asked of a histogram.

  U6  station RMSE as a function of BOTH the grid and how much fine structure
      is retained is a surface over two variables. Drawn flat, the three grids
      are three lines and the eye has to compare their vertical separation at
      each cutoff by memory. Drawn as ribbons at depth, the separation is a
      single visible fact: the sheets are parallel, which is exactly the
      finding - the refinement penalty is the same at every retained scale.

Usage:
    python scripts/make_uncertainty_3d.py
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

import matplotlib.pyplot as plt                                   # noqa: E402

from evaluation import paperstyle as ps                           # noqa: E402

OUT = REPO / "image_outputs" / "paper"
O = REPO / "outputs"


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


# --------------------------------------------------------------------------- #
# U5  sigma_rep over the terrain
# --------------------------------------------------------------------------- #
def u5(prod, panel):
    from matplotlib import cm
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    from evaluation.fields import Store

    srep = prod["sigma_rep_per_station"]
    st = Store("data_store_sc/aorc/dataset.zarr",
               cfg_name="configs/data_sc_aorc.yaml")
    i0, i1, j0, j1 = st.box
    dem = st.ds["input"].isel(
        time=0, channel_in=st.stored.index("dem")).values

    rows = [p for p in panel if p["key"] in srep
            and i0 <= p["row"] < i1 and j0 <= p["col"] < j1]
    v = np.array([srep[p["key"]] for p in rows])
    rr = np.array([p["row"] for p in rows])
    cc = np.array([p["col"] for p in rows])
    el = np.array([float(p["elev_m"]) for p in rows])
    print("  U5: %d stations inside the box" % len(rows))

    rng = np.random.default_rng(53)
    m = np.isfinite(v) & np.isfinite(el)
    r_elev = float(np.corrcoef(v[m], el[m])[0, 1])
    bs = []
    idx = np.arange(m.sum())
    for _ in range(5000):
        k = rng.choice(idx, idx.size)
        bs.append(np.corrcoef(v[m][k], el[m][k])[0, 1])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print("  U5: sigma_rep vs elevation r = %+.3f  95%% CI [%+.3f, %+.3f]"
          % (r_elev, lo, hi))

    Z = dem[i0:i1, j0:j1]
    ny, nx = Z.shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))

    fig = plt.figure(figsize=(ps.MID, 2.85))
    fig.subplots_adjust(left=0.0, right=0.98, bottom=0.12, top=0.97,
                        wspace=0.12)

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    terr = LinearSegmentedColormap.from_list("t", ["#fcfcfa", "#dcd8d0"])
    zn = Normalize(float(np.nanmin(Z)), float(np.nanmax(Z)))
    ax.plot_surface(X, Y, Z, rstride=1, cstride=1, facecolors=terr(zn(Z)),
                    shade=True, linewidth=0, antialiased=False)
    cmap = ps.ramp(ps.SEQUENTIAL)
    norm = Normalize(float(v.min()), float(v.max()))
    # One height for every marker, stems to the ground: matplotlib's 3D does
    # not depth-sort a scatter against a surface, so markers at their own
    # terrain height vanish behind higher ground in front of them.
    ztop = float(np.nanmax(Z)) + 170.0
    for xi, yi, zi in zip(cc - j0, rr - i0, [Z[a - i0, b - j0]
                                            for a, b in zip(rr, cc)]):
        ax.plot([xi, xi], [yi, yi], [zi, ztop], "-", color=ps.GREY,
                lw=.4, alpha=.55)
    ax.scatter(cc - j0, rr - i0, np.full(len(v), ztop), c=cmap(norm(v)),
               s=18, depthshade=False, edgecolors="white", linewidths=.35)
    ax.view_init(elev=44, azim=-118)
    ax.set_box_aspect((nx, ny, 0.46 * max(nx, ny)))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_zticks([0, 300, 600])
    ax.set_zlim(float(np.nanmin(Z)), ztop + 40)
    ax.tick_params(axis="z", labelsize=5.2, pad=-2)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_alpha(0.0)
    ax.grid(False)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=.030,
                      pad=.02, shrink=.72, aspect=24)
    cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1)
    cb.set_label("$\\sigma_{\\mathrm{rep}}$ (°C)", fontsize=6.0, labelpad=1)
    ax.text2D(0.01, 0.95, "(a)", transform=ax.transAxes,
              fontweight="bold", fontsize=9)
    ax.text2D(0.01, 0.03, "dark = this thermometer represents its cell worst",
              transform=ax.transAxes, fontsize=5.4, color=ps.BLACK)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(el, v, s=17, c=cmap(norm(v)), edgecolors=ps.GREY,
                linewidths=.35, zorder=3)
    b1, b0 = np.polyfit(el[m], v[m], 1)
    xs = np.linspace(el[m].min(), el[m].max(), 50)
    ax2.plot(xs, b0 + b1 * xs, "-", color=ps.BLACK, lw=1.0, zorder=2)
    ax2.set_xlabel("station elevation (m)", fontsize=7)
    ax2.set_ylabel("$\\sigma_{\\mathrm{rep}}$ (°C)", fontsize=7)
    ax2.tick_params(labelsize=6.4)
    ax2.set_title("r = %+.2f  [%+.2f, %+.2f]" % (r_elev, lo, hi),
                  fontsize=6.8, pad=3)
    ax2.annotate("no usable predictor: siting is idiosyncratic,\n"
                 "so this term cannot be modelled away",
                 xy=(0.97, 0.80), xycoords="axes fraction", fontsize=5.8,
                 ha="right", va="top", color=ps.BLACK)
    ps.panel(ax2, "b", dx=-0.20)

    ps.save(fig, OUT, "U5_sigma_rep_terrain")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# U6  the error surface over grid and retained scale
# --------------------------------------------------------------------------- #
def u6(lowp):
    rows = sorted(lowp, key=lambda r: -r["dx_km"])
    fig = plt.figure(figsize=(ps.MID, 3.0))
    fig.subplots_adjust(left=0.02, right=0.95, bottom=0.08, top=0.98)
    ax = fig.add_subplot(111, projection="3d")
    cols = [ps.SKY, ps.BLUE, ps.PURPLE]

    for k, r in enumerate(rows):
        seq = sorted((x for x in r["rows"] if x["cutoff_km"] is not None),
                     key=lambda x: -x["cutoff_km"])
        w = np.array([x["cutoff_km"] for x in seq])
        z = np.array([x["rmse"] for x in seq])
        y = np.full_like(w, float(k))
        c = cols[k % len(cols)]
        lw = np.log10(w)
        ax.plot(lw, y, z, "-", color=c, lw=2.0)
        ax.scatter(lw, y, z, s=14, color=c, depthshade=False,
                   edgecolors="white", linewidths=.3)
        # A skirt to the floor makes the vertical offset between sheets a
        # filled area rather than a gap the eye has to measure.
        for xi, yi, zi in zip(lw, y, z):
            ax.plot([xi, xi], [yi, yi], [0.88, zi], "-", color=c, lw=.6,
                    alpha=.25)
        full = next(x for x in r["rows"] if x["cutoff_km"] is None)
        ax.scatter([np.log10(w.min() * 0.80)], [k], [full["rmse"]], s=26,
                   marker="*", color=c, depthshade=False)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(["%.0f km" % r["dx_km"] for r in rows], fontsize=6.2)
    ticks = [100, 60, 35, 20]
    ax.set_xticks(np.log10(ticks))
    ax.set_xticklabels(["%d" % t for t in ticks], fontsize=6.2)
    ax.set_xlim(np.log10(115), np.log10(15))
    ax.set_zlim(0.88, 0.95)
    ax.tick_params(axis="z", labelsize=6.2)
    ax.set_xlabel("coarser than … (km retained)", fontsize=7, labelpad=-2)
    ax.set_ylabel("target grid", fontsize=7, labelpad=-2)
    ax.set_zlabel("station RMSE (°C)", fontsize=7, labelpad=-2)
    ax.view_init(elev=22, azim=-64)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_alpha(0.0)
    ax.text2D(0.01, 0.95, "the three sheets are PARALLEL:\n"
              "the refinement penalty is the same at every retained scale",
              transform=ax.transAxes, fontsize=6.0, va="top")
    ax.text2D(0.01, 0.80, "$\\star$ = nothing removed (the full model)",
              transform=ax.transAxes, fontsize=5.8, color=ps.BLACK)
    ps.save(fig, OUT, "U6_error_surface")
    plt.close(fig)


def main():
    ps.use()
    prod = load(O / "product" / "scorecard.json")
    panel = json.loads((REPO / "evaluation" / "station_panel.json").read_text())
    panel = panel["stations"] if isinstance(panel, dict) else panel
    lowp = load(O / "resolution" / "lowpass_increment.json")
    print("writing to %s" % OUT)
    if prod and panel:
        u5(prod, panel)
    if lowp:
        u6(lowp)


if __name__ == "__main__":
    main()
