"""P6: where refining to 5 km costs accuracy, draped over the terrain.

THE QUESTION THIS ANSWERS
    §4.8 found that refining 10 km -> 5 km makes station accuracy
    significantly worse (paired dRMSE +0.0196 degC, 95% CI [+0.0100,
    +0.0289]). That is a domain-wide average over 44 thermometers. It does not
    say WHERE the penalty falls, and the obvious hypothesis is terrain: the
    5 km grid resolves more of the Hill Country escarpment, so if its extra
    fine-scale structure is misplaced, the damage should concentrate where
    there is structure to misplace.

    This tests that directly. Each station is drawn on the elevation surface
    at its own cell, coloured by its 5 km RMSE minus its 10 km RMSE, and the
    penalty is regressed on terrain roughness and on elevation. If the
    hypothesis is right the warm markers cluster on the escarpment and the
    correlation is positive; if it is wrong the penalty is spread evenly and
    the mechanism is something else.

    3D is used here for the same reason P4 uses it: the claim being tested is
    explicitly about a spatial relationship with topography, so the topography
    has to be in the picture.

Usage:
    python scripts/make_resolution_terrain_3d.py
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
from evaluation.fields import Store                               # noqa: E402
from evaluation.station_panel import load_panel                   # noqa: E402

OUT = REPO / "image_outputs" / "paper"
RES = REPO / "outputs" / "resolution" / "resolution_skill.json"


def main():
    ps.use()
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from matplotlib.colors import Normalize

    rows = json.loads(RES.read_text())
    by = {f"{r['dx_km']:.0f}": r for r in rows}
    if not {"10", "5"} <= set(by):
        print("need both the 10 km and 5 km rows; run scripts/resolution_skill.py")
        return
    fine, coarse = by["5"]["per_station"], by["10"]["per_station"]
    keys = sorted(set(fine) & set(coarse))
    print(f"{len(keys)} stations scored on both grids")

    # Geometry and terrain come from the 10 km store: the figure is drawn once,
    # on one surface, and the station rows/cols must index the grid it shows.
    st = Store("data_store_sc/aorc/dataset.zarr", cfg_name="configs/data_sc_aorc.yaml")
    i0, i1, j0, j1 = st.box
    dem = st.ds["input"].isel(
        time=0, channel_in=st.stored.index("dem")).values
    esd = st.ds["input"].isel(
        time=0, channel_in=st.stored.index("elev_std")).values
    panel = {s["key"]: s for s in load_panel(st)}

    d, rr, cc, rough, elev = [], [], [], [], []
    for k in keys:
        s = panel.get(k)
        if s is None or not (i0 <= s["row"] < i1 and j0 <= s["col"] < j1):
            continue
        d.append(fine[k] - coarse[k])
        rr.append(s["row"]); cc.append(s["col"])
        rough.append(float(esd[s["row"], s["col"]]))
        elev.append(float(dem[s["row"], s["col"]]))
    d = np.array(d); rough = np.array(rough); elev = np.array(elev)
    print(f"{len(d)} of them inside the holdout box")

    # The quantitative test the picture is making.
    def corr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 2 else np.nan
    r_rough, r_elev = corr(d, rough), corr(d, elev)
    worse = int((d > 0).sum())

    # A correlation near zero over 44 sites is not evidence of independence
    # without an interval: the honest claim is "no detectable dependence", and
    # the width of that interval is what makes it quotable. Resampled over
    # stations, which is the unit that varies.
    rng = np.random.default_rng(23)
    def boot(x, y, n=5000):
        idx = np.arange(len(x))
        bs = [corr(x[i], y[i]) for i in
              (rng.choice(idx, len(idx)) for _ in range(n))]
        bs = np.array([b for b in bs if np.isfinite(b)])
        return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    ci_rough, ci_elev = boot(d, rough), boot(d, elev)
    print(f"\n5 km minus 10 km station RMSE (degC)")
    print(f"  mean               {d.mean():+.4f}")
    print(f"  stations worse     {worse}/{len(d)}")
    print(f"  vs elev_std        r = {r_rough:+.3f}  "
          f"95% CI [{ci_rough[0]:+.3f}, {ci_rough[1]:+.3f}]")
    print(f"  vs elevation       r = {r_elev:+.3f}  "
          f"95% CI [{ci_elev[0]:+.3f}, {ci_elev[1]:+.3f}]")
    span = max(abs(ci_rough[0]), abs(ci_rough[1]))
    print(f"  -> the interval admits |r| up to {span:.2f}, so this is "
          f"'no DETECTABLE\n     terrain dependence', not 'proven "
          f"independent'.")

    Z = dem[i0:i1, j0:j1]
    ny, nx = Z.shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    lim = float(np.nanpercentile(np.abs(d), 95))

    fig = plt.figure(figsize=(ps.MID, 2.75))
    fig.subplots_adjust(left=0.0, right=0.99, bottom=0.10, top=0.99,
                        wspace=0.10)

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    # A low-contrast grey elevation ramp, not a shaded solid: the markers carry
    # the signal and the terrain is context, so the surface must not compete
    # with a red/blue diverging scale.
    from matplotlib.colors import LinearSegmentedColormap
    terr = LinearSegmentedColormap.from_list("t", ["#fcfcfa", "#dcd8d0"])
    znorm = Normalize(float(np.nanmin(Z)), float(np.nanmax(Z)))
    ax.plot_surface(X, Y, Z, rstride=1, cstride=1,
                    facecolors=terr(znorm(Z)), shade=True,
                    linewidth=0, antialiased=False)
    cmap = ps.ramp(ps.DIVERGING)
    norm = Normalize(-lim, lim)
    # Every marker at ONE height above the highest ground, with a stem down to
    # its own cell. matplotlib's 3D does not depth-sort a scatter against a
    # surface, so markers placed just above their own terrain disappear behind
    # higher ground in front of them - in the first draft only 4 of 44 were
    # visible. Height carries no information here; colour does.
    ztop = float(np.nanmax(Z)) + 170.0
    for xi, yi, zi in zip(np.array(cc) - j0, np.array(rr) - i0,
                          [Z[r - i0, c - j0] for r, c in zip(rr, cc)]):
        ax.plot([xi, xi], [yi, yi], [zi, ztop], "-", color=ps.GREY,
                lw=.4, alpha=.55, zorder=4)
    ax.scatter(np.array(cc) - j0, np.array(rr) - i0,
               np.full(len(d), ztop), c=cmap(norm(d)), s=17,
               depthshade=False, edgecolors="white", linewidths=.35,
               zorder=6)
    ax.view_init(elev=44, azim=-118)
    ax.set_box_aspect((nx, ny, 0.46 * max(nx, ny)))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_zticks([0, 300, 600])
    ax.set_zlim(float(np.nanmin(Z)), ztop + 40)
    ax.tick_params(axis="z", labelsize=5.2, pad=-2)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_alpha(0.0)
    ax.grid(False)
    m = cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(m, ax=ax, orientation="horizontal", fraction=.030,
                      pad=.02, shrink=.70, aspect=24)
    cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1)
    cb.set_label("5 km $-$ 10 km station RMSE (°C)", fontsize=6.0, labelpad=1)
    ax.text2D(0.01, 0.95, "(a)", transform=ax.transAxes,
              fontweight="bold", fontsize=9)
    ax.text2D(0.01, 0.03, "red: refining made this station worse",
              transform=ax.transAxes, fontsize=5.5, color=ps.BLACK)

    # (b) the regression the map is a picture of
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axhline(0, color=ps.BLACK, lw=.8)
    ax2.scatter(rough, d, s=16, c=cmap(norm(d)), edgecolors=ps.GREY,
                linewidths=.35, zorder=3)
    if np.isfinite(r_rough):
        b1, b0 = np.polyfit(rough, d, 1)
        xs = np.linspace(rough.min(), rough.max(), 50)
        ax2.plot(xs, b0 + b1 * xs, "-", color=ps.BLACK, lw=1.0, zorder=2)
    ax2.set_xlabel("sub-grid relief at the station cell, elev_std (m)",
                   fontsize=6.8)
    ax2.set_ylabel("5 km $-$ 10 km RMSE (°C)", fontsize=6.8)
    ax2.tick_params(labelsize=6.4)
    ax2.set_title(f"r = {r_rough:+.2f} [{ci_rough[0]:+.2f}, "
                  f"{ci_rough[1]:+.2f}] against relief", fontsize=6.6, pad=3)
    ps.panel(ax2, "b", dx=-0.20)

    ps.save(fig, OUT, "P6_resolution_penalty_terrain")
    plt.close(fig)


if __name__ == "__main__":
    main()
