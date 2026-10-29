"""U7: the uncertainty index and the worst-case scenario layer.

Two deliverables named in SubTask 2.1C of the proposal that U1-U6 do not
cover:

  (a) "an uncertainty index that converts numeric expectations into a single
      color-coded layer (green = low uncertainty, yellow = moderate, red =
      high)"
  (b) scenario-based communication - "in the worst-case high-end scenario from
      our ensemble, part of east Austin could see up to 5 F higher ... whereas
      in the milder scenario it's 2 F" - "estimated using an l-inf norm".

THE INDEX IS A CALENDAR, NOT A MAP, AND THAT IS A RESULT.
Panel (a) is the spread of the product in space: it is FLAT. Across the
Austin holdout the coefficient of variation is 0.005. The error model behind
this product (a uniform daily offset, four scale bands and a coarse term) is
spatially stationary by construction, so a map of its spread carries no
information and a three-colour version of that map is Monte-Carlo speckle.

The same quantity varies by a factor of 2.4 across DAYS - cv 0.146, and it
correlates with the day's actual error at r = +0.27, because `fit_day_scale`
makes the spread flow-dependent. So the decision-relevant index is a daily
one, and panel (b) is a calendar. Its seasonal structure is real: spread
peaks in March (0.78 degC) and bottoms in August (0.61 degC), which is the
frontal season against settled summer heat.

An earlier version of this figure showed concentric rings of "high
uncertainty" toward the domain edge. That was an artefact of
`gaussian_filter(..., mode="nearest")` in the coarse-noise synthesis, not
geophysics; see the note in `evaluation/stochastic.sample_error`. The fix is
required for any number here to mean anything.

The spread in the stored product deliberately EXCLUDES representativeness
error (see the zarr attrs), so this is a statement about the cell mean. A
point comparison adds sigma_rep ~ 0.365 degC in quadrature.

Everything here is 10 km. The 5 km arm exists only as station scalars -
`scripts/resolution_skill.py` writes a JSON summary and never persists a
field - so there is no 5 km grid to draw.

Usage:
    python scripts/make_uncertainty_index.py
    DOWNSCALE_ENSEMBLE=/path/to/ensemble.zarr python scripts/...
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
import zarr                                                       # noqa: E402

from evaluation import paperstyle as ps                           # noqa: E402
from evaluation.fields import Store                               # noqa: E402

OUT = REPO / "image_outputs" / "paper"
O = REPO / "outputs"
STORE = "data_store_sc/aorc/dataset.zarr"
ENS = Path(os.environ.get("DOWNSCALE_ENSEMBLE",
                          str(O / "product" / "ensemble.zarr")))
SIGMA_REP = 0.3652          # station structure functions, degC
F_PER_C = 1.8
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def main():
    ps.use()
    st = Store(STORE)
    land, hold = st.land, st.m_hold

    e = zarr.open_group(str(ENS), mode="r")["tmp"][:]      # (member, t, y, x)
    dep = e - e.mean(axis=0)[None]
    sd = e.std(axis=0)                                     # (t, y, x)

    spread = np.sqrt((sd ** 2).mean(axis=0))               # per cell, the year
    day = sd[:, hold].mean(axis=1)                         # per day, the box

    cell_cv = float(spread[hold].std() / spread[hold].mean())
    day_cv = float(day.std() / day.mean())

    # Bands on the DAY distribution: typical / elevated / worst decile. The
    # cuts are the holdout's own 50th and 90th percentiles, so the index says
    # where a day sits among days actually validated, with no free constant.
    c1, c2 = (float(np.percentile(day, 50)), float(np.percentile(day, 90)))
    band = np.digitize(day, [c1, c2])

    hi = dep.max(axis=0)                                   # (t, y, x)
    hi_cell = hi.max(axis=0)
    h_f = hi[:, hold] * F_PER_C
    mild = float(np.median(np.percentile(dep[:, :, hold], 90, axis=0)) * F_PER_C)
    i_w, j_w = np.unravel_index(
        int(np.nanargmax(np.where(land, hi_cell, np.nan))), land.shape)

    times = st.times[st.i_test]
    mon, dom = times.month.values, times.day.values

    # ---------------------------------------------------------------- figure
    show = lambda f: np.ma.masked_invalid(np.where(land, f, np.nan))  # noqa: E731
    i0, i1, j0, j1 = st.box
    cols = [ps.GREEN, ps.YELLOW, ps.ORANGE]
    fig, ax = plt.subplots(1, 3, figsize=(ps.WIDE, 2.55))
    fig.subplots_adjust(wspace=0.42)

    # (a) the spread in space - the negative result
    im = ax[0].imshow(show(spread), cmap=ps.ramp(ps.SEQUENTIAL))
    cb = fig.colorbar(im, ax=ax[0], fraction=.046, pad=.03)
    cb.ax.tick_params(labelsize=5.6, length=1.6)
    cb.set_label("ensemble spread (°C)", fontsize=6.2)
    ax[0].set_title("in space: flat (cv %.3f over the box)" % cell_cv,
                    fontsize=6.6, pad=3)
    ps.graticule(ax[0], st.LAT, st.LON, step=2.0)
    ax[0].add_patch(plt.Rectangle((j0 - .5, i0 - .5), j1 - j0, i1 - i0,
                                  fill=False, ec=ps.BLACK, lw=0.9))

    # (b) the index, on the axis that carries the variation
    from matplotlib.colors import BoundaryNorm, ListedColormap
    cal = np.full((12, 31), np.nan)
    for b, m, d in zip(band, mon, dom):
        cal[m - 1, d - 1] = b
    cm = ListedColormap(cols)
    cm.set_bad("#ffffff")
    ax[1].imshow(np.ma.masked_invalid(cal), cmap=cm, aspect="auto",
                 norm=BoundaryNorm([-.5, .5, 1.5, 2.5], 3),
                 interpolation="nearest")
    ax[1].set_yticks(range(12))
    ax[1].set_yticklabels(MON, fontsize=5.4)
    ax[1].set_xticks([0, 9, 19, 29])
    ax[1].set_xticklabels([1, 10, 20, 30], fontsize=5.4)
    ax[1].set_xlabel("day of month", fontsize=6.2, labelpad=1.5)
    ax[1].tick_params(length=1.6)
    ax[1].set_title("in time: 2.4x range (cv %.3f)" % day_cv,
                    fontsize=6.6, pad=3)
    lab = [("typical", "≤ %.2f" % c1), ("elevated", "%.2f–%.2f" % (c1, c2)),
           ("worst decile", "> %.2f" % c2)]
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="none") for c in cols]

    # (c) the worst-case high-end layer
    im = ax[2].imshow(show(hi_cell * F_PER_C), cmap=ps.ramp(ps.SEQUENTIAL),
                      vmin=0,
                      vmax=float(np.percentile(hi_cell[land], 99) * F_PER_C))
    cb = fig.colorbar(im, ax=ax[2], fraction=.046, pad=.03)
    cb.ax.tick_params(labelsize=5.6, length=1.6)
    cb.set_label("high-end departure (°F)", fontsize=6.2)
    ax[2].set_title("worst case over members and days (l$_\\infty$)",
                    fontsize=6.6, pad=3)
    ps.graticule(ax[2], st.LAT, st.LON, step=2.0)
    ax[2].add_patch(plt.Rectangle((j0 - .5, i0 - .5), j1 - j0, i1 - i0,
                                  fill=False, ec=ps.BLACK, lw=0.9))

    for k, a in enumerate(ax):
        ps.panel(a, "abc"[k], dx=-0.16, dy=1.12)

    # Both the key and the caption are placed in FIGURE coordinates. Mixing
    # an axes-anchored legend with a figure-anchored caption put the two on
    # top of each other, because the axes' own height scales the offset.
    fig.legend(handles, ["%s  %s °C" % (n, r) for n, r in lab],
               loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=3,
               fontsize=5.6, frameon=False, handlelength=1.0,
               handleheight=0.8, columnspacing=1.6)
    fig.text(0.5, -0.17,
             "Black box: the Austin holdout, the only region where skill was "
             "measured against thermometers. Spread is spatially stationary "
             "by construction, so the index is daily; cuts are the holdout's "
             "own 50th and 90th percentile days. 10 km; spread excludes "
             "σ_rep = %.3f °C." % SIGMA_REP,
             ha="center", fontsize=5.4, color=ps.GREY)

    ps.save(fig, OUT, "U7_uncertainty_index")
    plt.close(fig)

    # ------------------------------------------------------------------ json
    by_month = {MON[m - 1]: float(day[mon == m].mean()) for m in range(1, 13)}
    rec = {
        "grid": "10 km",
        "ensemble": str(ENS),
        "members": int(e.shape[0]),
        "days": int(e.shape[1]),
        "spatial_cv_over_holdout": cell_cv,
        "daily_cv_over_holdout": day_cv,
        "index_is_daily_because": "the error model is spatially stationary; "
                                  "spread varies 0.5% in space and 15% in time",
        "day_bands_degC": {"typical_max": c1, "elevated_max": c2},
        "day_spread_by_month_degC": by_month,
        "spread_excludes_sigma_rep": SIGMA_REP,
        "scenario_degF": {
            "holdout_worst_cell_day": float(h_f.max()),
            "holdout_p99_cell_days": float(np.percentile(h_f, 99)),
            "holdout_typical_day": float(np.median(h_f)),
            "holdout_milder_p90_member": mild,
            "domain_worst_cell": float(hi_cell[i_w, j_w] * F_PER_C),
            "domain_worst_lat": float(st.LAT[i_w, j_w]),
            "domain_worst_lon": float(st.LON[i_w, j_w]),
            "domain_worst_in_holdout": bool(hold[i_w, j_w]),
        },
    }
    (O / "uncertainty_index.json").write_text(json.dumps(rec, indent=1))

    print("  spatial cv %.3f  (flat)   daily cv %.3f  (%.1fx range)"
          % (cell_cv, day_cv, day.max() / day.min()))
    print("  day bands  typical <= %.3f, elevated <= %.3f degC" % (c1, c2))
    print("  season     high %s %.3f, low %s %.3f degC"
          % (max(by_month, key=by_month.get), max(by_month.values()),
             min(by_month, key=by_month.get), min(by_month.values())))
    print("  scenario   worst %.1f F, p99 %.1f F, typical day %.1f F, "
          "milder %.1f F" % (h_f.max(), np.percentile(h_f, 99),
                             np.median(h_f), mild))
    print("  domain worst cell %.1f F at %.2f N %.2f E (in holdout: %s)"
          % (hi_cell[i_w, j_w] * F_PER_C, st.LAT[i_w, j_w], st.LON[i_w, j_w],
             hold[i_w, j_w]))


if __name__ == "__main__":
    main()
