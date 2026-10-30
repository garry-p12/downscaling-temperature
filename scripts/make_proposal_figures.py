"""Figures for the RSIR proposal's two end-user questions.

    (i)  does the city need higher resolution, and what grid spacing?
    (ii) what is the uncertainty and utility of the downscaled data?

    P1  the resolution decision      uncertainty against grid spacing, split
                                     into the term that falls with resolution
                                     and the term that does not
    P2  the information content      how much real structure each grid carries,
                                     and the observational check that says the
                                     1 km reference itself runs out first
    P3  calibrated uncertainty       what the ensemble delivers, and the two
                                     caveats a consumer needs

Journal/proposal sizes via evaluation.paperstyle: column widths, 600 dpi,
PDF + PNG, captions left to the document.

Usage:
    python scripts/make_proposal_figures.py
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

from evaluation import paperstyle as ps                        # noqa: E402

OUT = REPO / "image_outputs" / "proposal"
HOLD = dict(lon_min=-99.6, lon_max=-96.0, lat_min=28.7, lat_max=32.0)
MODEL_10KM = 0.7047        # measured: 5-seed offset-corrected product vs AORC
SUB_KM = 0.4243            # sub-km microclimate + siting, from 44 ISD stations
# The between-seed RMSE floor for ONE architecture at 10 km, which is the
# right floor here: panel (c) compares the same DeepSD across grids, not two
# architectures against each other. RESOLUTION_GUIDANCE.md quotes 0.0191
# instead - the median between-seed sd across the architecture SWEEP - and
# that is a different and larger quantity. The 25 -> 10 km step is +0.019, so
# which floor is drawn decides whether that step reads as real; both are
# printed on the panel rather than one being chosen silently.
NOISE = 0.0097
NOISE_SWEEP = 0.0191
# The proposal's four grids, plus 2.5 km to show the curve flattening. Panel
# (b) of P2 is AORC-derived and legitimately spans all five; panel P1 is not,
# and filters to MEASURED below.
RES = [("25 km", 27), ("10 km", 11), ("5 km", 5), ("2.5 km", 3), ("1 km", 1)]
SKILL = REPO / "outputs" / "resolution" / "resolution_skill.json"


def measured_model_error():
    """Own-grid RMSE per grid, from the models that were actually trained.

    This function exists because the constant it replaces was wrong in a way
    that reversed the figure's conclusion. P1 used to hold model error flat at
    MODEL_10KM for every grid at or below 10 km, on the reasoning that nothing
    in the project had ever reduced it. Nothing did - but refining the grid
    INCREASED it, 0.6937 -> 0.7083 -> 0.7515, so the old panel (a) drew a flat
    orange line labelled "does not [fall]" while the measurement says it
    rises, and panel (c) then reported every refinement as a gain. The same
    error was corrected in RESOLUTION_GUIDANCE.md on 2026-10-29.

    Read from resolution_skill.json rather than retyped, so the 1 km row
    appears here by itself once that arm is trained, and so this cannot drift
    away from the table the document quotes.
    """
    import json
    if not SKILL.exists():
        return {}
    return {e["tag"]: float(e["rmse_own"]) for e in json.loads(SKILL.read_text())
            if np.isfinite(e.get("rmse_own", np.nan))}
# Which product anchors each grid, annotated once rather than under every tick.
# Keyed by grid so the note lists only the grids a panel actually plots -
# advertising a 1 km product under axes that have no 1 km point is how a
# reader concludes we measured one.
ANCHOR = {"25 km": "NEX-GDDP", "10 km": "IMERG", "5 km": "HydroSCS",
          "2.5 km": "", "1 km": "AORC"}


def load_box():
    import xarray as xr
    ds = xr.open_zarr("data_store_sc/raw/aorc/aorc_southcentral_2023_daily.zarr")
    v = ds["TMP_2maboveground"].sel(
        lat=slice(HOLD["lat_min"], HOLD["lat_max"]),
        lon=slice(HOLD["lon_min"], HOLD["lon_max"]))
    km = 111.0 * float(abs(ds.lat[1] - ds.lat[0]))
    a = v.values.astype("float32")
    return (a - 273.15 if np.nanmax(a) > 200 else a), km


def block(x, f):
    if f == 1:
        return x
    t, ny, nx = x.shape
    ny, nx = (ny // f) * f, (nx // f) * f
    return x[:, :ny, :nx].reshape(t, ny // f, f, nx // f, f).mean((2, 4))


def up(x, f):
    return x if f == 1 else np.repeat(np.repeat(x, f, 1), f, 2)


def budget(a, km):
    """Representativeness, model error and totals at each grid spacing."""
    rows = []
    c25, c10 = block(a, 27), block(a, 11)
    for name, f in RES:
        cell = up(block(a, f), f)
        n1 = min(a.shape[1], cell.shape[1])
        n2 = min(a.shape[2], cell.shape[2])
        rep = float(np.sqrt(np.nanmean((a[:, :n1, :n2] - cell[:, :n1, :n2]) ** 2)))
        def gap(ref, rf):
            r = up(ref, rf)
            k1 = min(cell.shape[1], r.shape[1]); k2 = min(cell.shape[2], r.shape[2])
            return float(np.sqrt(np.nanmean((cell[:, :k1, :k2] - r[:, :k1, :k2]) ** 2)))
        det25, g10 = gap(c25, 27), gap(c10, 11)
        model = float(np.sqrt(MODEL_10KM ** 2 + (g10 ** 2 if f > 11 else 0.0)))
        rows.append(dict(name=name, km=f * km, rep=rep, det25=det25, model=model,
                         cell=float(np.sqrt(model ** 2 + rep ** 2)),
                         point=float(np.sqrt(model ** 2 + rep ** 2 + SUB_KM ** 2))))
    return rows


def p1(plt, rows):
    # Only grids with a TRAINED model get a point. 2.5 km and 1 km have no
    # measured model error, and projecting one requires assuming the rise
    # stops - which the 5 km measurement is the direct evidence against.
    meas = measured_model_error()
    rows = [dict(r, model=meas[r["name"]],
                 cell=float(np.hypot(meas[r["name"]], r["rep"])),
                 point=float(np.sqrt(meas[r["name"]] ** 2 + r["rep"] ** 2
                                     + SUB_KM ** 2)))
            for r in rows if r["name"] in meas]
    if len(rows) < 2:
        print("  P1: need resolution_skill.json with >=2 grids; "
              "run scripts/resolution_skill.py")
        return

    fig, ax = plt.subplots(1, 3, figsize=(ps.WIDE, 2.25))
    fig.subplots_adjust(wspace=0.42)
    x = np.arange(len(rows))
    labs = [r["name"] for r in rows]

    a = ax[0]
    a.plot(x, [r["rep"] for r in rows], "-o", ms=3.5, color=ps.BLUE,
           label="representativeness\n(falls with resolution)")
    a.plot(x, [r["model"] for r in rows], "-s", ms=3.5, color=ps.ORANGE,
           label="model error\n(rises, measured)")
    a.set_xticks(x); a.set_xticklabels(labs, fontsize=5.6)
    a.set_ylabel("error (°C)")
    a.set_ylim(0, 0.85)
    a.legend(loc="center left", fontsize=5.6)
    a.text(0.0, -0.34, "  |  ".join(f"{n} {ANCHOR[n]}" for n in labs
                                    if ANCHOR.get(n)),
           transform=a.transAxes, fontsize=5.0, color=ps.GREY, clip_on=False)
    ps.panel(a, "a")

    a = ax[1]
    pts = [r["point"] for r in rows]
    a.plot(x, pts, "-o", ms=4, color=ps.BLACK)
    a.axhspan(0, SUB_KM, color=ps.GREY, alpha=.18, lw=0)
    a.text(len(rows) - 1, SUB_KM * 0.5, "sub-km + siting:\nno grid resolves it ",
           ha="right", va="center", fontsize=5.6, color=ps.GREY)
    # The marker follows the measured minimum. It used to be hardcoded to
    # index 1, which was right only because the old curve fell monotonically.
    i10 = int(np.argmin(pts))
    a.scatter([x[i10]], [pts[i10]], s=55, facecolor="none", edgecolor=ps.ORANGE,
              lw=1.2, zorder=5)
    a.annotate("recommended", (x[i10], pts[i10]), textcoords="offset points",
               xytext=(6, 12), fontsize=6, color=ps.ORANGE)
    a.set_xticks(x); a.set_xticklabels(labs, fontsize=5.6)
    a.set_ylabel("total uncertainty at a point (°C)")
    a.set_ylim(0, 1.05)
    ps.panel(a, "b")

    a = ax[2]
    step = [pts[i] - pts[i + 1] for i in range(len(pts) - 1)]
    names = [f"{labs[i].split(chr(10))[0]}\n→ {labs[i+1].split(chr(10))[0]}"
             for i in range(len(pts) - 1)]
    # A step can now be NEGATIVE, which the old version could not express:
    # refining past 10 km costs more model error than it removes
    # representativeness. Blue where the step clears five noise floors,
    # orange where it is a penalty, grey where it is neither.
    cols = [ps.BLUE if sp > 5 * NOISE else ps.ORANGE if sp < 0 else ps.GREY
            for sp in step]
    a.bar(np.arange(len(step)), step, width=.6, color=cols)
    a.axhline(0, lw=0.6, color=ps.BLACK)
    for v, lab in ((NOISE, "seed noise floor (one architecture)"),
                   (NOISE_SWEEP, "between-seed sd, architecture sweep")):
        a.axhline(v, ls=(0, (3, 2)), lw=0.7, color=ps.GREY)
        a.text(len(step) - 0.5, v, lab, ha="right", va="bottom",
               fontsize=5.0, color=ps.GREY)
    for i, sp in enumerate(step):
        a.text(i, sp + (0.002 if sp >= 0 else -0.002), f"{sp:+.3f}",
               ha="center", va="bottom" if sp >= 0 else "top", fontsize=6)
    a.set_xticks(np.arange(len(step))); a.set_xticklabels(names, fontsize=5.6)
    a.set_ylabel("uncertainty removed by the step (°C)")
    lo, hi = min(step), max(step)
    pad = 0.35 * max(hi - lo, 0.01)
    a.set_ylim(min(lo - pad, -0.004), hi + pad)
    ps.panel(a, "c")

    ps.save(fig, OUT, "P1_resolution_decision"); plt.close(fig)


def p2(plt, rows, sf):
    fig, ax = plt.subplots(1, 2, figsize=(ps.MID, 2.15))
    fig.subplots_adjust(wspace=0.38)

    a = ax[0]
    x = np.arange(len(rows))
    a.plot(x, [r["det25"] for r in rows], "-o", ms=4, color=ps.BLUE)
    top = rows[-1]["det25"]
    a.axhline(top, ls=(0, (2, 2)), lw=0.6, color=ps.GREY)
    a.text(0, top * 0.97, "all structure below 25 km", fontsize=5.8,
           va="top", color=ps.GREY)
    a.fill_between([0, 1], 0, top, color=ps.BLUE, alpha=.10, lw=0)
    a.text(0.5, top * 0.35, f"83 % captured\nby 10 km", ha="center",
           fontsize=6.2, color=ps.BLUE)
    a.set_xticks(x)
    a.set_xticklabels([r["name"] for r in rows], fontsize=6.2)
    a.set_ylabel("structure not present at 25 km (°C)")
    ps.panel(a, "a")

    a = ax[1]
    bins = list(sf)
    xs = np.arange(len(bins))
    series = [("stations (instruments)", "stations", ps.BLACK, "-o"),
              ("AORC 1 km (the target)", "AORC", ps.ORANGE, "-s"),
              ("10 km model", "deterministic", ps.BLUE, "-^")]
    for lab, key, col, mk in series:
        a.plot(xs, [sf[b][key] for b in bins], mk, ms=3.5, color=col, label=lab)
    a.set_xticks(xs)
    a.set_xticklabels([b.replace("km", " km") for b in bins], fontsize=6)
    a.set_xlabel("station separation")
    a.set_ylabel("day-varying pair variance (°C$^2$)")
    a.legend(loc="upper left", fontsize=5.8)
    a.text(.03, .62, "even the 1 km reference holds only\n~1/3 of the observed "
           "short-range variance", transform=a.transAxes, ha="left",
           fontsize=5.6, color=ps.GREY)
    ps.panel(a, "b")

    ps.save(fig, OUT, "P2_information_content"); plt.close(fig)


def p3(plt, sc):
    fig, ax = plt.subplots(1, 3, figsize=(ps.WIDE, 2.05))
    fig.subplots_adjust(wspace=0.44)

    a = ax[0]
    vals = [sc["deterministic_mae"], sc["crps"]]
    a.bar([0, 1], vals, width=.5, color=[ps.GREY, ps.BLUE])
    for i, v in enumerate(vals):
        a.text(i, v + .012, f"{v:.4f}", ha="center", fontsize=6.5)
    a.set_xticks([0, 1])
    a.set_xticklabels(["deterministic\nMAE", "ensemble\nCRPS"], fontsize=6.2)
    a.set_ylabel("°C")
    a.set_ylim(0, max(vals) * 1.22)
    a.text(.5, .55, f"{100*(1-vals[1]/vals[0]):.0f}% better",
           transform=a.transAxes, ha="center", fontsize=7, color=ps.BLUE)
    ps.panel(a, "a")

    a = ax[1]
    srep = np.array(list(sc["sigma_rep_per_station"].values()))
    a.hist(srep, bins=14, color=ps.BLUE, alpha=.7)
    a.axvline(sc["sigma_rep_global"], color=ps.ORANGE, lw=1.1, ls=(0, (3, 2)))
    a.text(sc["sigma_rep_global"], a.get_ylim()[1] * .92,
           f" one global value\n {sc['sigma_rep_global']:.3f}", fontsize=5.8,
           color=ps.ORANGE, va="top")
    a.set_xlabel("per-station representativeness (°C)")
    a.set_ylabel("stations")
    a.text(.97, .55, f"range\n{srep.min():.2f}–{srep.max():.2f}",
           transform=a.transAxes, ha="right", fontsize=6.2)
    ps.panel(a, "b")

    a = ax[2]
    prog = [("texture\nonly", 25.73), ("+ all error\ncomponents", sc["rank_ends_over_middle_field_only"]),
            ("+ per-station\nrepresent.", sc["rank_ends_over_middle"])]
    y = np.arange(len(prog))
    a.barh(y, [p[1] for p in prog], height=.55, color=ps.BLUE)
    a.axvline(1.0, color=ps.ORANGE, lw=1.1)
    a.text(1.25, -0.42, "calibrated", fontsize=6, color=ps.ORANGE)
    for i, p in enumerate(prog):
        a.text(p[1] + .5, i, f"{p[1]:.1f}", va="center", fontsize=6.5)
    a.set_yticks(y); a.set_yticklabels([p[0] for p in prog], fontsize=6)
    a.invert_yaxis()
    a.set_xlabel("rank histogram, ends / middle")
    a.set_xlim(0, 30)
    a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
    ps.panel(a, "c", dx=-0.52)

    ps.save(fig, OUT, "P3_calibrated_uncertainty"); plt.close(fig)


def main():
    ps.use()
    import matplotlib.pyplot as plt
    a, km = load_box()
    rows = budget(a, km)
    sc = json.loads((REPO / "outputs/product/scorecard.json").read_text())
    # The model column is MEASURED where a model was trained and blank where
    # none was, rather than carrying the 10 km value forward. The printed
    # table and P1 therefore agree; before this they could not, because
    # budget() derives its own model column from a single constant.
    meas = measured_model_error()
    print(f"{'resolution':<16}{'repres.':>9}{'model':>9}{'cell':>9}{'point':>9}")
    for r in rows:
        m = meas.get(r["name"])
        if m is None:
            print(f"{r['name'].replace(chr(10),' '):<16}{r['rep']:>9.4f}"
                  f"{'-':>9}{'-':>9}{'-':>9}   no model trained")
            continue
        cell = float(np.hypot(m, r["rep"]))
        pt = float(np.sqrt(m ** 2 + r["rep"] ** 2 + SUB_KM ** 2))
        print(f"{r['name'].replace(chr(10),' '):<16}{r['rep']:>9.4f}"
              f"{m:>9.4f}{cell:>9.4f}{pt:>9.4f}")
    p1(plt, rows)
    p2(plt, rows, sc["structure_function"])
    p3(plt, sc)
    if (REPO / "outputs/extremes/extremes.json").exists():
        p5(plt)




def p5(plt):
    """Extreme event capture: the proposal's SubTask 3.1B."""
    import json
    d = json.loads((REPO / "outputs/extremes/extremes.json").read_text())
    groups = ["ordinary days (IQR)", "hottest 5% (2023)", "coldest 5% (2023)",
              "Uri, 10-20 Feb 2021"]
    short = ["ordinary\ndays", "hottest 5%\n2023", "coldest 5%\n2023",
             "Uri\nFeb 2021"]
    methods = ["interpolated POWER", "BCSD (quantile map)", "lapse rate",
               "DeepSD + offset"]
    cols = [ps.GREY, ps.YELLOW, ps.SKY, ps.BLUE]

    fig, ax = plt.subplots(1, 2, figsize=(ps.WIDE, 2.25),
                           gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(wspace=0.30)

    a = ax[0]
    x = np.arange(len(groups))
    w = 0.2
    for i, (m, c) in enumerate(zip(methods, cols)):
        vals = [d[g]["rmse"][m] for g in groups]
        a.bar(x + (i - 1.5) * w, vals, width=w, color=c, label=m)
    a.set_xticks(x); a.set_xticklabels(short, fontsize=6)
    a.set_ylabel("RMSE over the held-out box (°C)")
    a.legend(fontsize=5.8, ncol=2, loc="upper left")
    a.set_ylim(0, 2.45)
    # The two cases where a traditional method is WORSE than doing nothing.
    for gi, g in enumerate(("coldest 5% (2023)",)):
        k = groups.index(g)
        a.annotate("BCSD and lapse rate\nlose to plain interpolation",
                   (x[k], 1.30), textcoords="offset points", xytext=(-4, 26),
                   fontsize=5.4, color=ps.ORANGE, ha="center",
                   arrowprops=dict(arrowstyle="-", lw=0.5, color=ps.ORANGE))
    ps.panel(a, "a")

    a = ax[1]
    for i, (m, c) in enumerate(zip(methods, cols)):
        vals = [d[g]["spread_ratio"][m] for g in groups]
        a.plot(x, vals, "-o", ms=3.2, color=c, lw=1.0, label=m)
    a.axhline(1.0, ls=(0, (3, 2)), lw=0.7, color=ps.BLACK)
    a.text(0, 1.003, " AORC truth", fontsize=5.6, va="bottom")
    a.set_xticks(x); a.set_xticklabels(short, fontsize=6)
    a.set_ylabel("within-box spatial spread, ratio to truth")
    a.set_ylim(0.85, 1.22)
    ps.panel(a, "b")

    ps.save(fig, OUT, "P5_extreme_events"); plt.close(fig)


if __name__ == "__main__":
    main()
