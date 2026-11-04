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
def paired_station_step(tag_a, tag_b):
    """Paired change in station RMSE on refining tag_a -> tag_b, with a CI.

    The budget in `budget()` cannot price the last halving, because rep is
    undefined at the reference grid. The thermometers can: they are the same
    44 sites at every grid, so the comparison is paired and needs no budget.
    Read from resolution_skill.json for the same reason model error is -
    so the annotation cannot drift from the table the document quotes.

    THE BOOTSTRAP IS REPRODUCED, NOT APPROXIMATED. resolution_skill.py
    resamples stations - 5000 draws, percentile interval - from a single
    default_rng(11) consumed across consecutive pairs IN ORDER. A normal
    1.96*se interval here gave [-0.0102, +0.0121] against its [-0.0105,
    +0.0113]: the same conclusion, but two different numbers for one
    statistic in one document. So this walks the same pairs in the same order
    off the same seed and returns the requested one, which matches to every
    printed digit.

    POSITIVE means refining made it worse. Returns None if either row is
    absent, so the figure degrades to silence rather than to a wrong number.
    """
    if not SKILL.exists():
        return None
    rows = json.loads(SKILL.read_text())
    tags = [e["tag"] for e in rows]
    if tag_a not in tags or tag_b not in tags:
        return None
    rng = np.random.default_rng(11)
    out = None
    for a, b in zip(rows, rows[1:]):
        keys = sorted(set(a.get("per_station", {}))
                      & set(b.get("per_station", {})))
        if len(keys) < 3:
            continue
        d = np.array([b["per_station"][k] - a["per_station"][k] for k in keys])
        bs = np.array([rng.choice(d, d.size).mean() for _ in range(5000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        if a["tag"] == tag_a and b["tag"] == tag_b:
            out = dict(mean=float(d.mean()), lo=float(lo), hi=float(hi),
                       n=len(keys))
    return out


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
        # NOT MEASURABLE AT THE REFERENCE GRID. rep is the spread of native
        # AORC values inside each target cell, and at f = 1 the target cell IS
        # the native cell: block() and up() are both the identity there, so
        # the difference is exactly zero and rep comes out 0.0000. That is a
        # property of the ruler, not of the atmosphere - sub-kilometre
        # variance is real, AORC simply cannot see it. Reporting the zero let
        # P1 draw "representativeness (falls with resolution)" down to the
        # axis and panel (c) score 5 km -> 1 km as a +0.0044 degC IMPROVEMENT,
        # when the 44-station paired measurement puts that step at +0.0010
        # [-0.0105, +0.0113] - i.e. nothing. Same failure as the flat model
        # error this module already corrects: a plausible number that reverses
        # the figure's conclusion. NaN here, and the row is carried as a lower
        # bound. The genuinely sub-cell part is SUB_KM, added separately.
        rep = (np.nan if f == 1 else
               float(np.sqrt(np.nanmean((a[:, :n1, :n2]
                                         - cell[:, :n1, :n2]) ** 2))))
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
    # Only grids with a TRAINED model get a point. 2.5 km still has no
    # measured model error, and projecting one requires assuming the rise
    # stops - which the 5 km measurement is the direct evidence against.
    # 1 km DOES have one now (0.7609, three seeds), so it gets a point; the
    # earlier version of this comment said it did not and is why the row was
    # absent from the panel for longer than the measurement was.
    #
    # The 1 km row is a LOWER BOUND, not an estimate, because rep is NaN at
    # the reference grid (see budget). Treating the missing term as zero is
    # the most favourable assumption available to the finest grid, so a bound
    # that STILL loses to 10 km is a stronger statement than an estimate
    # would be - but it is drawn hollow and labelled, never as a measurement.
    meas = measured_model_error()
    rows = [dict(r, model=meas[r["name"]],
                 bound=not np.isfinite(r["rep"]),
                 rep_eff=(0.0 if not np.isfinite(r["rep"]) else r["rep"]))
            for r in rows if r["name"] in meas]
    for r in rows:
        r["cell"] = float(np.hypot(r["model"], r["rep_eff"]))
        r["point"] = float(np.sqrt(r["model"] ** 2 + r["rep_eff"] ** 2
                                   + SUB_KM ** 2))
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
    # The rep line stops where the ruler does. Without this note a reader
    # sees the blue line simply end and assumes the run was incomplete.
    for i, r in enumerate(rows):
        if r["bound"]:
            a.text(x[i], 0.045, "rep. not\nmeasurable\n(reference grid)",
                   ha="center", va="bottom", fontsize=4.6, color=ps.BLUE)
    a.text(0.0, -0.34, "  |  ".join(f"{n} {ANCHOR[n]}" for n in labs
                                    if ANCHOR.get(n)),
           transform=a.transAxes, fontsize=5.0, color=ps.GREY, clip_on=False)
    ps.panel(a, "a")

    a = ax[1]
    pts = [r["point"] for r in rows]
    solid = [i for i, r in enumerate(rows) if not r["bound"]]
    bnd = [i for i, r in enumerate(rows) if r["bound"]]
    a.plot([x[i] for i in solid], [pts[i] for i in solid], "-o", ms=4,
           color=ps.BLACK)
    # Hollow, with an upward arrow: the true value is at or above this.
    for i in bnd:
        a.plot([x[i]], [pts[i]], "o", ms=4, mfc="none", mec=ps.BLACK,
               mew=0.9)
        a.annotate("", (x[i], pts[i] + 0.085), (x[i], pts[i] + 0.012),
                   arrowprops=dict(arrowstyle="-|>", lw=0.7, color=ps.BLACK,
                                   shrinkA=0, shrinkB=0))
        a.text(x[i], pts[i] + 0.10, "lower\nbound", ha="center", va="bottom",
               fontsize=4.8)
    a.axhspan(0, SUB_KM, color=ps.GREY, alpha=.18, lw=0)
    a.text(len(rows) - 1, SUB_KM * 0.5, "sub-km + siting:\nno grid resolves it ",
           ha="right", va="center", fontsize=5.6, color=ps.GREY)
    # The marker follows the measured minimum. It used to be hardcoded to
    # index 1, which was right only because the old curve fell monotonically.
    # Over MEASURED points only. A lower bound cannot win a minimum: its true
    # value is somewhere above the marker.
    i10 = solid[int(np.argmin([pts[i] for i in solid]))]
    a.scatter([x[i10]], [pts[i10]], s=55, facecolor="none", edgecolor=ps.ORANGE,
              lw=1.2, zorder=5)
    a.annotate("recommended", (x[i10], pts[i10]), textcoords="offset points",
               xytext=(6, 12), fontsize=6, color=ps.ORANGE)
    a.set_xticks(x); a.set_xticklabels(labs, fontsize=5.6)
    a.set_ylabel("total uncertainty at a point (°C)")
    a.set_ylim(0, 1.05)
    ps.panel(a, "b")

    a = ax[2]
    # Only steps the budget can actually price. A step into a lower-bound row
    # would be read as a measured gain: with rep forced to 0 at 1 km the
    # 5 km -> 1 km bar came out +0.0044 degC, a free improvement manufactured
    # entirely by the ruler running out. The thermometers price that step
    # instead, and the annotation below carries their number.
    pairs = [(i, i + 1) for i in range(len(rows) - 1)
             if not rows[i]["bound"] and not rows[i + 1]["bound"]]
    step = [pts[i] - pts[j] for i, j in pairs]
    names = [f"{labs[i].split(chr(10))[0]}\n→ {labs[j].split(chr(10))[0]}"
             for i, j in pairs]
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
    # The step the budget cannot price, priced the other way. Stated as a
    # station result and labelled as one, so it is not mistaken for a bar.
    omitted = [i for i, r in enumerate(rows) if r["bound"]]
    if omitted:
        j = omitted[0]
        st = paired_station_step(rows[j - 1]["name"], rows[j]["name"]) if j else None
        if st:
            sign = "worse" if st["mean"] > 0 else "better"
            a.text(.98, .04,
                   f"{rows[j-1]['name']} → {rows[j]['name']} not priced here\n"
                   f"44 stations: {st['mean']:+.4f} °C {sign}\n"
                   f"95% CI [{st['lo']:+.4f}, {st['hi']:+.4f}]",
                   transform=a.transAxes, ha="right", va="bottom",
                   fontsize=4.6, color=ps.GREY)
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
        bound = not np.isfinite(r["rep"])
        rep_eff = 0.0 if bound else r["rep"]
        cell = float(np.hypot(m, rep_eff))
        pt = float(np.sqrt(m ** 2 + rep_eff ** 2 + SUB_KM ** 2))
        # n/a, never 0.0000: rep is undefined at the reference grid, and the
        # totals that follow are then lower bounds. Printing the zero is what
        # made 1 km look like a free improvement over 5 km.
        rep_s = "n/a" if bound else f"{r['rep']:.4f}"
        tail = "   lower bound (rep. n/a at reference grid)" if bound else ""
        print(f"{r['name'].replace(chr(10),' '):<16}{rep_s:>9}"
              f"{m:>9.4f}{cell:>9.4f}{pt:>9.4f}{tail}")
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
