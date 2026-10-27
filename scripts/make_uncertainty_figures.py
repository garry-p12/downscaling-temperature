"""U1-U4: the uncertainty analysis, as figures.

Uncertainty in this project has four distinct sources and they are routinely
conflated. These figures keep them apart:

  U1  REPRESENTATIVENESS - a prediction is a cell mean, an observation is a
      point. This term is irreducible by any model and, as it turns out,
      nearly irreducible by resolution.
  U2  CALIBRATION - does the ensemble's spread match its error? Measured on
      the rank histogram and CRPS, and shown to depend on whether the
      point-vs-cell term is included at all.
  U3  ATTRIBUTION - of a station's total error, how much belongs to the
      target product, how much to the model, and how much is the floor.
  U4  INFERENTIAL - how confident is each conclusion in this project? Every
      paired bootstrap interval collected in one place.

All numbers are read from the scorecards under outputs/; intervals are
recomputed here from stored per-station errors, because a confidence interval
should not be copied between files.

Usage:
    python scripts/make_uncertainty_figures.py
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


def paired(a, b, rng, n=5000):
    """Mean of b - a over shared stations, with a bootstrap over STATIONS."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    d = np.array([b[k] - a[k] for k in keys])
    bs = np.array([rng.choice(d, d.size).mean() for _ in range(n)])
    return float(d.mean()), float(np.percentile(bs, 2.5)), \
        float(np.percentile(bs, 97.5)), len(keys)


# --------------------------------------------------------------------------- #
# U1  representativeness error
# --------------------------------------------------------------------------- #
def u1(prod, res):
    srep = prod["sigma_rep_per_station"]
    vals = np.array(sorted(srep.values()))
    glob = prod["sigma_rep_global"]

    fig, ax = plt.subplots(1, 2, figsize=(ps.MID, 2.4), constrained_layout=True)

    a = ax[0]
    a.hist(vals, bins=14, color=ps.BLUE, alpha=.75, lw=0)
    a.axvline(glob, color=ps.ORANGE, lw=1.4)
    a.annotate("global estimate\n%.3f" % glob, xy=(glob, a.get_ylim()[1] * .92),
               xytext=(5, 0), textcoords="offset points", fontsize=6,
               color=ps.ORANGE, va="top")
    a.set_xlabel("$\\sigma_{\\mathrm{rep}}$ per station (°C)")
    a.set_ylabel("stations")
    a.set_title("point-vs-cell error varies 3.6$\\times$ across sites",
                fontsize=7, pad=3)
    a.annotate("%.3f to %.3f °C" % (vals.min(), vals.max()),
               xy=(0.97, 0.80), xycoords="axes fraction", fontsize=6.2,
               ha="right", color=ps.BLACK)
    ps.panel(a, "a", dx=-0.20)

    b = ax[1]
    rows = sorted(res, key=lambda r: -r["dx_km"])
    dx = np.array([r["dx_km"] for r in rows])
    sr = np.array([r["sigma_rep"] for r in rows])
    b.plot(dx, sr, "o-", color=ps.GREEN, ms=4.5, lw=1.3, label="measured")
    b.plot(dx, sr[0] * (dx / dx[0]), ":", color=ps.GREY, lw=1.3,
           label="if set by cell size")
    from matplotlib.ticker import NullFormatter, NullLocator
    b.set_xscale("log")
    b.set_xticks(list(dx))
    b.set_xticklabels(["%.0f" % d for d in dx], fontsize=7)
    b.xaxis.set_minor_locator(NullLocator())
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_xlim(dx.max() * 1.4, dx.min() * 0.72)
    b.set_ylim(0, sr[0] * 1.18)
    b.set_xlabel("target grid spacing (km)")
    b.set_ylabel("$\\sigma_{\\mathrm{rep}}$ (°C)")
    b.legend(fontsize=6.2, frameon=False, loc="lower left", handlelength=1.6)
    pct = 100 * (1 - sr[-1] / sr[0])
    b.annotate("measured fall: %.1f%%\nover a %.0f$\\times$ cell-area reduction"
               % (pct, (dx[0] / dx[-1]) ** 2),
               xy=(0.30, 0.56), xycoords="axes fraction", fontsize=6.2,
               color=ps.GREEN)
    b.set_title("and barely responds to resolution", fontsize=7, pad=3)
    ps.panel(b, "b", dx=-0.22)

    ps.save(fig, OUT, "U1_representativeness")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# U2  calibration
# --------------------------------------------------------------------------- #
def u2(prod, dif, dif5):
    fig, ax = plt.subplots(1, 3, figsize=(ps.WIDE, 2.3),
                           constrained_layout=True)

    a = ax[0]
    h = np.asarray(dif["rank_hist"], float)
    x = np.arange(len(h))
    a.bar(x, h, width=.92, color=ps.GREEN, alpha=.78, lw=0)
    a.axhline(1.0 / len(h), color=ps.BLACK, lw=.9)
    a.set_xticks([0, len(h) // 2, len(h) - 1])
    a.set_xlabel("rank among %d members" % dif["members"])
    a.set_ylabel("frequency")
    a.set_ylim(0, h.max() * 1.35)
    a.annotate("flat = calibrated", xy=(0.50, 0.90), xycoords="axes fraction",
               fontsize=6.2, ha="center")
    a.set_title("diffusion, ends/middle %.2f"
                % dif["rank_ends_over_middle"], fontsize=7, pad=3)
    ps.panel(a, "a", dx=-0.26)

    # The point-vs-cell term is not optional: without it the SAME ensemble
    # looks badly under-dispersed.
    b = ax[1]
    labs = ["field only\n(no $\\sigma_{rep}$)", "with $\\sigma_{rep}$"]
    vals = [prod["rank_ends_over_middle_field_only"],
            prod["rank_ends_over_middle"]]
    bars = b.bar([0, 1], vals, width=.56, color=[ps.ORANGE, ps.BLUE],
                 alpha=.85, lw=0)
    b.axhline(1.0, color=ps.BLACK, lw=.9)
    for xi, v in zip([0, 1], vals):
        b.annotate("%.2f" % v, xy=(xi, v), xytext=(0, 3),
                   textcoords="offset points", ha="center", fontsize=6.6)
    b.set_xticks([0, 1]); b.set_xticklabels(labs, fontsize=6.4)
    b.set_ylabel("rank ends / middle")
    b.set_ylim(0, max(vals) * 1.22)
    b.annotate("1.0 = calibrated", xy=(0.97, 0.07), xycoords="axes fraction",
               fontsize=6, ha="right", color=ps.BLACK)
    b.set_title("the same ensemble, scored two ways", fontsize=7, pad=3)
    ps.panel(b, "b", dx=-0.26)

    c = ax[2]
    names, vals, cols = [], [], []
    names.append("deterministic\nMAE"); vals.append(prod["deterministic_mae"])
    cols.append(ps.GREY)
    names.append("noise\ninjection"); vals.append(prod["crps"]); cols.append(ps.PURPLE)
    names.append("diffusion\n1 seed"); vals.append(dif["crps"]); cols.append(ps.GREEN)
    if dif5:
        names.append("diffusion\n5 seed"); vals.append(dif5["crps"])
        cols.append(ps.SKY)
    xs = np.arange(len(vals))
    c.bar(xs, vals, width=.60, color=cols, alpha=.85, lw=0)
    for xi, v in zip(xs, vals):
        c.annotate("%.4f" % v, xy=(xi, v), xytext=(0, 3),
                   textcoords="offset points", ha="center", fontsize=6.2)
    c.set_xticks(xs); c.set_xticklabels(names, fontsize=6.2)
    c.set_ylabel("CRPS at stations (°C)")
    c.set_ylim(0, max(vals) * 1.20)
    c.set_title("probabilistic skill", fontsize=7, pad=3)
    ps.panel(c, "c", dx=-0.26)

    ps.save(fig, OUT, "U2_calibration")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# U3  attribution of station error
# --------------------------------------------------------------------------- #
def u3(res, truth):
    by_t = {"%.0f" % r["dx_km"]: r for r in truth}
    rows = sorted(res, key=lambda r: -r["dx_km"])
    tags, tot, tru, exc, srep = [], [], [], [], []
    for r in rows:
        k = "%.0f" % r["dx_km"]
        if k not in by_t:
            continue
        tags.append("%s km" % k)
        tot.append(r["rmse_station"])
        tru.append(by_t[k]["truth_rmse"])
        exc.append(float(np.sqrt(max(r["rmse_station"] ** 2
                                     - by_t[k]["truth_rmse"] ** 2, 0.0))))
        srep.append(r["sigma_rep"])

    fig, ax = plt.subplots(figsize=(ps.MID, 2.75), constrained_layout=True)
    x = np.arange(len(tags))
    # Variances add, so the bar is built in variance and labelled in degC.
    v_tru = np.array(tru) ** 2
    v_exc = np.array(exc) ** 2
    ax.bar(x, v_tru, width=.52, color=ps.BLUE, alpha=.85, lw=0,
           label="target's own distance from the thermometer")
    ax.bar(x, v_exc, bottom=v_tru, width=.52, color=ps.ORANGE, alpha=.85,
           lw=0, label="model's excess over its target")
    for xi, s in zip(x, srep):
        ax.plot([xi - .30, xi + .30], [s ** 2, s ** 2], "-", color=ps.BLACK,
                lw=1.3, zorder=5)
    ax.plot([], [], "-", color=ps.BLACK, lw=1.3,
            label="$\\sigma_{\\mathrm{rep}}$, the irreducible floor")
    for xi, t in zip(x, tot):
        ax.annotate("%.4f" % t, xy=(xi, t ** 2), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=6.2)
    ax.set_xticks(x); ax.set_xticklabels(tags, fontsize=7)
    ax.set_ylabel("station error variance (°C$^2$)")
    ax.set_ylim(0, max(np.array(tot) ** 2) * 1.14)
    # Legend ABOVE the axes, not inside: at this width any in-axes placement
    # collides with a bar or with the value labels over them.
    ax.legend(fontsize=6.0, frameon=False, loc="lower left",
              bbox_to_anchor=(0.0, 1.02), ncol=1, handlelength=1.3,
              labelspacing=.30, borderaxespad=0.0)
    ax.annotate("refining moves the target closer and the model further",
                xy=(1.0, 1.02), xycoords="axes fraction", ha="right",
                va="bottom", fontsize=6.8)
    ps.save(fig, OUT, "U3_error_attribution")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# U4  every interval in one place
# --------------------------------------------------------------------------- #
def u4(res, truth, loro, lowp, p96):
    rng = np.random.default_rng(41)
    items = []   # (group, label, mean, lo, hi)

    def ps_of(rows, key):
        return {("%.0f" % r["dx_km"]): r[key] for r in rows}

    if res:
        d = ps_of(res, "per_station")
        for a, b in (("25", "10"), ("10", "5")):
            r = paired(d[a], d[b], rng)
            if r:
                items.append(("model, refining", "%s to %s km" % (a, b),
                              r[0], r[1], r[2]))
    if truth:
        d = ps_of(truth, "per_station")
        for a, b in (("25", "10"), ("10", "5")):
            r = paired(d[a], d[b], rng)
            if r:
                items.append(("target product, refining",
                              "%s to %s km" % (a, b), r[0], r[1], r[2]))
    for r in (loro or []):
        items.append(("model, 10 to 5 km by region", r["region"],
                      r["delta"], r["lo"], r["hi"]))
    for row in (lowp or []):
        base = next((x for x in row["rows"] if x["cutoff_km"] is None), None)
        cand = [x for x in row["rows"] if x["cutoff_km"] is not None]
        if not base or not cand:
            continue
        best = min(cand, key=lambda x: x["rmse"])
        r = paired(base["per_station"], best["per_station"], rng)
        if r:
            items.append(("interventions", "low-pass %s at %.0f km"
                          % (row["tag"], best["cutoff_km"]), r[0], r[1], r[2]))
    for p in ((p96 or {}).get("pairs") or []):
        if "patch 96" in p["to"] and "patch 48" in p["frm"] \
                and p["frm"].startswith("5 km"):
            items.append(("interventions", "patch 48 to 96 at 5 km",
                          p["delta"], p["lo"], p["hi"]))

    groups, ypos, labels, y = [], [], [], 0.0
    order = ["model, refining", "target product, refining",
             "model, 10 to 5 km by region", "interventions"]
    for g in order:
        rows = [i for i in items if i[0] == g]
        if not rows:
            continue
        groups.append((g, y))
        for _, lab, m, lo, hi in rows:
            ypos.append((y, m, lo, hi))
            labels.append(lab)
            y -= 1.0
        y -= 0.7

    fig, ax = plt.subplots(figsize=(ps.MID, 0.34 * len(ypos) + 1.5),
                           constrained_layout=True)
    ax.axvline(0, color=ps.BLACK, lw=.9, zorder=1)
    for (yy, m, lo, hi) in ypos:
        sig = lo > 0 or hi < 0
        col = ps.ORANGE if sig and m > 0 else (ps.GREEN if sig else ps.GREY)
        ax.plot([lo, hi], [yy, yy], "-", color=col, lw=1.8,
                solid_capstyle="butt", zorder=2)
        ax.plot([m], [yy], "o", color=col, ms=4.2, zorder=3)
    ax.set_yticks([p[0] for p in ypos])
    ax.set_yticklabels(labels, fontsize=6.4)
    for g, yy in groups:
        ax.annotate(g, xy=(0.0, yy + 0.72), xycoords=("axes fraction", "data"),
                    fontsize=6.4, fontweight="bold", color=ps.BLACK,
                    xytext=(2, 0), textcoords="offset points")
    ax.set_ylim(min(p[0] for p in ypos) - 0.8, 1.4)
    ax.set_xlabel("change in station RMSE (°C), 95% bootstrap interval")
    ax.annotate("worse $\\to$", xy=(0.97, 0.015), xycoords="axes fraction",
                fontsize=6.2, ha="right", color=ps.ORANGE)
    ax.annotate("$\\leftarrow$ better", xy=(0.03, 0.015),
                xycoords="axes fraction", fontsize=6.2, color=ps.GREEN)
    ps.save(fig, OUT, "U4_interval_summary")
    plt.close(fig)


def main():
    ps.use()
    prod = load(O / "product" / "scorecard.json")
    dif = load(O / "diffusion" / "scorecard.json")
    dif5 = load(O / "diffusion" / "scorecard_5seed.json")
    res = load(O / "resolution" / "resolution_skill.json")
    truth = load(O / "resolution" / "truth_at_stations.json")
    loro = load(O / "loro" / "loro_resolution.json")
    lowp = load(O / "resolution" / "lowpass_increment.json")
    p96 = load(O / "resolution" / "patch96.json")

    print("writing to %s" % OUT)
    if prod and res:
        u1(prod, res)
    if prod and dif:
        u2(prod, dif, dif5)
    if res and truth:
        u3(res, truth)
    if res:
        u4(res, truth, loro, lowp, p96)


if __name__ == "__main__":
    main()
