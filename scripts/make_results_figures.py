"""F10-F13: figures for the resolution, solar and generative results.

Continues scripts/make_paper_figures.py (F1-F9) in the same style and at the
same journal measures. Four figures, one per axis of the decoupling result
plus the figure that states it:

    F10  refinement buys structure and costs accuracy, with significance
    F11  the amplitude-coherence plane - the thesis in one panel pair
    F12  solar against temperature, by wavelength
    F13  diffusion against the spectrum-matched noise ensemble

WHY THESE READ JSON RATHER THAN RECOMPUTING
    F1-F9 compute their numbers at render time, which is the right default and
    keeps a figure from drifting from its measurement. It is not affordable
    here: the 5 km row needs predict_all over a 185x200 grid for three seeds,
    which is the step that already overran a ten-minute foreground budget, and
    a 25-member ensemble at 5 km is 1.3 GB. The measurement scripts therefore
    dump their spectra and per-station errors into their scorecards, and these
    figures draw those. The paired bootstrap IS recomputed here, from the
    stored per-station errors, because it is cheap and because a confidence
    interval is the kind of number that should not be copied between files.

Usage:
    python scripts/make_results_figures.py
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
RES = REPO / "outputs" / "resolution" / "resolution_skill.json"
SOL = REPO / "outputs" / "solar" / "solar_skill.json"
DIF = REPO / "outputs" / "diffusion" / "scorecard.json"
DIF5 = REPO / "outputs" / "diffusion" / "scorecard_5seed.json"
PROD = REPO / "outputs" / "product" / "scorecard.json"


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def band(spec, lo, hi, key):
    """Mean of `key` over bands with lo < wavelength <= hi; nan if empty."""
    v = [r[key] for r in spec if lo < r["wavelength_km"] <= hi]
    return float(np.mean(v)) if v else float("nan")


def grid_axis(a, dx):
    """Log x in grid spacing, labelled with the three spacings and nothing else."""
    from matplotlib.ticker import NullFormatter, NullLocator
    a.set_xscale("log")
    a.set_xticks(list(dx))
    a.set_xticklabels([f"{d:.0f}" for d in dx], fontsize=7)
    a.xaxis.set_minor_locator(NullLocator())
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlim(max(dx) * 1.35, min(dx) * 0.74)       # inverted: coarse -> fine


def wl_axis(a, wmin, wmax):
    """Decade-free wavelength axis: explicit ticks, plain labels, no minors.

    A log axis left to itself labels its minor ticks here, and at this width
    they overprint into "4 x 30x 10 2x 10^2". Wavelength is read as a number
    of km, not as a power of ten, so the ticks are set to round wavelengths
    inside the data range and the minor ticks are removed entirely.
    """
    from matplotlib.ticker import NullFormatter, NullLocator
    cand = [500, 300, 200, 150, 100, 70, 50, 35, 25, 20, 15, 10, 7, 5]
    t = [c for c in cand if wmin <= c <= wmax]
    a.set_xscale("log")
    a.set_xticks(t)
    a.set_xticklabels([f"{c:g}" for c in t], fontsize=6.4)
    a.xaxis.set_minor_locator(NullLocator())
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlim(wmax * 1.06, wmin * 0.94)          # inverted: coarse -> fine


def plain_log_y(a, ticks):
    """Plain decimal labels on a log y axis, no minor labels."""
    from matplotlib.ticker import NullFormatter, NullLocator
    a.set_yticks(ticks)
    a.set_yticklabels([f"{t:g}" for t in ticks], fontsize=7)
    a.yaxis.set_minor_locator(NullLocator())
    a.yaxis.set_minor_formatter(NullFormatter())


def paired_ci(a_per, b_per, rng, n=5000):
    """Bootstrap the mean paired difference b - a over shared stations.

    Resampled over STATIONS, which is the unit that varies: sigma_rep alone
    spans 0.278-0.990 degC across this panel, so station-to-station variation
    dwarfs the between-grid difference and an unpaired comparison is close to
    powerless.
    """
    keys = sorted(set(a_per) & set(b_per))
    d = np.array([b_per[k] - a_per[k] for k in keys])
    bs = np.array([rng.choice(d, d.size).mean() for _ in range(n)])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(keys)


# --------------------------------------------------------------------------- #
# F10  refinement buys structure and costs accuracy
# --------------------------------------------------------------------------- #
def f10(rows):
    rows = sorted(rows, key=lambda r: -r["dx_km"])          # 25, 10, 5
    dx = np.array([r["dx_km"] for r in rows])
    rng = np.random.default_rng(11)

    fig, ax = plt.subplots(1, 3, figsize=(ps.WIDE, 2.25), constrained_layout=True)

    # (a) the paired comparison - the result
    pairs, labels = [], []
    for a, b in zip(rows, rows[1:]):
        m, lo, hi, n = paired_ci(a["per_station"], b["per_station"], rng)
        pairs.append((m, lo, hi))
        labels.append(f"{a['dx_km']:.0f}$\\to${b['dx_km']:.0f} km")
    y = np.arange(len(pairs))
    for i, (m, lo, hi) in enumerate(pairs):
        sig = lo > 0 or hi < 0
        c = ps.ORANGE if sig else ps.GREY
        ax[0].plot([lo, hi], [i, i], color=c, lw=1.6,
                   solid_capstyle="butt", zorder=2)
        ax[0].plot([m], [i], "o", color=c, ms=4.5, zorder=3)
        ax[0].text(hi + 0.004, i, "significant" if sig else "n.s.",
                   va="center", ha="left", fontsize=6.4, color=c)
    ax[0].axvline(0, color=ps.BLACK, lw=.7, zorder=1)
    ax[0].set_yticks(y); ax[0].set_yticklabels(labels, fontsize=7)
    ax[0].set_ylim(-.6, len(pairs) - .4)
    ax[0].set_xlabel("$\\Delta$ station RMSE on refining (°C)")
    ax[0].set_xlim(-0.030, 0.044)
    ax[0].annotate("finer worse $\\to$", xy=(0.62, 0.06),
                   xycoords="axes fraction", fontsize=6.2, color=ps.BLACK)
    ax[0].annotate("$\\leftarrow$ finer better", xy=(0.04, 0.06),
                   xycoords="axes fraction", fontsize=6.2, color=ps.GREY)
    ps.panel(ax[0], "a", dx=-0.30)

    # (b) the trade: structure improves while accuracy degrades
    a2 = ax[1]
    a2.plot(dx, [r["rmse_station"] for r in rows], "o-", color=ps.ORANGE,
            ms=4, lw=1.2, label="station RMSE")
    grid_axis(a2, dx)
    a2.set_xlabel("target grid spacing (km)")
    a2.set_ylabel("station RMSE (°C)", color=ps.ORANGE)
    a2.tick_params(axis="y", colors=ps.ORANGE)
    a3 = a2.twinx()
    a3.plot(dx, [r["eff_res_km"] for r in rows], "s--", color=ps.BLUE,
            ms=3.6, lw=1.1, label="effective resolution")
    a3.set_ylabel("effective resolution (km)", color=ps.BLUE)
    a3.tick_params(axis="y", colors=ps.BLUE)
    a2.set_title("structure improves, accuracy degrades", fontsize=7, pad=3)
    ps.panel(a2, "b", dx=-0.34)

    # (c) sigma_rep against the prediction from cell area alone
    a4 = ax[2]
    srep = np.array([r["sigma_rep"] for r in rows])
    a4.plot(dx, srep, "o-", color=ps.GREEN, ms=4, lw=1.2, label="measured")
    # If sigma_rep were set by cell area, it would scale with the cell's linear
    # size: halving dx would cut it ~2x in RMS. Anchored at the coarsest grid.
    a4.plot(dx, srep[0] * (dx / dx[0]), ":", color=ps.GREY, lw=1.2,
            label="if set by cell size")
    grid_axis(a4, dx)
    a4.set_xlabel("target grid spacing (km)")
    a4.set_ylabel("$\\sigma_{\\mathrm{rep}}$ (°C)")
    a4.set_ylim(0, srep[0] * 1.15)
    a4.legend(fontsize=6.2, frameon=False, loc="lower left",
              handlelength=1.6, borderaxespad=0.2)
    pct = 100 * (1 - srep[-1] / srep[0])
    a4.annotate(f"measured fall: {pct:.1f}%\nover a {(dx[0]/dx[-1])**2:.0f}$\\times$ "
                f"cell-area reduction",
                xy=(0.30, 0.58), xycoords="axes fraction",
                fontsize=6.2, ha="left", va="bottom", color=ps.GREEN)
    ps.panel(a4, "c", dx=-0.30)

    ps.save(fig, OUT, "F10_resolution_tradeoff")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# F11  the amplitude-coherence plane
# --------------------------------------------------------------------------- #
def f11(rows, sol, dif, prod):
    """Every model measured here, placed by what it produces and where.

    Two bands, because the whole point is that the entries separate as the
    wavelength falls: a model can look reasonable at 30-60 km and be producing
    noise below 20 km.
    """
    # The three grids are one family and are labelled by their spacing beside
    # the marker rather than by three legend rows in the same colour, which is
    # unreadable: they sit within 0.03 of each other in both coordinates, and
    # that tightness is itself the point.
    # Offsets staggered per grid: the 10 and 5 km points sit within 0.02 of
    # each other in both coordinates, so a common offset overprints their
    # labels into one smudge.
    off = [(0, -9), (-9, -4), (9, -4)]
    pts = []        # (label, spectrum, colour, marker, tag, (dx, dy))
    for i, r in enumerate(sorted(rows, key=lambda r: -r["dx_km"])):
        pts.append(("DeepSD, grid spacing in km", r["spectrum"],
                    ps.BLUE, "o", f"{r['dx_km']:.0f}", off[i % len(off)]))
    for r in sol:
        if r["tag"] == "solar":
            pts.append(("DeepSD, shortwave", r["spectrum"], ps.ORANGE,
                        "D", None, (0, 0)))
    if dif:
        pts.append(("diffusion member", dif["spectrum"]["member"],
                    ps.GREEN, "^", None, (0, 0)))

    fig, ax = plt.subplots(1, 2, figsize=(ps.MID, 2.6),
                           constrained_layout=True)
    bands = [(30.0, 60.0, "30–60 km"), (0.0, 20.0, "below 20 km")]
    handles = {}
    for k, (lo, hi, name) in enumerate(bands):
        a = ax[k]
        # The failure region is high amplitude AND low coherence - structure
        # produced but not placed. Shading everything above 1.0 would also
        # condemn a field that is slightly over-sharp and correctly placed.
        # Edge pinned to coherence = 0.5 in DATA coordinates; axhspan takes
        # axes fractions, so it has to be converted or it lands beside the
        # dotted line rather than on it.
        x0, x1 = -0.08, 1.06
        a.axhspan(1.0, 2.95, xmin=0.0, xmax=(0.5 - x0) / (x1 - x0),
                  color=ps.ORANGE, alpha=.07, lw=0, zorder=0)
        a.axhline(1.0, color=ps.BLACK, lw=.7, zorder=1)
        a.axvline(0.5, color=ps.GREY, lw=.6, ls=":", zorder=1)
        a.plot([1.0], [1.0], "*", color=ps.BLACK, ms=10, zorder=5)
        a.annotate("truth", xy=(1.0, 1.0), xytext=(-4, -10),
                   textcoords="offset points", fontsize=6.2, ha="right")
        for label, spec, c, mk, tag, (ox, oy) in pts:
            amp = band(spec, lo, hi, "amplitude_ratio")
            coh = band(spec, lo, hi, "coherence")
            if not (np.isfinite(amp) and np.isfinite(coh)):
                continue
            h, = a.plot([coh], [amp], mk, color=c, ms=5.0, zorder=4,
                        mec="white", mew=.6, label=label)
            handles.setdefault(label, h)
            if tag:
                a.annotate(tag, xy=(coh, amp), xytext=(ox, oy),
                           textcoords="offset points", fontsize=5.8,
                           color=c, ha="center", va="center", zorder=6)
        if prod and k == 0:
            m = prod["grid"]["ensemble member"]
            h, = a.plot([m["coh"]], [m["amp"]], "s", color=ps.PURPLE, ms=5.0,
                        zorder=4, mec="white", mew=.6,
                        label="noise injection (<60 km)")
            handles.setdefault("noise injection (<60 km)", h)
            a.annotate("spectrum right,\nplacement absent",
                       xy=(m["coh"], m["amp"]), xytext=(7, -2),
                       textcoords="offset points", fontsize=5.6,
                       color=ps.PURPLE, va="center")
        a.set_xlim(x0, x1); a.set_ylim(0.35, 2.95)
        a.set_xlabel("coherence with truth")
        a.set_title(name, fontsize=7.5, pad=3)
        if k == 0:
            a.set_ylabel("amplitude ratio")
        ps.panel(a, "ab"[k], dx=-0.22 if k == 0 else -0.14)
    ax[1].annotate("25 km has no band below 20 km\n(Nyquist wavelength 50 km)",
                   xy=(0.03, 0.045), xycoords="axes fraction", fontsize=5.6,
                   color=ps.GREY)
    ax[0].legend(handles.values(), handles.keys(), fontsize=5.9,
                 frameon=False, loc="upper left", handlelength=1.0,
                 borderaxespad=0.25, labelspacing=.32, handletextpad=.4)
    ax[1].annotate("amplitude without coherence", xy=(0.02, 0.90),
                   xycoords="axes fraction", fontsize=6.2, color=ps.ORANGE)
    ps.save(fig, OUT, "F11_amplitude_coherence_plane")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# F12  solar against temperature, by wavelength
# --------------------------------------------------------------------------- #
def f12(sol):
    by = {r["tag"]: r for r in sol}
    if not {"solar", "Tmean"} <= set(by):
        print("  F12: need both solar and Tmean rows, skipping")
        return
    fig, ax = plt.subplots(1, 2, figsize=(ps.MID, 2.3),
                           constrained_layout=True)
    style = {"Tmean": (ps.BLUE, "o", "T$_{mean}$"),
             "solar": (ps.ORANGE, "D", "shortwave")}
    wall = []
    for key, (c, mk, lab) in style.items():
        sp = sorted(by[key]["spectrum"], key=lambda r: r["wavelength_km"])
        w = [r["wavelength_km"] for r in sp]
        wall += w
        ax[0].plot(w, [r["amplitude_ratio"] for r in sp], mk + "-", color=c,
                   ms=2.6, lw=1.1, label=lab)
        ax[1].plot(w, [r["coherence"] for r in sp], mk + "-", color=c,
                   ms=2.6, lw=1.1, label=lab)
    ax[0].axhline(1, color=ps.BLACK, lw=.7)
    ax[0].set_yscale("log")
    plain_log_y(ax[0], [0.5, 0.7, 1, 1.5, 2, 3, 5])
    ax[0].set_ylim(0.45, 7.5)
    ax[0].set_ylabel("amplitude ratio")
    ax[0].annotate("too much", xy=(0.03, 0.93), xycoords="axes fraction",
                   fontsize=6, color=ps.GREY)
    ax[0].annotate("too little", xy=(0.03, 0.04), xycoords="axes fraction",
                   fontsize=6, color=ps.GREY)
    ax[1].axhline(0.5, color=ps.GREY, lw=.6, ls=":")
    ax[1].axhline(0, color=ps.BLACK, lw=.9)
    ax[1].set_ylabel("coherence")
    # The axis must show below zero or the anticorrelation - the actual
    # finding at 16 km - is clipped flat against the frame.
    ax[1].set_ylim(-0.12, 0.92)
    # Placed at the short-wavelength end, which is where the curve actually
    # crosses zero (-0.029 at 16 km), not in whichever corner was free.
    ax[1].annotate("anticorrelated", xy=(0.995, 0.055),
                   xycoords="axes fraction", fontsize=6, color=ps.ORANGE,
                   ha="right")
    for k, a in enumerate(ax):
        a.set_xlabel("wavelength (km)")
        wl_axis(a, min(wall), max(wall))
        a.legend(fontsize=6.4, frameon=False, loc="upper left",
                 bbox_to_anchor=((0.01, 0.74) if k == 0 else (0.01, 0.34)),
                 handlelength=1.6, borderaxespad=0.0)
        ps.panel(a, "ab"[k], dx=-0.24 if k == 0 else -0.20)
    ps.save(fig, OUT, "F12_solar_vs_temperature")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# F13  diffusion against the cheap ensemble
# --------------------------------------------------------------------------- #
def f13(dif, dif5, prod):
    if not dif:
        print("  F13: no diffusion scorecard, skipping")
        return
    fig, ax = plt.subplots(1, 3, figsize=(ps.WIDE, 2.25),
                           constrained_layout=True)

    series = [("diffusion (1 seed)", dif["spectrum"]["member"], ps.GREEN, "^")]
    if dif5:
        series.append(("diffusion (5 seed)", dif5["spectrum"]["member"],
                       ps.SKY, "v"))
    wall = []
    for k, key in enumerate(("amplitude_ratio", "coherence")):
        a = ax[k]
        for lab, spec, c, mk in series:
            sp = sorted(spec, key=lambda r: r["wavelength_km"])
            wall += [r["wavelength_km"] for r in sp]
            a.plot([r["wavelength_km"] for r in sp], [r[key] for r in sp],
                   mk + "-", color=c, ms=2.6, lw=1.1, label=lab)
        if prod:
            m = prod["grid"]["ensemble member"]
            a.axhline(m["amp"] if k == 0 else m["coh"], color=ps.PURPLE,
                      lw=1.1, ls="--",
                      label="noise injection\n(<60 km mean)")
        a.axhline(1 if k == 0 else 0.5, color=ps.BLACK if k == 0 else ps.GREY,
                  lw=.7, ls="-" if k == 0 else ":")
        a.set_xlabel("wavelength (km)")
        wl_axis(a, min(wall), max(wall))
        a.set_ylabel("amplitude ratio" if k == 0 else "coherence")
        a.legend(fontsize=6, frameon=False,
                 loc="lower left" if k == 0 else "upper right",
                 handlelength=1.6, borderaxespad=0.3)
        ps.panel(a, "ab"[k], dx=-0.28)
    # Tight enough to read the curves, wide enough to keep the incumbent's
    # 1.346 and 0.399 reference lines inside the frame.
    ax[0].set_ylim(0.62, 1.46)
    ax[1].set_ylim(0.36, 0.80)

    # (c) the rank histogram, which is what calibration actually looks like
    a = ax[2]
    h = np.asarray(dif["rank_hist"], float)
    x = np.arange(len(h))
    a.bar(x, h, width=.92, color=ps.GREEN, alpha=.75, lw=0,
          label=f"diffusion (ends/mid {dif['rank_ends_over_middle']:.2f})")
    a.axhline(1.0 / len(h), color=ps.BLACK, lw=.8, ls="-",
              label="flat = calibrated")
    if prod:
        a.plot([], [], " ",
               label=f"noise injection ends/mid {prod['rank_ends_over_middle']:.2f}")
    a.set_xlabel(f"rank of observation among {dif['members']} members")
    a.set_ylabel("frequency")
    a.set_xticks([0, len(h) // 2, len(h) - 1])
    a.legend(fontsize=5.9, frameon=False, loc="upper center", handlelength=1.4)
    a.set_ylim(0, max(h.max() * 1.45, 1.6 / len(h)))
    ps.panel(a, "c", dx=-0.30)

    ps.save(fig, OUT, "F13_diffusion_vs_noise")
    plt.close(fig)


def main():
    ps.use()
    res, sol = load(RES), load(SOL)
    dif, dif5, prod = load(DIF), load(DIF5), load(PROD)
    print(f"writing to {OUT}")
    if res and all("spectrum" in r for r in res):
        f10(res)
        f11(res, sol or [], dif, prod)
    else:
        print("  F10/F11: resolution_skill.json missing or has no spectra "
              "- rerun scripts/resolution_skill.py")
    if sol:
        f12(sol)
    f13(dif, dif5, prod)


if __name__ == "__main__":
    main()
