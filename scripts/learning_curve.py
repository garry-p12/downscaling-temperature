"""Is 1096 training days enough, or is the record the ceiling at 10 km?

Every arm here sits on the SAME 10 km store, the same 13 channels, the same
architecture and the same val and test years. Only the number of training days
differs. That is what makes this table simpler to read than the resolution
ladder: RMSE IS comparable down the rows, because the truth, the cell area and
the representativeness error are identical in every row.

THE ARMS (see slurm/learning_curve_body.sh for how they are trained)

    lc365    365 days, 2021            20 epochs
    lc731    731 days, 2020-2021       20 epochs
    aorc    1096 days, 2019-2021       20 epochs   the published arm
    lc365x   365 days, 2021            60 epochs   step-matched control

WHY THE CONTROL IS NOT OPTIONAL
    At fixed epochs, a third of the data is also a third of the gradient steps
    (aorc 10960, lc731 7300, lc365 3640; lc365x 10920, matching aorc to 0.4%).
    A gap between lc365 and aorc therefore has two candidate causes and the
    table alone cannot separate them. lc365x gives the short arm the same step
    count as the long one. If lc365x lands on aorc, the gap was optimisation
    and says nothing about data; if lc365x lands on lc365, the gap is data.

WHAT WOULD COUNT AS "MORE DAYS WOULD HELP"
    The seed spread measured HERE, not borrowed from the architecture sweep.
    Three seeds per arm give a within-arm standard deviation, and an
    arm-to-arm difference smaller than that is not a result. The paired
    bootstrap over stations then says whether whatever difference exists is
    consistent across sites.

BOTH CHECKPOINTS ARE SCORED
    'last' is what the published arm is scored on, so it is the comparable
    number. 'best' is the val-selected epoch. Printing both makes overfitting
    visible rather than assumed: the 60-epoch control is the arm most able to
    overfit, and if its last and best diverge, that is the evidence.

Usage:
    python scripts/learning_curve.py --out outputs/learning_curve
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation.fields import Store, predict_all                  # noqa: E402
from evaluation.offset_correction import (ridge_fit_predict,       # noqa: E402
                                          subregion_means)
from evaluation.station_panel import load_panel                    # noqa: E402
# One definition of "what a station read that day", shared with the resolution
# ladder so the two tables cannot drift apart on the observation side.
from scripts.resolution_skill import station_obs                   # noqa: E402

STORE = "data_store_sc/aorc/dataset.zarr"
CFG = "configs/data_sc_aorc.yaml"
SEEDS = (1337, 7, 42)
YEAR = 2023

# prefix, label, training days, epochs
ARMS = [
    ("lc365", "365 d / 20 ep", 365, 20),
    ("lc731", "731 d / 20 ep", 731, 20),
    ("aorc", "1096 d / 20 ep", 1096, 20),
    ("lc365x", "365 d / 60 ep", 365, 60),
]
REF = "aorc"            # the published arm, and the reference for deltas


def one_arm(st, prefix, which):
    """Seed-mean field for one arm, plus each seed's own station RMSE.

    The per-seed loop mirrors resolution_skill.one_grid exactly - predict_all
    in anomaly space, then the k=6 block-ridge offset correction fitted on
    train and applied to the whole period - so a number here and a number
    there mean the same thing.
    """
    arms = [f"{prefix}_s{s}" for s in SEEDS]
    arms = [a for a in arms if (REPO / "checkpoints" / a / f"{which}.pt").exists()]
    if not arms:
        return None

    tr, te, hold = st.i_train, st.i_test, st.m_hold
    dx = st.dx_km
    det_te, per_seed = None, []
    for a in arms:
        pa = predict_all(st, a, which)
        anom = st.truth() - pa
        X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=dx)
        est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
        d = (st.to_absolute(pa) + est[:, None, None])[te].astype("float32")
        per_seed.append(d)
        det_te = d.copy() if det_te is None else det_te + d
        del pa, anom
    det_te /= len(per_seed)
    return dict(arms=arms, mean=det_te, seeds=per_seed)


def score(field, truth_te, hold, panel, times):
    """Station RMSE (per station and pooled) and own-grid holdout RMSE."""
    per_stn, sq = {}, []
    for s in panel:
        o = station_obs(s["usaf"], s["wban"], YEAR)
        if o is None:
            continue
        common = o.index.intersection(times)
        if len(common) < 100:
            continue
        ig = times.get_indexer(common)
        e2 = (field[ig, s["row"], s["col"]] - o.reindex(common).values) ** 2
        per_stn[s["key"]] = float(np.sqrt(np.mean(e2)))
        sq.append(e2)
    return dict(
        rmse_station=float(np.sqrt(np.mean(np.concatenate(sq)))),
        rmse_own=float(np.sqrt(np.nanmean((field - truth_te)[:, hold] ** 2))),
        stations=len(per_stn), per_station=per_stn)


def paired(a_per, b_per, rng, n=5000):
    """Paired bootstrap over the stations both arms scored.

    Stations are the unit that varies, so the comparison is paired over them.
    This does NOT capture between-seed spread; that is reported separately as
    the within-arm seed standard deviation, and the two must be read together.
    """
    keys = sorted(set(a_per) & set(b_per))
    d = np.array([b_per[k] - a_per[k] for k in keys])
    bs = np.array([rng.choice(d, d.size).mean() for _ in range(n)])
    return (float(d.mean()), float(np.percentile(bs, 2.5)),
            float(np.percentile(bs, 97.5)), len(keys),
            int((d > 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/learning_curve")
    # Scoring an arm costs ~5.5 min and the JSON is written only at the end, so
    # a walltime that expires mid-run loses everything. 'last' alone is the
    # comparable checkpoint - it is what the published arm is scored on - so it
    # carries the whole headline table at a third of the cost, and 'best' can
    # follow separately to answer the overfitting question.
    ap.add_argument("--which", default="both",
                    choices=["both", "last", "best"],
                    help="which checkpoint(s) to score (default both)")
    args = ap.parse_args()
    which_list = ("last", "best") if args.which == "both" else (args.which,)
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)

    st = Store(STORE, cfg_name=CFG)
    truth = st.to_absolute(st.truth())
    te, hold = st.i_test, st.m_hold
    truth_te = truth[te]
    times = st.times[te]
    panel = load_panel(st)
    print(f"panel: {len(panel)} stations on the 10 km grid")

    rows, results = [], {}
    for which in which_list:
        for prefix, label, days, epochs in ARMS:
            t0 = time.perf_counter()
            got = one_arm(st, prefix, which)
            if got is None:
                print(f"  {prefix} ({which}): no checkpoints, skipping")
                continue
            sc = score(got["mean"], truth_te, hold, panel, times)
            # Each seed scored alone, so the spread that matters - how much
            # this arm moves on a reseed - is measured in this experiment
            # rather than carried over from the architecture sweep.
            seed_rmse = [score(f, truth_te, hold, panel, times)["rmse_station"]
                         for f in got["seeds"]]
            rec = dict(arm=prefix, label=label, days=days, epochs=epochs,
                       which=which, seeds=len(got["arms"]),
                       seed_rmse_station=seed_rmse,
                       seed_sd=float(np.std(seed_rmse, ddof=1))
                       if len(seed_rmse) > 1 else float("nan"), **sc)
            results[(prefix, which)] = rec
            rows.append(rec)
            print(f"  {prefix:7s} {which:4s} {len(got['arms'])} seeds "
                  f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
            del got

    for which in which_list:
        sel = [r for r in rows if r["which"] == which]
        if not sel:
            continue
        ref = results.get((REF, which))
        print(f"\n=== checkpoint: {which}")
        print(f"{'arm':8s}{'days':>6s}{'ep':>4s}{'seeds':>6s}"
              f"{'stn RMSE':>10s}{'seed sd':>9s}{'own RMSE':>10s}"
              f"{'vs ref':>9s}")
        for r in sel:
            dv = ("  (ref)" if r["arm"] == REF or ref is None
                  else "%+9.4f" % (r["rmse_station"] - ref["rmse_station"]))
            print(f"{r['arm']:8s}{r['days']:>6d}{r['epochs']:>4d}"
                  f"{r['seeds']:>6d}{r['rmse_station']:>10.4f}"
                  f"{r['seed_sd']:>9.4f}{r['rmse_own']:>10.4f}{dv:>9s}")
        print("  'vs ref' is against the published 1096-day arm. Positive "
              "means\n  the arm is WORSE. Read it against that arm's seed sd: "
              "a gap\n  smaller than the spread is not a result.")

    # Paired over stations, in the order the curve is read.
    rng = np.random.default_rng(11)
    pairs = ([("lc365", "lc731"), ("lc731", "aorc"), ("lc365", "lc365x")]
             if "last" in which_list else [])
    print("\npaired station comparison (checkpoint: last)")
    print(f"{'pair':24s}{'d RMSE':>9s}{'95% CI':>22s}{'sites':>7s}{'worse':>7s}")
    boot = []
    for a, b in pairs:
        ra, rb = results.get((a, "last")), results.get((b, "last"))
        if not (ra and rb):
            continue
        m, lo, hi, nk, worse = paired(ra["per_station"], rb["per_station"], rng)
        boot.append(dict(frm=a, to=b, delta=m, lo=lo, hi=hi,
                         sites=nk, worse=worse))
        print(f"{a + ' -> ' + b:24s}{m:>9.4f}"
              f"{'[%+.4f, %+.4f]' % (lo, hi):>22s}{nk:>7d}{worse:>7d}")
    print("  POSITIVE means the second arm is WORSE. The first two rows ask\n"
          "  whether more days helped; the third asks whether more STEPS on\n"
          "  the same days did, which is the control on the first two.")

    name = ("learning_curve.json" if args.which == "both"
            else f"learning_curve_{args.which}.json")
    (out / name).write_text(json.dumps(
        dict(store=STORE, year=YEAR, seeds=list(SEEDS),
             which=args.which, rows=rows, paired=boot), indent=1))
    print(f"\nwrote {out / name}")


if __name__ == "__main__":
    main()
