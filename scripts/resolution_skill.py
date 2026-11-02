"""Does training at a finer grid buy skill? Measured with models, not inference.

RESOLUTION_GUIDANCE.md answers the proposal's resolution question from
INFORMATION CONTENT: how much variance lives below each scale in AORC truth.
That says what is there to win. It does not say whether a model can win it.
This trains DeepSD natively at 25 km, 10 km and 5 km and asks directly.

WHY THERE IS NO CROSS-GRID RMSE COLUMN WORTH READING
    RMSE is not comparable across grids and no amount of care makes it so.
    A 25 km cell averages 625 km2 and a 5 km cell 25 km2, so the truth itself
    is a different quantity, the representativeness error against a point
    thermometer differs by 5x in RMS, and the variance available to be wrong
    about grows as the cell shrinks. A table that puts the three in one column
    is wrong by construction; the own-grid column below is printed only
    because leaving it out invites someone to compute it themselves.

    The obvious fix - aggregate everything to the coarsest grid - does not
    work here either, because the grids are not nested. build_target_grid
    snaps the domain outward independently at each resolution, giving 38x40,
    93x100 and 185x200: 185 is not 2x93. Block-averaging 5 km to 10 km would
    silently straddle cell boundaries.

    So every comparable quantity here is referenced to PHYSICS rather than to
    grid indices:

      effective resolution   the finest wavelength still reproduced with
                             coherence >= 0.5, in km. Grid-independent by
                             construction, and the direct answer to "which
                             resolution of data can be used".
      station skill          ISD thermometers, restricted to those every grid
                             shares. This is the one accuracy number that IS
                             comparable, and the one where a finer cell should
                             help, since it shrinks sigma_rep.

                             The restriction is not a formality. The holdout
                             box is specified in lat/lon and snapped to grid
                             indices independently at each resolution, so the
                             three boxes are not the same region: 45 stations
                             fall inside at 10 km and 46 at both 25 km and
                             5 km, the extra one being Palacios Municipal on
                             the Gulf coast, near an edge. Scoring each grid on
                             its own panel would compare different station
                             sets and call the difference resolution.
      station CRPS           the same, for the calibrated ensemble, which is
                             the proposal's "uncertainty calibrated with
                             respect to resolution".

    Watch the distinct-cells column. At 25 km several stations fall in the
    same cell, which caps how finely a point panel can referee a coarse grid
    at all - a limit on the measurement, not on the model.

Usage:
    python scripts/resolution_skill.py
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from common.config import load_config                            # noqa: E402
from evaluation.fields import Store, predict_all                 # noqa: E402
from evaluation.offset_correction import (ridge_fit_predict,      # noqa: E402
                                          subregion_means)
from evaluation.spectral import radial_spectrum                   # noqa: E402
from evaluation.station_panel import (CACHE, MIN_HOURS,           # noqa: E402
                                      load_panel, panel_path)
from evaluation.stochastic import (crps, fit_error_model,         # noqa: E402
                                   make_full_ensemble)

OUT = REPO / "outputs" / "resolution"
SEEDS = (1337, 7, 42)
COH_FLOOR = 0.5
DRAWS = 8

GRIDS = [
    # tag, config, store, checkpoint prefix
    ("25 km", "configs/data_sc_25km.yaml", "data_store_sc/km25/dataset.zarr", "25km"),
    ("10 km", "configs/data_sc_aorc.yaml", "data_store_sc/aorc/dataset.zarr", "aorc"),
    ("5 km", "configs/data_sc_5km.yaml", "data_store_sc/km5/dataset.zarr", "5km"),
    ("1 km", "configs/data_sc_1km.yaml", "data_store_sc/km1/dataset.zarr", "1km"),
]


def station_obs(usaf, wban, year):
    f = CACHE / f"{usaf}-{wban}-{year}.gz"
    if not f.exists():
        return None
    with gzip.open(f, "rt") as fh:
        d = pd.read_fwf(fh, header=None,
                        colspecs=[(0, 4), (5, 7), (8, 11), (11, 13), (13, 19)],
                        names=["y", "m", "d", "h", "tmp"])
    d = d[d.tmp > -9000]
    if d.empty:
        return None
    t = pd.to_datetime(dict(year=d.y, month=d.m, day=d.d), errors="coerce")
    d = d.assign(t=t).dropna(subset=["t"])
    g = (d.tmp / 10.0).groupby(d.t)
    return g.mean()[g.count() >= MIN_HOURS]


def hav(a, b, c, d):
    R = 6371.0
    p1, p2 = np.radians(a), np.radians(c)
    h = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(d - b) / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(h))


def effective_resolution(spec, dx_km):
    """Finest wavelength whose coherence is still >= COH_FLOOR.

    Walked from coarse to fine and stopped at the first band that falls below
    the floor, rather than taking the finest band that happens to pass. The
    coherence curve is noisy at the smallest scales, where few radial bins
    contribute, and a single lucky bin would otherwise report a resolution the
    field does not have.

    Bands finer than 2*dx are dropped first. A radial bin of a 2D spectrum runs
    out to the corner of the frequency plane, |k| = sqrt(2) * k_nyquist, so
    wavelengths down to 1.41*dx appear in the output - 15 km on a 10 km grid.
    Those bins exist, but they sample only near-diagonal directions, so a
    coherence computed there is not a statement about the grid's resolution.
    Without this floor the 10 km grid reports an effective resolution of 15 km,
    which is below its own Nyquist wavelength and cannot be true.
    """
    rows = sorted((r for r in spec if r["wavelength_km"] >= 2.0 * dx_km),
                  key=lambda r: -r["wavelength_km"])
    best = None
    for r in rows:
        if r["coherence"] < COH_FLOOR:
            break
        best = r["wavelength_km"]
    return best


def common_station_keys(grids):
    """Station keys present in every grid's panel, read straight from disk.

    Done before any store is opened, so the intersection is known before the
    first grid is scored.
    """
    sets = []
    for tag, cfg_name, store_path, _ in grids:
        if not (REPO / store_path).exists():
            continue
        cfg = load_config(cfg_name)
        f = panel_path(res_m=float(cfg["grid"]["target_res_m"]))
        if not f.exists():
            print(f"  {tag}: {f.name} missing; build it with "
                  f"station_panel --build-panel --store {store_path} "
                  f"--config {cfg_name}")
            return None
        doc = json.loads(f.read_text())
        rows = doc["stations"] if isinstance(doc, dict) else doc
        sets.append({r["key"] for r in rows})
        print(f"  {tag}: {len(rows)} stations in {f.name}")
    if not sets:
        return None
    common = set.intersection(*sets)
    print(f"  scoring the {len(common)} station(s) every grid shares")
    return common


def one_grid(tag, cfg, store_path, prefix, keep=None):
    # Both guards run BEFORE the Store is opened: a missing store raises rather
    # than returning empty, and opening one is not free.
    if not (REPO / store_path).exists():
        print(f"  {tag}: {store_path} not built yet, skipping")
        return None
    arms = [f"{prefix}_s{s}" for s in SEEDS]
    arms = [a for a in arms if (REPO / "checkpoints" / a / "last.pt").exists()]
    if not arms:
        print(f"  {tag}: no checkpoints matching {prefix}_s*, skipping")
        return None

    # Stage clock. one_grid printed nothing between "=== 1 km" and the end,
    # so a 2 h walltime kill said only that 1 km is slower than 2 h - not
    # which of inference, the spectrum or the ensemble spent it. Each stage
    # reports as it finishes, which is what makes the next walltime a
    # measurement instead of another guess.
    _t = [time.perf_counter()]

    def stage(what):
        now = time.perf_counter()
        print(f"    [{tag}] {what}: {(now - _t[0]) / 60:.1f} min", flush=True)
        _t[0] = now

    st = Store(store_path, cfg_name=cfg)
    tr, te, hold, land = st.i_train, st.i_test, st.m_hold, st.land
    dx, (i0, i1, j0, j1) = st.dx_km, st.box
    truth = st.to_absolute(st.truth())
    stage("store open + truth")

    # Takes an ALREADY-SLICED (T, H, W) stack, not a full field plus an index.
    fill = lambda G: np.where(
        np.isfinite(G), G,
        np.nanmean(np.where(land, G, np.nan), axis=(1, 2))[:, None, None])

    # Per-seed fields are sliced to the split they are needed on and never held
    # full-period for every seed at once. At 5 km one (1826, 185, 200) float32
    # array is 270 MB, and np.mean over a list of three STACKS them and
    # promotes to float64 - 15 GB, which is exactly how this died the first
    # time it reached the 5 km grid. Only three things are needed downstream:
    # the seed-mean on test, seed 0 on train (for the error model), and each
    # seed on test (for the ensemble).
    #
    # At 1 km that same array is 6.71 GB (919 x 999 x 1826 x 4), so the
    # slicing above is what makes this grid possible at all, and the peak is
    # still the largest thing here. Counted: truth, pa, anom, the clim
    # broadcast inside to_absolute, and d are each 6.71 GB and live together
    # inside the loop, about 34 GB, plus ~10 GB of retained split slices.
    # Measured headroom is a gh node where the 1 km BUILD peaked at 70.6 GB
    # and completed, so ~45 GB fits - but it is close enough that adding a
    # fourth full-period array to this loop is the thing that breaks it.
    #
    # The climatologies are one zarr chunk each at 1 km (verified: two files
    # under clim_tmp), so the lazy read in Store decompresses 1.35 GB in a
    # single zstd call. That is fine on a compute node and is why the eager
    # version could not run on a login node at all.
    det_te, det0_tr, seed_te = None, None, []
    for a in arms:
        pa = predict_all(st, a, "last")          # anomaly space, cached
        anom = st.truth() - pa
        X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=dx)
        est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
        d = st.to_absolute(pa) + est[:, None, None]
        seed_te.append(d[te].astype("float32"))
        if det0_tr is None:
            det0_tr = d[tr].astype("float32")
        det_te = (seed_te[-1].copy() if det_te is None
                  else det_te + seed_te[-1])
        del pa, anom, d
        stage(f"seed {a}")
    det_te /= len(seed_te)

    rmse_own = float(np.sqrt(np.nanmean((det_te - truth[te])[:, hold] ** 2)))

    # Spectrum over the holdout box, per-day mean removed so the comparison is
    # of structure and not of the daily offset the correction already handles.
    crop = lambda G: (G[:, i0:i1, j0:j1]
                      - G[:, i0:i1, j0:j1].mean((1, 2))[:, None, None])
    spec = radial_spectrum(crop(det_te), crop(truth[te]), dx_km=dx)
    stage("spectrum")
    eff = effective_resolution(spec, dx)
    # Undefined, not missing, on a coarse grid: a 25 km cell has a Nyquist
    # wavelength of 50 km, so no band at or below 30 km exists to average.
    amp30 = float(np.mean([r["amplitude_ratio"] for r in spec
                           if r["wavelength_km"] <= 30.0] or [np.nan]))

    # ---- stations: the one comparable accuracy number -------------------- #
    panel = [s for s in load_panel(st)
             if (keep is None or s["key"] in keep)
             and station_obs(s["usaf"], s["wban"], 2023) is not None]
    times = st.times[te]

    model = fit_error_model(fill(det0_tr), fill(truth[tr]), hold, dx)
    # Generated per seed and reduced to station columns immediately. The full
    # (M, T, H, W) ensemble is 1.3 GB at 5 km and only the panel's columns are
    # ever read from it, so keeping all of it would be the same mistake again
    # in a different place.
    ij = [(sp["row"], sp["col"]) for sp in panel]
    cols = []
    for k, d in enumerate(seed_te):
        e = make_full_ensemble(fill(d), model, dx, DRAWS, seed=1000 + k)
        cols.append(np.stack([e[:, :, i, j] for i, j in ij], axis=-1))
        del e
    ens_cols = np.concatenate(cols)          # (members, days, stations)
    stage("ensemble")

    # sigma_rep at THIS grid, from the 0-30 km station-pair structure function.
    # A pair difference of two point series exceeds the same difference taken
    # from the grid by exactly 2*sigma_rep^2, so the gap measures how much of a
    # station's variance the cell cannot represent. It is grid-dependent by
    # construction - that dependence is the answer to "calibrate uncertainty
    # with respect to resolution" - so it has to be remeasured per grid rather
    # than carried over from the 10 km product.
    obs = {s["key"]: station_obs(s["usaf"], s["wban"], 2023) for s in panel}
    sf_s, sf_g = [], []
    for a in range(len(panel)):
        for b in range(a + 1, len(panel)):
            s1, s2 = panel[a], panel[b]
            if hav(s1["lat"], s1["lon"], s2["lat"], s2["lon"]) >= 30.0:
                continue
            o1, o2 = obs[s1["key"]], obs[s2["key"]]
            common = o1.index.intersection(o2.index).intersection(times)
            if len(common) < 150:
                continue
            ig = times.get_indexer(common)
            sf_s.append(np.nanvar(o1.reindex(common).values
                                  - o2.reindex(common).values))
            sf_g.append(np.nanvar(truth[te][ig, s1["row"], s1["col"]]
                                  - truth[te][ig, s2["row"], s2["col"]]))
    srep = (float(np.sqrt(max(np.mean(sf_s) - np.mean(sf_g), 0.0) / 2.0))
            if sf_s else float("nan"))

    rng = np.random.default_rng(7)
    se, ce, per_stn, scored_cells = [], [], {}, set()
    for si, s in enumerate(panel):
        o = station_obs(s["usaf"], s["wban"], 2023)
        common = o.index.intersection(times)
        if len(common) < 100:
            continue
        ig = times.get_indexer(common)
        ov = o.reindex(common).values
        e2 = (det_te[ig, s["row"], s["col"]] - ov) ** 2
        se.append(e2)
        # Per station, so grids can be compared on the SAME sites pairwise.
        # A difference of means over 45 sites says nothing about whether the
        # ordering would survive another year or another seed.
        per_stn[s["key"]] = float(np.sqrt(np.mean(e2)))
        # Counted over the stations actually SCORED, not over the panel. Taking
        # it from the panel mixed denominators and printed "44/45" at 5 km -
        # 44 stations in 45 cells, which is impossible on its face.
        scored_cells.add((s["row"], s["col"]))
        # sigma_rep is added to the MEMBERS, not subtracted from the score: the
        # ensemble is a claim about a cell mean and the observation is a point,
        # so the comparison is only fair once the members carry the point-vs-cell
        # term. Omitting it makes every grid look under-dispersed, and makes the
        # coarse grids look worst for a reason that is not their model's fault.
        e = ens_cols[:, ig, si]
        ev = e + rng.standard_normal(e.shape).astype("float32") * srep
        ce.append(crps(ev, ov))

    return dict(tag=tag, shape=list(st.shape), dx_km=dx, seeds=len(arms),
                hold_cells=int(hold.sum()), rmse_own=rmse_own,
                eff_res_km=eff, amp_below_30km=amp30,
                stations=len(se), distinct_cells=len(scored_cells),
                sigma_rep=srep, close_pairs=len(sf_s),
                # The curve, not just band means: the figures need amplitude
                # and coherence against wavelength, and recomputing it means
                # re-running predict_all on a 185x200 grid.
                spectrum=[{k: float(r[k]) for k in
                           ("wavelength_km", "amplitude_ratio", "coherence")}
                          for r in spec],
                rmse_station=float(np.sqrt(np.mean(np.concatenate(se)))),
                crps_station=float(np.mean(ce)),
                members=int(ens_cols.shape[0]),
                per_station=per_stn)


SKILL_JSON = OUT / "resolution_skill.json"


def save(rows):
    """Write after EVERY grid, not once at the end.

    The 1 km arm is the expensive one and it is LAST in GRIDS, so a single
    write at the end meant a walltime kill lost the new row and the three
    cheap rows recomputed beside it. There is no resume inside one_grid, so
    the only thing that can be salvaged is a grid that already finished.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    SKILL_JSON.write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser(
        description="Does training at a finer grid buy skill?")
    ap.add_argument("--only", nargs="+", metavar="PREFIX", default=None,
                    help="score only these grids, named by checkpoint prefix "
                         "(25km aorc 5km 1km). The rest are read back from "
                         "the existing resolution_skill.json so the table and "
                         "the paired comparison stay whole. Splits the run by "
                         "COST: 25/10/5 fit on a login node in minutes, while "
                         "1 km needs ~34 GB and a compute node, and queueing "
                         "all four together makes the cheap three wait for a "
                         "slot they do not need.")
    args = ap.parse_args()
    want = set(args.only or [])
    for w in want:
        if w not in {g[3] for g in GRIDS}:
            ap.error(f"unknown grid prefix {w!r}; "
                     f"expected from {sorted(g[3] for g in GRIDS)}")

    print("=== station panels")
    # Over ALL grids, never only the selected ones. The intersection is what
    # makes station RMSE comparable across rows, so scoring one grid against
    # a set computed from one panel would quietly change the quantity.
    keep = common_station_keys(GRIDS)

    prev = {}
    if SKILL_JSON.exists():
        prev = {e["tag"]: e for e in json.loads(SKILL_JSON.read_text())}

    rows, fresh = [], set()
    for g in GRIDS:
        tag, prefix = g[0], g[3]
        if want and prefix not in want:
            if tag in prev:
                rows.append(prev[tag])
                print(f"=== {tag}: read from the previous json, NOT rescored")
            continue
        print(f"=== {tag}")
        # Timed per grid, because the cost of this script was twice
        # mis-estimated from a guess when a measurement was available.
        t0 = time.perf_counter()
        r = one_grid(*g, keep=keep)
        dt = time.perf_counter() - t0
        print(f"--- {tag} took {dt/60:.1f} min")
        if r:
            rows.append(r)
            fresh.add(tag)
            save(rows)
    if not rows:
        print("nothing to report"); return

    print(f"\n{'grid':<8}{'shape':>10}{'seeds':>6}{'eff res':>9}"
          f"{'amp<30':>8}{'stn RMSE':>10}{'stn CRPS':>10}{'sig_rep':>9}"
          f"{'cells':>9}{'own RMSE':>11}")
    print(f"{'':<8}{'':>10}{'':>6}{'(km)':>9}{'':>8}{'(degC)':>10}"
          f"{'(degC)':>10}{'(degC)':>9}{'distinct':>9}{'(NOT cmp)':>11}")
    for r in rows:
        eff = f"{r['eff_res_km']:.0f}" if r["eff_res_km"] else "none"
        a30 = ("  n/a" if not np.isfinite(r["amp_below_30km"])
               else f"{r['amp_below_30km']:.3f}")
        shp = f"{r['shape'][0]}x{r['shape'][1]}"
        print(f"{r['tag']:<8}{shp:>10}{r['seeds']:>6}{eff:>9}"
              f"{a30:>8}{r['rmse_station']:>10.4f}"
              f"{r['crps_station']:>10.4f}{r['sigma_rep']:>9.4f}"
              f"{str(r['stations']) + '/' + str(r['distinct_cells']):>9}"
              f"{r['rmse_own']:>11.4f}")

    # The count comes from the data, not the caption. A hardcoded "44" here
    # would keep printing after the panels changed, which is how a label
    # outlives the thing it describes.
    n = min(r["stations"] for r in rows)
    print(f"\nRead the two rightmost columns with care.")
    print(f"  stn RMSE / stn CRPS are against the same {n} thermometers at")
    print(f"  every grid - the intersection of the panels - so they are")
    print(f"  comparable. own RMSE is each model against its own truth on its")
    print(f"  own grid: different quantities per row, printed only so nobody")
    print(f"  recomputes it and compares them.")
    print(f"  amp<30 is n/a where the grid's Nyquist wavelength is coarser")
    print(f"  than 30 km - undefined, not missing.")
    print(f"  'cells' is stations / distinct grid cells they occupy. Where those")
    print(f"  differ, the panel cannot resolve the grid it is judging.")
    print(f"  sig_rep is the point-vs-cell term, measured on each grid's own")
    print(f"  station pairs and ADDED to that grid's members before CRPS. It")
    print(f"  should fall as the cell shrinks; if it does not, the finer grid is")
    print(f"  not actually resolving more of what a thermometer sees.")

    # ---- is the ordering real? paired over stations ---------------------- #
    # Paired, because station-to-station variation dwarfs the difference
    # between grids: sigma_rep alone ranges 0.278-0.990 degC across this panel,
    # so an unpaired comparison of means is nearly powerless. The bootstrap is
    # over STATIONS, which is the unit that varies here; it does not capture
    # the between-seed component, so a CI that excludes zero means the ordering
    # is consistent across sites, not that it would survive a reseed.
    if len(rows) > 1:
        rng = np.random.default_rng(11)
        # One sign convention everywhere: d is the change in station RMSE
        # caused by REFINING, so positive means the finer grid is worse. The
        # earlier "negative favours the coarser grid" phrasing said the same
        # thing with the opposite sign and disagreed with the figure.
        print(f"\npaired station comparison: change on REFINING the grid")
        print(f"{'pair':<18}{'d RMSE':>9}{'95% CI':>20}{'sites':>7}")
        for a, b in zip(rows, rows[1:]):
            keys = sorted(set(a["per_station"]) & set(b["per_station"]))
            d = np.array([b["per_station"][k] - a["per_station"][k]
                          for k in keys])
            # resampled means of the paired differences
            bs = np.array([rng.choice(d, d.size).mean() for _ in range(5000)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            # d = b - a with a coarser and b finer, so d is already the
            # effect of refining and is printed unnegated.
            print(f"{a['tag']+' to '+b['tag']:<18}{d.mean():>9.4f}"
                  f"{f'[{lo:+.4f}, {hi:+.4f}]':>20}{len(keys):>7}")
        print(f"  POSITIVE means refining made it WORSE. A CI that excludes")
        print(f"  zero means the ordering holds across sites; it does NOT")
        print(f"  account for between-seed spread.")

    # Which rows this run actually measured. Without this the table reads as
    # one run's output when --only was passed, and a stale row is
    # indistinguishable from a fresh one - the same way a hardcoded station
    # count outlives the panel it describes.
    stale = [r["tag"] for r in rows if r["tag"] not in fresh]
    print(f"\nrescored this run: {', '.join(r['tag'] for r in rows if r['tag'] in fresh) or 'none'}")
    if stale:
        print(f"read from the previous json: {', '.join(stale)}")
        print(f"  Those rows are a RECORD of the last run, not a check on")
        print(f"  this one. Rerun without --only to make them a check again.")

    save(rows)
    print(f"wrote {SKILL_JSON}")


if __name__ == "__main__":
    main()
