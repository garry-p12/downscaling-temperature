"""The probabilistic downscaling product, end to end, with its scorecard.

THE STACK, each layer earning its place from a measurement:

  1. DeepSD trained on AORC          the deterministic field. AORC rather than
                                     ERA5-Land because the target swap was the
                                     largest effect in the project
                                     (dRMSE -0.314, Welch t = -61.3).
  2. + offset correction             roughly half the error is one number per
                                     day. A k=6 block ridge fitted outside the
                                     held-out region recovers ~91% of what
                                     knowing it exactly would give.
  3. + ensemble perturbation         the remaining error, sampled with its own
                                     spectrum: uniform daily offset, scale
                                     bands, and the coarse remainder. This is
                                     what makes the product probabilistic
                                     rather than a single over-smooth field.

WHAT EACH LAYER IS FOR, SO NOBODY READS THE SCORECARD WRONGLY
  The ensemble MEAN is the accuracy product. Individual MEMBERS are the
  texture product: each is a plausible field with realistic spatial structure,
  and no member is a better point forecast than the mean. The SPREAD is the
  uncertainty product. Judging a member by RMSE, or the mean by texture, will
  give a wrong answer about both.

Everything is fitted on training days and, where the quantity is an
out-of-sample one, on cells the model never trained on. No test day is used
for anything but scoring.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation.fields import Store, highpass, predict_all      # noqa: E402
from evaluation.offset_correction import (ridge_fit_predict,    # noqa: E402
                                          subregion_means)
from evaluation.spectral import radial_spectrum                 # noqa: E402
from evaluation.station_panel import CACHE, MIN_HOURS, load_panel  # noqa: E402
from evaluation.stochastic import (crps, fit_day_scale,          # noqa: E402
                                   fit_error_model, make_full_ensemble, ranks)

ARMS = ["aorc_s1337", "aorc_s7", "aorc_s42", "aorc_s2024", "aorc_s31337"]
DRAWS = 5          # noise realisations per seed -> 5 x 5 = 25 members
OUT = REPO / "outputs" / "product"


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


def haversine(a, b, c, d):
    R = 6371.0
    p1, p2 = np.radians(a), np.radians(c)
    h = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(d - b) / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(h))


def main():
    st = Store("data_store_sc/aorc/dataset.zarr", cfg_name="configs/data_sc_aorc.yaml")
    tr, te, hold, land = st.i_train, st.i_test, st.m_hold, st.land
    dx = st.dx_km
    i0, i1, j0, j1 = st.box
    sigma = st.sigma_cells(60.0)
    rim = max(2, int(np.ceil(3 * sigma)))
    fine = land.copy()
    fine[:rim] = False
    fine[-rim:] = False
    fine[:, :rim] = False
    fine[:, -rim:] = False
    m = hold & fine & land

    truth = st.to_absolute(st.truth())

    def fill(F, idx):
        g = F[idx].copy()
        return np.where(np.isfinite(g), g,
                        np.nanmean(np.where(land, g, np.nan),
                                   axis=(1, 2))[:, None, None])

    # ---- layers 1-2, once per seed --------------------------------------- #
    # Five independently trained models, each with its own offset correction
    # fitted on its own residual. Seed spread is REAL model uncertainty and
    # was previously represented as exactly zero: every member of the old
    # ensemble came from aorc_s1337.
    dets, raws, ests = [], [], []
    for arm in ARMS:
        if not (REPO / "checkpoints" / arm / "last.pt").exists():
            print(f"  {arm}: no checkpoint, skipping")
            continue
        anom = st.truth() - predict_all(st, arm, "last")
        X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=dx)
        est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
        ests.append(est)
        raws.append(st.to_absolute(predict_all(st, arm, "last")))
        dets.append(raws[-1] + est[:, None, None])
    print(f"{len(dets)} seeds with offset correction fitted per seed\n")

    # ---- layer 3: the error model, with seed spread already counted ------ #
    va = np.where(st.split == "val")[0]
    Dtr = [fill(d, tr) for d in dets]
    Dva = [fill(d, va) for d in dets]
    Dte = [fill(d, te) for d in dets]
    Ttr, Tva, Tte = fill(truth, tr), fill(truth, va), fill(truth, te)
    det_mean_te = np.mean(Dte, axis=0)

    model = fit_error_model(Dtr[0], Ttr, hold, dx)

    # Calibrate the NOISE to whatever the seeds do not already cover:
    #   total ensemble variance = seed variance + noise variance
    # measured against the validation split, which is out of sample in time
    # for both the models and the offset ridge. Without this the seed spread
    # would be double counted and the ensemble over-dispersed.
    resid_va = np.var(np.stack([(Tva - d)[:, hold] for d in Dva]).mean(0))
    seed_va = float(np.mean(np.var(np.stack([d[:, hold] for d in Dva]), axis=0)))
    model_var = (model["offset_sd"] ** 2 + sum(x ** 2 for x in model["band_sds"])
                 + model["coarse_sd"] ** 2)
    want = max(float(resid_va) - seed_va, 0.0)
    infl = float(np.sqrt(want / model_var)) if model_var > 0 else 1.0
    model = {**model, "offset_sd": model["offset_sd"] * infl,
             "band_sds": [x * infl for x in model["band_sds"]],
             "coarse_sd": model["coarse_sd"] * infl, "inflation": infl}
    print(f"validation residual var {resid_va:.4f}, seed var {seed_va:.4f}")
    print(f"  -> noise carries {want:.4f}, inflate x{infl:.3f}")
    print(f"error model: offset {model['offset_sd']:.4f}  bands "
          + " ".join(f"{x:.4f}" for x in model["band_sds"])
          + f"  coarse {model['coarse_sd']:.4f}\n")

    # Flow-dependent spread, fitted on validation days from predictors that
    # need no truth. The day's error varies with cv ~0.33, so a constant
    # spread is wrong on most days even when its average is right.
    coarse_abs = st.coarse(absolute=True)
    est_mean = np.mean(ests, axis=0)

    def daily_predictors(idx):
        c = coarse_abs[idx]
        prev = coarse_abs[np.maximum(idx - 1, 0)]
        return {"abs_offset": np.abs(est_mean[idx]),
                "coarse_sd": c[:, land].std(1),
                "d_dt": np.abs((c - prev)[:, land].mean(1)),
                "grad": np.abs(np.gradient(c, axis=1))[:, land].mean(1),
                "anom": np.abs(c[:, land].mean(1) - coarse_abs[:, land].mean())}

    err_va = np.sqrt(((np.mean(Dva, 0) - Tva)[:, hold] ** 2).mean(1))
    apply_scale, info = fit_day_scale(daily_predictors(va), err_va)
    dsc = apply_scale(daily_predictors(te))
    print(f"flow-dependent spread: r={info['r_on_fit']:.3f} on validation, "
          f"test day scale {dsc.min():.2f}-{dsc.max():.2f}\n")

    ens = np.concatenate([make_full_ensemble(d, model, dx, DRAWS,
                                             seed=1337 + 17 * i, day_scale=dsc)
                          for i, d in enumerate(Dte)])
    MEMBERS = ens.shape[0]
    emean = ens.mean(0)
    print(f"ensemble {ens.shape}: {len(Dte)} seeds x {DRAWS} draws\n")

    # ---- gridded scorecard ----------------------------------------------- #
    crop = lambda f: f[:, i0:i1, j0:j1] - f[:, i0:i1, j0:j1].mean((1, 2))[:, None, None]
    A = crop(Tte)
    hpT = highpass(Tte, sigma).std(0)[m].mean()

    def grid_scores(F):
        spec = radial_spectrum(crop(F), A, dx_km=dx)
        w = [r["wavelength_km"] for r in spec]
        return dict(
            amp=float(np.mean([r["amplitude_ratio"] for r, x in zip(spec, w) if x <= 60])),
            coh=float(np.mean([r["coherence"] for r, x in zip(spec, w) if x <= 60])),
            sd=float(highpass(F, sigma).std(0)[m].mean() / hpT),
            rmse=float(np.sqrt(np.nanmean((F - Tte)[:, m] ** 2))))

    rows = [("raw model (seed 0)", grid_scores(fill(raws[0], te))),
            ("+ offset correction", grid_scores(Dte[0])),
            ("5-seed det. mean", grid_scores(det_mean_te)),
            ("ensemble member", grid_scores(ens[0])),
            ("ensemble MEAN", grid_scores(emean))]
    print(f"{'field':<24}{'amp<60':>9}{'coh<60':>9}{'sd ratio':>10}{'RMSE':>9}")
    for n, s in rows:
        print(f"{n:<24}{s['amp']:>9.3f}{s['coh']:>9.3f}{s['sd']:>10.3f}{s['rmse']:>9.4f}")

    # ---- station scorecard ------------------------------------------------ #
    times = st.times[te]
    panel = [s for s in load_panel(st)
             if station_obs(s["usaf"], s["wban"], 2023) is not None]
    O = {s["key"]: station_obs(s["usaf"], s["wban"], 2023) for s in panel}

    BINS = [(0, 30), (30, 60), (60, 90)]
    SF = {n: {b: [] for b in BINS}
          for n in ("stations", "AORC", "deterministic", "member")}
    for a in range(len(panel)):
        for b in range(a + 1, len(panel)):
            s1, s2 = panel[a], panel[b]
            d = haversine(s1["lat"], s1["lon"], s2["lat"], s2["lon"])
            bn = next((x for x in BINS if x[0] <= d < x[1]), None)
            if bn is None:
                continue
            o1, o2 = O[s1["key"]], O[s2["key"]]
            common = o1.index.intersection(o2.index).intersection(times)
            if len(common) < 150:
                continue
            ig = times.get_indexer(common)
            SF["stations"][bn].append(
                np.nanvar(o1.reindex(common).values - o2.reindex(common).values))
            for nm, F in (("AORC", Tte), ("deterministic", Dte[0]), ("member", ens[0])):
                SF[nm][bn].append(np.nanvar(F[ig, s1["row"], s1["col"]]
                                            - F[ig, s2["row"], s2["col"]]))
    print(f"\nday-varying structure function, degC^2")
    print(f"{'separation':>12}" + "".join(f"{n:>15}" for n in SF))
    sf_out = {}
    for bn in BINS:
        vals = {n: float(np.mean(SF[n][bn])) for n in SF}
        sf_out[f"{bn[0]}-{bn[1]}km"] = vals
        print(f"{f'{bn[0]}-{bn[1]} km':>12}" + "".join(f"{vals[n]:>15.3f}" for n in SF))

    # Representativeness error, estimated from the structure function itself.
    # A thermometer is a point and a cell is a 100 km^2 average, so a station
    # sees variance no 10 km field contains. At 0-30 km the stations carry
    # 0.411 degC^2 of pair variance against AORC's 0.144; the excess is
    # 2*sigma_rep^2 by definition of a pair difference.
    #
    # This belongs at VERIFICATION, not in the product. Inflating the field
    # until it is calibrated against points would bake point-scale variance
    # into a 10 km grid - which is precisely what the first attempt did, and
    # why its members overshot AORC's structure function while still scoring
    # as under-dispersed.
    b0 = sf_out["0-30km"]
    sigma_rep_global = float(np.sqrt(max(b0["stations"] - b0["AORC"], 0.0) / 2.0))

    # PER STATION, and estimated on 2019-2022 rather than on the year being
    # scored. A single global sigma_rep cannot calibrate 44 sites whose siting
    # differs, and a pooled rank histogram goes U-shaped in exactly that case
    # even when the mean spread is right - which is what the last version was
    # showing. Each station's own point-vs-cell discrepancy is measured
    # against AORC over the training years, so it is out of sample in time and
    # never touches 2023.
    aorc_all = st.to_absolute(st.truth())
    srep = {}
    for sp in panel:
        o = station_obs(sp["usaf"], sp["wban"], 2019)
        parts = [station_obs(sp["usaf"], sp["wban"], y) for y in (2019, 2020, 2021, 2022)]
        parts = [x for x in parts if x is not None and len(x)]
        if not parts:
            srep[sp["key"]] = sigma_rep_global
            continue
        ob = pd.concat(parts).sort_index()
        ob = ob[~ob.index.duplicated()]
        common = st.times.intersection(ob.index)
        if len(common) < 200:
            srep[sp["key"]] = sigma_rep_global
            continue
        ig = st.times.get_indexer(common)
        d = aorc_all[ig, sp["row"], sp["col"]] - ob.reindex(common).values
        srep[sp["key"]] = float(np.nanstd(d))
    vals = np.array(list(srep.values()))
    print(f"\nrepresentativeness error, degC")
    print(f"  global, from the 0-30 km structure function: {sigma_rep_global:.4f}")
    print(f"  per station from 2019-2022 vs AORC: mean {vals.mean():.4f}, "
          f"range {vals.min():.4f}-{vals.max():.4f}")

    rng_v = np.random.default_rng(7)
    rr, ce, cd, rr_raw = [], [], [], []
    for s in panel:
        o = O[s["key"]]
        common = o.index.intersection(times)
        if len(common) < 100:
            continue
        ig = times.get_indexer(common)
        ov = o.reindex(common).values
        e = ens[:, ig, s["row"], s["col"]]
        ev = e + rng_v.standard_normal(e.shape).astype("float32") * srep[s["key"]]
        ce.append(crps(ev, ov))
        cd.append(float(np.mean(np.abs(det_mean_te[ig, s["row"], s["col"]] - ov))))
        rr.append(ranks(ev, ov))
        rr_raw.append(ranks(e, ov))

    def hist(r):
        r = np.concatenate(r)
        h = np.bincount(r, minlength=MEMBERS + 1) / len(r)
        return h, 0.5 * (h[0] + h[-1]) / h[1:-1].mean()

    h, ratio = hist(rr)
    _, ratio_raw = hist(rr_raw)
    flat = 1.0 / (MEMBERS + 1)
    print(f"\ncalibration at {len(ce)} stations")
    print(f"  ensemble CRPS         {np.mean(ce):.4f} degC")
    print(f"  deterministic MAE     {np.mean(cd):.4f} degC")
    print(f"  rank ends/middle, field only        {ratio_raw:.2f}")
    print(f"  rank ends/middle, + representativeness {ratio:.2f}"
          f"   (1.0 = calibrated)")
    print(f"  flat would be {flat:.4f}; ends {h[0]:.4f} / {h[-1]:.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scorecard.json").write_text(json.dumps(
        {"arms": ARMS, "members": int(MEMBERS), "error_model": model,
         "grid": {n: s for n, s in rows}, "structure_function": sf_out,
         "crps": float(np.mean(ce)), "deterministic_mae": float(np.mean(cd)),
         "rank_ends_over_middle": float(ratio),
         "rank_ends_over_middle_field_only": float(ratio_raw),
         "flow_dependent_r": info["r_on_fit"],
         "sigma_rep_global": sigma_rep_global,
         "sigma_rep_per_station": srep}, indent=1))
    import xarray as xr
    ds_out = xr.Dataset(
        {"tmp": (("member", "time", "y", "x"), ens.astype("float32"))},
        coords={"member": np.arange(MEMBERS), "time": st.times[te],
                "y": st.ds["y"].values, "x": st.ds["x"].values},
        attrs={
            "title": "Probabilistic 10 km daily mean temperature, South-Central US",
            "summary": ("DeepSD on AORC, plus a per-day offset correction, plus "
                        "an ensemble perturbation carrying model spread (5 seeds) "
                        "and representation error (offset, scale bands, coarse)."),
            "units": "degC",
            "how_to_use": ("The ENSEMBLE MEAN is the accuracy product. INDIVIDUAL "
                           "MEMBERS are the texture product - each is a plausible "
                           "field with realistic spatial structure, and no member "
                           "is a better point forecast than the mean. The SPREAD "
                           "is the uncertainty product."),
            "spread_excludes": ("Representativeness error. A thermometer is a "
                                "point and a cell is a 100 km^2 average; comparing "
                                "this product to a station requires adding "
                                f"sigma_rep ~ {sigma_rep_global:.3f} degC in "
                                "quadrature. It is deliberately not in the field."),
            "known_limitation": ("Day-varying fine structure correlates with truth "
                                 "at r ~ 0.30. Members have the right amount of "
                                 "texture, not the right placement of it."),
            "seeds": ", ".join(ARMS), "draws_per_seed": DRAWS,
        })
    ds_out["tmp"].attrs["long_name"] = "2 m air temperature, daily mean"
    enc = {"tmp": {"chunks": (1, 32, ds_out.sizes["y"], ds_out.sizes["x"])}}
    ds_out.to_zarr(OUT / "ensemble.zarr", mode="w", consolidated=True, encoding=enc)
    print(f"\nwrote {OUT / 'scorecard.json'}")
    print(f"wrote {OUT / 'ensemble.zarr'}  {ens.shape}  "
          f"{ens.nbytes / 1e6:.0f} MB in memory")


if __name__ == "__main__":
    main()
