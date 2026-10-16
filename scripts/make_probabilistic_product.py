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
from evaluation.stochastic import (crps, fit_error_model,       # noqa: E402
                                   make_full_ensemble, ranks)

ARM = "aorc_s1337"
MEMBERS = 25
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
    raw = st.to_absolute(predict_all(st, ARM, "last"))

    # ---- layer 2: the offset correction --------------------------------- #
    # Fitted on the TRAINING region's block means, on training days only, so
    # every test-day estimate is out of sample in both space and time.
    resid_anom = st.truth() - predict_all(st, ARM, "last")
    X = subregion_means(resid_anom, st.m_train, *st.shape, k=6, dx_km=dx)
    target = resid_anom[:, hold].mean(1)
    est = ridge_fit_predict(X, target, tr)
    det = raw + est[:, None, None]

    def fill(F, idx):
        g = F[idx].copy()
        return np.where(np.isfinite(g), g,
                        np.nanmean(np.where(land, g, np.nan),
                                   axis=(1, 2))[:, None, None])

    Dtr, Ttr = fill(det, tr), fill(truth, tr)
    Dte, Tte = fill(det, te), fill(truth, te)

    # ---- layer 3: the error model and the ensemble ----------------------- #
    model = fit_error_model(Dtr, Ttr, hold, dx)

    # Spread calibration on the VALIDATION split (2022), which is neither the
    # days the error model was fitted on nor the days it is scored on.
    #
    # Fitting the error model on training days understates it: the ridge that
    # produces the offset correction was itself fitted there, so its residual
    # is in-sample and too small. Left uncorrected the ensemble came out
    # several times under-dispersed for a reason that has nothing to do with
    # the spatial structure being modelled. One scalar, estimated out of
    # sample in time, fixes the level without touching the shape.
    va = np.where(st.split == "val")[0]
    Dva, Tva = fill(det, va), fill(truth, va)
    resid_va_sd = float(np.nanstd((Tva - Dva)[:, hold]))
    model_sd = float(np.sqrt(model["offset_sd"] ** 2
                             + sum(x ** 2 for x in model["band_sds"])
                             + model["coarse_sd"] ** 2))
    infl = resid_va_sd / model_sd if model_sd > 0 else 1.0
    model = {**model,
             "offset_sd": model["offset_sd"] * infl,
             "band_sds": [x * infl for x in model["band_sds"]],
             "coarse_sd": model["coarse_sd"] * infl,
             "inflation": infl}
    print(f"spread calibration on {len(va)} validation days: "
          f"residual sd {resid_va_sd:.4f} vs model {model_sd:.4f} "
          f"-> inflate x{infl:.3f}\n")
    print(f"error model, fitted on {len(tr)} train days over held-out cells:")
    print(f"  uniform daily offset sd {model['offset_sd']:.4f} degC")
    print(f"  band sds   " + "  ".join(f"{s:.4f}" for s in model["band_sds"]))
    print(f"  coarse sd  {model['coarse_sd']:.4f}\n")

    ens = make_full_ensemble(Dte, model, dx, MEMBERS, seed=1337)
    emean = ens.mean(0)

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

    rows = [("raw model", grid_scores(fill(raw, te))),
            ("+ offset correction", grid_scores(Dte)),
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
            for nm, F in (("AORC", Tte), ("deterministic", Dte), ("member", ens[0])):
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
    sigma_rep = float(np.sqrt(max(b0["stations"] - b0["AORC"], 0.0) / 2.0))
    print(f"\nrepresentativeness error from the 0-30 km bin: "
          f"sigma_rep = {sigma_rep:.4f} degC")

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
        ev = e + rng_v.standard_normal(e.shape).astype("float32") * sigma_rep
        ce.append(crps(ev, ov))
        cd.append(float(np.mean(np.abs(Dte[ig, s["row"], s["col"]] - ov))))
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
        {"arm": ARM, "members": MEMBERS, "error_model": model,
         "grid": {n: s for n, s in rows}, "structure_function": sf_out,
         "crps": float(np.mean(ce)), "deterministic_mae": float(np.mean(cd)),
         "rank_ends_over_middle": float(ratio),
         "rank_ends_over_middle_field_only": float(ratio_raw),
         "sigma_rep": sigma_rep}, indent=1))
    print(f"\nwrote {OUT / 'scorecard.json'}")


if __name__ == "__main__":
    main()
