"""Score the diffusion ensemble against the cheap incumbent.

evaluation/stochastic.py produces a calibrated ensemble by injecting noise
with the residual's measured spectrum - a few CPU hours, no training. The
diffusion model is only worth its GPU time if it beats that, so both are
scored here on identical metrics and the comparison is printed side by side.

Judged the way a probabilistic product has to be judged, with each property
measured on the object that carries it:

    MEMBERS         texture - amplitude, coherence, fine-scale sd ratio
    ENSEMBLE MEAN   accuracy - RMSE, coherence
    ENSEMBLE        calibration - CRPS and the rank histogram at stations
    STATION PAIRS   the observational structure function, which is the only
                    texture check that does not lean on a gridded product

Usage:
    python scripts/score_diffusion.py
    python scripts/score_diffusion.py --ens outputs/diffusion/ensemble_test_leaky.npy

The --ens form exists to price the holdout leak. The first run took its loss
over whole patches, so it trained on the 1295 cells it was scored on; that
ensemble is kept as ensemble_test_leaky.npy rather than deleted, because the
difference between the two is the only honest measurement of what the leak was
worth - and texture metrics are exactly where a leak flatters a model most.
"""
from __future__ import annotations

import argparse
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

from evaluation.fields import Store, highpass                  # noqa: E402
from evaluation.spectral import radial_spectrum                # noqa: E402
from evaluation.station_panel import CACHE, MIN_HOURS, load_panel  # noqa: E402
from evaluation.stochastic import crps, ranks                  # noqa: E402

ENS = REPO / "outputs" / "diffusion" / "ensemble_test.npy"
CUT_KM = 60.0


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


def main(ens_path=None, out_path=None):
    ens_path = Path(ens_path) if ens_path else ENS
    print(f"scoring {ens_path.name}")
    ens = np.load(ens_path)
    st = Store("data_store_sc/aorc/dataset.zarr", cfg_name="configs/data_sc_aorc.yaml")
    # train_diffusion writes members in ANOMALY space (it models the residual
    # about a deterministic anomaly field). Truth here is absolute, so the
    # climatology has to be added back. Without this the RMSE comes out around
    # 20 degC - the magnitude of the seasonal cycle - while the structure
    # function looks fine, because a per-cell constant cancels in a variance
    # taken over time.
    te, land, hold = st.i_test, st.land, st.m_hold
    clim = st.clim[st.doy[te]]
    # clim is NaN off land, and a Gaussian high-pass spreads NaN out to
    # 4*sigma - past the rim - so it has to be filled, not just masked.
    clim = np.where(np.isfinite(clim), clim,
                    np.nanmean(np.where(land, clim, np.nan),
                               axis=(1, 2))[:, None, None])
    ens = ens + clim[None]
    i0, i1, j0, j1 = st.box
    sigma = st.sigma_cells(CUT_KM)
    rim = max(2, int(np.ceil(3 * sigma)))
    fine = land.copy()
    fine[:rim] = False; fine[-rim:] = False
    fine[:, :rim] = False; fine[:, -rim:] = False
    m = hold & fine & land
    print(f"diffusion ensemble {ens.shape}")

    truth = st.to_absolute(st.truth())
    T = np.where(np.isfinite(truth[te]), truth[te],
                 np.nanmean(np.where(land, truth[te], np.nan),
                            axis=(1, 2))[:, None, None])
    emean = ens.mean(0)
    crop = lambda f: f[:, i0:i1, j0:j1] - f[:, i0:i1, j0:j1].mean((1, 2))[:, None, None]
    A = crop(T)
    hpT = highpass(T, sigma).std(0)[m].mean()

    curves = {}

    def grid(F, name=None):
        spec = radial_spectrum(crop(F), A, dx_km=st.dx_km)
        if name:
            curves[name] = [{k: float(r[k]) for k in
                             ("wavelength_km", "amplitude_ratio", "coherence")}
                            for r in spec]
        w = [r["wavelength_km"] for r in spec]
        return dict(
            amp=float(np.mean([r["amplitude_ratio"] for r, x in zip(spec, w) if x <= CUT_KM])),
            coh=float(np.mean([r["coherence"] for r, x in zip(spec, w) if x <= CUT_KM])),
            sd=float(highpass(F, sigma).std(0)[m].mean() / hpT),
            rmse=float(np.sqrt(np.nanmean((F - T)[:, m] ** 2))))

    rows = [("diffusion member", grid(ens[0], "member")),
            ("diffusion MEAN", grid(emean, "mean"))]
    print(f"\n{'field':<22}{'amp<60':>9}{'coh<60':>9}{'sd ratio':>10}{'RMSE':>9}")
    for n, s in rows:
        print(f"{n:<22}{s['amp']:>9.3f}{s['coh']:>9.3f}{s['sd']:>10.3f}{s['rmse']:>9.4f}")

    # ---- stations: structure function and calibration ---------------------- #
    times = st.times[te]
    panel = [s for s in load_panel(st)
             if station_obs(s["usaf"], s["wban"], 2023) is not None]
    O = {s["key"]: station_obs(s["usaf"], s["wban"], 2023) for s in panel}
    BINS = [(0, 30), (30, 60), (60, 90)]
    SF = {n: {b: [] for b in BINS} for n in ("stations", "AORC", "member")}
    for a in range(len(panel)):
        for b in range(a + 1, len(panel)):
            s1, s2 = panel[a], panel[b]
            d = hav(s1["lat"], s1["lon"], s2["lat"], s2["lon"])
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
            for nm, F in (("AORC", T), ("member", ens[0])):
                SF[nm][bn].append(np.nanvar(F[ig, s1["row"], s1["col"]]
                                            - F[ig, s2["row"], s2["col"]]))
    print(f"\nday-varying structure function (degC^2)")
    print(f"{'separation':>12}{'stations':>11}{'AORC':>9}{'diffusion':>11}")
    sf_out = {}
    for bn in BINS:
        v = {n: float(np.mean(SF[n][bn])) for n in SF}
        sf_out[f"{bn[0]}-{bn[1]}km"] = v
        print(f"{f'{bn[0]}-{bn[1]} km':>12}{v['stations']:>11.3f}"
              f"{v['AORC']:>9.3f}{v['member']:>11.3f}")

    sc = json.loads((REPO / "outputs/product/scorecard.json").read_text())
    srep = sc["sigma_rep_per_station"]
    rng = np.random.default_rng(7)
    ce, cd, rr = [], [], []
    for s in panel:
        o = O[s["key"]]
        common = o.index.intersection(times)
        if len(common) < 100:
            continue
        ig = times.get_indexer(common)
        ov = o.reindex(common).values
        e = ens[:, ig, s["row"], s["col"]]
        ev = e + rng.standard_normal(e.shape).astype("float32") * srep.get(
            s["key"], sc["sigma_rep_global"])
        ce.append(crps(ev, ov))
        cd.append(float(np.mean(np.abs(emean[ig, s["row"], s["col"]] - ov))))
        rr.append(ranks(ev, ov))
    rr = np.concatenate(rr)
    M = ens.shape[0]
    h = np.bincount(rr, minlength=M + 1) / len(rr)
    ratio = 0.5 * (h[0] + h[-1]) / h[1:-1].mean()

    print(f"\n{'':<34}{'diffusion':>12}{'spectral noise':>16}")
    cmp = [("CRPS at stations (degC)", float(np.mean(ce)), sc["crps"]),
           ("rank ends/middle (1.0 ideal)", float(ratio), sc["rank_ends_over_middle"]),
           ("member sd ratio", rows[0][1]["sd"],
            sc["grid"]["ensemble member"]["sd"]),
           ("member amp<60", rows[0][1]["amp"],
            sc["grid"]["ensemble member"]["amp"]),
           ("ensemble-mean RMSE (degC)", rows[1][1]["rmse"],
            sc["grid"]["ensemble MEAN"]["rmse"]),
           ("SF 0-30 km (AORC 0.144)", sf_out["0-30km"]["member"],
            sc["structure_function"]["0-30km"]["member"])]
    for n, a, b in cmp:
        print(f"{n:<34}{a:>12.4f}{b:>16.4f}")

    out = (Path(out_path) if out_path
           else ens_path.with_name(
               ens_path.stem.replace("ensemble_test", "scorecard") + ".json"))
    out.write_text(json.dumps(
        {"grid": {n: s for n, s in rows}, "structure_function": sf_out,
         "spectrum": curves,
         # The rank histogram itself, so the calibration panel plots the shape
         # rather than the single ends/middle ratio summarising it.
         "rank_hist": [float(x) for x in h], "members": int(M),
         "crps": float(np.mean(ce)), "mean_mae": float(np.mean(cd)),
         "rank_ends_over_middle": float(ratio),
         "incumbent": {"crps": sc["crps"],
                       "rank": sc["rank_ends_over_middle"]}}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ens", default=None,
                    help="ensemble .npy to score (default: the masked-loss run)")
    ap.add_argument("--out", default=None,
                    help="scorecard path (default: derived from --ens)")
    a = ap.parse_args()
    main(a.ens, a.out)
