"""Leave-one-region-out: do the structural claims reproduce off Austin?

Every trained model in this project holds out the same Austin box, so every
structural claim is potentially a claim about Austin. This retrains the same
architecture with the holdout moved to three contrasting regions - the
roughest and highest ground, the flattest and only coastal ground, and
moderate plains - and re-measures the quantities the thesis rests on.

WHAT HAS TO REPRODUCE, AND WHAT IT WOULD MEAN IF IT DID NOT

    static pattern r        The terrain-locked half the model reproduces at
                            r = 0.906 over Austin. If this is much lower
                            elsewhere, the model is exploiting Hill Country
                            terrain specifically rather than terrain.
    day-varying r           ~0.30 over Austin, and stuck there under every
                            intervention. If it is high somewhere else, the
                            ceiling is regional and not a property of the
                            problem.
    amplitude / coherence   0.745 / 0.692 below 60 km over Austin. The
                            decoupling thesis needs the PATTERN - damped
                            amplitude with moderate coherence - not the exact
                            values.
    error budget            50.8 / 2.8 / 46.4 over Austin. The offset share
                            is a product-to-product bias and should be
                            broadly regional-invariant; the static share
                            should track how much terrain a box contains.
    offset recovery         ~91% of the oracle. This is the largest practical
                            result in the project and the one most worth
                            knowing is not Austin-specific.

No store rebuild is involved: the holdout is applied from the data config at
train and evaluation time, so only the config differs between regions.

Usage:
    python scripts/loro_report.py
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

from evaluation.fields import (Store, cellwise_corr,              # noqa: E402
                               decompose, highpass, predict_all)
from evaluation.offset_correction import (ridge_fit_predict,      # noqa: E402
                                          subregion_means)
from evaluation.spectral import radial_spectrum                   # noqa: E402

OUT = REPO / "outputs" / "loro"
ZARR = "data_store_sc/aorc/dataset.zarr"
CUT_KM = 60.0
SEEDS = (1337, 7)

REGIONS = [
    ("austin", "configs/data_sc_aorc.yaml", "aorc"),
    ("west", "configs/data_sc_aorc_west.yaml", "loro_west"),
    ("coast", "configs/data_sc_aorc_coast.yaml", "loro_coast"),
    ("north", "configs/data_sc_aorc_north.yaml", "loro_north"),
]


def corr(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 2 else np.nan


def one(tag, cfg, prefix):
    arms = [f"{prefix}_s{s}" for s in SEEDS]
    arms = [a for a in arms if (REPO / "checkpoints" / a / "last.pt").exists()]
    if not arms:
        print(f"  {tag}: no checkpoints matching {prefix}_s*, skipping")
        return None

    st = Store(ZARR, cfg_name=cfg)
    tr, te, hold, land = st.i_train, st.i_test, st.m_hold, st.land
    dx, (i0, i1, j0, j1) = st.dx_km, st.box
    truth = st.to_absolute(st.truth())
    fill = lambda G: np.where(
        np.isfinite(G), G,
        np.nanmean(np.where(land, G, np.nan), axis=(1, 2))[:, None, None])

    raw_te, det_te = None, None
    for a in arms:
        pa = predict_all(st, a, "last")
        anom = st.truth() - pa
        X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=dx)
        est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
        r = st.to_absolute(pa)[te].astype("float32")
        d = r + est[te, None, None]
        raw_te = r if raw_te is None else raw_te + r
        det_te = d if det_te is None else det_te + d
        del pa, anom
    raw_te = fill(raw_te / len(arms))
    det_te = fill(det_te / len(arms))
    T = fill(truth[te])

    rms = lambda e: float(np.sqrt(np.nanmean(e[:, hold] ** 2)))
    raw_rmse, det_rmse = rms(raw_te - T), rms(det_te - T)

    # Oracle: the RMSE if that day's uniform offset were known exactly.
    resid = raw_te - T
    dev = resid - resid[:, hold].mean(1)[:, None, None]
    oracle = float(np.sqrt(np.nanmean(dev[:, hold] ** 2)))
    recov = (raw_rmse - det_rmse) / max(raw_rmse - oracle, 1e-9)

    _, _, _, shares = decompose(resid, hold)

    sig = st.sigma_cells(CUT_KM)
    rim = max(2, int(np.ceil(3 * sig)))
    m = hold & land
    m[:rim] = False; m[-rim:] = False
    m[:, :rim] = False; m[:, -rim:] = False
    hT, hP = highpass(T, sig), highpass(det_te, sig)
    static_r = corr(hT.mean(0)[m], hP.mean(0)[m])
    # Per CELL over time, then averaged over cells - the statistic the rest of
    # this project uses (scripts/tmin_model_skill.py), and the one that asks
    # the question the interaction ceiling asks: can the model track the
    # day-to-day variation AT A PLACE.
    #
    # Not a pooled correlation over all (day, cell) pairs. Pooling includes
    # between-cell variance and reads 0.47 over Austin where this reads 0.30;
    # a per-day spatial correlation averaged over days reads 0.42. Three
    # different numbers for three different questions, and only this one is
    # comparable with the figures already in the record.
    day_r = float(np.nanmean(
        cellwise_corr(hP - hP.mean(0), hT - hT.mean(0), m)[m]))
    sd_ratio = float(hP.std(0)[m].mean() / hT.std(0)[m].mean())

    crop = lambda G: (G[:, i0:i1, j0:j1]
                      - G[:, i0:i1, j0:j1].mean((1, 2))[:, None, None])
    spec = radial_spectrum(crop(det_te), crop(T), dx_km=dx)
    band = [r for r in spec if r["wavelength_km"] <= CUT_KM]
    amp = float(np.mean([r["amplitude_ratio"] for r in band]))
    coh = float(np.mean([r["coherence"] for r in band]))

    print(f"  {tag}: {len(arms)} seed(s), {int(hold.sum())} held-out cells")
    return dict(tag=tag, seeds=len(arms), cells=int(hold.sum()),
                raw_rmse=raw_rmse, det_rmse=det_rmse, oracle=oracle,
                recovery=float(recov), static_r=static_r, day_r=day_r,
                sd_ratio=sd_ratio, amp=amp, coh=coh,
                truth_fine_sd=float(hT.std(0)[m].mean()),
                offset=float(shares["offset"]),
                static=float(shares["static"]),
                remainder=float(shares["remainder"]))


def main():
    rows = [r for r in (one(*g) for g in REGIONS) if r]
    if not rows:
        print("nothing trained yet"); return

    print(f"\n{'region':<8}{'cells':>7}{'static r':>10}{'day r':>8}"
          f"{'amp<60':>8}{'coh<60':>8}{'sd ratio':>10}{'truth fine sd':>15}")
    for r in rows:
        print(f"{r['tag']:<8}{r['cells']:>7}{r['static_r']:>10.3f}"
              f"{r['day_r']:>8.3f}{r['amp']:>8.3f}{r['coh']:>8.3f}"
              f"{r['sd_ratio']:>10.3f}{r['truth_fine_sd']:>15.4f}")

    print(f"\n{'region':<8}{'offset %':>10}{'static %':>10}{'remain %':>10}"
          f"{'raw RMSE':>10}{'oracle':>9}{'corrected':>11}{'recovery':>10}")
    for r in rows:
        print(f"{r['tag']:<8}{100*r['offset']:>10.1f}{100*r['static']:>10.1f}"
              f"{100*r['remainder']:>10.1f}{r['raw_rmse']:>10.4f}"
              f"{r['oracle']:>9.4f}{r['det_rmse']:>11.4f}"
              f"{100*r['recovery']:>9.1f}%")

    print(f"\nRMSE columns are NOT comparable between rows: each region is a "
          f"different\nset of cells with its own difficulty. The ratios - "
          f"recovery, correlations,\namplitude and coherence - are what "
          f"transfers.")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "loro.json").write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {OUT / 'loro.json'}")


if __name__ == "__main__":
    main()
