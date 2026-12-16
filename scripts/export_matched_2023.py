"""Export 2023 daily temperature and wind fields for the matched product set.

The matched set puts the four downscaled variables (temperature, radiation,
precipitation, wind) on one EPSG:5070 grid per resolution, for one year (2023)
that none of the models trained on. This script writes the temperature and
wind halves; the radiation and precipitation projects export their own, and
downscaling-radiation/evaluation/matched_set.py assembles all four.

What each field is (the best model at that grid, as reported):

  tmp 10 km  aorc_s{1337,7,42,2024,31337}: per-seed prediction + per-seed
             offset ridge, then the 5-seed mean (the deterministic product of
             outputs/product/scorecard.json, "5-seed det. mean", 0.7047).
  tmp 5/1 km 5km_s* / 1km_s* (3 seeds), the same construction
             (scripts/resolution_skill.py, export_resolution_fields.py).
  ws 10 km   honucal3: U-Net LO + same-day ISD stations + calibrated residual
             diffusion. Mean over both station folds x 25 members, plus the
             w10o0as climatology. Both folds together use all 42 holdout
             stations as inputs, so withheld-ISD scoring inside the box no
             longer applies to this field. The member spread is kept.
  ws 5/1 km  w5_L_s* (5 seeds) / w1_L_s* (3 seeds): DeepSD on the ladder set,
             no stations, offset-corrected seed mean (scripts/wind_suite.py).

Every file also carries AORC for 2023 (the target), the land and holdout
masks, the cell-centre x/y, and the holdout RMSE printed at the end.

Usage (Vista; 1 km needs a compute node, wind 1 km a GPU):
    DOWNSCALE_DEVICE=cuda python scripts/export_matched_2023.py --only tmp10 ws10
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation.fields import Store, predict_all                 # noqa: E402
from evaluation.offset_correction import (ridge_fit_predict,     # noqa: E402
                                          subregion_means)

S3 = (1337, 7, 42)
S5 = (1337, 7, 42, 2024, 31337)
# key -> (config, store, checkpoint prefix, seeds)
DET = {
    "tmp10": ("configs/data_sc_aorc.yaml", "data_store_sc/aorc/dataset.zarr", "aorc", S5),
    "tmp5": ("configs/data_sc_5km.yaml", "data_store_sc/km5/dataset.zarr", "5km", S3),
    "tmp1": ("configs/data_sc_1km.yaml", "data_store_sc/km1/dataset.zarr", "1km", S3),
    "ws5": ("configs/data_sc_wind5.yaml", "data_store_sc/wind5/dataset.zarr", "w5_L", S5),
    "ws1": ("configs/data_sc_wind1.yaml", "/scratch/11755/gurup12/wind_km1/dataset.zarr", "w1_L", S3),
}
HONU = ("configs/data_sc_wind_obs_f0.yaml", "data_store_sc/wind_var/w10o0as/dataset.zarr")
HONU_FILES = ["outputs/wind/diffusion/honucal3_w10o%das_test.npy" % f for f in (0, 1)]


def _coords(st: Store):
    x = st.ds["x"].values if "x" in st.ds else np.arange(st.shape[1])
    y = st.ds["y"].values if "y" in st.ds else np.arange(st.shape[0])
    return x.astype("float64"), y.astype("float64")


def _base(st: Store, te) -> dict:
    x, y = _coords(st)
    truth = st.truth(absolute=True)[te].astype("float32")
    truth[:, ~st.land] = np.nan
    return {"x": x, "y": y, "land": st.land, "hold": st.m_hold, "box": np.array(st.box),
            "dx_km": st.dx_km, "time": np.array([str(t)[:10] for t in st.times[te]]),
            "aorc": truth}


def det_field(key: str, device: str | None) -> dict:
    cfg, store, prefix, seeds = DET[key]
    # The store path is part of predict_all's cache key, so pass it exactly as
    # resolution_skill.py / wind_suite.py do (relative to the repo, run from the
    # repo root); an absolute path misses every cached seed and re-infers on CPU.
    st = Store(store, cfg_name=cfg)
    tr, te, hold = st.i_train, st.i_test, st.m_hold
    arms = ["%s_s%d" % (prefix, s) for s in seeds
            if (REPO / "checkpoints" / ("%s_s%d" % (prefix, s)) / "last.pt").exists()]
    if len(arms) != len(seeds):
        print("  %s: only %s of %d seeds have checkpoints" % (key, arms, len(seeds)), flush=True)
    truth_anom = st.truth()
    det = None
    for a in arms:
        # 1 km wind was never cached (6.7 GB per seed); everything else hits .field_cache.
        pa = predict_all(st, a, "last", device=device, use_cache=(key != "ws1"))
        anom = truth_anom - pa
        X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=st.dx_km)
        est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
        d = (st.to_absolute(pa) + est[:, None, None])[te].astype("float32")
        det = d if det is None else det + d
        del pa, anom, X, d
        print("  %s: %s done" % (key, a), flush=True)
    det /= len(arms)
    det[:, ~st.land] = np.nan
    rec = _base(st, te)
    rec.update(field=det, arms=np.array(arms),
               method="offset-corrected %d-seed mean of %s_s*" % (len(arms), prefix))
    return rec


def honu_field() -> dict:
    cfg, store = HONU
    st = Store(store, cfg_name=cfg)
    te = st.i_test
    clim = st.clim[st.doy[te]].astype("float32")                      # (365, H, W)
    n, s1, s2 = 0, None, None
    for f in HONU_FILES:
        m = np.load(REPO / f, mmap_mode="r")                         # (25, 365, H, W) anomaly m/s
        assert m.shape[1] == te.size, (f, m.shape, te.size)
        for k in range(m.shape[0]):
            v = np.clip(np.asarray(m[k], "float64") + clim, 0, None)   # speeds are non-negative
            s1 = v if s1 is None else s1 + v
            s2 = v * v if s2 is None else s2 + v * v
            n += 1
    mean = (s1 / n).astype("float32")
    sd = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0)).astype("float32")
    mean[:, ~st.land] = np.nan
    sd[:, ~st.land] = np.nan
    rec = _base(st, te)
    rec.update(field=mean, spread=sd, arms=np.array(["honucal3_w10o0as", "honucal3_w10o1as"]),
               method="honucal3: mean of 2 station folds x 25 calibrated diffusion members (clipped at 0) + w10o0as climatology")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/matched")
    ap.add_argument("--only", nargs="+", default=None,
                    choices=["tmp10", "tmp5", "tmp1", "ws10", "ws5", "ws1"])
    a = ap.parse_args()
    os.chdir(REPO)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    device = os.environ.get("DOWNSCALE_DEVICE")
    for key in a.only or ["tmp10", "tmp5", "ws10", "ws5", "tmp1", "ws1"]:
        print("[matched] %s" % key, flush=True)
        rec = honu_field() if key == "ws10" else det_field(key, device)
        f, t, h = rec["field"], rec["aorc"], rec["hold"]
        rmse = float(np.sqrt(np.nanmean((f - t)[:, h] ** 2)))
        rec["holdout_rmse_vs_aorc"] = rmse
        np.savez(out / ("%s_2023.npz" % key), **rec)
        print("[matched] %s shape %s holdout RMSE vs AORC %.4f -> %s"
              % (key, f.shape, rmse, out / ("%s_2023.npz" % key)), flush=True)


if __name__ == "__main__":
    main()
