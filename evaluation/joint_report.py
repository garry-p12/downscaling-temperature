"""Score the joint temperature + shortwave model against the separate models.

Paper B, question 3 (training/train_joint.py). On the 2023 test year, over the
held-out box and over the training region:

    temperature  RMSE vs AORC:   dynaorc (T only)   vs  jntaorc (joint)
    shortwave    RMSE vs NSRDB:  coarse POWER, jswaorc (S only), jntaorc (joint)

Five seeds per arm, Welch t-test against the separate model. Also writes the
seed-mean test fields (degC, kWh/m2/day absolute) for the joint Mesonet check:
outputs/joint/joint_test.zarr with tmean_jnt, ghi_jnt, ghi_jsw.

Usage:
    python -m evaluation.joint_report --rad <radiation export zarr> --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from data.build_dataset import NO_NORMALIZE, doy_climatology        # noqa: E402
from evaluation.interaction_report import NOISE, SEEDS, _stat, welch  # noqa: E402
from training.train_joint import DYN25, SW_TARGET, build             # noqa: E402


def predict(st, arm, seed, device, tchunk=128):
    """(T, k, H, W) de-normalised anomalies: T in degC, S in kWh/m2/day."""
    ck = torch.load(REPO / "checkpoints" / f"{arm}_s{seed}" / "last.pt", map_location="cpu")
    model = build(arm).to(device).eval()
    model.load_state_dict(ck["model"])
    idx = [st.stored.index(c) for c in DYN25]
    nz, outs = st.nz, []
    for k0 in range(0, st.times.size, tchunk):
        x = st.ds["input"].isel(time=slice(k0, k0 + tchunk), channel_in=idx).values.astype("float32")
        for c, n in enumerate(DYN25):
            if n not in NO_NORMALIZE:
                x[:, c] = nz.transform(f"in::{n}", x[:, c])
        np.nan_to_num(x, copy=False)
        with torch.no_grad():
            outs.append(model(torch.from_numpy(x).to(device)).cpu().numpy())
    o = np.concatenate(outs)
    res = {}
    for k, n in enumerate(ck["estimates"]):
        res[n] = nz.inverse("out::tmp", o[:, k]) if n == "coarse_tmp" \
            else nz.inverse("in::coarse_swdown", o[:, k])
    return res


def rmse(a, b, te, mask):
    return float(np.sqrt(np.nanmean(((a - b)[te][:, mask]) ** 2)))


def main(rad, out_dir, device):
    from evaluation.fields import Store, predict_all

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st = Store("data_store_sc/rad_aorc/dataset.zarr")
    te, hold, train = st.i_test, st.m_hold, st.m_train
    truth_t = st.truth()                                       # anomaly degC
    ch = lambda n: st.ds["input"].isel(channel_in=st.stored.index(n)).values.astype("float32")  # noqa: E731
    truth_s, coarse_s = ch(SW_TARGET), ch("coarse_swdown")
    R = {"T": {}, "S": {}}
    R["S"]["coarse"] = {"rmse_hold": [rmse(coarse_s, truth_s, te, hold)],
                        "rmse_region": [rmse(coarse_s, truth_s, te, train)], "seeds": [0]}
    fields = {"tmean_jnt": [], "ghi_jnt": [], "ghi_jsw": []}
    ix = Store("data_store_sc/ix_aorc/dataset.zarr")
    for seed in SEEDS:
        for arm in ("dynaorc", "jntaorc", "jswaorc"):
            p = REPO / "checkpoints" / f"{arm}_s{seed}" / "last.pt"
            if not p.exists():
                print(f"  {arm}_s{seed}: missing")
                continue
            if arm == "dynaorc":
                pt = predict_all(ix, f"dynaorc_s{seed}", "last", device=device)
                r = R["T"].setdefault("dynaorc", {"rmse_hold": [], "rmse_region": [], "seeds": []})
                r["rmse_hold"].append(rmse(pt, truth_t, te, hold))
                r["rmse_region"].append(rmse(pt, truth_t, te, train))
                r["seeds"].append(seed)
                continue
            pr = predict(st, arm, seed, device)
            if "coarse_tmp" in pr:
                r = R["T"].setdefault(arm, {"rmse_hold": [], "rmse_region": [], "seeds": []})
                r["rmse_hold"].append(rmse(pr["coarse_tmp"], truth_t, te, hold))
                r["rmse_region"].append(rmse(pr["coarse_tmp"], truth_t, te, train))
                r["seeds"].append(seed)
                fields["tmean_jnt"].append(st.to_absolute(pr["coarse_tmp"])[te])
            s = pr["coarse_swdown"]
            r = R["S"].setdefault(arm, {"rmse_hold": [], "rmse_region": [], "seeds": []})
            r["rmse_hold"].append(rmse(s, truth_s, te, hold))
            r["rmse_region"].append(rmse(s, truth_s, te, train))
            r["seeds"].append(seed)
            fields["ghi_jnt" if arm == "jntaorc" else "ghi_jsw"].append(s[te])
            print(f"  {arm}_s{seed}: S hold {r['rmse_hold'][-1]:.4f}", flush=True)
    (out / "raw.json").write_text(json.dumps(R, indent=2))
    write_report(out / "report.md", R)

    # Absolute fields for the Mesonet check: S anomaly + the train-split NSRDB
    # climatology, rebuilt exactly as make_radiation_store built it.
    r = xr.open_zarr(rad).reindex(time=st.times)
    v = r["nsrdb_ghi"].values.astype("float32")
    clim = doy_climatology(v, st.times, st.split == "train", 15)[st.doy][te]
    land = st.land
    data = {}
    for k, lst in fields.items():
        if lst:
            f = np.mean(lst, 0) + (clim if k.startswith("ghi") else 0)
            data[k] = (("time", "y", "x"), np.where(land, f, np.nan).astype("float32"))
    xr.Dataset(data, coords={"time": st.times[te], "y": st.ds.y.values, "x": st.ds.x.values},
               attrs={"crs": "EPSG:5070"}).to_zarr(out / "joint_test.zarr", mode="w")
    print(f"wrote {out / 'report.md'} and joint_test.zarr")


def write_report(path, R):
    L = ["# Joint temperature + shortwave model (Paper B, Q3)\n",
         "DeepSD on the AORC / NSRDB targets, DYN25 inputs, five seeds, 2023 test year.\n",
         "| variable | arm | seeds | RMSE holdout | RMSE training region |", "|---|---|---|---|---|"]
    for var, unit in (("T", "degC"), ("S", "kWh/m2/day")):
        for a, r in R[var].items():
            (m, s), (mr, sr) = _stat(r["rmse_hold"]), _stat(r["rmse_region"])
            L.append(f"| {var} ({unit}) | `{a}` | {len(r['seeds'])} | {m:.4f} ± {s:.4f} | {mr:.4f} ± {sr:.4f} |")
    L.append("")
    for var, ref in (("T", "dynaorc"), ("S", "jswaorc")):
        if ref in R[var] and "jntaorc" in R[var] and len(R[var][ref]["seeds"]) > 1:
            for key in ("rmse_hold", "rmse_region"):
                t, dof, d = welch(R[var][ref][key], R[var]["jntaorc"][key])
                L.append(f"- {var}: `jntaorc` vs `{ref}`, {key}: Δ {d:+.4f} (Welch t = {t:+.2f}, dof {dof:.1f})")
    L += ["", f"Temperature between-seed noise floor: {NOISE['rmse']} degC."]
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rad", required=True)
    ap.add_argument("--out", default="outputs/joint")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.rad, a.out, a.device)
