"""Export daily-mean temperature fields for the joint Mesonet check (Paper B, Q2).

Writes one zarr on the 10 km grid, (time, y, x), degC, for the requested split:

    tmean_aorc     the AORC target
    tmean_coarse   POWER 1 deg, bilinear (the baseline every arm starts from)
    tmean_<arm>    seed-mean DeepSD output for each arm, e.g. dynaorc, fswaorc

The radiation side of the pair comes from the radiation repo's
evaluation/export_fields.py on the same grid; downscaling-radiation's
evaluation/mesonet_joint.py samples both at the station cells.

Usage (Vista, after the radiation coupling runs have trained):
    python -m evaluation.export_joint_fields --out outputs/joint/tmean_2023.zarr \\
        --arm dynaorc:ix_aorc --arm fswaorc:rad_aorc --device cuda
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import xarray as xr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SEEDS = (1337, 7, 42, 2024, 31337)


def main(out, arms, split, ckpt, device):
    from evaluation.fields import Store, predict_all

    stores, fields, base = {}, {}, None
    for spec in arms:
        arm, sname = spec.split(":")
        st = stores.setdefault(sname, Store(f"data_store_sc/{sname}/dataset.zarr"))
        sel = np.where(st.split == split)[0]
        if base is None:
            base = st, sel
            fields["tmean_aorc"] = st.to_absolute(st.truth())[sel]
            fields["tmean_coarse"] = st.coarse(absolute=True)[sel]
        preds = []
        for seed in SEEDS:
            name = f"{arm}_s{seed}"
            if not (REPO / "checkpoints" / name / f"{ckpt}.pt").exists():
                print(f"  {name}: missing, skipped")
                continue
            preds.append(st.to_absolute(predict_all(st, name, ckpt, device=device))[sel])
            print(f"  {name}: done", flush=True)
        if preds:
            fields[f"tmean_{arm}"] = np.mean(preds, 0)
            print(f"[joint] {arm}: {len(preds)} seeds", flush=True)
    st, sel = base
    land = st.land
    ds = xr.Dataset({k: (("time", "y", "x"), np.where(land, v, np.nan).astype("float32"))
                     for k, v in fields.items()},
                    coords={"time": st.times[sel], "y": st.ds.y.values, "x": st.ds.x.values},
                    attrs={"crs": st.cfg["grid"].get("target_crs", "EPSG:5070"),
                           "units": "degC", "split": split, "ckpt": ckpt})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(out, mode="w")
    print(f"[joint] wrote {out}: {list(fields)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", action="append", required=True, help="arm:store, e.g. dynaorc:ix_aorc")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="last", choices=["best", "last"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.out, a.arm, a.split, a.ckpt, a.device)
