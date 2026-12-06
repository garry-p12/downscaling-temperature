"""Score the radiation coupling arms: does better radiation buy better temperature?

Three DeepSD arms on the AORC target, five seeds each, identical except for the
shortwave channel (data/make_radiation_store.py):

    dynaorc   coarse_swdown  POWER at 1 deg, bilinear   (the existing dyn arm)
    fswaorc   fine_swdown    downscaled radiation, 10 km (radiation repo)
    nswaorc   nsrdb_swdown   NSRDB: the radiation ceiling, an oracle input

Same scoring as evaluation/interaction_report.py: RMSE against AORC over the
held-out box on test days, with and without the 5.7 offset correction, and the
effective resolution against AORC. Added here: RMSE over the TRAINING region on
test days (the temporal-only cell), because a radiation channel can help
everywhere, not only where the offset correction bites.

Usage:
    python -m evaluation.radiation_coupling_report --out outputs/radiation_coupling
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from evaluation.interaction_report import NOISE, SEEDS, _stat, welch   # noqa: E402

ARMS = [
    ("dynaorc", "ix_aorc", "coarse POWER shortwave (1 deg, bilinear)"),
    ("fswaorc", "rad_aorc", "downscaled shortwave (10 km, radiation repo)"),
    ("nswaorc", "rad_aorc", "NSRDB shortwave (oracle)"),
]


def main(out_dir, ckpt, k, seeds, device):
    from evaluation.fields import Store, predict_all
    from evaluation.offset_correction import ridge_fit_predict, subregion_means
    from evaluation.spectral import effective_resolution, radial_spectrum

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stores = {s: Store(f"data_store_sc/{s}/dataset.zarr") for s in {a[1] for a in ARMS}}
    results = {}
    for arm, sname, label in ARMS:
        st = stores[sname]
        te, hold, train = st.i_test, st.m_hold, st.m_train
        i0, i1, j0, j1 = st.box
        truth = st.to_absolute(st.truth())
        per = {k_: [] for k_ in ("rmse", "rmse_corr", "rmse_region", "eff_res", "amp60", "coh60")}
        present = []
        for seed in seeds:
            name = f"{arm}_s{seed}"
            if not (REPO / "checkpoints" / name / f"{ckpt}.pt").exists():
                print(f"  {name}: no {ckpt}.pt, skipping")
                continue
            present.append(seed)
            anom = predict_all(st, name, ckpt, device=device)
            pred = st.to_absolute(anom)
            per["rmse"].append(float(np.sqrt(((pred - truth)[te][:, hold] ** 2).mean())))
            per["rmse_region"].append(float(np.sqrt(np.nanmean(((pred - truth)[te][:, train] ** 2)))))
            resid = st.truth() - anom
            X = subregion_means(resid, st.m_train, *st.shape, k=k)
            est = ridge_fit_predict(X, resid[:, hold].mean(1), st.i_train)
            corr = pred + est[:, None, None]
            per["rmse_corr"].append(float(np.sqrt(((corr - truth)[te][:, hold] ** 2).mean())))
            p = pred[te][:, i0:i1, j0:j1]
            a = truth[te][:, i0:i1, j0:j1]
            rows = radial_spectrum(p - p.mean((1, 2))[:, None, None],
                                   a - a.mean((1, 2))[:, None, None], dx_km=st.dx_km)
            fine = [r for r in rows if r["wavelength_km"] <= 60]
            per["eff_res"].append(effective_resolution(rows) or float("nan"))
            per["amp60"].append(float(np.mean([r["amplitude_ratio"] for r in fine])))
            per["coh60"].append(float(np.mean([r["coherence"] for r in fine])))
            print(f"  {name}: holdout {per['rmse'][-1]:.4f} -> {per['rmse_corr'][-1]:.4f} | "
                  f"region {per['rmse_region'][-1]:.4f} | eff res {per['eff_res'][-1]:.0f} km",
                  flush=True)
        if present:
            results[arm] = {"store": sname, "label": label, "seeds": present, **per}
    (out / "raw.json").write_text(json.dumps(results, indent=2))
    write_report(out / "report.md", results, ckpt, k)
    print(f"\nwrote {out / 'report.md'}")


def write_report(path, R, ckpt, k):
    L = [f"# Radiation coupling: shortwave input to temperature downscaling ({ckpt}.pt)\n",
         "DeepSD, AORC target, five seeds per arm. Arms differ ONLY in the shortwave",
         "channel. Scored against AORC on the 2023 test year.\n",
         "| arm | shortwave input | seeds | RMSE holdout | + offset corr (k=%d) | RMSE training region |" % k,
         "|---|---|---|---|---|---|"]
    for a, r in R.items():
        (m, s), (mc, sc), (mr, sr) = _stat(r["rmse"]), _stat(r["rmse_corr"]), _stat(r["rmse_region"])
        L.append(f"| `{a}` | {r['label']} | {len(r['seeds'])} | {m:.4f} ± {s:.4f} "
                 f"| {mc:.4f} ± {sc:.4f} | {mr:.4f} ± {sr:.4f} |")
    if "dynaorc" in R:
        L.append("")
        for a in [x for x in R if x != "dynaorc"]:
            for key, lab in (("rmse", "holdout"), ("rmse_corr", "holdout, offset-corrected"),
                             ("rmse_region", "training region")):
                t, dof, d = welch(R["dynaorc"][key], R[a][key])
                verdict = ("below the between-seed noise floor" if abs(d) < NOISE["rmse"]
                           else f"{abs(d) / NOISE['rmse']:.1f}x the noise floor")
                L.append(f"- `{a}` vs `dynaorc`, {lab}: ΔRMSE {d:+.4f} "
                         f"(Welch t = {t:+.2f}, dof {dof:.1f}) — {verdict}")
    L += ["\n## Effective resolution and fine-scale skill (vs AORC, holdout box)\n",
          "| arm | eff. res. (km) | amplitude <60 km | coherence <60 km |", "|---|---|---|---|"]
    for a, r in R.items():
        (e, es), (am, _), (ch, chs) = _stat(r["eff_res"]), _stat(r["amp60"]), _stat(r["coh60"])
        L.append(f"| `{a}` | {e:.0f} ± {es:.0f} | {am:.3f} | {ch:.3f} ± {chs:.3f} |")
    L += ["\n---\n", f"Between-seed RMSE noise floor: {NOISE['rmse']}.",
          "`nswaorc` uses NSRDB as an input and is an oracle for radiation, not a",
          "deployable product: it bounds what better radiation can buy.\n"]
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="outputs/radiation_coupling")
    ap.add_argument("--ckpt", default="last", choices=["best", "last"])
    ap.add_argument("-k", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    main(a.out, a.ckpt, a.k, a.seeds, a.device)
