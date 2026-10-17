"""Train the residual diffusion model, and sample an ensemble from it.

This is the proposal's fourth AI method (diffusion; flow matching is the
fifth and shares this conditioning setup). It is deliberately posed as a
challenger to a cheap incumbent rather than as the method:

    evaluation/stochastic.py already produces a calibrated ensemble by
    injecting noise with the residual's measured spectrum, for a few CPU
    hours. It reaches 92% of AORC's observed short-range structure, CRPS 25%
    better than the deterministic MAE, and spread-skill 1.07.

If diffusion cannot beat that, the negative result is worth more than the
model - and this project's history (ten architectures tied; 0.40 M DeepSD
beating SwinIR, ConvNeXt and U-Net) says that outcome is likely enough to
plan for.

Usage:
    python scripts/train_diffusion.py --epochs 60
    python scripts/train_diffusion.py --sample-only --members 25
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from data.build_dataset import NO_NORMALIZE                     # noqa: E402
from evaluation.fields import Store, predict_all                # noqa: E402
from evaluation.offset_correction import (ridge_fit_predict,    # noqa: E402
                                          subregion_means)
from models.diffusion import EDM, ResidualDenoiser              # noqa: E402

# The deterministic field diffusion conditions on and perturbs. One seed by
# default, which is what the first runs used; --arms all switches to the same
# five the probabilistic product perturbs.
#
# This is not cosmetic. The scored single-seed run lost ensemble-mean RMSE to
# evaluation/stochastic.py by 0.017 degC, but the two were not perturbing the
# same field: aorc_s1337 alone is 0.7143 and the 5-seed mean is 0.7047, and
# each ensemble mean sits just above its own base (+0.0108 and +0.0031). Most
# of that gap is the seed count, not the method, and the only honest way to
# separate them is to give diffusion the same base and re-measure.
ARMS_ONE = ["aorc_s1337"]
ARMS_ALL = ["aorc_s1337", "aorc_s7", "aorc_s42", "aorc_s2024", "aorc_s31337"]
CKPT = REPO / "checkpoints" / "diffusion_residual"
OUT = REPO / "outputs" / "diffusion"


def build(device, arms=None):
    """Conditioning stack, residual target, and the masks, all in anomaly space."""
    arms = arms or ARMS_ONE
    st = Store("data_store_sc/aorc/dataset.zarr", cfg_name="configs/data_sc_aorc.yaml")
    tr, hold = st.i_train, st.m_hold

    # One offset correction fitted PER SEED on that seed's own residual, then
    # averaged - not one correction fitted on the averaged field. The product
    # does it this way because seed spread is real model uncertainty, and
    # collapsing the seeds first throws it away before it can be corrected.
    dets = []
    for arm in arms:
        if not (REPO / "checkpoints" / arm / "last.pt").exists():
            print(f"  {arm}: no checkpoint, skipping")
            continue
        det_anom = predict_all(st, arm, "last")
        anom = st.truth() - det_anom
        X = subregion_means(anom, st.m_train, *st.shape, k=6, dx_km=st.dx_km)
        est = ridge_fit_predict(X, anom[:, hold].mean(1), tr)
        dets.append(det_anom + est[:, None, None])
    if not dets:
        raise FileNotFoundError(f"no checkpoints among {arms}")
    print(f"deterministic base: {len(dets)} seed(s)")
    det = np.mean(dets, axis=0)                  # the deterministic product
    resid = st.truth() - det                     # what diffusion must model

    # Conditioning: the normalised input channels plus the deterministic
    # field. Without the latter the model would have to re-infer what it is
    # correcting, which is the whole point of posing this on the residual.
    names = list(st.stored)
    inp = np.empty((st.ds.sizes["time"], len(names), *st.shape), "float32")
    for c, nm in enumerate(names):
        v = st.ds["input"].isel(channel_in=c).values
        # NO_NORMALIZE is the repo's own list of channels that carry no
        # normalisation stats (masks, cyclic day-of-year terms, land-cover
        # fractions). predict_all consults it for the same reason.
        inp[:, c] = (v if nm in NO_NORMALIZE
                     else st.nz.transform(f"in::{nm}", v))
    np.nan_to_num(inp, copy=False)
    cond = np.concatenate([inp, det[:, None]], axis=1).astype("float32")
    # The loss mask: land, minus the spatial holdout. resid is FINITE off land
    # (99th percentile of |resid| there is 10.4 degC against a land sd of 0.93),
    # so nothing crashes if this is skipped - the model just fits the garbage.
    # And this project enforces the Austin holdout by masking the loss, not by
    # rejecting patches, so an unmasked loss trains on the evaluation cells.
    return st, cond, resid.astype("float32"), det, st.m_train.astype("float32")


def main(a):
    device = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu"
                          else "cpu")
    arms = ARMS_ALL if a.arms == "all" else ARMS_ONE
    st, cond, resid, det, lmask = build(device, arms)
    tr, va, te = st.i_train, np.where(st.split == "val")[0], st.i_test
    land = torch.from_numpy(st.land.astype("float32")).to(device)

    # Measured on exactly the cells the loss sees. Taking it from the holdout
    # instead gives 0.6674 while the loss sees 0.9747, which mis-scales every
    # preconditioning coefficient.
    sigma_data = float(resid[tr][:, st.m_train].std())
    print(f"residual sd on train, loss cells: {sigma_data:.4f} degC "
          f"(holdout cells would give "
          f"{float(resid[tr][:, st.m_hold].std()):.4f})")
    net = EDM(ResidualDenoiser(cond_channels=cond.shape[1], width=a.width),
              sigma_data=sigma_data).to(device)
    print(f"parameters: {sum(p.numel() for p in net.parameters())/1e6:.3f} M")

    CKPT.mkdir(parents=True, exist_ok=True)
    # A model trained against a one-seed base must not resume from a five-seed
    # checkpoint: det is a CONDITIONING channel, so changing the base changes
    # the input distribution, not just the target.
    ck = CKPT / ("last.pt" if a.arms != "all" else "last_5seed.pt")
    if ck.exists():
        net.load_state_dict(torch.load(ck, map_location=device)["model"])
        print(f"resumed from {ck}")

    if not a.sample_only:
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
        P, rng = a.patch, np.random.default_rng(a.seed)
        H, W = st.shape
        steps = max(1, len(tr) * a.per_day // a.batch)
        for ep in range(a.epochs):
            net.train(); tot = 0.0; t0 = time.time()
            for _ in range(steps):
                d = rng.choice(tr, a.batch)
                i = rng.integers(0, H - P + 1, a.batch)
                j = rng.integers(0, W - P + 1, a.batch)
                c = np.stack([cond[d[k], :, i[k]:i[k]+P, j[k]:j[k]+P]
                              for k in range(a.batch)])
                y = np.stack([resid[d[k], i[k]:i[k]+P, j[k]:j[k]+P]
                              for k in range(a.batch)])[:, None]
                mk = np.stack([lmask[i[k]:i[k]+P, j[k]:j[k]+P]
                               for k in range(a.batch)])[:, None]
                c = torch.from_numpy(c).to(device)
                y = torch.from_numpy(y).to(device)
                mk = torch.from_numpy(mk).to(device)
                loss = net.loss(y, c, mk)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step(); tot += float(loss.detach())
            print(f"epoch {ep+1:>3}/{a.epochs}  loss {tot/steps:.4f}  "
                  f"{time.time()-t0:.1f}s", flush=True)
            torch.save({"model": net.state_dict(), "sigma_data": sigma_data,
                        "epoch": ep}, ck)

    # ---- sample an ensemble on the test split ----------------------------- #
    net.eval()
    g = torch.Generator(device=device).manual_seed(a.seed)
    mem = np.empty((a.members, len(te), *st.shape), "float32")
    ct = torch.from_numpy(cond[te]).to(device)
    for m in range(a.members):
        outs = []
        for k in range(0, len(te), a.chunk):
            s = net.sample(ct[k:k+a.chunk], steps=a.steps, generator=g)
            outs.append((s[:, 0] * land).cpu().numpy())
        mem[m] = np.concatenate(outs) + det[te]
        print(f"member {m+1}/{a.members}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    # Separate filenames so a 5-seed run cannot overwrite the scored
    # single-seed one; score_diffusion.py takes --ens and derives its
    # scorecard name, so both can be compared directly.
    name = ("ensemble_test.npy" if a.arms != "all"
            else "ensemble_test_5seed.npy")
    np.save(OUT / name, mem)
    print(f"wrote {OUT/name} {mem.shape}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--patch", type=int, default=48)
    p.add_argument("--per-day", type=int, default=4)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--members", type=int, default=25)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--sample-only", action="store_true")
    p.add_argument("--arms", default="one", choices=["one", "all"],
                   help="deterministic base: one seed, or the product's five")
    main(p.parse_args())
