"""One network for two variables: temperature and shortwave downscaled together.

Paper B, question 3. The dyn arm (dynaorc) downscales temperature and sees
coarse POWER shortwave only as a static-like input. Here a DeepSD stack keeps
TWO running estimates, one started from coarse_tmp and one from coarse_swdown,
and every stage sees both estimates plus the statics, so each variable's
refinement can use the other's current fine-scale state:

    est_T, est_S <- est_T, est_S + stage([est_T, est_S, statics])

Arms (same 25 inputs as dynaorc, the DYN25 set, on the rad_aorc store):

    dynaorc   temperature only, standard DeepSD             (exists)
    jswaorc   shortwave only: est_S refined, coarse_tmp a static
    jntaorc   both, loss = L(T) + lambda * L(S)

The shortwave target is NSRDB GHI as an anomaly from its train-split
climatology (the store's nsrdb_swdown channel, data/make_radiation_store.py),
read from the input stack and never fed to the network. It is put in the
normalised space of coarse_swdown, so the residual starts from the coarse
field exactly as the temperature estimate starts from coarse_tmp. Holdout
cells are masked out of both losses, as in training/train.py.

Usage:
    python -m training.train_joint --arm jntaorc --seed 1337 --epochs 20
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import load_config
from training.dataset import DownscaleDataset
from training.losses import temp_loss

ZARR = "data_store_sc/rad_aorc/dataset.zarr"
DYN25 = ("coarse_tmp coarse_wind coarse_rh coarse_dewpt coarse_swdown dem landcover "
         "coastal_dist urban_frac land_mask doy_sin doy_cos elev_std slope_mean tpi "
         "northness eastness lc_water lc_developed lc_barren lc_forest lc_shrub "
         "lc_herbaceous lc_cultivated lc_wetland").split()
SW_TARGET = "nsrdb_swdown"
ARMS = {"jntaorc": ("coarse_tmp", "coarse_swdown"), "jswaorc": ("coarse_swdown",)}


class Block(nn.Module):
    """SRCNN 9-1-5, k estimates in -> k corrections out."""

    def __init__(self, c_in: int, k: int, n1: int = 64, n2: int = 32):
        super().__init__()
        pm = "reflect"
        self.body = nn.Sequential(
            nn.Conv2d(c_in, n1, 9, padding=4, padding_mode=pm), nn.ReLU(True),
            nn.Conv2d(n1, n2, 1), nn.ReLU(True),
            nn.Conv2d(n2, k, 5, padding=2, padding_mode=pm))

    def forward(self, x):
        return self.body(x)


class JointDeepSD(nn.Module):
    def __init__(self, in_channels: int, est_idx: list[int], n_stages: int = 3,
                 n1: int = 64, n2: int = 32):
        super().__init__()
        self.est_idx = list(est_idx)
        self.static_idx = [i for i in range(in_channels) if i not in self.est_idx]
        k = len(self.est_idx)
        self.stages = nn.ModuleList(
            [Block(k + len(self.static_idx), k, n1, n2) for _ in range(n_stages)])

    def forward(self, x):
        est = x[:, self.est_idx]
        statics = x[:, self.static_idx]
        for s in self.stages:
            est = est + s(torch.cat([est, statics], 1))
        return est                                    # (B, k, H, W), normalised


def sw_target(x_sw: torch.Tensor, nz) -> torch.Tensor:
    """nsrdb_swdown, normalised with its own stats -> coarse_swdown's space."""
    a, c = nz.stats[f"in::{SW_TARGET}"], nz.stats["in::coarse_swdown"]
    return (x_sw * a["std"] + a["mean"] - c["mean"]) / c["std"]


def build(arm: str, n_in: int = len(DYN25)) -> JointDeepSD:
    return JointDeepSD(n_in, [DYN25.index(c) for c in ARMS[arm]])


def main(arm, seed, epochs, lam, zarr, ckpt_root):
    tcfg, dcfg = load_config("train"), load_config("data")
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = str(Path(zarr).parent / "norm_stats.json")
    holdout = dcfg.get("holdout")
    ds = DownscaleDataset(zarr, norm, "train", tcfg["data"]["patch_size"], seed,
                          holdout=holdout, holdout_mode="exclude" if holdout else None,
                          patches_per_sample=tcfg["data"].get("patches_per_sample", 1),
                          use_channels=DYN25 + [SW_TARGET])
    ld = DataLoader(ds, batch_size=tcfg["data"]["batch_size"], shuffle=True,
                    num_workers=0, drop_last=True)
    model = build(arm).to(dev)
    names = ARMS[arm]
    w = dict(tcfg["loss_weights"])
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["optim"]["lr"],
                            weight_decay=tcfg["optim"]["weight_decay"],
                            betas=tuple(tcfg["optim"]["betas"]))
    steps_per = max(1, len(ld))
    total, warm = epochs * steps_per, tcfg["schedule"]["warmup_epochs"] * steps_per
    base, lo = tcfg["optim"]["lr"], tcfg["schedule"]["min_lr"]
    ti = ds.target_index("tmp")
    print(f"[joint] arm={arm} estimates={names} seed={seed} lambda={lam} "
          f"params={sum(p.numel() for p in model.parameters()) / 1e3:.0f}k device={dev}")
    step = 0
    for ep in range(epochs):
        model.train()
        for x, y, m in ld:
            lr = base * (step + 1) / max(1, warm) if step < warm else \
                lo + 0.5 * (base - lo) * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = lr
            x, y, m = x.to(dev), y.to(dev), m.to(dev)
            tgt_s = sw_target(x[:, -1:], ds.nz)
            out = model(x[:, :-1])
            loss = x.new_zeros(())
            for k, n in enumerate(names):
                tgt = y[:, ti:ti + 1] if n == "coarse_tmp" else tgt_s
                wk = 1.0 if n == "coarse_tmp" else lam
                loss = loss + wk * temp_loss(out[:, k:k + 1], tgt, w.get("ssim", 0.2),
                                             base=w.get("pixel_loss", "l1"), mask=m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % tcfg["logging"]["log_every"] == 0:
                print(f"[joint] e{ep} s{step} lr={lr:.2e} loss={loss.item():.4f}", flush=True)
            step += 1
    d = Path(ckpt_root) / f"{arm}_s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "arm": arm, "inputs": DYN25,
                "estimates": list(names), "lambda": lam, "epochs": epochs}, d / "last.pt")
    print(f"[joint] saved {d / 'last.pt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--zarr", default=ZARR)
    ap.add_argument("--ckpt-root", default="checkpoints")
    a = ap.parse_args()
    main(a.arm, a.seed, a.epochs, a.lam, a.zarr, a.ckpt_root)
