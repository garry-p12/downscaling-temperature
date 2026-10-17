"""Conditional residual diffusion for downscaling, EDM-parameterised.

WHAT IT MODELS, AND WHY NOT THE FIELD
    The deterministic model already reproduces everything that is reliably
    predictable: the terrain-locked half of fine structure at r = 0.906, and
    the large scales almost exactly. What it cannot do is PLACE the
    day-varying half, which sits at r ~ 0.30 under every intervention tried -
    a different loss (AMSE), different features (weather-modulated terrain),
    and post-hoc rescaling all moved amplitude and none moved placement.

    So this learns the distribution of the RESIDUAL, truth minus the
    deterministic prediction, conditioned on the same inputs plus that
    prediction. Modelling the whole field would spend most of the model's
    capacity re-learning the part that is already solved, on 1096 training
    days that cannot afford it.

    A sample is then: deterministic prediction + a draw from the residual.
    The ensemble mean tends back to the deterministic field, which is the
    right behaviour - it is the best point estimate available.

WHY EDM RATHER THAN DDPM
    Karras et al. 2022 preconditioning. The network always sees a unit-scale
    input and predicts a unit-scale target whatever the noise level, which is
    what makes a 20-30 step Heun sampler sufficient where DDPM needs
    hundreds. On a limited-area field at 93x100 that difference decides
    whether an ensemble is affordable.

WHAT WOULD MAKE THIS FAIL, STATED UP FRONT
    1096 training days is very little for a diffusion model; overfitting is
    the default outcome rather than the exception. And the conditional
    information is weak by measurement - if there is little conditional
    structure to learn, this reduces to an expensive way to generate noise
    with the right spectrum, which evaluation/stochastic.py already does for
    a few CPU-hours. The comparison against that baseline is the experiment,
    not a formality.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _noise_embedding(sigma: torch.Tensor, dim: int) -> torch.Tensor:
    """Fourier features of log-sigma; the standard continuous-noise encoding."""
    half = dim // 2
    freqs = torch.exp(torch.linspace(0, math.log(1000.0), half,
                                     device=sigma.device))
    ang = torch.log(sigma).view(-1, 1) * freqs.view(1, -1)
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


class _Block(nn.Module):
    """Two 3x3 convolutions with a per-channel shift from the noise level."""

    def __init__(self, c_in: int, c_out: int, emb: int):
        super().__init__()
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.emb = nn.Linear(emb, c_out)
        self.skip = (nn.Conv2d(c_in, c_out, 1) if c_in != c_out
                     else nn.Identity())
        self.n1 = nn.GroupNorm(min(8, c_out), c_out)
        self.n2 = nn.GroupNorm(min(8, c_out), c_out)

    def forward(self, x, e):
        h = F.silu(self.n1(self.c1(x)))
        h = h + self.emb(e)[:, :, None, None]
        h = F.silu(self.n2(self.c2(h)))
        return h + self.skip(x)


class ResidualDenoiser(nn.Module):
    """U-Net that denoises the residual, conditioned on predictors.

    Deliberately small. Nothing in this project has rewarded capacity - ten
    architectures spanning two orders of magnitude of parameters tied within
    seed noise - and the training set is 1096 days.
    """

    def __init__(self, cond_channels: int, width: int = 48, emb: int = 64):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(),
                                 nn.Linear(emb, emb))
        self.emb_dim = emb
        w = width
        self.inp = nn.Conv2d(1 + cond_channels, w, 3, padding=1)
        self.d1, self.d2 = _Block(w, w, emb), _Block(w, 2 * w, emb)
        self.mid = _Block(2 * w, 2 * w, emb)
        self.u2 = _Block(4 * w, w, emb)
        self.u1 = _Block(2 * w, w, emb)
        self.out = nn.Conv2d(w, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_noisy, cond, c_noise):
        e = self.emb(_noise_embedding(c_noise, self.emb_dim))
        h0 = self.inp(torch.cat([x_noisy, cond], dim=1))
        h1 = self.d1(h0, e)
        h2 = self.d2(F.avg_pool2d(h1, 2), e)
        m = self.mid(h2, e)
        u2 = self.u2(torch.cat([m, h2], dim=1), e)
        u2 = F.interpolate(u2, size=h1.shape[-2:], mode="nearest")
        u1 = self.u1(torch.cat([u2, h1], dim=1), e)
        return self.out(u1)


class EDM(nn.Module):
    """EDM preconditioning, loss and Heun sampler around a denoiser.

    sigma_data is the standard deviation of the target (the residual), which
    must be measured on the training split and passed in. Leaving it at a
    default of 1.0 when the residual has sd ~0.6 silently mis-scales every
    preconditioning coefficient.
    """

    def __init__(self, net: ResidualDenoiser, sigma_data: float,
                 p_mean: float = -1.2, p_std: float = 1.2,
                 sigma_min: float = 0.002, sigma_max: float = 20.0):
        super().__init__()
        self.net = net
        self.sigma_data = float(sigma_data)
        self.p_mean, self.p_std = p_mean, p_std
        self.sigma_min, self.sigma_max = sigma_min, sigma_max

    def denoise(self, x, cond, sigma):
        sd = self.sigma_data
        s = sigma.view(-1, 1, 1, 1)
        c_skip = sd ** 2 / (s ** 2 + sd ** 2)
        c_out = s * sd / torch.sqrt(s ** 2 + sd ** 2)
        c_in = 1.0 / torch.sqrt(s ** 2 + sd ** 2)
        c_noise = sigma.clamp(min=1e-8)
        return c_skip * x + c_out * self.net(c_in * x, cond, c_noise)

    def loss(self, target, cond, mask=None):
        """Denoising score matching with EDM's noise schedule and weighting.

        mask is required in practice, not optional in spirit: on a limited-area
        grid the target is only defined on land, and only outside the spatial
        holdout. An unmasked mean fits the model to off-land values an order of
        magnitude larger than the signal AND to the very cells it is scored on.
        """
        n = target.shape[0]
        rnd = torch.randn(n, device=target.device) * self.p_std + self.p_mean
        sigma = rnd.exp()
        s = sigma.view(-1, 1, 1, 1)
        noise = torch.randn_like(target) * s
        pred = self.denoise(target + noise, cond, sigma)
        w = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        se = w.view(-1, 1, 1, 1) * (pred - target) ** 2
        if mask is None:
            return se.mean()
        return (se * mask).sum() / mask.sum().clamp(min=1.0)

    @torch.no_grad()
    def sample(self, cond, steps: int = 24, rho: float = 7.0,
               generator=None):
        """Heun (2nd-order) sampler over the EDM sigma schedule."""
        n, _, h, w = cond.shape
        dev = cond.device
        i = torch.arange(steps, device=dev, dtype=torch.float64)
        a, b = self.sigma_max ** (1 / rho), self.sigma_min ** (1 / rho)
        sig = (a + i / max(steps - 1, 1) * (b - a)) ** rho
        sig = torch.cat([sig, torch.zeros(1, device=dev, dtype=torch.float64)])
        sig = sig.to(cond.dtype)

        x = torch.randn(n, 1, h, w, device=dev, generator=generator) * sig[0]
        for k in range(steps):
            s_cur, s_nxt = sig[k], sig[k + 1]
            sv = s_cur.repeat(n)
            d = (x - self.denoise(x, cond, sv)) / s_cur
            x_nxt = x + (s_nxt - s_cur) * d
            if s_nxt > 0:                       # Heun correction
                sv2 = s_nxt.repeat(n)
                d2 = (x_nxt - self.denoise(x_nxt, cond, sv2)) / s_nxt
                x_nxt = x + (s_nxt - s_cur) * 0.5 * (d + d2)
            x = x_nxt
        return x
