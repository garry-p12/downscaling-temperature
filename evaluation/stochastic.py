"""Ensemble fine-structure by spectral noise injection, and its scoring.

THE IDEA
    A deterministic model trained on MSE emits the conditional mean, which is
    smoother than the truth by construction. Rather than scaling the structure
    it did produce (evaluation/texture.py), add NEW structure with the right
    statistics, independently per ensemble member.

WHY ADDING ERROR-SPECTRUM NOISE IS THE RIGHT AMOUNT
    If the prediction is the conditional mean then the residual is uncorrelated
    with it, so

        var(truth) = var(pred) + var(residual)

    and a member built as pred + noise, where noise carries the residual's
    spectrum, has the truth's variance in expectation. Not approximately - this
    is why the error spectrum is the correct thing to inject rather than the
    difference between the truth's and the prediction's spectra.

WHAT IT CANNOT DO
    The noise is independent of the truth, so it cannot put structure in the
    right place. Any single member therefore has LOWER coherence than the
    deterministic field it came from. That is not a defect of the method; it is
    what honestly representing an unpredictable component looks like. Judge
    members on texture, the ensemble mean on placement, and the ensemble on
    calibration - never a member on coherence.

WHY THE NOISE IS BUILT FROM SMOOTHED WHITE NOISE
    Filtering white noise through the same difference-of-Gaussians bands used
    to measure the deficit guarantees the generated field has the intended
    per-band amplitude, with no FFT, no periodicity assumption and no edge
    leakage on a limited-area domain.
"""
from __future__ import annotations

import numpy as np

from evaluation.texture import DEFAULT_EDGES_KM, decompose_bands


def fit_residual_bands(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray,
                       dx_km: float, edges_km=DEFAULT_EDGES_KM) -> list[float]:
    """Per-band standard deviation of the residual's day-to-day part.

    Fitted on TRAINING days. As with the amplitude gains, it must be fitted
    over cells the model did not train on: the deficit being represented is an
    out-of-sample effect and in-sample cells understate it badly.
    """
    r = truth - pred
    bands, _ = decompose_bands(r, dx_km, edges_km)
    return [float(np.nanstd((b - b.mean(0))[:, mask])) for b in bands]


def sample_noise(shape, sds, dx_km: float, rng,
                 edges_km=DEFAULT_EDGES_KM) -> np.ndarray:
    """A (T, H, W) field whose per-band day-to-day sd matches `sds`."""
    white = rng.standard_normal(shape).astype("float32")
    bands, _ = decompose_bands(white, dx_km, edges_km)
    out = np.zeros(shape, dtype="float32")
    for b, target in zip(bands, sds):
        s = float(b.std())
        if s > 0:
            out += (target / s) * b
    return out


def make_ensemble(pred: np.ndarray, sds, dx_km: float, n_members: int,
                  seed: int = 0, edges_km=DEFAULT_EDGES_KM) -> np.ndarray:
    """(M, T, H, W) ensemble: the deterministic field plus independent noise."""
    rng = np.random.default_rng(seed)
    return np.stack([pred + sample_noise(pred.shape, sds, dx_km, rng, edges_km)
                     for _ in range(n_members)])


def crps(ens: np.ndarray, obs: np.ndarray) -> float:
    """Ensemble CRPS, the fair (unbiased) estimator.

        CRPS = E|X - y| - 0.5 E|X - X'|

    The second term is what stops an overconfident ensemble scoring well; a
    deterministic forecast is the degenerate case where it is zero and CRPS
    reduces to absolute error.
    """
    ens = np.asarray(ens, dtype="float64")
    m = ens.shape[0]
    t1 = np.mean(np.abs(ens - obs[None, :]))
    # Pairwise term without materialising an m x m x T array.
    s = np.sort(ens, axis=0)
    w = np.arange(1, m + 1)[:, None]
    t2 = 2.0 * np.sum((2 * w - m - 1) * s, axis=0) / (m * m)
    return float(t1 - 0.5 * np.mean(t2))


def ranks(ens: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Rank of each observation among its ensemble members, 0..M.

    A calibrated ensemble gives a flat histogram. U-shaped means the spread is
    too small, dome-shaped means too large.
    """
    return (ens < obs[None, :]).sum(0)
