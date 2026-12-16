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
    per-band amplitude, with no FFT and no periodicity assumption.

    Edge leakage is NOT free, though this docstring once claimed it was. A
    Gaussian filter's boundary mode replicates the edge and so preserves far
    more variance at the rim than in the interior; normalising the result by
    its global standard deviation then deflates the interior. The band
    sigmas are 0.37-3.0 cells and are unaffected at any sensible distance
    from the boundary, but the coarse term's sigma is the band EDGE in cells
    - 16 at 10 km - and it was badly affected. See `sample_error`.
"""
from __future__ import annotations

import os

import numpy as np

from evaluation.texture import DEFAULT_EDGES_KM, decompose_bands

# Above this sigma (in cells) the coarse term is synthesised with an FFT
# instead of scipy's FIR Gaussian. 32 is exactly the 5 km value, so 25, 10 and
# 5 km all stay on the original path and no published number can move; only
# 1 km, at sigma 160, crosses it.
FFT_SIGMA_CELLS = 32.0


def fit_error_model(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray,
                    dx_km: float, edges_km=DEFAULT_EDGES_KM) -> dict:
    """Every component of the error, so the ensemble can represent all of them.

    The first attempt at this perturbed only the fine-scale bands and came out
    25x under-dispersed at stations. The reason was not subtle: by the error
    budget, roughly half of the variance is a SPATIALLY UNIFORM daily offset
    and most of the rest sits at scales coarser than the finest bands. An
    ensemble that perturbs texture alone cannot be dispersed enough anywhere,
    because texture is not where the error lives.

    So the residual is split the way the budget splits it, and each piece gets
    its own spread:

        offset     one number per day, uniform in space
        bands      the day-to-day part of each scale band
        coarse     whatever is left above the coarsest band edge

    Fitted on TRAINING days over cells the model did not train on, for the
    same reason the amplitude gains are: the error is an out-of-sample
    quantity and in-sample cells understate it.
    """
    r = truth - pred
    mu = r[:, mask].mean(1)                     # the uniform daily offset
    rest = r - mu[:, None, None]
    bands, coarse = decompose_bands(rest, dx_km, edges_km)
    return {
        "offset_sd": float(np.std(mu)),
        "band_sds": [float(np.nanstd((b - b.mean(0))[:, mask])) for b in bands],
        "coarse_sd": float(np.nanstd((coarse - coarse.mean(0))[:, mask])),
        "edges_km": tuple(edges_km),
    }


def sample_error(shape, model: dict, dx_km: float, rng,
                 day_scale: np.ndarray | None = None) -> np.ndarray:
    """One realisation of the full error: offset + bands + coarse.

    `day_scale` multiplies the whole error on each day, making the spread
    flow-dependent. Without it every day gets identical spread, which is
    over-dispersed on the days the model happens to be right and
    under-dispersed on the days it is wrong - and pools into a U-shaped rank
    histogram even when the mean spread is exactly calibrated.
    """
    T = shape[0]
    out = np.repeat(rng.standard_normal(T).astype("float32")[:, None, None]
                    * model["offset_sd"], 1, axis=0) * np.ones(shape, "float32")
    edges = model["edges_km"]
    out = out + sample_noise(shape, model["band_sds"], dx_km, rng, edges)
    if model["coarse_sd"] > 0:
        # Smoothed white noise, with the smoothing length set by the SCALE the
        # component represents rather than by the high-pass cut-off that
        # DEFINED it. Those differ by about 5x, and using the cut-off produced
        # a "160 km+" field with a 30 km correlation length: it carried the
        # right total variance into the wrong scales and inflated the
        # structure function at 0-30 km by more than the real fine-scale bands
        # did. The coarse residual is a gradient across the box; it should
        # look like one.
        from scipy.ndimage import gaussian_filter
        sig = max(1.0, edges[-1] / dx_km)
        # Synthesise on a padded grid and crop the interior. Every edge mode
        # gaussian_filter offers replicates or reflects the boundary, which
        # leaves the rim far more correlated - and so far higher in variance -
        # than the interior: at sig = 16 cells on the 93x100 grid the corner
        # carried 14x the centre's standard deviation, on pure noise with no
        # data involved. Normalising by the GLOBAL std then divided the whole
        # field by that hot rim and deflated the interior, which is exactly
        # where the holdout the error model was FITTED on sits - the coarse
        # term realised 0.30x its declared sd there and, carrying 80% of the
        # noise variance, left the whole ensemble 1.7x under-dispersed.
        # Padding by 3 sigma puts the boundary beyond the kernel's reach, so
        # the cropped field is stationary and the global normalisation is also
        # the local one. Drawn per day to keep the padded array off the heap.
        pad = int(np.ceil(3.0 * sig))
        T, H, W = shape
        c = np.empty((T, H, W), dtype="float32")
        if sig > FFT_SIGMA_CELLS:
            # gaussian_filter is a separable FIR with a 2*4*sigma+1 tap kernel,
            # so its cost grows LINEARLY in sigma while sigma itself grows as
            # 1/dx. At 10 km (sigma 16) a day-draw is 6 ms and at 5 km (32) it
            # is 51 ms, but at 1 km (160) it is 7.4 s - 18 hours for one
            # resolution_skill ensemble, against 2.1 h this way. The transform
            # is the same convolution in O(N log N), and the Gaussian is its
            # own transform, so this is the identical operation rather than an
            # approximation of it.
            #
            # Thresholded rather than used everywhere: 10 km and 5 km stay on
            # the exact code path that produced the published numbers, and
            # tests/test_stochastic_edges.py pins the two against each other
            # where both are affordable.
            # Padded, like the FIR branch, and the pad is NOT droppable here
            # even though a periodic convolution has no boundary to push away.
            # Dropping it is 10x faster again and exactly stationary, which is
            # why it looked right - but periodicity wraps the long lags. At
            # the real 1 km geometry (sigma 160 on 919 x 999) the lag-480
            # autocorrelation comes out -0.006 unpadded against -0.152 for the
            # FIR filter, because opposite edges are forced into agreement.
            # 480 cells is 480 km, half the domain and inside the scales the
            # Austin box spans, so that is a changed field and not a cheaper
            # one. Padded, every lag matches the FIR branch to four decimals.
            hp, wp = H + 2 * pad, W + 2 * pad
            ky = np.fft.fftfreq(hp)[:, None]
            kx = np.fft.rfftfreq(wp)[None, :]
            G = np.exp(-2.0 * (np.pi * sig) ** 2 * (ky ** 2 + kx ** 2))
            # DRAWN SERIALLY, TRANSFORMED IN PARALLEL. Day k's transform
            # depends on day k alone, so spreading the transforms over threads
            # reorders no arithmetic - verified bit-identical with
            # np.array_equal at this exact geometry (sigma 160, 919 x 999).
            # The DRAW stays on one thread, and that is the load-bearing half
            # of the split: it is what fixes which normals belong to which
            # day. Handing the rng to the pool would reshuffle the stream and
            # silently change the field rather than the time it takes.
            #
            # Blocked rather than drawing all T up front: a padded day is
            # 1879 x 1959 float64, so holding all 365 is 10.7 GB to save
            # nothing. A 32-day block is 0.94 GB.
            #
            # numpy's FFT does release the GIL, so threads apply - but this is
            # bandwidth bound, not core bound: measured 2.09x at 4 workers and
            # flat at 8. scipy.fft's workers= was tried and REJECTED. It is
            # the obvious thing to reach for and it is not bit-identical here
            # (maxdiff 2.8e-14, and slower batched), and this path feeds
            # published numbers, so an 1e-14 drift is not worth a speedup it
            # did not even deliver.
            workers = max(1, min(int(os.environ.get("DOWNSCALE_SMOOTH_WORKERS",
                                                    "8")), T))

            def _day(k, w):
                c[k] = np.fft.irfft2(np.fft.rfft2(w) * G, s=(hp, wp))[
                    pad:pad + H, pad:pad + W].astype("float32")

            if workers == 1:
                for k in range(T):
                    _day(k, rng.standard_normal((hp, wp)))
            else:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(workers) as ex:
                    for k0 in range(0, T, 32):
                        k1 = min(k0 + 32, T)
                        ws = [rng.standard_normal((hp, wp))
                              for _ in range(k0, k1)]
                        for _ in ex.map(_day, range(k0, k1), ws):
                            pass
                        del ws
        else:
            for k in range(T):
                w = rng.standard_normal((H + 2 * pad, W + 2 * pad)).astype("float32")
                c[k] = gaussian_filter(w, sig, mode="nearest")[pad:pad + H,
                                                               pad:pad + W]
        sd = float(c.std())
        if sd > 0:
            out = out + (model["coarse_sd"] / sd) * c
    if day_scale is not None:
        out = out * np.asarray(day_scale, dtype="float32")[:, None, None]
    return out


def make_full_ensemble(pred: np.ndarray, model: dict, dx_km: float,
                       n_members: int, seed: int = 0,
                       day_scale: np.ndarray | None = None) -> np.ndarray:
    """(M, T, H, W) ensemble perturbing every error component."""
    rng = np.random.default_rng(seed)
    return np.stack([pred + sample_error(pred.shape, model, dx_km, rng, day_scale)
                     for _ in range(n_members)])


def fit_day_scale(predictors: dict, err: np.ndarray):
    """Least squares from cheap daily predictors to that day's error.

    Returns (apply, info). `apply` maps a predictor dict to a multiplicative
    day scale with mean 1, so it changes WHICH days are uncertain without
    changing the overall spread, which stays calibrated separately.

    Fitted on validation days. Seed disagreement is deliberately not worth
    including - measured correlation with the day's error is +0.05, against
    +0.27 for the magnitude of the offset estimate.
    """
    names = list(predictors)
    mu = {n: float(np.mean(predictors[n])) for n in names}
    sd = {n: float(np.std(predictors[n])) + 1e-9 for n in names}
    A = np.column_stack([(predictors[n] - mu[n]) / sd[n] for n in names])
    beta = np.linalg.lstsq(np.c_[A, np.ones(len(A))], err, rcond=None)[0]
    r = float(np.corrcoef(np.c_[A, np.ones(len(A))] @ beta, err)[0, 1])

    def apply(pr: dict, floor: float = 0.5, cap: float = 2.0) -> np.ndarray:
        B = np.column_stack([(pr[n] - mu[n]) / sd[n] for n in names])
        f = np.c_[B, np.ones(len(B))] @ beta
        f = np.clip(f, 1e-6, None)
        f = f / f.mean()
        return np.clip(f, floor, cap)

    return apply, {"names": names, "r_on_fit": r}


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
