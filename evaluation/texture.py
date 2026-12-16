"""Restore the fine-scale amplitude an MSE-trained model shrinks away.

WHY THIS EXISTS
    Under MSE, for a scale the inputs predict with correlation rho < 1, the
    loss-optimal amplitude is rho. The model minimises its loss by SHRINKING
    what it cannot predict rather than predicting it (see training/losses.py).
    Measured on the AORC-trained DeepSD over the held-out box: fine-scale sd is
    0.597 of truth's, and the shrinkage is worst exactly where predictability
    is worst.

    That is a defect of the objective, not of the field, and it is correctable
    after the fact: rescale each spatial scale so its variance matches the
    target's.

WHAT THIS IS AND IS NOT
    Coherence is invariant to a positive scaling. This corrects HOW MUCH
    structure there is, and cannot correct WHERE it is. Measured cost on the
    AORC arm: restoring full amplitude moves RMSE from 0.9614 to 0.9726, about
    one between-seed noise floor. Whether that is a good trade depends on
    whether you want a field that is statistically right or one that is
    pointwise closest, and those are different products.

WHY BANDS RATHER THAN ONE FACTOR
    A single gain restores total variance while leaving the SHAPE of the
    spectrum wrong, because shrinkage is scale-dependent: it is mild at 200 km
    and severe at 20 km. Per-band gains restore the spectrum itself. The bands
    are differences of Gaussians rather than Fourier bins so the correction
    applies to the whole domain without windowing, periodicity assumptions or
    edge leakage, and so the output is a field rather than a diagnostic.

WHY THE GAINS ARE FITTED ON TRAIN DAYS
    Fitting them against test-split truth would be reading the answer. They are
    estimated once on the training split and applied unchanged to test, exactly
    as the offset estimator is.
"""
from __future__ import annotations

import os

import numpy as np

# Band edges in km, finest first. Each band is the detail between consecutive
# cut-offs; everything coarser than the last edge is left untouched, because
# the model already reproduces those scales (amplitude ratio ~0.96 at 500 km).
DEFAULT_EDGES_KM = (20.0, 40.0, 80.0, 160.0)


def _sigma_cells(cutoff_km: float, dx_km: float) -> float:
    """Gaussian sigma in cells whose high-pass half-AMPLITUDE is cutoff_km."""
    return float(np.sqrt(np.log(2)) / (np.pi * np.sqrt(2)) * cutoff_km / dx_km)


def _smooth(stack: np.ndarray, sigma: float) -> np.ndarray:
    """Per-day 2-D Gaussian, with the days spread over threads.

    THREADS CHANGE NOTHING ABOUT THE ANSWER. Day k's output depends on day k
    alone, so distributing the loop reorders no arithmetic and the result is
    bit-identical to the serial version at any worker count. That is why this
    is threaded and not, say, approximated with an FFT: the cost had to come
    down without any of the numbers moving.

    IT IS WORTH THE MACHINERY BECAUSE THIS COST SCALES WITH RESOLUTION TWICE
    OVER. A separable Gaussian is O(cells x sigma), and refining the grid
    raises both factors: against the 10 km grid, 1 km has 99x the cells and
    sigmas of 3.75/7.5/15/30 cells against 0.375/0.75/1.5/3. The ~1000x that
    implies is the difference between an ensemble stage that takes seconds and
    one that does not finish inside a 1 h job - measured on job 1119610, which
    spent 39 of its 45 min here after every other stage had come in under a
    minute.

    scipy's gaussian_filter releases the GIL, so threads get the parallelism
    without handing each worker its own copy of a stack that is 1.3 GB at
    1 km. Processes would cost more in pickling than they return.
    """
    from scipy.ndimage import gaussian_filter

    out = np.empty_like(stack)
    n = int(stack.shape[0])
    workers = max(1, min(int(os.environ.get("DOWNSCALE_SMOOTH_WORKERS", "8")), n))

    if workers == 1:
        for k in range(n):
            out[k] = gaussian_filter(stack[k], sigma, mode="nearest")
        return out

    from concurrent.futures import ThreadPoolExecutor

    def one(k):
        out[k] = gaussian_filter(stack[k], sigma, mode="nearest")

    with ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(one, range(n)):
            pass
    return out


def decompose_bands(stack: np.ndarray, dx_km: float,
                    edges_km=DEFAULT_EDGES_KM):
    """Split (T, H, W) into scale bands plus the coarse remainder.

    Returns (bands, coarse) where bands[i] holds the detail between
    edges_km[i-1] and edges_km[i] (bands[0] is everything finer than
    edges_km[0]) and the sum of bands plus coarse reconstructs the input
    exactly.
    """
    sm = [_smooth(stack, _sigma_cells(e, dx_km)) for e in edges_km]
    bands = [stack - sm[0]]
    for i in range(1, len(sm)):
        bands.append(sm[i - 1] - sm[i])
    return bands, sm[-1]


def fit_gains(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray,
              dx_km: float, edges_km=DEFAULT_EDGES_KM,
              clip: tuple[float, float] = (1.0, 6.0)) -> list[float]:
    """Per-band gains that match the prediction's DAY-TO-DAY variance to the
    target's.

    ONLY THE TIME-VARYING PART. Fine-scale structure splits almost exactly in
    half into a static terrain-locked pattern, which the model already
    reproduces at 0.914 of the right amplitude and 0.906 correlation, and a
    day-varying part, which it reproduces at 0.671 and 0.237. Inflating the
    whole field would amplify a component that is already correct in order to
    fix one that is not, and a gain fitted on the two combined comes out far
    too small (1.24 against the ~1.7 the varying part actually needs) because
    the healthy half dilutes it. So the per-cell time mean of each band passes
    through untouched and the anomaly about it is what gets scaled.

    `pred` and `truth` must be the TRAINING days only. `mask` selects the
    cells. Note that estimating this over the held-out cells uses truth there,
    on training days - weaker provenance than the offset estimator, which
    never touches the box at all. It is unavoidable: the deficit being
    corrected is an OUT-OF-SAMPLE effect and in-sample cells do not show it
    (measured: gain 1.07 on training cells against 1.25 on held-out ones).

    Clipped below at 1.0 so a band the model over-produces is left alone
    rather than damped, which would be a second, opposite error.
    """
    pb, _ = decompose_bands(pred, dx_km, edges_km)
    tb, _ = decompose_bands(truth, dx_km, edges_km)
    gains = []
    for p, t in zip(pb, tb):
        sp = float(np.nanstd((p - p.mean(0))[:, mask]))
        st = float(np.nanstd((t - t.mean(0))[:, mask]))
        g = 1.0 if sp <= 0 else st / sp
        gains.append(float(np.clip(g, *clip)))
    return gains


def apply_gains(stack: np.ndarray, gains, dx_km: float,
                edges_km=DEFAULT_EDGES_KM) -> np.ndarray:
    """Scale each band's day-to-day anomaly by its gain and reassemble.

    The reference for "anomaly" is the stack's own per-cell time mean, so this
    uses nothing but the model's own output and leaks nothing.
    """
    bands, coarse = decompose_bands(stack, dx_km, edges_km)
    out = coarse.copy()
    for b, g in zip(bands, gains):
        bm = b.mean(0)
        out += bm + g * (b - bm)
    return out


def describe(gains, edges_km=DEFAULT_EDGES_KM) -> str:
    lab = [f"<{edges_km[0]:.0f}"] + [f"{edges_km[i-1]:.0f}-{edges_km[i]:.0f}"
                                     for i in range(1, len(edges_km))]
    return "  ".join(f"{l} km x{g:.2f}" for l, g in zip(lab, gains))
