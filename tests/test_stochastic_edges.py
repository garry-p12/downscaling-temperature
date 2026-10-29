"""The synthesised error must be stationary, and must realise what it declares.

These pin a bug that produced confidently wrong numbers rather than crashing.
`sample_error` built its coarse component as white noise through
`gaussian_filter(..., mode="nearest")`. Every edge mode that filter offers
replicates or reflects the boundary, so the rim stays far more correlated -
and far higher in variance - than the interior: at sigma = 16 cells on the
93x100 grid the corner carried 14.9x the centre's standard deviation.

The component standard deviations are fitted on the HOLDOUT mask but were
then normalised by the GLOBAL standard deviation, which that hot rim
dominates. The division deflated the interior, where the holdout sits, and
the shipped ensemble came out 1.7x under-dispersed - rank ends/middle 7.016
instead of 1.963. Nothing raised, and the only visible symptom was an
uncertainty map of concentric rings.

Both halves are tested because either alone would have passed: a stationary
field normalised against the wrong mask would still mis-scale, and a correctly
scaled field could still be non-stationary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.stochastic import sample_error                     # noqa: E402
from evaluation.texture import _sigma_cells, _smooth               # noqa: E402

SHAPE = (120, 93, 100)
MODEL = {
    "offset_sd": 0.2467,
    "band_sds": [0.0126, 0.0843, 0.0872, 0.1271],
    "coarse_sd": 0.6080,
    "edges_km": (20.0, 40.0, 80.0, 160.0),
}
DX = 10.0


def _interior(shape, margin):
    m = np.zeros(shape[-2:], dtype=bool)
    m[margin:-margin, margin:-margin] = True
    return m


def test_sample_error_realises_its_declared_sd_in_the_interior():
    """What the model declares is what the interior gets.

    The holdout sits 20-30 cells from the nearest edge, so that is where the
    guarantee has to hold. Before the fix this ratio was 0.58.
    """
    e = sample_error(SHAPE, MODEL, DX, np.random.default_rng(0))
    declared = np.sqrt(MODEL["offset_sd"] ** 2
                       + sum(x ** 2 for x in MODEL["band_sds"])
                       + MODEL["coarse_sd"] ** 2)
    got = float(e[:, _interior(SHAPE, 20)].std())
    assert 0.85 < got / declared < 1.15, (
        "interior realises %.4f against a declared %.4f (%.2fx)"
        % (got, declared, got / declared))


def test_the_synthesised_error_is_spatially_stationary():
    """No part of the domain may be systematically noisier than another.

    The error model has no spatial structure in it, so any gradient in the
    realised spread is an artefact. Corner against centre was 14.9x on the
    coarse term alone.
    """
    e = sample_error(SHAPE, MODEL, DX, np.random.default_rng(1))
    sd = e.std(axis=0)
    h, w = sd.shape
    corner = float(np.mean([sd[:8, :8].mean(), sd[:8, -8:].mean(),
                            sd[-8:, :8].mean(), sd[-8:, -8:].mean()]))
    centre = float(sd[h // 2 - 8:h // 2 + 8, w // 2 - 8:w // 2 + 8].mean())
    assert 0.8 < corner / centre < 1.25, (
        "corner/centre = %.2f; the synthesis is not stationary" % (corner / centre))


def test_the_measurement_filter_stays_far_from_the_boundary():
    """decompose_bands shares the edge mode but not the problem.

    Its sigmas come from `_sigma_cells` and top out at 3.0 cells, against the
    16 the synthesis used. This pins that separation: if someone ever routes
    the measurement path through a band-edge sigma, the holdout stops being
    safe and this fails.
    """
    sigmas = [_sigma_cells(e, DX) for e in MODEL["edges_km"]]
    assert max(sigmas) <= 4.0, "measurement sigma grew to %.1f cells" % max(sigmas)

    # And at that sigma the boundary genuinely does not reach 20 cells in:
    # smoothing a field that is zero everywhere except the rim must leave the
    # interior untouched.
    rim = np.zeros((1, 93, 100), dtype="float32")
    rim[0, 0, :] = rim[0, -1, :] = rim[0, :, 0] = rim[0, :, -1] = 1.0
    leaked = _smooth(rim, max(sigmas))[0]
    assert float(np.abs(leaked[_interior((1, 93, 100), 20)]).max()) < 1e-6


def test_the_fft_path_is_the_same_filter_as_the_fir_one():
    """Above FFT_SIGMA_CELLS the coarse term is synthesised by transform.

    That switch exists only for cost - at 1 km sigma is 160 cells and the FIR
    kernel makes one resolution_skill ensemble an 18-hour job - so the two
    paths have to be the same operation, not merely both plausible. Compared
    at a sigma where each is affordable, on the statistics that matter: the
    realised standard deviation, and the spatial autocorrelation that IS the
    filter's signature. The draws differ (the paths consume the RNG
    differently), so this is a distributional comparison, not elementwise.
    """
    import evaluation.stochastic as S

    # THE GEOMETRY MATTERS AND IS CHOSEN TO MATCH PRODUCTION. The real 1 km
    # case is sigma 160 on 919 x 999, a grid only 5.7x sigma, so that ratio is
    # reproduced here (sigma 40 on 240 x 250, 6.0x). It is not an arbitrary
    # small grid: the subtle way to get this wrong is an unpadded (periodic)
    # transform, which is exactly stationary and matches at short lag but
    # wraps the long ones, and the size of that error depends entirely on
    # grid/sigma. At 20x it is undetectable; at the production 5.7x the FIR
    # filter gives -0.152 at lag 480 where periodic gives -0.006. A test on a
    # comfortably large grid would have passed the broken version.
    shape, dx = (40, 240, 250), 4.0          # sigma = 40 cells, grid 6.0x that
    model = {"offset_sd": 0.0, "band_sds": [0.0, 0.0, 0.0, 0.0],
             "coarse_sd": 1.0, "edges_km": (20.0, 40.0, 80.0, 160.0)}
    keep = S.FFT_SIGMA_CELLS
    try:
        S.FFT_SIGMA_CELLS = 1e9                      # force FIR
        a = S.sample_error(shape, model, dx, np.random.default_rng(0))
        S.FFT_SIGMA_CELLS = 0.0                      # force FFT
        b = S.sample_error(shape, model, dx, np.random.default_rng(0))
    finally:
        S.FFT_SIGMA_CELLS = keep

    m = _interior(shape, 30)
    ra, rb = float(a[:, m].std()), float(b[:, m].std())
    assert 0.9 < rb / ra < 1.1, "sd differs: FIR %.4f vs FFT %.4f" % (ra, rb)

    def acf(x, lag):
        y = x - x.mean()
        return float((y[:, :, :-lag] * y[:, :, lag:]).mean() / y.var())

    for lag in (10, 20, 40, 80, 120):
        ca, cb = acf(a, lag), acf(b, lag)
        assert abs(ca - cb) < 0.05, (
            "autocorrelation differs at lag %d: FIR %+.4f vs FFT %+.4f"
            % (lag, ca, cb))


def test_the_fft_threshold_leaves_every_published_grid_on_the_fir_path():
    """25, 10 and 5 km must not change path, or published numbers move.

    sigma is the coarse band edge in cells, 160 km / dx: 6.4 at 25 km, 16 at
    10 km, 32 at 5 km, 160 at 1 km. Only the last may cross.
    """
    import evaluation.stochastic as S

    for dx, expect_fft in ((25.0, False), (10.0, False), (5.0, False),
                           (1.0, True)):
        sig = 160.0 / dx
        assert (sig > S.FFT_SIGMA_CELLS) is expect_fft, (
            "dx %g km gives sigma %g cells; FFT=%s" % (dx, sig, not expect_fft))
