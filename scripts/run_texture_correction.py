"""Fit the per-band amplitude correction on train days, score it on test."""
import os, sys
sys.path.insert(0, ".")
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")
import numpy as np
from evaluation.fields import Store, cellwise_corr, highpass, predict_all
from evaluation.spectral import radial_spectrum
from evaluation.texture import DEFAULT_EDGES_KM, apply_gains, describe, fit_gains

ARM = "aorc_s1337"
st = Store("data_store_sc/aorc/dataset.zarr", cfg_name="configs/data_sc_aorc.yaml")
tr, te, hold, land = st.i_train, st.i_test, st.m_hold, st.land
i0, i1, j0, j1 = st.box
dx = st.dx_km
sigma = st.sigma_cells(60.0)
rim = max(2, int(np.ceil(3 * sigma)))
fine = land.copy()
fine[:rim] = False; fine[-rim:] = False; fine[:, :rim] = False; fine[:, -rim:] = False
m = hold & fine & land

truth = st.to_absolute(st.truth())
pred = st.to_absolute(predict_all(st, ARM, "last"))

def fill(F, idx):
    g = F[idx].copy()
    return np.where(np.isfinite(g), g,
                    np.nanmean(np.where(land, g, np.nan), axis=(1, 2))[:, None, None])

# Gains fitted on TRAIN days, over the training region only - the held-out box
# contributes nothing to them, exactly as with the offset estimator.
# Two fits, because WHERE they are estimated turns out to matter more than
# anything else: the model's amplitude deficit is an OUT-OF-SAMPLE effect.
g_in = fit_gains(fill(pred, tr), fill(truth, tr), st.m_train, dx)
g_out = fit_gains(fill(pred, tr), fill(truth, tr), st.m_hold, dx)
print(f"gains on TRAINING cells (in-sample),  {len(tr)} train days:")
print(f"  {describe(g_in)}")
print(f"gains on HELD-OUT cells (out-of-sample), same train days:")
print(f"  {describe(g_out)}\n")
gains = g_out

Tt, Pt = fill(truth, te), fill(pred, te)
Ct = apply_gains(Pt, gains, dx)

crop = lambda f: f[:, i0:i1, j0:j1] - f[:, i0:i1, j0:j1].mean((1, 2))[:, None, None]
A = crop(Tt)

def score(F, name):
    spec = radial_spectrum(crop(F), A, dx_km=dx)
    w = [r["wavelength_km"] for r in spec]
    amp = np.mean([r["amplitude_ratio"] for r, ww in zip(spec, w) if ww <= 60])
    coh = np.mean([r["coherence"] for r, ww in zip(spec, w) if ww <= 60])
    hp = highpass(F, sigma)
    sd = hp.std(0)[m].mean() / highpass(Tt, sigma).std(0)[m].mean()
    rm = float(np.sqrt(np.nanmean((F - Tt)[:, m] ** 2)))
    return name, amp, coh, sd, rm, spec

Ci = apply_gains(Pt, g_in, dx)
rows = [score(Pt, "model as trained"), score(Ci, "+ gains from train cells"),
        score(Ct, "+ gains from holdout")]
print(f"{'':<20}{'amp<60':>9}{'coh<60':>9}{'sd ratio':>10}{'RMSE':>9}")
for n, a, c, s, r, _ in rows:
    print(f"{n:<20}{a:>9.3f}{c:>9.3f}{s:>10.3f}{r:>9.4f}")

print(f"\namplitude ratio by scale (want 1.000 everywhere):")
print(f"{'wavelength km':>14}{'as trained':>12}{'corrected':>11}{'coherence':>11}")
for r0, r1 in zip(rows[0][5], rows[1][5]):
    if r0["wavelength_km"] <= 220:
        print(f"{r0['wavelength_km']:>14.0f}{r0['amplitude_ratio']:>12.3f}"
              f"{r1['amplitude_ratio']:>11.3f}{r1['coherence']:>11.3f}")
