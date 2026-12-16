"""Option A: spectral noise injection, scored against the pre-registered criteria."""
import os, sys, gzip
sys.path.insert(0, ".")
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")
import numpy as np, pandas as pd
from evaluation.fields import Store, cellwise_corr, highpass, predict_all
from evaluation.spectral import radial_spectrum
from evaluation.station_panel import CACHE, MIN_HOURS, load_panel
from evaluation.stochastic import crps, fit_residual_bands, make_ensemble, ranks
from evaluation.texture import apply_gains, describe, fit_gains

M = 25
st = Store("data_store_sc/aorc/dataset.zarr", cfg_name="configs/data_sc_aorc.yaml")
tr, te, hold, land = st.i_train, st.i_test, st.m_hold, st.land
dx = st.dx_km
i0, i1, j0, j1 = st.box
sigma = st.sigma_cells(60.0)
rim = max(2, int(np.ceil(3 * sigma)))
fine = land.copy()
fine[:rim] = False; fine[-rim:] = False; fine[:, :rim] = False; fine[:, -rim:] = False
m = hold & fine & land

truth = st.to_absolute(st.truth())
pred = st.to_absolute(predict_all(st, "aorc_s1337", "last"))
def fill(F, idx):
    g = F[idx].copy()
    return np.where(np.isfinite(g), g,
                    np.nanmean(np.where(land, g, np.nan), axis=(1, 2))[:, None, None])
Ptr, Ttr = fill(pred, tr), fill(truth, tr)
Pte, Tte = fill(pred, te), fill(truth, te)

sds = fit_residual_bands(Ptr, Ttr, hold, dx)
print("residual band sd fitted on train days, held-out cells:")
print("  " + "  ".join(f"{s:.4f}" for s in sds))
gains = fit_gains(Ptr, Ttr, hold, dx)
print(f"amplitude gains (for comparison): {describe(gains)}\n")

ens = make_ensemble(Pte, sds, dx, M, seed=1337)
emean = ens.mean(0)
corr = apply_gains(Pte, gains, dx)
print(f"ensemble {ens.shape}, {M} members\n")

crop = lambda f: f[:, i0:i1, j0:j1] - f[:, i0:i1, j0:j1].mean((1, 2))[:, None, None]
A = crop(Tte)
hpT = highpass(Tte, sigma)
def tex(F):
    spec = radial_spectrum(crop(F), A, dx_km=dx)
    w = [r["wavelength_km"] for r in spec]
    return (np.mean([r["amplitude_ratio"] for r, x in zip(spec, w) if x <= 60]),
            np.mean([r["coherence"] for r, x in zip(spec, w) if x <= 60]),
            highpass(F, sigma).std(0)[m].mean() / hpT.std(0)[m].mean(),
            float(np.sqrt(np.nanmean((F - Tte)[:, m] ** 2))))

print(f"{'field':<26}{'amp<60':>9}{'coh<60':>9}{'sd ratio':>10}{'RMSE':>9}")
for name, F in (("deterministic", Pte), ("+ amplitude correction", corr),
                ("ensemble member 0", ens[0]), ("ensemble MEAN", emean)):
    a, c, s, r = tex(F)
    print(f"{name:<26}{a:>9.3f}{c:>9.3f}{s:>10.3f}{r:>9.4f}")

# ---- station structure function + calibration ----------------------------
def obs(u, w, y):
    f = CACHE / f"{u}-{w}-{y}.gz"
    if not f.exists(): return None
    with gzip.open(f, "rt") as fh:
        d = pd.read_fwf(fh, header=None,
                        colspecs=[(0,4),(5,7),(8,11),(11,13),(13,19)],
                        names=["y","m","d","h","tmp"])
    d = d[d.tmp > -9000]
    if d.empty: return None
    t = pd.to_datetime(dict(year=d.y, month=d.m, day=d.d), errors="coerce")
    d = d.assign(t=t).dropna(subset=["t"])
    g = (d.tmp/10.0).groupby(d.t)
    return g.mean()[g.count() >= MIN_HOURS]

def hav(a,b,c,d):
    R=6371.0; p1,p2=np.radians(a),np.radians(c)
    h=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(np.radians(d-b)/2)**2
    return 2*R*np.arcsin(np.sqrt(h))

times = st.times[te]
panel = [s for s in load_panel(st) if obs(s["usaf"], s["wban"], 2023) is not None]
O = {s["key"]: obs(s["usaf"], s["wban"], 2023) for s in panel}
BINS = [(0,30),(30,60),(60,90)]
SF = {n: {b: [] for b in BINS} for n in ("stations","AORC","deterministic","+corr","member")}
for a in range(len(panel)):
    for b in range(a+1, len(panel)):
        s1, s2 = panel[a], panel[b]
        d = hav(s1["lat"],s1["lon"],s2["lat"],s2["lon"])
        bn = next((x for x in BINS if x[0] <= d < x[1]), None)
        if bn is None: continue
        o1,o2 = O[s1["key"]], O[s2["key"]]
        common = o1.index.intersection(o2.index).intersection(times)
        if len(common) < 150: continue
        ig = times.get_indexer(common)
        SF["stations"][bn].append(np.nanvar(o1.reindex(common).values - o2.reindex(common).values))
        for nm, F in (("AORC",Tte),("deterministic",Pte),("+corr",corr),("member",ens[0])):
            SF[nm][bn].append(np.nanvar(F[ig,s1["row"],s1["col"]] - F[ig,s2["row"],s2["col"]]))
print(f"\nday-varying structure function, degC^2 (criteria 1-2)")
print(f"{'separation':>12}" + "".join(f"{n:>15}" for n in SF))
for bn in BINS:
    print(f"{f'{bn[0]}-{bn[1]} km':>12}" + "".join(f"{np.mean(SF[n][bn]):>15.3f}" for n in SF))

allr, cr_e, cr_d = [], [], []
for s in panel:
    o = O[s["key"]]
    common = o.index.intersection(times)
    if len(common) < 100: continue
    ig = times.get_indexer(common); ov = o.reindex(common).values
    e = ens[:, ig, s["row"], s["col"]]
    cr_e.append(crps(e, ov))
    cr_d.append(float(np.mean(np.abs(Pte[ig, s["row"], s["col"]] - ov))))
    allr.append(ranks(e, ov))
allr = np.concatenate(allr)
h = np.bincount(allr, minlength=M+1) / len(allr)
print(f"\ncalibration at {len(cr_e)} stations (criteria 3-4)")
print(f"  ensemble CRPS      {np.mean(cr_e):.4f} degC")
print(f"  deterministic MAE  {np.mean(cr_d):.4f} degC   (CRPS must be <= this)")
print(f"  rank histogram: flat would be {1/(M+1):.4f} each")
print(f"    ends {h[0]:.4f} / {h[-1]:.4f}   middle mean {h[1:-1].mean():.4f}")
print(f"    ends-to-middle ratio {0.5*(h[0]+h[-1])/h[1:-1].mean():.2f}  "
      f"(>1 = under-dispersed, <1 = over-dispersed)")
