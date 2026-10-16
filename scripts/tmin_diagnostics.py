"""Were the covariate nulls real, or measured against the wrong variable?

Every covariate result in this project - elev_std, tpi, slope_mean,
northness/eastness, the nine weather-modulated interactions - was measured
against the daily MEAN, and every one came out null. Tmin carries 1.7x the
sub-10 km structure of Tmean (0.2452 against 0.1446 degC, measured from hourly
AORC) and its mechanism is nocturnal cold-air drainage, which is terrain-locked
in a way the mixed-layer daily mean simply is not.

So this asks three questions, none of which needs a model trained:

  1. BUDGET     Is the error still half a uniform daily offset, as it is for
                Tmean (54.1 / 2.5 / 43.4)? If the offset share drops, more of
                the error is spatial and there is more for covariates to do.

  2. TEXTURE    Does Tmin actually carry more fine-scale structure on the
                10 km grid, and is more of it in the static terrain-locked
                half the model already handles well?

  3. TERRAIN    THE ACTUAL QUESTION. How much of the static fine-scale pattern
                is linearly explained by the terrain covariates? If that R^2
                is much higher for Tmin than for Tmean, the nulls were a
                property of the target, not of the covariates.

Run after both Tmin stores exist:
    DOWNSCALE_CONFIG_data=configs/data_sc_tmin.yaml python -m data.build_dataset
    python scripts/tmin_diagnostics.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("DOWNSCALE_MAX_WORKERS", "4")

from evaluation.fields import Store, decompose, highpass        # noqa: E402

TERRAIN = ["elev_std", "tpi", "slope_mean", "northness", "eastness",
           "dem", "coastal_dist", "urban_frac"]
CUT_KM = 60.0


def load(tag, zarr, cfg):
    st = Store(zarr, cfg_name=cfg)
    return tag, st


def r2_on_terrain(field2d, st, mask, names=TERRAIN):
    """Fraction of a static 2-D pattern explained by the terrain covariates.

    Plain least squares with an intercept. Not a model - a ceiling on what any
    method could extract from these channels linearly, which is the right
    comparison when asking whether the channels carry signal at all.
    """
    cols, used = [], []
    for n in names:
        if n not in st.stored:
            continue
        v = st.ds["input"].isel(time=0, channel_in=st.stored.index(n)).values
        if not np.isfinite(v[mask]).all() or v[mask].std() == 0:
            continue
        cols.append((v[mask] - v[mask].mean()) / (v[mask].std() + 1e-9))
        used.append(n)
    A = np.c_[np.column_stack(cols), np.ones(int(mask.sum()))]
    y = field2d[mask]
    y = y - y.mean()
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float((y ** 2).sum())
    return 1.0 - ss_res / ss_tot, used


def main():
    pairs = [("Tmean", "data_store_sc/aorc/dataset.zarr", "configs/data_sc_aorc.yaml"),
             ("Tmin", "data_store_sc/tmin/dataset.zarr", "configs/data_sc_tmin.yaml")]
    missing = [z for _, z, _ in pairs if not (REPO / z).exists()]
    if missing:
        raise SystemExit(f"missing store(s): {missing}\n"
                         f"build with DOWNSCALE_CONFIG_data=configs/data_sc_tmin.yaml "
                         f"python -m data.build_dataset")

    print(f"{'':<8}{'offset%':>9}{'static%':>9}{'remain%':>9}{'total var':>11}"
          f"{'interp RMSE':>13}")
    budgets = {}
    for tag, zarr, cfg in pairs:
        st = Store(zarr, cfg_name=cfg)
        te, hold = st.i_test, st.m_hold
        task = (st.truth() - st.coarse())[te]
        _, _, _, sh = decompose(task, hold)
        budgets[tag] = sh
        rm = float(np.sqrt(np.nanmean(task[:, hold] ** 2)))
        print(f"{tag:<8}{sh['offset']*100:>8.1f}%{sh['static']*100:>8.1f}%"
              f"{sh['remainder']*100:>8.1f}%{sh['total_var']:>11.4f}{rm:>13.4f}")

    print(f"\n{'':<8}{'fine sd':>10}{'static sd':>11}{'varying sd':>12}"
          f"{'static share':>14}")
    stats = {}
    for tag, zarr, cfg in pairs:
        st = Store(zarr, cfg_name=cfg)
        te, land = st.i_test, st.land
        sigma = st.sigma_cells(CUT_KM)
        rim = max(2, int(np.ceil(3 * sigma)))
        finem = land.copy()
        finem[:rim] = False; finem[-rim:] = False
        finem[:, :rim] = False; finem[:, -rim:] = False
        m = st.m_hold & finem & land
        T = st.to_absolute(st.truth())[te]
        T = np.where(np.isfinite(T), T,
                     np.nanmean(np.where(land, T, np.nan), axis=(1, 2))[:, None, None])
        hp = highpass(T, sigma)
        stat_p = hp.mean(0)
        vary = hp - stat_p
        sd_all = float(hp[:, m].std())
        sd_s = float(stat_p[m].std())
        sd_v = float(vary[:, m].std())
        stats[tag] = (st, stat_p, m, sd_all, sd_s, sd_v)
        print(f"{tag:<8}{sd_all:>10.4f}{sd_s:>11.4f}{sd_v:>12.4f}"
              f"{100*sd_s**2/(sd_s**2+sd_v**2):>13.1f}%")

    print(f"\nTHE QUESTION: how much of the static fine-scale pattern do the "
          f"terrain covariates explain?")
    print(f"{'':<8}{'R^2':>8}   channels used")
    for tag, (st, stat_p, m, *_rest) in stats.items():
        r2, used = r2_on_terrain(stat_p, st, m)
        print(f"{tag:<8}{r2:>8.3f}   {', '.join(used)}")

    a, b = stats["Tmean"], stats["Tmin"]
    r2a, _ = r2_on_terrain(a[1], a[0], a[2])
    r2b, _ = r2_on_terrain(b[1], b[0], b[2])
    print(f"\nTmin fine-scale sd is {b[3]/a[3]:.2f}x Tmean's, and terrain "
          f"explains {r2b:.3f} of its static pattern against {r2a:.3f}.")
    if r2b > r2a * 1.25 and b[3] > a[3] * 1.2:
        print("=> The covariates have materially more to work with on Tmin. "
              "The nulls were a property of the target.")
    elif b[3] > a[3] * 1.2:
        print("=> More structure, but no better explained by terrain. More to "
              "predict, not more that these channels can predict.")
    else:
        print("=> No material difference. The nulls were real.")


if __name__ == "__main__":
    main()
