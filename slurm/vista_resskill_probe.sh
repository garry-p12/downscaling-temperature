#!/bin/bash
#SBATCH -J resprobe
#SBATCH -o logs/resprobe_%j.out
#SBATCH -e logs/resprobe_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gh-dev
#SBATCH -t 00:20:00
#SBATCH -A ATM23014
#
# Twenty minutes to answer one question: does DOWNSCALE_DEVICE=cuda actually
# work for predict_all on a gh node, and how fast is a 1 km day?
#
# Asked separately because the last two walltimes were guesses that cost a
# queue wait each. This one cannot be a guess: it times ONE seed over a
# bounded number of days and divides. A 20 min job on gh-dev starts almost
# immediately, where the 6 h gh job it replaces sat for 14 h.
#
# It deliberately does NOT write to .field_cache (use_cache=False): a partial
# run must not leave an array that a later full run would treat as complete.
# predict_all's own write-then-rename protects against a truncated file, but
# this probe stops early by design, which is a different hazard.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs
echo "=== node $(hostname)  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0
export PYTHONUNBUFFERED=1
export DOWNSCALE_CONFIG_data=configs/data_sc_1km.yaml

$PYTHON - <<'PY'
import os, sys, time
sys.path.insert(0, ".")
import numpy as np, torch
print("torch", torch.__version__, "cuda avail", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), flush=True)

from common.config import load_config
from evaluation.fields import Store, load_checkpoint, NO_NORMALIZE

st = Store("data_store_sc/km1/dataset.zarr", cfg_name="configs/data_sc_1km.yaml")
print("shape", st.shape, "days", st.ds.sizes["time"], flush=True)

for dev in ("cuda", "cpu"):
    if dev == "cuda" and not torch.cuda.is_available():
        continue
    model, mcfg = load_checkpoint("checkpoints/1km_s1337/last.pt", dev,
                                  load_config("model"))
    names = list(mcfg.get("use_channels") or st.stored)
    idx = [st.stored.index(n) for n in names]
    N = 20 if dev == "cuda" else 5      # cpu is the slow one; time fewer
    # Warm up outside the timer: the first cuda call pays context creation and
    # the first zarr read pays a cold chunk, neither of which recurs.
    t_read = t_fwd = 0.0
    for k in range(N + 1):
        t0 = time.perf_counter()
        x = st.ds["input"].isel(time=k).values[idx].copy()
        for c, nm in enumerate(names):
            if nm not in NO_NORMALIZE:
                x[c] = st.nz.transform(f"in::{nm}", x[c])
        np.nan_to_num(x, copy=False)
        t1 = time.perf_counter()
        with torch.no_grad():
            y = model(torch.from_numpy(x).unsqueeze(0).to(dev),
                      {"temp"})["temp"][0, 0].cpu().numpy()
        if dev == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        if k == 0:
            continue                      # warm-up, not counted
        t_read += t1 - t0
        t_fwd += t2 - t1
    per = (t_read + t_fwd) / N
    print(f"{dev}: {per*1000:.0f} ms/day  (read {t_read/N*1000:.0f}, "
          f"fwd {t_fwd/N*1000:.0f})  -> 1826 days x 3 seeds = "
          f"{per*1826*3/60:.0f} min", flush=True)
PY
echo "   exit $?"
echo "=== done $(date)"
