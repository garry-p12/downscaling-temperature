#!/bin/bash
#SBATCH -J km1cache
#SBATCH -o logs/km1cache_%j.out
#SBATCH -e logs/km1cache_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gh
#SBATCH -t 00:30:00
#SBATCH -A ATM23014
#
# ONE seed's 1 km field into .field_cache, and nothing else.
#
# WHY SPLIT THIS OFF. resolution_skill.py --only 1km needs ~80 min: three
# seeds of full-period inference plus the spectrum, ensemble and station
# stages. Asking for 2 h to cover that put it behind every gap shorter than
# 2 h on a partition with 555 pending, and the gh-dev estimate slipped from
# 20:30 tonight to 17:00 tomorrow while it waited. A 30 min job fits gaps a
# 2 h job cannot, and three of them run at the same time rather than in
# series inside one job.
#
# This works only because predict_all CACHES on
# (checkpoint mtime, store path, day count, grid shape), so a later
# resolution_skill run finds the field already computed and skips inference
# entirely. The cache write is atomic - np.save to a temp name then
# os.replace - so a job killed mid-write leaves no half array behind.
#
# COST PER SEED, measured: the input read is 140 GB (1826 days x 21 channels
# x 918,081 cells x 4 B) at 219 MB/s through Store.zread, about 11 min, and
# the forward pass is 10 ms/day on a GH200, about 30 s. The 6.71 GB cache
# write is seconds. 30 min is therefore ~2.5x the estimate, and the estimate
# is measured rather than reasoned this time.
#
# Submit all three with:
#   for s in 1337 42 7; do sbatch --export=ALL,SEED=$s slurm/vista_km1_cache.sh; done
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs
: "${SEED:?set SEED to one of 1337 42 7}"
ARM="1km_s${SEED}"
echo "=== node $(hostname)  $ARM  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0
export PYTHONUNBUFFERED=1
export DOWNSCALE_CONFIG_data=configs/data_sc_1km.yaml
export DOWNSCALE_DEVICE=cuda
export DOWNSCALE_PREDICT_BLOCK=32

[ -f "checkpoints/${ARM}/last.pt" ] || {
    echo "!!! checkpoints/${ARM}/last.pt missing"; exit 3; }

$PYTHON - <<PY
import sys, time
sys.path.insert(0, ".")
import numpy as np
from evaluation.fields import Store, predict_all
st = Store("data_store_sc/km1/dataset.zarr", cfg_name="configs/data_sc_1km.yaml")
print("shape", st.shape, "days", st.ds.sizes["time"], flush=True)
t0 = time.perf_counter()
a = predict_all(st, "${ARM}", "last")
dt = time.perf_counter() - t0
print(f"${ARM}: {dt/60:.1f} min  shape {a.shape} "
      f"mean {float(np.nanmean(a)):.4f} finite {int(np.isfinite(a).sum())}",
      flush=True)
PY
echo "   exit $?"
ls -la .field_cache/ | grep 1km || echo "(no 1km cache entries)"
echo "=== done $(date)"
