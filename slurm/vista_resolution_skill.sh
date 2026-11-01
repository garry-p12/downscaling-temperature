#!/bin/bash
#SBATCH -J resskill
#SBATCH -o logs/resskill_%j.out
#SBATCH -e logs/resskill_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 06:00:00
#SBATCH -A ATM23014
#
# scripts/resolution_skill.py, which until now ran on a LOGIN NODE
# (logs/resskill_login.out, 2026-10-29, three grids in a few minutes). The
# 1 km row is what makes that impossible and this wrapper necessary.
#
# WHY NOT A LOGIN NODE ANY MORE. one_grid holds truth, pa, anom, the clim
# broadcast inside to_absolute, and d simultaneously; at 1 km each is
# 919 x 999 x 1826 x 4 = 6.71 GB, so the loop sits near 34 GB plus ~10 GB of
# retained split slices. A login node caps ulimit -v at 8 GB per process.
# This is the same wall that stopped --build-panel until the climatologies
# were made lazy in evaluation/fields.py.
#
# WHY gh AND NOT gg. Unlike vista_km1_build.sh, this one does need the GPU:
# predict_all runs three seeds over 1826 days of full fields. The build is
# pure numpy/xarray and belongs on the CPU partition; this is not.
#
# WALLTIME. Estimated, not measured, and deliberately loose. The 1 km
# training epoch ran 8.6 min for 365 full-field val passes plus 4384 patch
# samples, which puts a full-field forward in the few-tenths-of-a-second
# range; 3 seeds x 1826 days is then well under an hour of compute, with
# Lustre reads of the 61 GB store the likelier cost. 6 h is roughly 2x the
# honest estimate because there is NO RESUME - one_grid either finishes a
# grid or loses it - and a too-short limit here costs a whole queue wait.
# Record the real elapsed time below once it has run.
#
# IT RERUNS ALL FOUR GRIDS, and that is wanted, not waste. main() has no
# per-grid cache, so 25/10/5 are recomputed alongside 1 km; their rows are a
# regression check. The published ladder is station RMSE 0.8993 / 0.9120 /
# 0.9318 and own-grid RMSE 0.6937 / 0.7083 / 0.7515. If any of those moves,
# something other than the new grid changed and the 1 km row is not to be
# trusted either. Adding the 1 km panel does NOT move them by construction:
# the four panels intersect in the same 45 stations the three did, the only
# 1 km-exclusive station being Palacios Municipal, which the 10 km panel
# already lacked.
#
# DISK. predict_all caches each seed's field under .field_cache, 6.71 GB per
# seed at 1 km, so this adds ~20 GB to the 7.1 GB already there.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs outputs/resolution
echo "=== node $(hostname)  $(date)"; free -g | head -2
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
export PYTHONUNBUFFERED=1

# Guard on the thing this job exists to add. A missing 1 km checkpoint would
# otherwise let the script print the same three-grid table it printed on the
# login node and exit 0, which looks like success.
for s in 1337 42 7; do
    [ -f "checkpoints/1km_s${s}/last.pt" ] || {
        echo "!!! checkpoints/1km_s${s}/last.pt missing - train it first"; exit 3; }
done

# Keep the previous answer. The script overwrites resolution_skill.json in
# place, and the three-grid version is the only record of what the numbers
# were before the 1 km row existed.
[ -f outputs/resolution/resolution_skill.json ] && \
    cp -p outputs/resolution/resolution_skill.json \
          outputs/resolution/resolution_skill.3grid.json

echo "=== resolution_skill"
$PYTHON scripts/resolution_skill.py
echo "   exit $?"
du -sh .field_cache
echo "=== done $(date)"
