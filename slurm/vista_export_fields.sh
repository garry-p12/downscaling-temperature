#!/bin/bash
#SBATCH -J expfields
#SBATCH -o logs/expfields_%j.out
#SBATCH -e logs/expfields_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gh-dev
#SBATCH -t 01:00:00
#SBATCH -A ATM23014
#
# scripts/export_resolution_fields.py, so F14 can gain its 1 km row.
#
# WHY A COMPUTE NODE. The exporter holds truth, det and coarse over the test
# split simultaneously - 365 x 919 x 999 x 4 = 1.34 GB each at 1 km - and
# predict_all hands it a 6.71 GB per-seed field before slicing. A login node
# caps ulimit -v at 8 GB per process, the same wall that stopped
# resolution_skill.py and --build-panel.
#
# IT EXPORTS ALL FOUR GRIDS, not just 1 km, and that is deliberate. The day
# set is chosen ONCE on the first grid that succeeds (25 km) and reused BY
# DATE everywhere else, so the rows of F14 are the same four days rather than
# merely four days each. Running 1 km alone would have no day set to inherit.
# The three coarse grids re-export identically from cache; the cost is a
# couple of minutes, not a reason to split the job.
#
# CHEAP ONLY BECAUSE THE FIELDS ARE CACHED. vista_km1_cache.sh warmed the
# three 1 km seeds into .field_cache (6.71 GB each, 26 GB total). With a cold
# cache this job pays full inference and will not fit in an hour - see the
# header of vista_resolution_skill.sh for what that cost.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs outputs/resolution/fields
echo "=== node $(hostname)  $(date)"; free -g | head -2
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
export PYTHONUNBUFFERED=1

# The GPU and the block read, for the same reasons vista_resolution_skill.sh
# sets them: predict_all defaults to cpu and no call site passes a device,
# and a {time: 1} chunked 1 km day is otherwise read one chunk at a time.
export DOWNSCALE_DEVICE=cuda
export DOWNSCALE_PREDICT_BLOCK=32

for s in 1337 42 7; do
    [ -f "checkpoints/1km_s${s}/last.pt" ] || {
        echo "!!! checkpoints/1km_s${s}/last.pt missing - train it first"; exit 3; }
done

echo "=== export"
$PYTHON scripts/export_resolution_fields.py --out outputs/resolution/fields
echo "   exit $?"
ls -la outputs/resolution/fields
echo "=== done $(date)"
