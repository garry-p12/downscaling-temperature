#!/bin/bash
#SBATCH -J loro5
#SBATCH -o logs/loro5_%j.out
#SBATCH -e logs/loro5_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A ATM23014
#
# Leave-one-region-out at 5 km: one region, one seed.
#
# Pairs with the 10 km loro_* runs so the refinement penalty can be tested
# WITHIN each region rather than only over Austin. ~21 min per seed on the
# 185x200 grid (measured, jobs 1077788-90), so 35 min is comfortable.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs checkpoints
: "${REGION:?set REGION}"
: "${SEED:?set SEED}"
CFG="configs/data_sc_5km_${REGION}.yaml"
[ -f "$CFG" ] || { echo "!!! no $CFG"; exit 2; }

echo "=== node $(hostname)  loro5 ${REGION} s${SEED}  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
export DOWNSCALE_CONFIG_data="$CFG"

NAME="loro5_${REGION}_s${SEED}"
exec 9>"logs/.loro5_${REGION}_${SEED}.lock"
if ! flock -n 9; then
    echo "--- another job holds the lock for $NAME; skipping"; exit 0
fi
if [ -f "checkpoints/$NAME/last.pt" ]; then
    echo "--- $NAME already trained"
else
    $PYTHON -u -m training.train --arch deepsd --epochs "${EPOCHS:-20}" \
        --seed "$SEED" --precision fp32 \
        --zarr data_store_sc/km5/dataset.zarr \
        --run-name "$NAME" --num-workers "$NUM_WORKERS" \
        || { echo "!!! $NAME FAILED"; exit 1; }
fi
echo "=== done $(date)"
