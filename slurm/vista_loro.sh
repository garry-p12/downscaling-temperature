#!/bin/bash
#SBATCH -J loro
#SBATCH -o logs/loro_%j.out
#SBATCH -e logs/loro_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A ATM23014
#
# Leave-one-region-out. One region, one seed, per job.
#
# Every trained model in this project holds out the same Austin box, so every
# structural claim is potentially a claim about Austin. This retrains the same
# architecture on three other regions chosen for contrast - the roughest and
# highest ground, the flattest and only coastal ground, and moderate plains -
# and asks whether the amplitude/coherence pattern reproduces.
#
# No store rebuild: the holdout is applied from the data config at train time
# and at evaluation time, so only the config differs.
#
# ~10.5 min per seed on the 21-channel 10 km store (measured, job 1076761).
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs checkpoints
: "${REGION:?set REGION to west, coast or north}"
: "${SEED:?set SEED}"
CFG="configs/data_sc_aorc_${REGION}.yaml"
[ -f "$CFG" ] || { echo "!!! no $CFG"; exit 2; }

echo "=== node $(hostname)  loro ${REGION} s${SEED}  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
export DOWNSCALE_CONFIG_data="$CFG"

NAME="loro_${REGION}_s${SEED}"
# A lock per (region, seed). This script is submitted to BOTH gh (one job per
# pair) and gh-dev (one job looping over all pairs), so whichever partition
# frees first wins - but the checkpoint test below only skips work that is
# already FINISHED, and two jobs starting the same pair minutes apart would
# both see no checkpoint and both train into the same directory. Same failure
# the multires build hit; same fix.
mkdir -p logs
exec 9>"logs/.loro_${REGION}_${SEED}.lock"
if ! flock -n 9; then
    echo "--- another job holds the lock for $NAME; skipping"
    exit 0
fi
if [ -f "checkpoints/$NAME/last.pt" ]; then
    echo "--- $NAME already trained"
else
    $PYTHON -u -m training.train --arch deepsd --epochs "${EPOCHS:-20}" \
        --seed "$SEED" --precision fp32 \
        --zarr data_store_sc/aorc/dataset.zarr \
        --run-name "$NAME" --num-workers "$NUM_WORKERS" \
        || { echo "!!! $NAME FAILED"; exit 1; }
fi
echo "=== done $(date)"
