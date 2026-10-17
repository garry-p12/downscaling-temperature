#!/bin/bash
#SBATCH -J mrtrain
#SBATCH -o logs/mrtrain_%j.out
#SBATCH -e logs/mrtrain_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A ATM23014
#
# One seed, one grid. Submitted once per (TAG, SEED) rather than as the single
# loop in vista_multires.sh, for two reasons:
#
#   Queue. gh is dominated by 2-day jobs and had 566 of 566 nodes allocated;
#   squeue --start returns N/A for everything on it. Backfill can only place a
#   job that fits the gap ahead of the next reservation, so six short jobs have
#   six chances to be placed where one long job has one. The 2 h vista_multires.sh
#   sat PENDING for exactly this reason.
#
#   Cost. The two grids are not comparable. Per-sample work scales with cell
#   count: 25 km is 38x40 = 1520 cells against 10 km's 9300, and 5 km is
#   185x200 = 37000. Against a MEASURED 10.5 min per seed on the 21-channel
#   10 km store (job 1076761), that is roughly 2 min at 25 km and 42 min at
#   5 km. One walltime for both wastes an hour of 25 km reservation or starves
#   5 km. Walltime is therefore passed in with the submission, not set here.
#
# Do NOT size this from README 10's "DeepSD ~3.5 min" - that is the 8-channel
# store, and trusting it is what made the Tmin job time out.
#
# Requires the store to exist already; built by vista_multires_build.sh. Submit
# with --dependency=afterok:<that job> so a failed build cancels these rather
# than leaving six jobs to fail one at a time on a missing path.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs checkpoints
: "${TAG:?set TAG to 25km or 5km}"
: "${SEED:?set SEED}"

case "$TAG" in
    25km) CFG=configs/data_sc_25km.yaml; STORE=data_store_sc/km25/dataset.zarr ;;
    5km)  CFG=configs/data_sc_5km.yaml;  STORE=data_store_sc/km5/dataset.zarr ;;
    *)    echo "!!! unknown TAG '$TAG'"; exit 2 ;;
esac

echo "=== node $(hostname)  $TAG s$SEED  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh

# check_store, not [ -d ]: a corrupt ix_aorc store once reported "already
# built" from a bare directory test and every number downstream was wrong.
$PYTHON -m data.check_store "$STORE" --channels 21 --days 1826 || {
    echo "!!! $STORE is missing or invalid - build it first"; exit 3; }

NAME="${TAG}_s${SEED}"
if [ -f "checkpoints/$NAME/last.pt" ]; then
    echo "--- $NAME already trained"
else
    # DOWNSCALE_CONFIG_data must be EXPORTED, not set inline on the command:
    # load_config("data") reads the environment, and setting it inline once
    # silently fell back to the Colorado prototype config and downloaded the
    # wrong AORC domain.
    export DOWNSCALE_CONFIG_data="$CFG"
    $PYTHON -u -m training.train \
        --arch deepsd --epochs "${EPOCHS:-20}" --seed "$SEED" \
        --precision fp32 --zarr "$STORE" --run-name "$NAME" \
        --num-workers "$NUM_WORKERS" || { echo "!!! $NAME FAILED"; exit 1; }
fi
echo "=== done $(date)"
