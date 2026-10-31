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
#   Cost. The grids are not comparable. Per-sample work USED to scale with
#   cell count, because __getitem__ loaded the whole day and then cropped a
#   48x48 patch out of it: 25 km is 38x40 = 1520 cells against 10 km's 9300,
#   and 5 km is 185x200 = 37000. Against a MEASURED 10.5 min per seed on the
#   21-channel 10 km store (job 1076761), that was roughly 2 min at 25 km and
#   42 min at 5 km.
#
#   That scaling no longer holds. The reader now picks the patch window before
#   the read, so GPU work is set by patch_size alone and I/O by the chunking.
#   1 km would otherwise have been ~100x the 10 km cost for the same 48x48
#   patches. Treat the old per-grid timings as upper bounds and keep passing
#   walltime in with the submission rather than setting it here.
#
#   PATCH SIZE IS 48 CELLS AT EVERY GRID, which means the physical extent
#   varies: 1200 km at 25 km, 480 at 10, 240 at 5, and 48 at 1 - smaller than
#   one ~55 km POWER cell. That is a real asymmetry and it is kept anyway,
#   because the other three arms were run this way and changing it at 1 km
#   alone would confound grid with receptive field. The 5 km patch 48 vs 96
#   test found no effect (-0.0000 [-0.0058, +0.0059]), which is the evidence
#   that this matters less than it looks.
#
# MEASURED AT 1 KM, job 1110930 on 2026-10-30: ONE epoch took 25:42 wall,
# MaxRSS 6.6 GB. Twenty epochs is therefore ~8.3 h, not the ~10.5 min the
# 10 km seeds took. The reason is NOT the training reader, which benchmarks
# at 121.8 ms/sample against 40.7 at 10 km - only 3x - and so contributes
# ~9 min per epoch over 1096 days x 4 patches.
#
# It is VALIDATION. train.py builds val_ds with patch_size=None, so every
# val day is a FULL-FIELD forward pass at batch_size 1: 365 days x 919 x 999
# x 21 channels is ~28 GB read and 365 full-grid passes per epoch, about 15
# min. That cost scales with cell count while the training half does not,
# which is the thing the note above gets wrong - it reasons only about
# patch_size and chunking.
#
# Walltime was raised on the already-queued seeds with
#   scontrol update job=<id> TimeLimit=10:00:00
# which slurm ACCEPTS from an unprivileged user and which preserves accrued
# age (priority stayed 1701). Cancelling and resubmitting would have reset
# it. Verify before assuming the reverse; the usual advice is that only
# operators can raise a limit.
#
# If a future 1 km run needs to be shorter, thin VAL, not training. The LR
# schedule is step-based with no early stopping and nothing downstream reads
# best.pt for these arms - resolution_skill.py calls predict_all(st, a,
# "last") - so validation here is diagnostics only and the trained weights
# are unaffected by how often it runs.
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
    1km)  CFG=configs/data_sc_1km.yaml;  STORE=data_store_sc/km1/dataset.zarr ;;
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
