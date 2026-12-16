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
# MEASURED AT 1 KM. Two jobs, solved together rather than read separately:
# the 1-epoch smoke 1110930 ran 25:42 wall, and the three 20-epoch seeds
# 1110931/2/3 ran 189:46, 190:39 and 195:29 on separate nodes. Solving
# S + E = 25.7 and S + 20E = 189.8 gives a ONE-TIME SETUP of 17.1 min and an
# epoch of 8.6 min. That predicts 190.5 min against the three measured, so
# twenty epochs is ~3.2 h, not the ~10.5 min the 10 km seeds took.
# MaxRSS 27.2 / 21.9 / 16.8 GB.
#
# The first version of this note read the smoke's 25:42 as the epoch cost and
# projected 8.3 h. Wrong by 2.6x, because two thirds of that job was setup -
# check_store streaming the 61 GB store, imports, cold Lustre - which a
# single-epoch run cannot separate from the epoch. One measurement of a sum
# cannot be attributed to one of its terms; two runs at different epoch
# counts can, and that is the whole correction.
#
# The EXPLANATION went with it. That note blamed VALIDATION, on the grounds
# that train.py builds val_ds with patch_size=None so every val day is a
# full-field forward pass at batch_size 1, and put 15 min per epoch on it.
# The 8.6 min epoch leaves no room for that: the training reader alone
# benchmarks at 121.8 ms/sample, which over 1096 days x 4 patches is 8.9 min
# and accounts for essentially the whole epoch. So val is cheap here, not
# dominant - the GH200 clears a 919 x 999 x 21 forward fast enough that 365
# of them vanish into the noise. How the epoch actually splits between reader
# and val is NOT measured, and cannot be from wall clock alone; it needs
# instrumentation inside train.py.
#
# Walltime was raised on the already-queued seeds with
#   scontrol update job=<id> TimeLimit=10:00:00
# which slurm ACCEPTS from an unprivileged user and which preserves accrued
# age (priority stayed 1701, later climbing to 2222). Cancelling and
# resubmitting would have reset it. Verify before assuming the reverse; the
# usual advice is that only operators can raise a limit. That limit was 3x
# the real need - harmless here, but it narrows the gaps backfill can use.
#
# Validation is still diagnostics only, which now matters for a different
# reason than the old note gave. The LR schedule is step-based with no early
# stopping and nothing downstream reads best.pt for these arms -
# resolution_skill.py calls predict_all(st, a, "last") - so val frequency
# cannot touch the trained weights. It is simply not the lever to pull for
# walltime, because it is not where the time goes.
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
