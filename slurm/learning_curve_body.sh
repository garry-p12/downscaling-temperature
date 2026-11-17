#!/bin/bash
# Does the 10 km model have enough training days, or is the record the ceiling?
#
# Every result in this project trains on 2019-2021 (1096 days). Nothing has
# tested whether that is enough. The project's own findings say the TARGET was
# the ceiling - ten architectures, five covariate sets, a spectral loss and
# temporal context all moved nothing - and grid refinement is flat below 5 km.
# Training-set SIZE is the one axis never varied, and POWER and AORC both hold
# ~45 more years, so the answer decides whether fetching them is worth it.
#
# THE ARMS. Same architecture, channels, precision and schedule as the
# published aorc_* arm; only the number of training days differs.
#
#   lc365   2021 only          365 days   20 epochs
#   lc731   2020-2021          731 days   20 epochs
#   (1096)  aorc_s*           1096 days   20 epochs   ALREADY TRAINED, reused
#   lc365x  2021 only          365 days   60 epochs   step-matched control
#
# WHY TRIM INSTEAD OF REBUILD. training/dataset.py takes --train-since, which
# drops training days before a date and leaves val and test whole. Rebuilding
# the store with a shorter train window would move val and test as well, and
# arms selected and scored on different years answer a different question.
#
# WHY THE MOST RECENT DAYS. The trim keeps the days nearest val/test, so the
# arms differ in LENGTH alone. Keeping the oldest days instead would confound
# "less data" with "data further from the year being scored".
#
# WHY lc365x EXISTS. At fixed epochs a third of the data is also a third of the
# gradient steps, so a gap between lc365 and the 1096-day arm has two possible
# causes. At batch 8 with 4 patches per day the arms run:
#
#   aorc   548 steps/ep x 20 = 10960      lc365   182 x 20 =  3640
#   lc731  365 steps/ep x 20 =  7300      lc365x  182 x 60 = 10920
#
# so lc365x matches the 1096-day arm's step count to within 0.4% while seeing
# a third of the days. If lc365x closes the gap, the shortfall was
# optimisation; if it does not, it was data.
#
# COST, MEASURED not guessed. logs/aorctrain_1025562.out timestamps four
# consecutive 1096-day / 20-epoch seeds at 10:49, 10:25, 10:15 and 10:26, so
# 10.4 min per seed. Scaling by days x epochs:
#
#   lc365    3.5 min/seed    lc731   6.9 min/seed    lc365x  10.4 min/seed
#
# Three seeds each is 62 min of training, ~67 with startup and scoring, which
# is what 01:30:00 is sized against. The last.pt guard below makes a timeout
# recoverable - a resubmit picks up where this left off.
set -uo pipefail
PYTHON="${PYTHON:-python}"
PRECISION="${PRECISION:-fp32}"
ZARR="data_store_sc/aorc/dataset.zarr"

# The same 13 channels as the published arm, parsed from the file that defines
# them rather than copied, so the two cannot drift apart.
V2=$(grep -A2 '^V2="' slurm/covariate_ablation_body.sh \
     | tr '\n' ' ' | tr -d '\\' | sed 's/.*V2="//; s/".*//')
NCH=$(echo $V2 | wc -w)
[ "$NCH" -ne 13 ] && { echo "parsed $NCH channels, expected 13"; exit 1; }

[ -d "$ZARR" ] || { echo "!!! $ZARR missing - run slurm/vista_aorc_truth.sh first"; exit 3; }

export DOWNSCALE_CONFIG_data=configs/data_sc_aorc.yaml

read -r -a SEEDS <<< "${SEEDS_OVERRIDE-1337 7 42}"

# LOADER_ARGS carries the DataLoader settings the caller established work on
# this node (see vista_learning_curve.sh, which smoke-tests them first). It is
# deliberately NOT defaulted here: an empty value means torch's own default, so
# this body keeps behaving exactly as it did for the published arm.
#
# tag:since:epochs. The 1096-day arm is absent on purpose: it is aorc_s*,
# already trained under exactly these settings, and retraining it here would
# produce a second copy that could silently disagree with the published one.
ARMS="lc365:2021-01-01:20 lc731:2020-01-01:20 lc365x:2021-01-01:60"

for arm in $ARMS; do
    tag_base="${arm%%:*}"; rest="${arm#*:}"
    since="${rest%%:*}"; epochs="${rest##*:}"
    for seed in "${SEEDS[@]}"; do
        tag="${tag_base}_s${seed}"
        [ -f "checkpoints/${tag}/last.pt" ] && { echo "=== $tag done, skipping"; continue; }
        echo "=============== ${tag}  since=${since} epochs=${epochs}  $(date +%H:%M:%S)"
        "$PYTHON" -u -m training.train --arch deepsd --epochs "$epochs" \
            --seed "$seed" --run-name "$tag" --zarr "$ZARR" \
            --precision "$PRECISION" --train-since "$since" \
            ${LOADER_ARGS:-} \
            --use-channels $V2 || echo "[lc] $tag FAILED, continuing"
    done
done
echo "=== done $(date +%H:%M:%S)"
