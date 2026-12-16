#!/bin/bash
# Train a DeepSD baseline on the Tmin store and measure what it extracts from
# the day-varying fine-scale component.
#
# WHY A BASELINE SETTLES THE INTERACTION QUESTION WITHOUT AN INTERACTION ARM.
# On Tmean the nine weather-modulated terrain channels failed because their
# ceiling - 0.021 day-varying field R^2 from weather-predicted terrain
# coefficients - sat BELOW the r^2 ~ 0.09 a plain model already extracted from
# the raw channels. They could only add noise.
#
# For Tmin the ceiling is 0.044, measured. The unknown is the other side of
# that comparison, and a baseline measures it. If the baseline's day-varying
# r^2 lands below 0.044 the interactions finally have room and are worth
# building a 25-channel store for; if above, they lose again and we have saved
# the store build.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs checkpoints outputs
echo "=== node $(hostname)  $(date)"

export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export DOWNSCALE_CONFIG_data=configs/data_sc_tmin.yaml
STORE=data_store_sc/tmin/dataset.zarr
EPOCHS="${EPOCHS:-20}"

# NUM_WORKERS=0 IS NOT A PERFORMANCE CHOICE, IT IS THE ONLY SETTING THAT RUNS.
# With the default worker count every job on these stores hung on the first
# `for x, y, m in train_ld` and was killed at its wall limit having produced
# zero batches - thirteen jobs, no epochs, no error message.
export NUM_WORKERS=0

$PYTHON -m data.check_store "$STORE" --channels 21 --days 1826 || {
    echo "!!! Tmin store missing or invalid"; exit 1; }

for seed in 1337 7 42; do
    name="tmin_s${seed}"
    if [ -f "checkpoints/$name/last.pt" ]; then
        echo "--- $name already trained, skipping"; continue
    fi
    echo "=============== $name  $(date +%H:%M:%S)"
    $PYTHON -u -m training.train \
        --arch deepsd --epochs "$EPOCHS" --seed "$seed" \
        --precision fp32 --zarr "$STORE" --run-name "$name" \
        --num-workers "$NUM_WORKERS" || echo "!!! $name FAILED, continuing"
done

echo "=============== day-varying skill vs the 0.044 interaction ceiling"
TC_ZARR="$STORE" TC_CFG=configs/data_sc_tmin.yaml \
    $PYTHON scripts/tmin_model_skill.py --arms tmin_s1337 tmin_s7 tmin_s42

echo "=== done $(date)"
