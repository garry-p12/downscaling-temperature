#!/bin/bash
# Paper B, Q3: joint temperature + shortwave DeepSD (training/train_joint.py),
# five seeds each of jntaorc (both) and jswaorc (shortwave only), then
# evaluation/joint_report.py against dynaorc. Needs rad_aorc, which the
# radiation coupling job builds. Resumable: a seed with last.pt is skipped.
set -uo pipefail
PYTHON="${PYTHON:-python}"
EPOCHS="${EPOCHS:-20}"
export DOWNSCALE_CONFIG_data=configs/data_sc_dyn.yaml
export DOWNSCALE_MAX_WORKERS="${DOWNSCALE_MAX_WORKERS:-8}"
RAD="${RAD:-/scratch/11755/gurup12/downscaling-radiation/exports/rad10_swin_B_cod_2019_2023.zarr}"
"$PYTHON" -m data.check_store data_store_sc/rad_aorc/dataset.zarr --channels 36 --days 1826 \
    --require fine_swdown nsrdb_swdown || { echo "rad_aorc missing: run the coupling job first"; exit 1; }
read -r -a SEEDS <<< "${SEEDS_OVERRIDE-1337 7 42 2024 31337}"
for arm in jntaorc jswaorc; do
    for seed in "${SEEDS[@]}"; do
        [ -f "checkpoints/${arm}_s$seed/last.pt" ] && { echo "--- ${arm}_s$seed done"; continue; }
        echo "=============== ${arm}_s$seed $(date +%H:%M:%S)"
        "$PYTHON" -u -m training.train_joint --arm "$arm" --seed "$seed" --epochs "$EPOCHS" \
            || echo "[joint] ${arm}_s$seed FAILED"
    done
done
DOWNSCALE_DEVICE=cuda "$PYTHON" -u -m evaluation.joint_report --rad "$RAD" --out outputs/joint --device cuda
echo "=============== done $(date)"
