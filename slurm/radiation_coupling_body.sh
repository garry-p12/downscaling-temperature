#!/bin/bash
# Radiation coupling: the dyn arm with its shortwave channel swapped.
#
# dynaorc (coarse POWER shortwave) already exists, five seeds, from
# interaction_target_body.sh. This trains the two swaps on rad_aorc — the
# ix_aorc store plus fine_swdown and nsrdb_swdown (data/make_radiation_store.py)
# — with the SAME 25-channel set except the shortwave channel, then scores all
# three arms with evaluation/radiation_coupling_report.py.
#
# Resumable: the store is rebuilt only if its check fails, a seed with last.pt
# is skipped, so a wall-time kill loses nothing.
set -uo pipefail
PYTHON="${PYTHON:-python}"
EPOCHS="${EPOCHS:-20}"
export DOWNSCALE_CONFIG_data=configs/data_sc_dyn.yaml
export DOWNSCALE_MAX_WORKERS="${DOWNSCALE_MAX_WORKERS:-8}"
export NUM_WORKERS="${NUM_WORKERS:-0}"      # see interaction_target_body.sh
RAD="${RAD:-/scratch/11755/gurup12/downscaling-radiation/exports/rad10_swin_B_cod_2019_2023.zarr}"

BASE="coarse_wind coarse_rh coarse_dewpt dem landcover coastal_dist urban_frac \
land_mask doy_sin doy_cos elev_std slope_mean tpi northness eastness lc_water \
lc_developed lc_barren lc_forest lc_shrub lc_herbaceous lc_cultivated lc_wetland"
# coarse_tmp first: training/train.py recovers the baseline from that index.
FSW="coarse_tmp fine_swdown $BASE"
NSW="coarse_tmp nsrdb_swdown $BASE"
[ "$(echo $FSW | wc -w)" -ne 25 ] && { echo "FSW is not 25 channels"; exit 1; }

if ! "$PYTHON" -m data.check_store data_store_sc/rad_aorc/dataset.zarr --channels 36 --days 1826 \
      --require fine_swdown nsrdb_swdown 2>/dev/null; then
    rm -rf data_store_sc/rad_aorc
    "$PYTHON" -u -m data.make_radiation_store --src data_store_sc/ix_aorc/dataset.zarr \
        --rad "$RAD" --out data_store_sc/rad_aorc/dataset.zarr || { echo "BUILD FAILED"; exit 1; }
fi

read -r -a SEEDS <<< "${SEEDS_OVERRIDE-1337 7 42 2024 31337}"
for spec in "fswaorc FSW" "nswaorc NSW"; do
    set -- $spec
    [ "$2" = FSW ] && chans="$FSW" || chans="$NSW"
    for seed in "${SEEDS[@]}"; do
        name="$1_s$seed"
        [ -f "checkpoints/$name/last.pt" ] && { echo "--- $name done"; continue; }
        echo "=============== $name $(date +%H:%M:%S)"
        "$PYTHON" -u -m training.train --arch deepsd --epochs "$EPOCHS" --seed "$seed" \
            --precision fp32 --zarr data_store_sc/rad_aorc/dataset.zarr --run-name "$name" \
            --num-workers "$NUM_WORKERS" --use-channels $chans || echo "[rad] $name FAILED"
    done
done

DOWNSCALE_DEVICE=cuda "$PYTHON" -u -m evaluation.radiation_coupling_report \
    --out outputs/radiation_coupling --device cuda
# Paper B, Q2: 2023 daily-mean fields for the joint Mesonet check
# (downscaling-radiation/evaluation/mesonet_joint.py samples them at stations).
DOWNSCALE_DEVICE=cuda "$PYTHON" -u -m evaluation.export_joint_fields \
    --out outputs/joint/tmean_test.zarr --arm dynaorc:ix_aorc --arm fswaorc:rad_aorc \
    --arm nswaorc:rad_aorc --device cuda
echo "=============== done $(date)"
