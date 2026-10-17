#!/bin/bash
#SBATCH -J multires
#SBATCH -o logs/multires_%j.out
#SBATCH -e logs/multires_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A ATM23014
#
# Build the 25 km and 5 km stores and train DeepSD on each, so the proposal's
# resolution question is answered by models at each grid rather than only by
# information content.
#
# 2 hours from MEASURED timing: a seed on the 21-channel 10 km store takes
# ~10.5 min (job 1076761), 25 km is ~7x smaller and 5 km ~4x larger, so six
# seeds plus two builds is roughly 80 min. Do NOT re-derive this from
# README 10's 3.5 min, which is the 8-channel store.
#
# A compute node, not a login node: build_dataset stacks the whole
# (T, C, y, x) array, which is 5.7 GB at 5 km, and the login node killed it
# with MemoryError.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs checkpoints
echo "=== node $(hostname)  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh

for spec in "25km:configs/data_sc_25km.yaml:data_store_sc/km25/dataset.zarr" \
            "5km:configs/data_sc_5km.yaml:data_store_sc/km5/dataset.zarr"; do
    tag="${spec%%:*}"; rest="${spec#*:}"; cfg="${rest%%:*}"; store="${rest#*:}"
    echo "=============== $tag store  $(date +%H:%M:%S)"
    if $PYTHON -m data.check_store "$store" --channels 21 --days 1826 >/dev/null 2>&1; then
        echo "    $store already valid"
    else
        DOWNSCALE_CONFIG_data="$cfg" $PYTHON -u -m data.build_dataset || {
            echo "!!! $tag build failed"; continue; }
        $PYTHON -m data.check_store "$store" --channels 21 --days 1826 || {
            echo "!!! $tag did not validate"; continue; }
    fi
    for seed in 1337 7 42; do
        name="${tag}_s${seed}"
        [ -f "checkpoints/$name/last.pt" ] && { echo "--- $name done"; continue; }
        echo "=============== $name  $(date +%H:%M:%S)"
        DOWNSCALE_CONFIG_data="$cfg" $PYTHON -u -m training.train \
            --arch deepsd --epochs "${EPOCHS:-20}" --seed "$seed" \
            --precision fp32 --zarr "$store" --run-name "$name" \
            --num-workers "$NUM_WORKERS" || echo "!!! $name FAILED"
    done
done
echo "=== done $(date)"
