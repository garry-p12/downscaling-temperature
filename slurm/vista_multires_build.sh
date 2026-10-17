#!/bin/bash
#SBATCH -J mrbuild
#SBATCH -o logs/mrbuild_%j.out
#SBATCH -e logs/mrbuild_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:25:00
#SBATCH -A ATM23014
#
# Build the 25 km and 5 km stores only. Split out of vista_multires.sh, which
# asked for 2 h and sat PENDING: backfill takes jobs that fit the gap ahead of
# a reservation, and a 2 h request is hard to place in a 300-deep queue.
#
# Training is a separate job because the two grids have very different costs -
# a 25 km seed is quick on a 38x40 grid, a 5 km seed is ~4x the 10 km cost
# (~42 min) because per-sample work scales with cell count. Bundling them
# forced one long walltime on both.
#
# Compute node, not login: build_dataset stacks the whole (T, C, y, x) array,
# 5.7 GB at 5 km, and the login node killed it with MemoryError.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs
echo "=== node $(hostname)  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8

for spec in "25km:configs/data_sc_25km.yaml:data_store_sc/km25/dataset.zarr" \
            "5km:configs/data_sc_5km.yaml:data_store_sc/km5/dataset.zarr"; do
    tag="${spec%%:*}"; rest="${spec#*:}"; cfg="${rest%%:*}"; store="${rest#*:}"
    echo "=============== $tag  $(date +%H:%M:%S)"

    # A lock, not just the check_store guard below. This script is submitted to
    # both gh and gh-dev on purpose, so whichever partition frees first wins -
    # but check_store only skips a store that is already VALID, and two copies
    # that start minutes apart both see an absent store and both start building
    # it, into the same zarr path. That is a write race, and it is silent: it
    # corrupts the store rather than failing. flock makes the second copy skip.
    lock="logs/.build_${tag}.lock"
    exec 9>"$lock"
    if ! flock -n 9; then
        echo "    another job holds $lock; skipping $tag"
        continue
    fi

    if $PYTHON -m data.check_store "$store" --channels 21 --days 1826 >/dev/null 2>&1; then
        echo "    already valid, skipping"
        flock -u 9
        continue
    fi
    DOWNSCALE_CONFIG_data="$cfg" $PYTHON -u -m data.build_dataset \
        || { echo "!!! $tag build failed"; flock -u 9; continue; }
    $PYTHON -m data.check_store "$store" --channels 21 --days 1826 \
        || { echo "!!! $tag did not validate"; flock -u 9; continue; }
    flock -u 9
done

# The station panel stores row/col as GRID INDICES, so the 10 km panel is
# simply wrong on another grid. load_panel checks res_m and shape against the
# store and raises rather than reusing a stale file, so scoring at 25 km or
# 5 km fails without this - built here, while the store is known good, rather
# than discovered missing by six training jobs.
for spec in "25km:configs/data_sc_25km.yaml:data_store_sc/km25/dataset.zarr" \
            "5km:configs/data_sc_5km.yaml:data_store_sc/km5/dataset.zarr"; do
    tag="${spec%%:*}"; rest="${spec#*:}"; cfg="${rest%%:*}"; store="${rest#*:}"
    [ -d "$store" ] || continue
    echo "=============== $tag station panel  $(date +%H:%M:%S)"
    # --config is not optional here: Store reads target_res_m from the config,
    # so without it the panel is laid out on the 10 km grid and stamped 10 km.
    $PYTHON -m evaluation.station_panel --build-panel --store "$store" \
        --config "$cfg" || echo "!!! $tag panel failed"
done
echo "=== done $(date)"
