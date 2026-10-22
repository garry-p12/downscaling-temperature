#!/bin/bash
#SBATCH -J p96
#SBATCH -o logs/p96_%j.out
#SBATCH -e logs/p96_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -A ATM23014
#
# Is the refinement penalty an artefact of patch_size being held fixed in
# CELLS across resolutions?
#
# The scale decomposition showed the 5 km minus 10 km station gap is already
# +0.0201 at a 100 km low-pass, where both grids represent the retained scales
# identically, against +0.0198 with everything retained. The fine bands
# contribute -0.0002. So the penalty lives at large scales.
#
# configs/train.yaml sets patch_size: 48, which is 480 km at 10 km and 240 km
# at 5 km. Refinement halves the receptive field in PHYSICAL units, and large
# scale is exactly where the error is. patch_size 96 at 5 km restores 480 km
# of physical context, holding everything else fixed.
#
# If the gap closes, the refinement penalty is an artefact of a hyperparameter
# held fixed in the wrong units rather than a property of refinement, and the
# "10 km is the right grid" conclusion needs rewriting.
#
# ~4x the pixels per step against the patch-48 run's ~21 min, so ~85 min.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs checkpoints
: "${SEED:?set SEED}"
echo "=== node $(hostname)  patch96 s${SEED}  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
export DOWNSCALE_CONFIG_data=configs/data_sc_5km.yaml

NAME="km5p96_s${SEED}"
exec 9>"logs/.km5p96_${SEED}.lock"
if ! flock -n 9; then echo "--- lock held for $NAME; skipping"; exit 0; fi
if [ -f "checkpoints/$NAME/last.pt" ]; then
    echo "--- $NAME already trained"
else
    $PYTHON -u -m training.train --arch deepsd --epochs "${EPOCHS:-20}" \
        --seed "$SEED" --precision fp32 --patch-size 96 \
        --zarr data_store_sc/km5/dataset.zarr \
        --run-name "$NAME" --num-workers "$NUM_WORKERS" \
        || { echo "!!! $NAME FAILED"; exit 1; }
fi
echo "=== done $(date)"
