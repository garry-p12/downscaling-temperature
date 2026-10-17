#!/bin/bash
#SBATCH -J solar
#SBATCH -o logs/solar_%j.out
#SBATCH -e logs/solar_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -A ATM23014
#
# Build the solar store and train DeepSD on it. This is the proposal's claim
# that "there is no unique model that will be best for all the parameters of
# interest" - untested here, because every result so far is temperature.
#
# Solar is the sharpest available test and the one Austin Energy cares most
# about: its spatial structure is set by cloud fields, not terrain, so the
# terrain-locked/day-varying split that organises every temperature result
# in this project should NOT carry over. If it does, that is a surprise worth
# reporting; if it does not, the proposal's claim is quantified.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs checkpoints
echo "=== node $(hostname)  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
CFG=configs/data_sc_solar.yaml
STORE=data_store_sc/solar/dataset.zarr

if $PYTHON -m data.check_store "$STORE" --channels 21 --days 1826 >/dev/null 2>&1; then
    echo "--- store already valid"
else
    DOWNSCALE_CONFIG_data=$CFG $PYTHON -u -m data.build_dataset || {
        echo "!!! solar build failed"; exit 1; }
    $PYTHON -m data.check_store "$STORE" --channels 21 --days 1826 || {
        echo "!!! solar store did not validate"; exit 1; }
fi

for seed in 1337 7 42; do
    name="solar_s${seed}"
    [ -f "checkpoints/$name/last.pt" ] && { echo "--- $name done"; continue; }
    echo "=============== $name  $(date +%H:%M:%S)"
    DOWNSCALE_CONFIG_data=$CFG $PYTHON -u -m training.train \
        --arch deepsd --epochs "${EPOCHS:-20}" --seed "$seed" \
        --precision fp32 --zarr "$STORE" --run-name "$name" \
        --num-workers "$NUM_WORKERS" || echo "!!! $name FAILED"
done

echo "=============== solar structure split vs temperature"
TC_ZARR="$STORE" TC_CFG=$CFG $PYTHON scripts/terrain_ceiling.py || true
echo "=== done $(date)"
