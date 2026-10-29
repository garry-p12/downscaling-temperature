#!/bin/bash
#SBATCH -J km1build
#SBATCH -o logs/km1build_%j.out
#SBATCH -e logs/km1build_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -A ATM23014
#
# Build the 1 km South-Central store.
#
# See configs/data_sc_1km.yaml for why this is expected to make station skill
# WORSE, not better. The octaves below 25 km are flat at ~0.15 degC each, the
# day-varying half is captured at r ~ 0.30, and station RMSE has already moved
# the wrong way three times: 0.8993 -> 0.9120 -> 0.9318 at 25/10/5 km. The
# result worth having here is a fourth point on that line.
#
# --stream IS NOT OPTIONAL. The grid is 919 x 999 = 918,081 cells, so
# assemble()'s np.stack of (T, C, y, x) is 140.8 GB with a second copy live
# during the stack. assemble_streaming writes in time blocks instead; the
# resident cost is then the one dynamic channel plus the truth, ~13 GB, and a
# 32-day block is 2.47 GB.
#
# A compute node, and not only because of the stack: load_truth regrids 1826
# days of AORC onto 918k cells, load_statics reads the full 90 m DEM, and
# doy_climatology's np.apply_along_axis iterates 918,081 columns in Python.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs data_store_sc/km1
echo "=== node $(hostname)  $(date)"
free -g | head -2
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_CONFIG_data=configs/data_sc_1km.yaml
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
export PYTHONUNBUFFERED=1

echo "=== build"
$PYTHON -m data.build_dataset --stream --time-chunk 32
echo "   build exit $?"

echo "=== validate (validity, not existence - a corrupt ix_aorc store once"
echo "    reported 'already built' from a bare [ -d ] test)"
$PYTHON -m data.check_store data_store_sc/km1/dataset.zarr --channels 21 --days 1826
echo "   check exit $?"
du -sh data_store_sc/km1
echo "=== done $(date)"
