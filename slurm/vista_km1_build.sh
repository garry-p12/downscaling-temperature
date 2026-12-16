#!/bin/bash
#SBATCH -J km1build
#SBATCH -o logs/km1build_%j.out
#SBATCH -e logs/km1build_%j.err
#SBATCH -p gg,gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 03:00:00
#SBATCH -A ATM23014
#
# Build the 1 km South-Central store. Submit with
# --dependency=afterok:<vista_gate10.sh job> so a builder that cannot
# reproduce the 10 km store never produces a 1 km one.
#
# See configs/data_sc_1km.yaml for why this is expected to make station skill
# WORSE, not better: the octaves below 25 km are flat at ~0.14-0.20 degC over
# five years, the day-varying half is captured at r ~ 0.30, and station RMSE
# has already moved the wrong way three times (0.8993 -> 0.9120 -> 0.9318).
# The result worth having is a fourth point on that line.
#
# RESULT, job 1109547 on 2026-10-30: COMPLETED in 00:42:44, MaxRSS 70.6 GB,
# store 61 GB, check_store ok (21 channels, 1826 days). It started at 13:03 on
# gh, not gg, and not at the 17:20 estimate slurm was quoting - backfill placed
# it ~4 h early in a gap on the GPU partition. So listing both partitions paid
# off, but not the way the comment below predicts: gh freed first.
#
# MaxRSS is the number to watch if this is ever rerun with more channels. The
# 32-day block is 2.47 GB, but the resident cost is dominated by the truth and
# the per-channel day arrays, and 70.6 GB on a 112 GB node leaves little slack.
#
# --stream IS NOT OPTIONAL. 919 x 999 = 918,081 cells, so assemble()'s
# np.stack of (T, C, y, x) is 140.8 GB with a second copy live during it.
# assemble_streaming writes in time blocks; resident cost is the one dynamic
# channel plus the truth, ~13 GB, and a 32-day block is 2.47 GB.
#
# gg FIRST, AND THAT IS NOT A PREFERENCE. This build imports numpy, pandas,
# xarray and rasterio and nothing else - there is no torch anywhere in
# data/build_dataset.py, data/regrid.py, data/covariates.py or common/grid.py -
# so it has no use for a GPU. Queued on gh alone it sat for four hours at
# 360th of 616 pending, competing with training jobs for hardware it cannot
# use. gg is the CPU partition: 148 pending, 144 cores per node, and slurm
# starts the job in whichever of the two frees first.
#
# gh-dev is NOT an option for this one despite being the shallowest queue:
# qdevelopment caps MaxWall at 02:00:00 and this asks for three hours.
# Listing it would make the job unschedulable there, not faster.
#
# NOT A LOGIN NODE: ulimit -v is 8 GB per process there, and the AORC field
# alone is 8.4 GB. Nothing about free memory changes that.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs data_store_sc/km1
echo "=== node $(hostname)  $(date)"; free -g | head -2
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_CONFIG_data=configs/data_sc_1km.yaml
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
export PYTHONUNBUFFERED=1

echo "=== build"
$PYTHON -m data.build_dataset --stream --time-chunk 32
echo "   build exit $?"

echo "=== validate (validity, not existence)"
$PYTHON -m data.check_store data_store_sc/km1/dataset.zarr --channels 21 --days 1826
echo "   check exit $?"
du -sh data_store_sc/km1
echo "=== done $(date)"
