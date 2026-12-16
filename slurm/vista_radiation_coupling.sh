#!/bin/bash
#SBATCH -J radcouple
#SBATCH -o logs/radcouple_%j.out
#SBATCH -e logs/radcouple_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 06:00:00
#SBATCH -A ATM23014
#
# Radiation coupling: build rad_aorc, train fswaorc and nswaorc (5 seeds each),
# score against the existing dynaorc arm. Needs the radiation export
# (downscaling-radiation evaluation/export_fields.py) to exist first.
#
# Submit from the repo root:  sbatch slurm/vista_radiation_coupling.sh
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs
echo "=== node $(hostname)  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
bash slurm/radiation_coupling_body.sh
