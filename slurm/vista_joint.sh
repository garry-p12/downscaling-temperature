#!/bin/bash
#SBATCH -J joint
#SBATCH -o logs/joint_%j.out
#SBATCH -e logs/joint_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 06:00:00
#SBATCH -A ATM23014
#
# Paper B, Q3: joint temperature + shortwave DeepSD, 5 seeds x 2 arms, then the
# report against dynaorc. Submit with --dependency=afterok:<radcouple job>.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs
echo "=== node $(hostname)  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
bash slurm/joint_body.sh
