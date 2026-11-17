#!/bin/bash
#SBATCH -J lcurve
#SBATCH -o logs/lcurve_%j.out
#SBATCH -e logs/lcurve_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gh
#SBATCH -t 02:00:00
#SBATCH -A ATM23014
#
# The learning curve at 10 km. See slurm/learning_curve_body.sh for the design
# and the arms; this file only sets the environment the cluster needs.
#
# WALLTIME. 02:00:00 is both the estimate (~1.8 h for nine runs) and gh-dev's
# MaxWall, so this job can be moved to gh-dev for backfill while it is still
# PENDING:  scontrol update job=<id> Partition=gh-dev
# Raising the limit later is not possible on a RUNNING job, so if it does time
# out, just resubmit - the body skips every seed whose last.pt already exists.
#
# Submit from the repo root:  sbatch slurm/vista_learning_curve.sh
set -euo pipefail

ROOT="${WORK}/downscaling"          # $WORK already ends in /vista
cd "$ROOT"
mkdir -p logs

echo "=== node $(hostname)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

source "${WORK}/miniforge3/etc/profile.d/conda.sh"
conda activate dsc
python -c "import torch; print('torch', torch.__version__,
           '| cuda', torch.cuda.is_available())" || true

export DOWNSCALE_CONFIG_data=configs/data_sc_aorc.yaml
export WANDB_MODE=offline          # compute nodes have no outbound network
export PYTHONUNBUFFERED=1

export PYTHON=python
export PRECISION=fp32

source slurm/learning_curve_body.sh

echo "=== scoring"
python -u scripts/learning_curve.py --out outputs/learning_curve
echo "   exit $?"
echo "=== done $(date)"
