#!/bin/bash
#SBATCH -J diffusion
#SBATCH -o logs/diffusion_%j.out
#SBATCH -e logs/diffusion_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:40:00
#SBATCH -A ATM23014
#
# Residual diffusion - the proposal's fourth AI method - posed as a challenger
# to evaluation/stochastic.py, which already delivers a calibrated ensemble
# for a few CPU hours (92% of AORC's short-range structure, CRPS 25% better
# than deterministic MAE, spread-skill 1.07). If diffusion cannot beat that,
# the negative result is the deliverable.
#
# 40 min from a measured CPU smoke test: 137 steps/epoch at 25.5 s on CPU, so
# 60 epochs plus 25-member sampling fits several times over on a GH200. The
# checkpoint is written every epoch and the script resumes from it, so an
# overrun costs a resubmit rather than the run.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs
echo "=== node $(hostname)  $(date)"
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
$PYTHON -u scripts/train_diffusion.py --device cuda --epochs "${EPOCHS:-60}" \
    --members 25 --steps 24
echo "=== done $(date)"
