#!/bin/bash
#SBATCH -J diffdev
#SBATCH -o logs/diffdev_%j.out
#SBATCH -e logs/diffdev_%j.err
#SBATCH -p gh-dev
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
# gh-dev, not gh. gh had 566 of 566 nodes allocated and squeue --start
# returned N/A for every job: backfill needs an idle node ahead of a
# reservation and there was no gap to place anything in, so shortening the
# walltime achieved nothing. gh-dev caps walltime at 2 h, so its nodes cycle
# constantly, where gh is dominated by 2-day jobs. MaxJobsPU is 1 there, so
# only one job of mine can use it - this one, because it produces a complete
# result rather than an input to another job.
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
# ARMS=all conditions on the 5-seed deterministic mean instead of one seed,
# which is the only way to compare ensemble-mean RMSE against
# evaluation/stochastic.py fairly - it perturbs the 5-seed field. Writes to
# its own checkpoint and ensemble filename, so it cannot clobber the
# single-seed result.
$PYTHON -u scripts/train_diffusion.py --device cuda --epochs "${EPOCHS:-60}" \
    --members 25 --steps 24 --arms "${ARMS:-one}"
echo "=== done $(date)"
