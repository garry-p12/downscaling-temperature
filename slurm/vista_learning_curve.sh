#!/bin/bash
#SBATCH -J lcurve
#SBATCH -o logs/lcurve_%j.out
#SBATCH -e logs/lcurve_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gh-dev
#SBATCH -t 02:00:00
#SBATCH -A ATM23014
#
# The learning curve at 10 km. See slurm/learning_curve_body.sh for the design
# and the arms; this file only sets the environment the cluster needs.
#
# WALLTIME. 02:00:00, gh-dev's MaxWall, against a measured ~67 min of training
# (see learning_curve_body.sh for the per-seed timings) plus the loader probe
# below. gh-dev because gh quoted a fresh 2 h job 30 h out; gh-dev starts in
# about a minute whenever its one-job-per-user slot is free. Raising the limit
# later is not possible on a RUNNING job, so if it does time out, just resubmit
# - the body skips every seed whose last.pt already exists.
#
# THE LOADER PROBE. Three jobs (1148014, 1149047, 1149544) hung on the FIRST
# batch on three different nodes: dataset built, model built, workers forked,
# then every process asleep with the GPU at 0% and no [train] e0 s0 line. The
# cause is not this experiment's code - a run with no --train-since at all hung
# the same way, while the same run with 0 workers trained. zarr 3.1.6 serves
# reads through an asyncio event loop whose locks a fork copies in a held state.
#
# So the mode is MEASURED here rather than assumed: a one-epoch probe under
# `timeout` tries spawn first (fresh interpreter per worker, nothing inherited,
# full throughput) and falls back to 0 workers (in-process, ~4x slower but
# known-good). Either way the arms train under a loader that has been shown to
# produce a step on THIS node.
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

# --- loader probe ------------------------------------------------------------
V2_PROBE=$(grep -A2 '^V2="' slurm/covariate_ablation_body.sh \
           | tr '\n' ' ' | tr -d '\\' | sed 's/.*V2="//; s/".*//')
probe () {   # args... -> 0 if a training step printed
    timeout 300 python -u -m training.train --arch deepsd --epochs 1 \
        --seed 1337 --run-name probe_loader --zarr data_store_sc/aorc/dataset.zarr \
        --precision fp32 --train-since 2021-01-01 --use-channels $V2_PROBE "$@" \
        2>&1 | grep -qE '^\[train\] e0 s0'
}

echo "=== loader probe: spawn, 4 workers"
if probe --num-workers 4 --mp-start spawn; then
    export LOADER_ARGS="--num-workers 4 --mp-start spawn"
    echo "=== spawn works -> LOADER_ARGS='${LOADER_ARGS}'"
else
    export LOADER_ARGS="--num-workers 0"
    echo "=== spawn did NOT produce a step -> falling back to '${LOADER_ARGS}'"
    echo "=== NOTE: 0 workers is ~4x slower; 02:00:00 will not hold all nine"
    echo "===       seeds, so expect to resubmit - the last.pt guard resumes."
fi
rm -rf checkpoints/probe_loader

source slurm/learning_curve_body.sh

echo "=== scoring"
python -u scripts/learning_curve.py --out outputs/learning_curve
echo "   exit $?"
echo "=== done $(date)"
