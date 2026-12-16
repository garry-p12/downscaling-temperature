#!/bin/bash
#SBATCH -J lcscore
#SBATCH -o logs/lcscore_%j.out
#SBATCH -e logs/lcscore_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gh-dev
#SBATCH -t 01:30:00
#SBATCH -A ATM23014
#
# Score the learning curve from checkpoints that already exist. Training and
# scoring were one job (vista_learning_curve.sh) until the nine seeds plus
# eight scoring passes overran gh-dev's 2 h MaxWall with ~2 min to spare; the
# scorer writes its JSON only at the end, so that lost all 44 min of it.
#
# Splitting it out costs one queue wait and makes the expensive half
# independently resumable. ~5.5 min per arm per checkpoint, measured in
# logs/lcurve_1149843.out.
#
#   sbatch slurm/vista_lc_score.sh            # both checkpoints, ~45 min
#   sbatch slurm/vista_lc_score.sh last       # the headline table, ~17 min
set -euo pipefail
WHICH="${1:-both}"

ROOT="${WORK}/downscaling"
cd "$ROOT"
mkdir -p logs

echo "=== node $(hostname)  $(date)   which=${WHICH}"
source "${WORK}/miniforge3/etc/profile.d/conda.sh"
conda activate dsc

export DOWNSCALE_CONFIG_data=configs/data_sc_aorc.yaml
export PYTHONUNBUFFERED=1

# The nine seeds must be on disk; this job never trains.
for t in lc365 lc731 lc365x; do
    for s in 1337 7 42; do
        [ -f "checkpoints/${t}_s${s}/last.pt" ] \
            || { echo "!!! checkpoints/${t}_s${s}/last.pt missing"; exit 3; }
    done
done
echo "=== all nine seeds present"

python -u scripts/learning_curve.py --out outputs/learning_curve --which "$WHICH"
echo "=== done $(date)"
