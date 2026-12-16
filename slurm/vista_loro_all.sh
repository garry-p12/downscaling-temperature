#!/bin/bash
#SBATCH -J loroall
#SBATCH -o logs/loroall_%j.out
#SBATCH -e logs/loroall_%j.err
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -A ATM23014
#
# All six leave-one-region-out runs in one job, as a gh-dev path.
#
# gh is dominated by 2-day jobs and gave no start estimate for six separate
# 25-minute submissions. gh-dev caps walltime at 2 h so its nodes cycle, but
# MaxJobsPU is 1 there - so the way to use it is ONE job that loops, not six
# that queue behind each other.
#
# Safe to run alongside the per-pair gh jobs: vista_loro.sh takes a flock per
# (region, seed), so whichever starts a pair first owns it and the other skips.
# Six seeds at ~10.5 min each is ~63 min, inside the 2 h cap.
set -uo pipefail
cd "${WORK}/downscaling"
for REGION in west coast north; do
    for SEED in 1337 7; do
        echo "=============== ${REGION} s${SEED}  $(date +%H:%M:%S)"
        REGION=$REGION SEED=$SEED bash slurm/vista_loro.sh || \
            echo "!!! ${REGION} s${SEED} returned $?"
    done
done
echo "=== all done $(date)"
