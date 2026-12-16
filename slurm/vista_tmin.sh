#!/bin/bash
#SBATCH -J tmin
#SBATCH -o logs/tmin_%j.out
#SBATCH -e logs/tmin_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH -A ATM23014
#
# 30 minutes, from MEASURED timing rather than the README's.
#
# README 10 quotes "DeepSD ~3.5 min at 20 epochs on a GH200". That figure is
# for the 8-channel store; on this 21-channel one a seed takes ~10.5 min
# (job 1076761: seeds started 00:41:19, 00:52:31, 01:02:22). Sizing a 3-seed
# job off 3.5 min gave 25 minutes, which timed out with the third seed
# unwritten. Do not re-derive the estimate from the README.
#
# Overrunning stays cheap: tmin_body.sh skips any seed whose last.pt exists,
# so a killed job resumes rather than restarting - which is why the two
# completed seeds survived the timeout.
bash slurm/tmin_body.sh
