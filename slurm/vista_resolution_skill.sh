#!/bin/bash
#SBATCH -J resskill
#SBATCH -o logs/resskill_%j.out
#SBATCH -e logs/resskill_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -p gh-dev
#SBATCH -t 02:00:00
#SBATCH -A ATM23014
#
# scripts/resolution_skill.py for the 1 km grid ALONE. The other three ran on
# a login node in minutes (logs/resskill_login.out, 2026-10-29) and still do;
# only 1 km needs a compute node, so only 1 km is queued here.
#
# WHY NOT A LOGIN NODE FOR 1 KM. one_grid holds truth, pa, anom, the clim
# broadcast inside to_absolute, and d simultaneously; at 1 km each is
# 919 x 999 x 1826 x 4 = 6.71 GB, so the loop sits near 34 GB plus ~10 GB of
# retained split slices. A login node caps ulimit -v at 8 GB per process.
# This is the same wall that stopped --build-panel until the climatologies
# were made lazy in evaluation/fields.py.
#
# WHY gh-dev, 2 h, AND --only 1km. The first version of this job asked for
# 6 h on gh and sat PENDING for 14 h at Reason=Priority with StartTime
# Unknown, because gh had 569 of 569 nodes allocated against 555 pending.
# Three separate mistakes, all mine:
#
#   The walltime was a guess doubled. The honest estimate was ~3 h and that
#   estimate ignored evidence already in hand: training does 365 full-field
#   1 km val passes inside an 8.6 min epoch, so 1826 days x 3 seeds of
#   inference is tens of minutes, not hours. Backfill can only use a gap big
#   enough for the limit asked, so 6 h bought nothing and cost placement.
#
#   It scored all four grids to get one row, making the three cheap grids
#   wait for a slot they do not need.
#
#   1 km is LAST in GRIDS and the script wrote once at the end, so a
#   walltime kill would have lost exactly the row the job existed for.
#   resolution_skill.py now writes after every grid and takes --only.
#
# gh-dev had 33 pending against 5 running on 20 nodes, quotes concrete start
# times where gh quotes N/A, and caps MaxWall at 02:00:00 - which the real
# cost fits inside. Same reasoning as vista_gate10.sh. If this is ever
# killed at 2 h, the per-grid timing line tells you the real number; move it
# to gh with THAT as the limit, not another guess.
#
# MEASURED, job 1119610 on gh-dev: every stage but the ensemble came in at
# 0.7 min. Do NOT read that as the job being cheap - it is cheap only because
# the three seed fields were cached first by vista_km1_cache.sh, and only
# after the ensemble smoother was threaded. A run with a cold .field_cache
# pays the inference again.
#
# IT SCORES ONLY 1 KM, so the 25/10/5 rows in the table come from the
# previous json and are NOT a regression check on this run. To make them one,
# run the three on a login node first:
#   python scripts/resolution_skill.py --only 25km aorc 5km
# and confirm station RMSE 0.8993 / 0.9120 / 0.9318 and own-grid RMSE
# 0.6937 / 0.7083 / 0.7515 before trusting the 1 km row beside them.
#
# The station intersection does not depend on --only: common_station_keys
# reads all four panels regardless, so station RMSE stays the same quantity
# in every row. The four panels intersect in the same 45 stations the three
# did, the only 1 km-exclusive station being Palacios Municipal, which the
# 10 km panel already lacked.
#
# DISK. predict_all caches each seed's field under .field_cache, 6.71 GB per
# seed at 1 km, so this adds ~20 GB to the 7.1 GB already there.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs outputs/resolution
echo "=== node $(hostname)  $(date)"; free -g | head -2
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
export PYTHONUNBUFFERED=1

# THE GPU, EXPLICITLY. predict_all defaults to cpu and no call site in the
# repo passes a device, so the first attempt at this job spent 2 h doing
# 919 x 999 convolutions on one core while this node's GH200 idled. Measured
# on job 1117041: forward pass 10 ms on cuda against 8822 ms on cpu.
export DOWNSCALE_DEVICE=cuda

# And the read, which is what dominates once the forward pass is 10 ms. The
# same job measured a cold single-day read at 2975 ms - 26 MB/s, because
# {time: 1, y: 128, x: 128} chunking makes one 1 km day 1,344 separate ~57 KB
# reads. predict_all now fetches a block of days per call; 32 days is 2.5 GB
# resident at this grid.
export DOWNSCALE_PREDICT_BLOCK=32

# And the ensemble, which is what dominates once BOTH of those are fixed.
# Job 1119610 cleared the truth read, all three cached seeds and the spectrum
# in 0.7 min each and then spent 39 min in make_full_ensemble, which builds a
# full (8, T, 919, 999) field per seed to keep 45 station columns from it. The
# cost is decompose_bands' per-day Gaussian: O(cells x sigma), and 1 km has
# 99x the 10 km cells with 10x the sigma. evaluation/texture.py now threads
# that loop over days - bit-identical, since day k depends on day k alone.
# This node has 72 cores; the filter is memory-bandwidth bound well before it
# runs out of them, so 32 is a ceiling that leaves the measured 3.66x-on-8
# room to scale without thrashing.
export DOWNSCALE_SMOOTH_WORKERS=32

# Guard on the thing this job exists to add. A missing 1 km checkpoint would
# otherwise let the script print the same three-grid table it printed on the
# login node and exit 0, which looks like success.
for s in 1337 42 7; do
    [ -f "checkpoints/1km_s${s}/last.pt" ] || {
        echo "!!! checkpoints/1km_s${s}/last.pt missing - train it first"; exit 3; }
done

# Keep the previous answer. The script overwrites resolution_skill.json in
# place, and the three-grid version is the only record of what the numbers
# were before the 1 km row existed.
#
# WRITE-ONCE, and that is the whole point of the -f test. The first version
# copied unconditionally, so the SECOND successful run copied an
# already-four-row json over the backup and the file named 3grid stopped
# holding three grids. A backup that the next run overwrites is not a backup.
# Jobs 1120206 and 1120207 both completed - the gh and gh-dev copies of the
# same work - and the second one destroyed the record the first had kept. It
# was recoverable only because resolution_skill.prefix.json happened to exist.
if [ -f outputs/resolution/resolution_skill.json ] && \
   [ ! -f outputs/resolution/resolution_skill.3grid.json ]; then
    cp -p outputs/resolution/resolution_skill.json \
          outputs/resolution/resolution_skill.3grid.json
fi

echo "=== resolution_skill --only ${ONLY:-1km}"
$PYTHON scripts/resolution_skill.py --only ${ONLY:-1km}
echo "   exit $?"
du -sh .field_cache
echo "=== done $(date)"
