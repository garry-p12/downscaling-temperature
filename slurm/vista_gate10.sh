#!/bin/bash
#SBATCH -J gate10
#SBATCH -o logs/gate10_%j.out
#SBATCH -e logs/gate10_%j.err
#SBATCH -p gh-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -A ATM23014
#
# The 10 km gate, run as TWO comparisons because the first attempt conflated
# two different questions and could not say which had failed.
#
#   stream vs stack, both built today  -> is assemble_streaming a pure
#                                         refactor? This is the real gate.
#   stack vs shipped                   -> has anything else drifted since the
#                                         store was built on 2026-09-25?
#
# Comparing streamed-today against shipped-five-weeks-ago failed on terrain
# statics (slope_mean, northness, eastness), which the streaming path cannot
# touch - it copies statics[name].values - so that difference had to come
# from somewhere else. Splitting the comparison is the only way to attribute
# it.
#
# RESULT, job 1109452 on 2026-10-29: stream vs stack IDENTICAL on input,
# target, both climatologies AND chunking - assemble_streaming is a pure
# refactor, so the 1 km build is unblocked. stack vs shipped DIFFERS, and
# `scripts/store_drift.py` attributes it: 175 land_mask cells flipped, all
# ocean -> land, in the Gulf corner (rows 60-92, cols 63-99), taking the
# target NaN count from 1449 to 1262. Where both stores are finite the truth
# is EXACTLY equal, and 0 of the drifted cells fall in the scored Austin
# holdout. So the shipped 10 km store is no longer bit-reproducible from a
# clean checkout, and no 10 km number moves. Do not "fix" this by rebuilding
# the shipped store: that would change land_mask under every published result
# to no benefit.
#
# The chunks line differing (1 vs 32) is not drift - this gate builds with
# --time-chunk 32 by design.
#
# Both stores are KEPT on failure. The first version deleted the scratch copy
# before reporting, which left nothing to diagnose.
#
# NOT A LOGIN NODE: ulimit -v is 8 GB per process there and the AORC field
# alone is 8.4 GB, so load_truth cannot complete regardless of free memory.
#
# ON gh-dev, NOT gh: gh had 594 pending against 125 running and returned no
# start estimate at all, while gh-dev had 38 pending against 6 and was giving
# concrete start times. The gate is an hour; it does not need the big
# partition.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs
# Job-unique, so two copies of this job cannot overwrite each
# other's stores if it is ever queued on two partitions at once.
ST="${SCRATCH}/g_stream_${SLURM_JOB_ID:-local}"
SK="${SCRATCH}/g_stack_${SLURM_JOB_ID:-local}"
rm -rf "${ST}" "${SK}"; mkdir -p "${ST}" "${SK}"
echo "=== node $(hostname)  $(date)"; free -g | head -2
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_CONFIG_data=configs/data_sc_aorc.yaml
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
export PYTHONUNBUFFERED=1

echo; echo "=== build 1/2: streamed"
$PYTHON -m data.build_dataset --stream --time-chunk 128 --out-zarr "${ST}/dataset.zarr"
echo "   exit $?"
echo; echo "=== build 2/2: stacked (the original path)"
$PYTHON -m data.build_dataset --out-zarr "${SK}/dataset.zarr"
echo "   exit $?"

echo; echo "################ GATE: streamed vs stacked, same day ################"
$PYTHON cmp_stores.py "${SK}/dataset.zarr" "${ST}/dataset.zarr"; gate=$?

echo; echo "################ DRIFT: stacked today vs shipped ####################"
$PYTHON cmp_stores.py data_store_sc/aorc/dataset.zarr "${SK}/dataset.zarr"; drift=$?

echo; echo "gate(stream vs stack)=${gate}  drift(stack vs shipped)=${drift}"
echo "stores kept at ${ST} and ${SK}"
[ "${gate}" -ne 0 ] && { echo "GATE FAILED - streaming is not a pure refactor"; exit 1; }
echo "GATE PASSED"
echo "=== done $(date)"
