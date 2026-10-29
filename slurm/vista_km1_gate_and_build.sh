#!/bin/bash
#SBATCH -J km1gate
#SBATCH -o logs/km1gate_%j.out
#SBATCH -e logs/km1gate_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 05:00:00
#SBATCH -A ATM23014
#
# Two steps, and the first gates the second.
#
# STEP 1 - the 10 km regression gate. assemble_streaming must reproduce the
# SHIPPED 10 km store exactly, or every published result stops being
# reproducible from a clean checkout, which is a worse outcome than not
# having 1 km at all. Rebuild data_store_sc/aorc with --stream into a scratch
# path and compare input, target, split, every climatology and the chunking,
# with array_equal rather than allclose. A streaming rewrite of a builder is
# only safe as a pure refactor.
#
# STEP 2 - the 1 km build, run ONLY if step 1 passes. See
# configs/data_sc_1km.yaml for why this is expected to make station skill
# worse rather than better.
#
# A compute node, not a login node. An earlier attempt at the gate on the
# login node died with MemoryError inside the conservative regrid: the AORC
# temperature field alone is 1826 x 960 x 1200 float32 = 8.4 GB and the login
# node had 9 GB free while seven of the radiation project's download workers
# were running.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs
GATE="${SCRATCH}/km1gate"
rm -rf "${GATE}"; mkdir -p "${GATE}"

echo "=== node $(hostname)  $(date)"
free -g | head -2
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
export PYTHONUNBUFFERED=1

echo
echo "=== STEP 1/2: rebuild the 10 km store with --stream"
DOWNSCALE_CONFIG_data=configs/data_sc_aorc.yaml \
  $PYTHON -m data.build_dataset --stream --time-chunk 128 \
  --out-zarr "${GATE}/dataset.zarr"
rc=$?
echo "   build exit ${rc}"
if [ "${rc}" -ne 0 ]; then echo "GATE ABORTED: the streamed build failed"; exit 1; fi

echo
echo "=== STEP 1/2: compare streamed vs shipped"
$PYTHON cmp_stores.py data_store_sc/aorc/dataset.zarr "${GATE}/dataset.zarr"
gate=$?
$PYTHON - <<'EOF'
import json
a = json.load(open("data_store_sc/aorc/norm_stats.json"))
import os
b = json.load(open(os.environ["SCRATCH"] + "/km1gate/norm_stats.json"))
diff = [k for k in a if k in b and a[k] != b[k]]
print("norm stats: keys equal", set(a) == set(b), "| differing:", diff or "none")
EOF

if [ "${gate}" -ne 0 ]; then
  echo
  echo "GATE FAILED - the streamed builder does not reproduce the 10 km store."
  echo "Not building 1 km. Fix assemble_streaming first; a 1 km store built"
  echo "by a builder that cannot reproduce 10 km would mean nothing."
  exit 1
fi
echo "GATE PASSED"
rm -rf "${GATE}"

echo
echo "=== STEP 2/2: build the 1 km store"
date
DOWNSCALE_CONFIG_data=configs/data_sc_1km.yaml \
  $PYTHON -m data.build_dataset --stream --time-chunk 32
echo "   build exit $?"

echo
echo "=== validate (validity, not existence)"
$PYTHON -m data.check_store data_store_sc/km1/dataset.zarr --channels 21 --days 1826
echo "   check exit $?"
du -sh data_store_sc/km1
echo "=== done $(date)"
