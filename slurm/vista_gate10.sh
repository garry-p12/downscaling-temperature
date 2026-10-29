#!/bin/bash
#SBATCH -J gate10
#SBATCH -o logs/gate10_%j.out
#SBATCH -e logs/gate10_%j.err
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:45:00
#SBATCH -A ATM23014
#
# The 10 km regression gate, on its own so it backfills.
#
# assemble_streaming must reproduce the SHIPPED 10 km store exactly, or every
# published result stops being reproducible from a clean checkout. Rebuild
# data_store_sc/aorc with --stream into scratch and compare input, target,
# split, every climatology, the norm stats and the chunking with array_equal
# rather than allclose.
#
# WHY NOT A LOGIN NODE: ulimit -v is 8388608 KB there - 8 GB of address space
# per process, confirmed by probe (8 GB allocates, 12 GB raises MemoryError).
# The AORC temperature field alone is 1826 x 960 x 1200 float32 = 8.4 GB, so
# load_truth cannot complete regardless of how much memory is free. Two
# earlier attempts died in zstd decompress inside the conservative regrid and
# the free-memory reading had nothing to do with it.
#
# WHY SPLIT FROM THE 1 KM BUILD: gh had 597 pending jobs. This script's
# sibling notes that short jobs get more backfill chances than one long one,
# so the gate asks 45 minutes and the build is a separate, dependent job.
set -uo pipefail
cd "${WORK}/downscaling"
mkdir -p logs
GATE="${SCRATCH}/km1gate"
rm -rf "${GATE}"; mkdir -p "${GATE}"
echo "=== node $(hostname)  $(date)"; free -g | head -2
export PYTHON="${WORK}/miniforge3/envs/dsc/bin/python"
export DOWNSCALE_MAX_WORKERS=8
export NUM_WORKERS=0      # load-bearing; see slurm/tmin_body.sh
export PYTHONUNBUFFERED=1

DOWNSCALE_CONFIG_data=configs/data_sc_aorc.yaml \
  $PYTHON -m data.build_dataset --stream --time-chunk 128 \
  --out-zarr "${GATE}/dataset.zarr"
rc=$?; echo "   build exit ${rc}"
[ "${rc}" -ne 0 ] && { echo "GATE ABORTED: streamed build failed"; exit 1; }

echo; echo "=== compare streamed vs shipped"
$PYTHON cmp_stores.py data_store_sc/aorc/dataset.zarr "${GATE}/dataset.zarr"
gate=$?
$PYTHON - <<'PYEOF'
import json, os
a = json.load(open("data_store_sc/aorc/norm_stats.json"))
b = json.load(open(os.environ["SCRATCH"] + "/km1gate/norm_stats.json"))
d = [k for k in a if k in b and a[k] != b[k]]
print("norm stats: keys equal", set(a) == set(b), "| differing:", d or "none")
PYEOF
rm -rf "${GATE}"
[ "${gate}" -ne 0 ] && { echo "GATE FAILED"; exit 1; }
echo "GATE PASSED"
echo "=== done $(date)"
