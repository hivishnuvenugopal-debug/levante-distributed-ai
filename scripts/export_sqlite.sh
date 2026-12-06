#!/bin/bash
# Turn Nsight Systems recordings (.nsys-rep) into SQLite databases, so that plain Python
# (scripts/time_breakdown.py) can read every kernel with its start and end time.
#
#   bash scripts/export_sqlite.sh <jobid> [<jobid> ...]      on the login node, no GPU needed
#
# Reads and writes $SCRATCH/nsys/<jobid>/ (where scripts/megatron_train.sbatch puts the recordings).
# A recording that already has its .sqlite is skipped, so the script can be run again safely.
#
# Why the container's nsys: the recordings were made with the container's Nsight Systems 2026.5.
# The host's nsys (module nvhpc, 2025.6) is older and cannot be relied on to read newer files.
# Every `singularity exec <image>.sif` unpacks the whole image first (~1 minute on the login node,
# Singularity 3.8 is not setuid: see scripts/container.sh), so all exports run inside ONE exec.

set -u
cd "$(dirname "$0")/.."

type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load singularity/3.8.5-gcc-11.2.0

SIF=containers/pytorch_26.11.sif
SCRATCH=${SCRATCH:-/scratch/${USER:0:1}/$USER}   # Levante's scratch layout: /scratch/<first letter>/<user>

# Collect the recordings that still need an export.
todo=()
for job in "$@"; do
  for rep in "$SCRATCH"/nsys/"$job"/*.nsys-rep; do
    [ -f "$rep" ] || continue
    [ -f "${rep%.nsys-rep}.sqlite" ] && continue
    todo+=("$rep")
  done
done
if [ ${#todo[@]} -eq 0 ]; then
  echo "nothing to export"
  exit 0
fi
echo "exporting ${#todo[@]} recordings (container unpack first, about 1 minute)"

# The unpack needs a scratch folder; the login node's local /tmp is fast and large enough.
export SINGULARITY_TMPDIR=$(mktemp -d /tmp/$USER-sing-XXXX)

# Inside the container: one `nsys export` per recording. --type sqlite writes <name>.sqlite next to
# the recording. (Single quotes: the loop runs inside the container, not in this shell.)
singularity exec -B /work,/scratch "$SIF" bash -c '
  for rep in "$@"; do
    nsys export --type sqlite --force-overwrite true --output "${rep%.nsys-rep}.sqlite" "$rep" \
      > /dev/null 2>&1 && echo "  done: $(basename "$rep")" || echo "  FAILED: $rep"
  done' export "${todo[@]}"

rm -rf "$SINGULARITY_TMPDIR"
