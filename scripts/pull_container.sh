#!/bin/bash
# Pull an NGC PyTorch image to a .sif (run on a login node; takes a while).
#   scripts/pull_container.sh 26.11
# Pick a tag whose CUDA the GPU-node driver supports (see results/topology/*:
# driver_version; A100 can run newer CUDA via forward-compat, but check it).
# Tags: https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch/tags
set -eo pipefail   # no -u: the module function uses unset vars
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh

tag="${1:?usage: $0 <ngc-pytorch-tag, e.g. 26.11>}"
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
sif="$repo_dir/containers/pytorch_${tag}.sif"

module load singularity/3.8.5-gcc-11.2.0

# Downloaded layers are cached on /scratch (kept, reused by later pulls).
export SINGULARITY_CACHEDIR="/scratch/${USER:0:1}/$USER/singularity/cache"
# Unpacking writes ~25 GB of small files: on Lustre (/scratch) that stalled for 30+ min,
# so unpack on the login node's local disk instead (needs ~40 GB free in /tmp) and clean up after.
export SINGULARITY_TMPDIR="$(mktemp -d /tmp/singularity-$USER-XXXX)"
trap 'rm -rf "$SINGULARITY_TMPDIR"' EXIT
mkdir -p "$SINGULARITY_CACHEDIR" "$(dirname "$sif")"

singularity pull "$sif" "docker://nvcr.io/nvidia/pytorch:${tag}-py3"

# Quick check (Levante's Singularity unpacks the image for this, so it takes a few minutes).
singularity exec "$sif" python -c 'import ctypes, torch
v = ctypes.c_int(); ctypes.CDLL("libnccl.so.2").ncclGetVersion(ctypes.byref(v)); v = v.value
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, runtime NCCL {v // 10000}.{v // 100 % 100}.{v % 100}")'
echo "SIF=$sif"
