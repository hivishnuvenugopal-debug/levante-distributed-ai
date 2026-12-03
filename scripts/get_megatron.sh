#!/bin/bash
# Download Megatron-LM (NVIDIA's large-model training code) at a fixed release, for use inside
# the NGC PyTorch container. Run once on a login node (compute nodes have no internet):
#
#   scripts/get_megatron.sh                 -> deps/Megatron-LM (tag core_v0.20.1)
#
# Why this version: the container (NGC PyTorch 26.11: PyTorch 2.15, Transformer Engine 2.21,
# nvidia-modelopt 0.47.1) does not include Megatron. core_v0.20.1 (2026-11-19) is the last
# release before the container and asks for nvidia-modelopt >= 0.47, which the container has.
# Megatron is plain Python, so it is not installed: the job scripts put it on PYTHONPATH.
set -eo pipefail

TAG=${1:-core_v0.20.1}
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
dest="$repo_dir/deps/Megatron-LM"
SIF="$repo_dir/containers/pytorch_26.11.sif"

# 1. Get the code: only the one release, without history (--depth 1 keeps it small).
if [ ! -d "$dest" ]; then
  git clone --quiet --depth 1 --branch "$TAG" https://github.com/NVIDIA/Megatron-LM.git "$dest"
fi
echo "Megatron-LM: $(git -C "$dest" describe --tags) in deps/Megatron-LM"

# 2. Megatron's data loader uses a small C++ helper (megatron/core/datasets/helpers.cpp).
#    If it is missing, the first training job compiles it on rank 0 while all other ranks wait.
#    Compile it here instead, with the container's compiler and Python (3.12), so jobs start clean.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load singularity/3.8.5-gcc-11.2.0
# Singularity unpacks the image to a temporary folder first (~1 min). Use the login node's local
# /tmp: Lustre (/scratch, /work) is very slow with the many small files of the image.
export SINGULARITY_TMPDIR="$(mktemp -d /tmp/singularity-$USER-XXXX)"
trap 'rm -rf "$SINGULARITY_TMPDIR"' EXIT
singularity exec -B "$repo_dir" "$SIF" make -C "$dest/megatron/core/datasets"
ls "$dest"/megatron/core/datasets/helpers_cpp*.so
