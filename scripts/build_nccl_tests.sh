#!/bin/bash
# Build NVIDIA nccl-tests against the NCCL that the pytorch/2.5.1 module uses (2.26.2),
# with MPI so one binary can span several nodes. Run on a login node (no GPU needed).
#   scripts/build_nccl_tests.sh            -> build/nccl-tests/build/*_perf
set -eo pipefail
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh

TAG=${NCCL_TESTS_TAG:-v2.22.0}
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
src="$repo_dir/build/nccl-tests"

# The module's conda env provides nvcc 12.8, cuda_runtime.h, libcudart and nccl.h/libnccl 2.26.2.
ENV_PREFIX=/sw/spack-levante/miniforge3-24.11.3-2-Linux-x86_64-hbhytx
module load openmpi/5.0.10-gcc-13.4.0     # MPI only starts the ranks; data moves over NCCL
MPI_HOME=$(dirname "$(dirname "$(which mpicc)")")

if [ ! -d "$src" ]; then
  git clone --depth 1 --branch "$TAG" https://github.com/NVIDIA/nccl-tests.git "$src"
fi

make -C "$src" -j 16 MPI=1 MPI_HOME="$MPI_HOME" \
  CUDA_HOME="$ENV_PREFIX" CUDA_LIB="$ENV_PREFIX/lib" NCCL_HOME="$ENV_PREFIX" \
  NVCC="$ENV_PREFIX/bin/nvcc" NVCC_GENCODE="-gencode=arch=compute_80,code=sm_80"

ls "$src/build/"*_perf
