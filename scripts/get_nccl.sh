#!/bin/bash
# Download a newer NCCL (CUDA 12 build, from PyPI) to use with the pytorch/2.5.1 module.
#   scripts/get_nccl.sh 2.32.7        -> deps/nccl-2.32.7/libnccl.so.2
# Use it by preloading it in front of the module's NCCL 2.26.2:
#   NCCL_LIB=deps/nccl-2.32.7 sbatch scripts/experiments/nccl_2node_matrix.sbatch
set -eo pipefail
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh

version="${1:?usage: $0 <nccl version, e.g. 2.32.7>}"
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
dest="$repo_dir/deps/nccl-$version"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

module load pytorch/2.5.1   # only for pip/python
pip download --no-deps --only-binary=:all: --dest "$tmp" "nvidia-nccl-cu12==$version"
mkdir -p "$dest"
# A wheel is a zip file; the library sits at nvidia/nccl/lib/libnccl.so.2.
python -m zipfile -e "$tmp"/nvidia_nccl_cu12-*.whl "$tmp/whl"
cp "$tmp/whl/nvidia/nccl/lib/libnccl.so.2" "$dest/"

# Check it loads and report its version.
python - "$dest/libnccl.so.2" <<'EOF'
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1]); v = ctypes.c_int(); lib.ncclGetVersion(ctypes.byref(v)); v = v.value
print(f"{sys.argv[1]}: NCCL {v // 10000}.{v // 100 % 100}.{v % 100}")
EOF
