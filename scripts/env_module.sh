# Source this for quick tests with the Levante PyTorch module (no container).
#   source scripts/env_module.sh
# The module is a self-contained conda env (torch 2.5.1, CUDA 12.6, NCCL 2.26.2 at runtime);
# it needs no compiler or MPI module. NCCL settings live in configs/nccl.env.
module load pytorch/2.5.1
set -a; source "$(dirname "${BASH_SOURCE[0]}")/../configs/nccl.env"; set +a
export NCCL_PXN_DISABLE=1   # module NCCL 2.26.2 crashes 2-node runs with PXN on (war story #1)
