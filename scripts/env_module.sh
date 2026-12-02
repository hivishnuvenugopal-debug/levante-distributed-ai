# Source this for quick tests with the Levante PyTorch module (no container).
#   source scripts/env_module.sh
# The module is a self-contained conda env (torch 2.5.1, CUDA 12.6, NCCL 2.25.1);
# it needs no compiler or MPI module. NCCL settings live in configs/nccl.env.
module load pytorch/2.5.1
set -a; source "$(dirname "${BASH_SOURCE[0]}")/../configs/nccl.env"; set +a
