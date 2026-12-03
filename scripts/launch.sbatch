#!/bin/bash
# Generic multi-node launcher: one Slurm task per GPU, ranks from SLURM_* vars.
#   sbatch -N2 scripts/launch.sbatch scripts/allreduce.py [args...]
#   SIF=containers/pytorch_26.11.sif sbatch -N2 scripts/launch.sbatch scripts/allreduce.py
#   NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET sbatch -N2 scripts/launch.sbatch scripts/allreduce.py
# Without SIF it uses the Levante pytorch module instead of a container.
#SBATCH --job-name=launch
#SBATCH --partition=gpu
#SBATCH --account=bm1233_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=64   # 4 x 64 = whole node: map_ldom below needs the step to own every CPU
#SBATCH --gpus-per-node=a100_80:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail   # no -u: the module function uses unset vars
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
cd "$SLURM_SUBMIT_DIR"
[ $# -ge 1 ] || { echo "usage: sbatch $0 <script.py> [args...]" >&2; exit 2; }

# NCCL settings (one place for all launchers); exported to every task.
set -a; source configs/nccl.env; set +a

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

echo "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST tasks=$SLURM_NTASKS master=$MASTER_ADDR:$MASTER_PORT sif=${SIF:-<module>}"

if [ -n "${SIF:-}" ]; then
  # Container: unpack the image once per node (see scripts/container.sh for why).
  # Its NCCL (2.32.x) keeps PXN on: there PXN off also disables GPUDirect RDMA (configs/nccl.env).
  source scripts/container.sh
  container_unpack
  trap container_cleanup EXIT
  runner=("${CONTAINER[@]}")
else
  module load pytorch/2.5.1
  export NCCL_PXN_DISABLE=${NCCL_PXN_DISABLE:-1}   # module NCCL 2.26.2 crashes with PXN on (war story #1)
  runner=()
fi

# Bind each local rank to the NUMA domain of its GPU (GPU0..3 -> NUMA 3,1,7,5; see notes.md).
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=map_ldom:3,1,7,5 "${runner[@]}" python -u "$@"

# torchrun variant (one task per node, torchrun spawns 4 workers):
#   srun --ntasks-per-node=1 --cpus-per-task=256 "${runner[@]}" torchrun \
#     --nnodes=$SLURM_NNODES --nproc_per_node=4 \
#     --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT --rdzv_id=$SLURM_JOB_ID "$@"
