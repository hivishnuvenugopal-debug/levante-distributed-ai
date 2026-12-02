#!/bin/bash
# NCCL 2.26.2 (module) vs 2.32.7 (preloaded) on the SAME 2 nodes, full NCCL_DEBUG=INFO.
# Run 1 (job 29442806, nodes on different leaf switches): 6.50 vs 6.69 ms -> placement, not version.
# Same leaf switch:
#   sbatch --switches=1@01:00:00 scripts/experiments/nccl_version_debug.sbatch
#SBATCH --job-name=nccl-vdebug
#SBATCH --partition=gpu
#SBATCH --account=bm1233_gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=a100_80:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
cd "$SLURM_SUBMIT_DIR"
module load pytorch/2.5.1

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export OMP_NUM_THREADS=8
export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,TUNING,ENV

for n in $(scontrol show hostnames "$SLURM_JOB_NODELIST"); do
  echo "node $n -> leaf switch $(scontrol show topology 2>/dev/null | awk '/Level=0/' | while read -r sw l s nodes; do
    scontrol show hostnames "${nodes#Nodes=}" | grep -qx "$n" && echo "${sw#SwitchName=}"; done)"
done

i=0
run() {  # run <name> <PXN_DISABLE 0|1> [preload-lib]
  i=$((i + 1)); export MASTER_PORT=$((20000 + (SLURM_JOB_ID + i) % 20000))
  local pre=(env "NCCL_PXN_DISABLE=$2"); [ -n "${3:-}" ] && pre+=("LD_PRELOAD=$(realpath "$3")")
  local log="logs/nccl-vdebug-$SLURM_JOB_ID-$1.log"
  timeout 180 srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=map_ldom:3,1,7,5 \
      "${pre[@]}" python -u scripts/allreduce.py > "$log" 2>&1
  echo "$1 (exit $?): $(grep -h 'ms each' "$log")"
}

L=deps/nccl-2.32.7/libnccl.so.2
run nccl-2.26.2-pxnoff   1        # PXN on crashes 2.26.2 (war story #1)
run nccl-2.32.7-pxnoff   1 $L
run nccl-2.32.7-pxnon    0 $L
run nccl-2.26.2-pxnoff-r 1
run nccl-2.32.7-pxnoff-r 1 $L
run nccl-2.32.7-pxnon-r  0 $L
