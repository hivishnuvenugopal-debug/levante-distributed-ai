#!/bin/bash
# 2-node NCCL settings matrix: one allocation, several short srun steps,
# each prints PASS/FAIL + timing of $SCRIPT (default scripts/allreduce.py, 64 MiB).
#   sbatch scripts/experiments/nccl_2node_matrix.sbatch                                   # module NCCL 2.26.2
#   SIF=containers/pytorch_26.11.sif sbatch scripts/experiments/nccl_2node_matrix.sbatch  # NGC container
#   NCCL_LIB=deps/nccl-2.32.7 sbatch scripts/experiments/nccl_2node_matrix.sbatch        # module + newer NCCL (scripts/get_nccl.sh)
#SBATCH --job-name=nccl-matrix
#SBATCH --partition=gpu
#SBATCH --account=bm1233_gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=a100_80:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out

set -o pipefail
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
cd "$SLURM_SUBMIT_DIR"

if [ -n "${SIF:-}" ]; then
  module load singularity/3.8.5-gcc-11.2.0
  runner=(singularity exec --nv -B /work,/scratch "$SIF")
else
  module load pytorch/2.5.1
  runner=()
  if [ -n "${NCCL_LIB:-}" ]; then
    # Load this NCCL before the module's 2.26.2 (same API, so PyTorch uses it unchanged).
    # Set only for python (via the runner prefix), not for srun/scontrol.
    runner=(env "LD_PRELOAD=$(realpath "$NCCL_LIB")/libnccl.so.2")
  fi
fi

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export OMP_NUM_THREADS=8 NCCL_DEBUG=WARN
unset NCCL_IB_HCA NCCL_PXN_DISABLE NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME NCCL_IB_DISABLE

SCRIPT=${SCRIPT:-scripts/allreduce.py}
echo "runtime: ${SIF:-module pytorch/2.5.1${NCCL_LIB:+ + $NCCL_LIB}}   script: $SCRIPT"
# Record placement: crossing leaf switches (via the spine) was ~2.3x slower (jobs 29441874 vs 29442806).
scontrol show topology 2>/dev/null | awk '/Level=0/' > "/tmp/topo.$SLURM_JOB_ID"
for n in $(scontrol show hostnames "$SLURM_JOB_NODELIST"); do
  leaf=$(while read -r sw lvl spd nodes; do
           scontrol show hostnames "${nodes#Nodes=}" | grep -qx "$n" && echo "${sw#SwitchName=}"
         done < "/tmp/topo.$SLURM_JOB_ID")
  echo "node $n -> leaf switch ${leaf:-?}"
done
rm -f "/tmp/topo.$SLURM_JOB_ID"
srun -N1 -n1 "${runner[@]}" python -c 'import ctypes, torch
v = ctypes.c_int(); ctypes.CDLL("libnccl.so.2").ncclGetVersion(ctypes.byref(v)); v = v.value
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, runtime NCCL {v // 10000}.{v // 100 % 100}.{v % 100}")'

case_no=0
try() {  # try "<label>" VAR=value ...
  local label=$1; shift
  case_no=$((case_no + 1))
  export MASTER_PORT=$((20000 + (SLURM_JOB_ID + case_no) % 20000))
  echo; echo "########## case $case_no: $label"
  local log="logs/nccl-matrix-$SLURM_JOB_ID-case$case_no.log"
  env "$@" timeout 180 srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=map_ldom:3,1,7,5 \
      "${runner[@]}" python -u "$SCRIPT" > "$log" 2>&1
  local rc=$?
  grep -hE 'ms each|NCCL WARN|Error' "$log" | sort | uniq -c | head -5
  [ $rc -eq 0 ] && echo "RESULT case $case_no: PASS ($label)" || echo "RESULT case $case_no: FAIL rc=$rc ($label)"
}

if [ -n "${SIF:-}" ]; then
  # Container: does newer NCCL fix PXN, and do both HCAs help?
  try "both HCAs, PXN on"         NCCL_IB_HCA=mlx5_0:1,mlx5_1:1
  try "HCA autodetect, PXN on"    NCCL_DEBUG=WARN
  try "mlx5_0 only, PXN on"       NCCL_IB_HCA=mlx5_0:1
  try "both HCAs, PXN off"        NCCL_IB_HCA=mlx5_0:1,mlx5_1:1 NCCL_PXN_DISABLE=1
  try "mlx5_0 only, PXN off (module's working setting)"  NCCL_IB_HCA=mlx5_0:1 NCCL_PXN_DISABLE=1
  try "both HCAs, PXN on, repeat" NCCL_IB_HCA=mlx5_0:1,mlx5_1:1
elif [ -n "${NCCL_LIB:-}" ]; then
  # Module + newer NCCL: does it fix PXN, and is PXN faster than the 2.84 ms PXN-off result?
  try "both HCAs, PXN on"          NCCL_IB_HCA=mlx5_0:1,mlx5_1:1
  try "HCA autodetect, PXN on"     NCCL_DEBUG=WARN
  try "both HCAs, PXN off"         NCCL_IB_HCA=mlx5_0:1,mlx5_1:1 NCCL_PXN_DISABLE=1
  try "both HCAs, PXN on, repeat"  NCCL_IB_HCA=mlx5_0:1,mlx5_1:1
  try "both HCAs, PXN off, repeat" NCCL_IB_HCA=mlx5_0:1,mlx5_1:1 NCCL_PXN_DISABLE=1
else
  # Module (NCCL 2.26.2). Run 1 (job 29441523): every PXN-on case failed with
  # "Could not find NET with id 0"; only mlx5_0 + PXN off passed (busbw 35.9 GB/s, ~3.3 ms per 64 MiB).
  try "mlx5_0 only, PXN off (baseline)"  NCCL_IB_HCA=mlx5_0:1 NCCL_PXN_DISABLE=1
  try "both HCAs, PXN off"               NCCL_IB_HCA=mlx5_0:1,mlx5_1:1 NCCL_PXN_DISABLE=1
  try "HCA autodetect, PXN off"          NCCL_PXN_DISABLE=1
  try "mlx5_1 only, PXN off"             NCCL_IB_HCA=mlx5_1:1 NCCL_PXN_DISABLE=1
  try "both HCAs, PXN off, repeat"       NCCL_IB_HCA=mlx5_0:1,mlx5_1:1 NCCL_PXN_DISABLE=1
fi
