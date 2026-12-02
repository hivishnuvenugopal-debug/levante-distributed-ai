#!/bin/bash
# Smoke test: do the NVIDIA profilers work on a Levante GPU node, and which extras are allowed?
#
#   sbatch scripts/experiments/profiler_check.sbatch
#
# Checks, each printed as a "RESULT ..." line in logs/profiler-check-<jobid>.out:
#   1. nsys basic:        CUDA + NVTX timeline of a small workload (should always work)
#   2. nsys GPU metrics:  GPU hardware counters over time (may need admin permission)
#   3. nsys NIC metrics:  InfiniBand traffic counters (may need admin permission)
#   4. ncu:               detailed analysis of one GPU kernel (needs GPU counter permission)
# Reports go to results/raw/profiler-check/<jobid>/ (git-ignored); open .nsys-rep files in the
# Nsight Systems GUI on your own computer.

#SBATCH --job-name=profiler-check
#SBATCH --partition=gpu
#SBATCH --account=bm1233_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=a100_80:1     # one GPU is enough for this test
#SBATCH --exclude=l50060              # node with a faulty IB port (war_stories.md #2)
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load pytorch/2.5.1                 # python + torch for the workload
module load nvhpc/26.1-gcc-13.4.0         # nsys (Nsight Systems) and ncu (Nsight Compute)

out="results/raw/profiler-check/$SLURM_JOB_ID"
mkdir -p "$out"
workload="python scripts/experiments/profile_workload.py"

echo "node: $(hostname -s)"
echo "nsys: $(nsys --version)"
echo "ncu:  $(ncu --version | tail -1)"

# The NVIDIA driver setting that decides whether normal users may read GPU performance counters.
# RmProfilingAdminOnly: 1 = only root may (ncu and GPU metrics will fail), 0 = everyone may.
echo "driver setting: $(grep RmProfilingAdminOnly /proc/driver/nvidia/params)"

# Small helper: run a command, save its output, print PASS/FAIL with the last lines on failure.
check() {
  local name=$1; shift
  echo; echo "== $name"
  "$@" > "$out/$name.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo "RESULT $name: PASS"; else echo "RESULT $name: FAIL (exit $rc)"; tail -5 "$out/$name.log"; fi
}

# 1. Basic timeline: CUDA API calls, GPU kernels, NVTX ranges. --stats prints summary tables.
check nsys_basic \
  nsys profile --trace=cuda,nvtx,osrt --stats=true --force-overwrite=true -o "$out/basic" $workload

# 2. Same, plus GPU hardware metrics (SM activity, memory bandwidth, NVLink, PCIe) sampled over time.
check nsys_gpu_metrics \
  nsys profile --trace=cuda,nvtx --gpu-metrics-devices=cuda-visible --force-overwrite=true -o "$out/gpu_metrics" $workload

# 3. Same, plus InfiniBand NIC counters (useful later to see inter-node traffic on the timeline).
check nsys_nic_metrics \
  nsys profile --trace=cuda,nvtx --nic-metrics=true --force-overwrite=true -o "$out/nic_metrics" $workload

# 4. Nsight Compute: analyse only the first matrix-multiplication kernel (-k regex, -c 1 kernel).
check ncu_one_kernel \
  ncu -k regex:gemm -c 1 --section SpeedOfLight -o "$out/ncu_gemm" -f $workload

# Short look at what nsys saw in test 1: did it record our NVTX ranges and the GEMM kernels?
echo; echo "== NVTX ranges and top GPU kernels from the basic run"
grep -E 'step [0-9]|warmup' "$out/nsys_basic.log" | head -4
grep -iE 'gemm|relu' "$out/nsys_basic.log" | head -3
