#!/bin/bash
# Measure GPU-to-GPU communication speed with NVIDIA's nccl-tests.
#
# What it does: for each collective (all_reduce, all_gather, ...) it runs the matching
# nccl-tests program on all GPUs of the job, for message sizes from 8 bytes to 8 GB,
# and saves the timing table. One process (MPI rank) drives one GPU.
#
# Build the programs once first:  scripts/build_nccl_tests.sh
#
# Examples:
#   sbatch -N1 scripts/nccl_tests.sbatch                         # 1 node = 4 GPUs
#   sbatch -N2 --exclude=l50060 scripts/nccl_tests.sbatch        # 2 nodes, avoiding the node with a faulty IB port
#   TESTS="all_reduce" MAXBYTES=1G sbatch -N4 scripts/nccl_tests.sbatch
#
# Results: results/raw/nccl-tests/<jobid>/<collective>.txt and placement.txt
# Collect all runs into one CSV with:  python scripts/parse_nccl_tests.py

# ----- Slurm resources (the -N on the command line overrides --nodes) -----
#SBATCH --job-name=nccl-tests
#SBATCH --partition=gpu
#SBATCH --account=bm1233_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4          # 4 processes per node, one per GPU
#SBATCH --cpus-per-task=64           # 4 x 64 = all 256 CPUs of the node (needed for the binding below)
#SBATCH --gpus-per-node=a100_80:4    # the 80 GB A100 nodes
#SBATCH --exclusive                  # no other jobs on our nodes
#SBATCH --mem=0                      # all node memory
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out      # %x = job name, %j = job id

cd "$SLURM_SUBMIT_DIR"                 # run from the repo folder

# ----- What to run (can be changed when submitting, e.g. TESTS="all_reduce" sbatch ...) -----
TESTS=${TESTS:-"all_reduce all_gather reduce_scatter alltoall"}
MINBYTES=${MINBYTES:-8}               # smallest message
MAXBYTES=${MAXBYTES:-8G}              # largest message; sizes double in between
CHECK=${CHECK:-1}                     # 1 = also check the results are correct (a bit slower)
ITERS=${ITERS:-20}                    # timed repetitions per message size

# ----- Software -----
# nccl-tests was built against the NCCL inside the pytorch/2.5.1 module's environment,
# so at run time it needs that environment's libraries (NCCL, CUDA runtime, C++ runtime)...
ENV_PREFIX=/sw/spack-levante/miniforge3-24.11.3-2-Linux-x86_64-hbhytx
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load openmpi/5.0.10-gcc-13.4.0
MPI_HOME=$(dirname "$(dirname "$(which mpicc)")")
# ...and the MPI library. LD_LIBRARY_PATH tells programs where to find shared libraries.
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$MPI_HOME/lib"

# MPI is only used to start the processes and hand out NCCL's connection ids; the actual
# GPU data goes through NCCL. So keep MPI on its simplest transports (shared memory, TCP).
export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=self,sm,tcp

# ----- NCCL settings -----
# configs/nccl.env: use both InfiniBand ports (mlx5_0 and mlx5_1).
set -a                                # export every variable the next file sets
source configs/nccl.env
set +a
# This NCCL version (2.26.2) crashes on multi-node runs with PXN on (war_stories.md #1).
export NCCL_PXN_DISABLE=1

# ----- Record where we ran -----
out="results/raw/nccl-tests/$SLURM_JOB_ID"
mkdir -p "$out"
{
  echo "job=$SLURM_JOB_ID nodes=$SLURM_NNODES gpus=$SLURM_NTASKS date=$(date -Is)"
  env | grep '^NCCL_' | sort          # the NCCL settings used
  scripts/show_placement.sh           # one line per node: its leaf switch
} | tee "$out/placement.txt"

# ----- Run each test -----
# srun starts one process per GPU on every node:
#   --mpi=pmix                        lets the MPI processes find each other
#   --cpu-bind=map_ldom:3,1,7,5       pins process i to the CPU socket part (NUMA domain)
#                                     closest to GPU i (GPU0->3, GPU1->1, GPU2->7, GPU3->5)
# nccl-tests options: -b/-e smallest/largest size, -f 2 double each step,
#   -g 1 one GPU per process, -n timed iterations, -w warm-up iterations, -c check results
for test in $TESTS; do
  echo "== $test"
  srun --mpi=pmix --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=map_ldom:3,1,7,5 \
      build/nccl-tests/build/${test}_perf \
      -b $MINBYTES -e $MAXBYTES -f 2 -g 1 -n $ITERS -w 5 -c $CHECK \
      > "$out/$test.txt" 2>&1
  # Show the summary lines at the bottom of the output file.
  grep -E 'Out of bounds|Avg bus bandwidth' "$out/$test.txt"
done
