#!/bin/bash
# Train a ~1.3B-parameter GPT with Megatron-LM on 1 node (4 GPUs) for a few steps and record the
# speed, once for each tensor-parallel (TP) size. Data is random tokens (--mock-data): this run
# measures speed, not learning.
#
#   sbatch --exclude=l50060,l50151 scripts/megatron_gpt.sbatch          # TP = 1, 2, 4
#   TP_SIZES="4" ITERS=20 sbatch --exclude=l50060,l50151 scripts/megatron_gpt.sbatch
#
# TP splits every layer's matrices across GPUs; with 4 GPUs, TP=2 leaves 2 copies of the model that
# each train on half the batch (data parallel, DP), TP=1 leaves 4 copies, TP=4 one copy.
#
# Needs (once, login node): scripts/get_megatron.sh   -> deps/Megatron-LM at core_v0.20.1
# Output: results/raw/megatron/<jobid>/tp<N>.log (one per TP size), summary lines in logs/.

#SBATCH --job-name=megatron-gpt
#SBATCH --partition=gpu
#SBATCH --account=bm1233_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4          # one process per GPU
#SBATCH --cpus-per-task=64           # 4 x 64 = whole node (needed for --cpu-bind=map_ldom)
#SBATCH --gpus-per-node=a100_80:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"

# ----- What to run (can be changed when submitting) -----
TP_SIZES=${TP_SIZES:-"1 2 4"}
ITERS=${ITERS:-50}                    # training steps per run; the first ~10 are warm-up

# ----- Software: NGC PyTorch container + Megatron-LM on the Python path -----
SIF=${SIF:-containers/pytorch_26.11.sif}
source scripts/container.sh           # defines CONTAINER, container_unpack, container_cleanup
container_unpack
trap container_cleanup EXIT
MEGATRON=$PWD/deps/Megatron-LM
export PYTHONPATH=$MEGATRON
# Ignore Python packages installed in ~/.local (home is visible inside the container); they were
# built for the module's Python, not the container's Python 3.12.
export PYTHONNOUSERSITE=1

# ----- Settings for every process -----
set -a; source configs/nccl.env; set +a   # both InfiniBand ports (only used from 2 nodes up)
# Megatron needs this with TP: GPU work is sent in one queue, so a TP layer's communication is
# started in the order the code asks for it (Megatron's own examples set it the same way).
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=8
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))

# ----- The model and training settings (same for every TP size) -----
# 24 layers x hidden 2048 x 16 heads, sequence 2048 tokens: ~1.3B parameters (GPT-3 "XL" size).
MODEL_ARGS=(
  --num-layers 24 --hidden-size 2048 --num-attention-heads 16
  --seq-length 2048 --max-position-embeddings 2048
)
# Global batch 64 sequences (= 131k tokens) per step for every TP size, so the runs compare fairly.
# Micro-batch 4 per GPU; Megatron adds gradient-accumulation steps when DP is small.
TRAIN_ARGS=(
  --micro-batch-size 4 --global-batch-size 64
  --train-iters "$ITERS"
  --lr 3e-4 --min-lr 3e-5 --lr-decay-style cosine --lr-warmup-iters 5
  --weight-decay 0.1 --clip-grad 1.0 --adam-beta1 0.9 --adam-beta2 0.95 --init-method-std 0.02
  --bf16                                # A100 has fast bfloat16 math
  --use-distributed-optimizer           # split optimizer state across the data-parallel copies
)
# Random tokens from a vocabulary of 32000; no tokenizer files needed.
DATA_ARGS=(--mock-data --tokenizer-type NullTokenizer --vocab-size 32000)
# Log every 5 steps with the time per step and TFLOP/s per GPU; no evaluation, no checkpoints.
LOG_ARGS=(--log-interval 5 --log-throughput --eval-iters 0 --eval-interval 100000)

out="results/raw/megatron/$SLURM_JOB_ID"
mkdir -p "$out"
echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME megatron=$(git -C "$MEGATRON" describe --tags) sif=$SIF"

# ----- One run per TP size -----
for tp in $TP_SIZES; do
  extra=()
  # Sequence parallel splits the remaining per-token work (layer norm, dropout) across the TP
  # GPUs too; it saves memory and is the usual setting with TP > 1.
  [ "$tp" -gt 1 ] && extra=(--sequence-parallel)

  echo "== TP=$tp ($(date +%T))"
  # srun starts 4 processes; each sets the rank variables Megatron (torch.distributed) reads,
  # then runs Megatron's GPT training script inside the container.
  #   --cpu-bind=map_ldom:3,1,7,5  each process on the CPU part (NUMA domain) closest to its GPU
  srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=map_ldom:3,1,7,5 \
    "${CONTAINER[@]}" bash -c '
      export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
      exec python -u '"$MEGATRON"'/pretrain_gpt.py "$@"' _ \
      "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" "${DATA_ARGS[@]}" "${LOG_ARGS[@]}" \
      --tensor-model-parallel-size "$tp" "${extra[@]}" \
    > "$out/tp$tp.log" 2>&1
  echo "exit code $?"

  # Show the last progress line and the peak memory line, so the job log has the summary.
  grep 'elapsed time per iteration' "$out/tp$tp.log" | tail -1
  grep -m1 'max allocated' "$out/tp$tp.log"
done
