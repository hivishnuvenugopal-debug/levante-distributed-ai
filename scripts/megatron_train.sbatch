#!/bin/bash
# Train a GPT model with Megatron-LM on real data (tokenized FineWeb-Edu), on several nodes, with
# checkpoints. Day 5 runs it on 2 nodes; later days change the layout with variables:
#
#   sbatch --exclude=l50060,l50151 scripts/megatron_train.sbatch                   # Day 5 (2 nodes)
#   RUNS="train" TP=2 PP=2 sbatch -N4 --exclude=l50060,l50151 scripts/megatron_train.sbatch
#
# One job runs up to three trainings one after another (RUNS), so the container is unpacked and
# the job waits in the queue only once:
#   mock    50 steps on random tokens: the speed without reading data (baseline)
#   train   ITERS steps on real data; saves a checkpoint every SAVE_INTERVAL steps and evaluates
#           on held-back data every 100 steps
#   resume  loads the checkpoint of step SAVE_INTERVAL from "train" and trains to ITERS again.
#           Its losses must match "train" for the same steps: proof that save + load are correct.
#
# Needs: scripts/get_megatron.sh, scripts/get_data.sh, then scripts/tokenize.sbatch (CPU job).
# Output: results/raw/megatron/<jobid>/<run>.log; checkpoints on /scratch (each ~23 GB).

#SBATCH --job-name=megatron-train
#SBATCH --partition=gpu
#SBATCH --account=bm1233_gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4          # one process per GPU
#SBATCH --cpus-per-task=64           # 4 x 64 = whole node (needed for --cpu-bind=map_ldom)
#SBATCH --gpus-per-node=a100_80:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"

# ----- What to run (can be changed when submitting) -----
RUNS=${RUNS:-"mock train resume"}
ITERS=${ITERS:-400}                   # training steps of "train" and "resume"
SAVE_INTERVAL=${SAVE_INTERVAL:-200}   # checkpoint every this many steps (and "resume" starts here)
TP=${TP:-1}                           # tensor parallel size (inside a node: 1, 2 or 4)
PP=${PP:-1}                           # pipeline parallel size (stages, may span nodes)
MBS=${MBS:-4}                         # micro-batch: sequences per GPU per forward/backward
GBS=${GBS:-64}                        # global batch: sequences per optimizer step

# ----- Software: NGC PyTorch container + Megatron-LM on the Python path -----
SIF=${SIF:-containers/pytorch_26.11.sif}
source scripts/container.sh           # defines CONTAINER, container_unpack, container_cleanup
container_unpack
trap container_cleanup EXIT
MEGATRON=$PWD/deps/Megatron-LM
export PYTHONPATH=$MEGATRON:$PWD/deps/pylibs   # + HuggingFace transformers (scripts/get_data.sh)
export PYTHONNOUSERSITE=1             # ignore ~/.local packages (built for another Python)
# The GPT-2 tokenizer is HuggingFace's; its settings were stored by get_data.sh. GPU nodes have
# no internet, so never try to download.
export HF_HOME=$PWD/data/hf_home
export HF_HUB_OFFLINE=1

# ----- Settings for every process -----
set -a; source configs/nccl.env; set +a   # both InfiniBand ports; PXN stays on (NCCL 2.32.6)
# Megatron needs this with TP: GPU work goes into one queue, so communication starts in the
# order the code asks for it (Megatron's own examples set it the same way).
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=8
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))

# ----- Where data and checkpoints are -----
DATA=$PWD/data/fineweb_edu_gpt2_text_document   # from scripts/tokenize.sbatch
TOK_DIR=$PWD/data/tokenizer/gpt2
SCRATCH="/scratch/${USER:0:1}/$USER"
# Checkpoints are large (~18 bytes per parameter: weights + optimizer state), so they go to
# /scratch, not /work (nearly full). One folder per job.
CKPT_DIR=$SCRATCH/checkpoints/$SLURM_JOB_ID
# Megatron builds index files (which document goes into which sample) on first use; keep them
# on /scratch so every job does not rebuild them.
CACHE_DIR=$SCRATCH/megatron-cache

# ----- The model and training settings -----
# Same model as Day 4: 24 layers x hidden 2048 x 16 heads, sequence 2048 tokens. With GPT-2's
# vocabulary (50257) it has ~1.3B parameters.
MODEL_ARGS=(
  --num-layers 24 --hidden-size 2048 --num-attention-heads 16
  --seq-length 2048 --max-position-embeddings 2048
)
TRAIN_ARGS=(
  --micro-batch-size "$MBS" --global-batch-size "$GBS"
  --tensor-model-parallel-size "$TP" --pipeline-model-parallel-size "$PP"
  --lr 3e-4 --min-lr 3e-5 --lr-decay-style cosine
  --lr-warmup-iters 50                  # real data: ramp the learning rate up slowly at the start
  --weight-decay 0.1 --clip-grad 1.0 --adam-beta1 0.9 --adam-beta2 0.95 --init-method-std 0.02
  --bf16                                # A100 has fast bfloat16 math
  --use-distributed-optimizer           # split optimizer state across the data-parallel copies
)
# Sequence parallel splits the remaining per-token work (layer norm, dropout) over the TP GPUs.
[ "$TP" -gt 1 ] && TRAIN_ARGS+=(--sequence-parallel)
REAL_DATA_ARGS=(
  --data-path "$DATA"
  --split 98,2,0                        # 98% training, 2% held back for evaluation, 0% test
  --tokenizer-type GPT2BPETokenizer
  --vocab-file "$TOK_DIR/vocab.json" --merge-file "$TOK_DIR/merges.txt"
  --data-cache-path "$CACHE_DIR"
  --num-workers 2                       # background processes per GPU that prepare batches
)
# Random tokens, same vocabulary size, so the model and its FLOPs are the same as with real data.
MOCK_DATA_ARGS=(--mock-data --tokenizer-type NullTokenizer --vocab-size 50257)
# --timing-log-level 1 adds per-step timers to the log, among them "dataloader-next" (time
# waiting for the next batch) and the gradient communication; it costs a little speed.
# The "save-checkpoint" and "load-checkpoint" times are always printed.
LOG_ARGS=(--log-interval 10 --log-throughput --timing-log-level 1)

out="results/raw/megatron/$SLURM_JOB_ID"
mkdir -p "$out" "$CACHE_DIR"
{
  echo "job=$SLURM_JOB_ID nodes=$SLURM_NNODES gpus=$SLURM_NTASKS date=$(date -Is)"
  echo "megatron=$(git -C "$MEGATRON" describe --tags) sif=$SIF TP=$TP PP=$PP MBS=$MBS GBS=$GBS"
  env | grep '^NCCL_' | sort          # the NCCL settings used
  scripts/show_placement.sh           # one line per node: its leaf switch
} | tee "$out/placement.txt"

# run_megatron <name> <arguments...>: one training run on all GPUs of the job.
run_megatron() {
  local name=$1; shift
  echo "== $name ($(date +%T))"
  # srun starts one process per GPU; each sets the rank variables Megatron (torch.distributed)
  # reads, then runs Megatron's GPT training script inside the container.
  #   --cpu-bind=map_ldom:3,1,7,5  each process on the CPU part (NUMA domain) closest to its GPU
  srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=map_ldom:3,1,7,5 \
    "${CONTAINER[@]}" bash -c '
      export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
      exec python -u '"$MEGATRON"'/pretrain_gpt.py "$@"' _ \
      "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" "${LOG_ARGS[@]}" "$@" \
    > "$out/$name.log" 2>&1
  echo "exit code $? ($(date +%T))"
  # Short summary in the job log: last progress line, peak memory, checkpoint times.
  grep 'elapsed time per iteration' "$out/$name.log" | tail -1
  grep -m1 'max allocated' "$out/$name.log"
  grep -E 'save-checkpoint|load-checkpoint' "$out/$name.log" | grep -v '^ *$' | head -4
}

for run in $RUNS; do
  case $run in
    mock)
      # No evaluation, no checkpoints: speed only.
      run_megatron mock "${MOCK_DATA_ARGS[@]}" --train-iters 50 \
        --eval-iters 0 --eval-interval 100000 ;;
    train)
      run_megatron train "${REAL_DATA_ARGS[@]}" --train-iters "$ITERS" \
        --eval-interval 100 --eval-iters 10 \
        --save "$CKPT_DIR" --save-interval "$SAVE_INTERVAL"
      du -sh "$CKPT_DIR"/iter_* 2>/dev/null ;;       # checkpoint size on disk
    resume)
      # Start from the step-SAVE_INTERVAL checkpoint of "train"; no --save, so the checkpoints of
      # "train" stay untouched.
      run_megatron resume "${REAL_DATA_ARGS[@]}" --train-iters "$ITERS" \
        --eval-interval 100 --eval-iters 10 \
        --load "$CKPT_DIR" --ckpt-step "$SAVE_INTERVAL" ;;
  esac
done
