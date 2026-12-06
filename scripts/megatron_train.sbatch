#!/bin/bash
# Train a GPT model with Megatron-LM on real data (tokenized FineWeb-Edu), on several nodes, with
# checkpoints. Settings come from variables given when submitting:
#
#   sbatch --exclude=l50060,l50151 scripts/megatron_train.sbatch                   # Day 5 (2 nodes)
#   RUNS=mock sbatch -t 00:15:00 --exclude=l50060,l50151 scripts/megatron_train.sbatch
#                                       # Day 5 model on random data: speed without data loading
#   RUNS=sweep MODEL=gpt2.7b GBS=256 sbatch -N4 -t 01:30:00 --exclude=l50060,l50151 \
#       scripts/megatron_train.sbatch                                              # Day 6 (4 nodes)
#   for N in 1 2 4 8 16; do                                                        # Day 7 (scaling)
#     RUNS=scale MODEL=gpt2.7b sbatch -N$N -t 00:40:00 --exclude=l50060,l50151 scripts/megatron_train.sbatch
#   done
#   RUNS=moe_sweep MODEL=moe8x1.3b GBS=256 PROFILE=1 sbatch -N4 -t 01:30:00 \
#       --exclude=l50060,l50151 scripts/megatron_train.sbatch                      # Day 8 (MoE, 4 nodes)
#   RUNS=scale SCALE_GBS=64 PROFILE=all METRICS=1 NCCL_LOG=1 MODEL=gpt2.7b sbatch -N1 -t 00:30:00 \
#       --exclude=l50060,l50151 scripts/megatron_train.sbatch                      # Day 9 (traces)
#   RUNS=variants GBS=256 PROFILE=all MODEL=gpt2.7b sbatch -N4 -t 00:40:00 \
#       --exclude=l50060,l50151 scripts/megatron_train.sbatch                      # Day 11 (overlap)
#   RUNS=ckpt OVERLAP=1 MODEL=gpt2.7b GBS=128 sbatch -N2 -t 00:45:00 \
#       --exclude=l50060,l50151 scripts/megatron_train.sbatch                      # Day 12 (checkpoints)
#   RUNS=fault OVERLAP=1 MODEL=gpt2.7b GBS=128 ITERS=150 CKPT_EVERY=25 sbatch -N2 -t 00:40:00 --requeue \
#       --open-mode=append --exclude=l50060,l50151 scripts/megatron_train.sbatch   # Day 12 (fault)
#
# One job runs several trainings one after another (RUNS), so the container is unpacked and the
# job waits in the queue only once:
#   mock    60 steps on random tokens: the speed without reading data (baseline)
#   train   ITERS steps on real data; saves a checkpoint every SAVE_INTERVAL steps and evaluates
#           on held-back data every 100 steps
#   resume  loads the checkpoint of step SAVE_INTERVAL from "train" and trains to ITERS again.
#           Its losses must match "train" for the same steps: proof that save + load are correct.
#   sweep   one short speed run (SWEEP_ITERS steps, no evaluation, no checkpoints) for every
#           parallel layout in CONFIGS (Day 6). scripts/parse_sweep.py makes the table.
#   scale   one short speed run of the TP/PP/MBS layout for every global batch in SCALE_GBS (Day 7).
#           Submitted once per node count; scripts/plot_scaling.py makes the scaling plot.
#   moe_sweep  like sweep, for a Mixture-of-Experts model: one speed run per entry of MOE_CONFIGS
#           (expert parallel size, token dispatcher, capacity; Day 8). scripts/parse_moe_sweep.py.
#   variants   the "scale" layout at GBS once per entry of VARIANTS: the same training with different
#           communication settings, before/after an optimization (Day 11). scripts/parse_variants.py.
#   ckpt    checkpoint cost (Day 12): CKPT_ITERS steps once per entry of CKPT_VARIANTS (no saving,
#           synchronous saving, asynchronous saving every CKPT_EVERY steps). scripts/parse_ckpt.py.
#   fault   fault injection with automatic resume (Day 12): trains ITERS steps with async checkpoints
#           every CKPT_EVERY steps; at step FAULT_AT of the first attempt, all training processes of
#           the last node are killed; the job then requeues itself and resumes from the latest
#           checkpoint. Submit with --requeue --open-mode=append. scripts/parse_ckpt.py.
# PROFILE=1 records 5 steps of rank 0 of every run with Nsight Systems and saves a table of GPU
# kernel times next to the log (used for the all-to-all share of the MoE runs).
# PROFILE=all records the same 5 steps on every rank, one report per rank (Day 9).
# METRICS=1 adds GPU metrics (NVLink/PCIe traffic, SM use) and InfiniBand counters to the recordings.
# NCCL_LOG=1 writes NCCL's start-up log per rank: which communicators exist and how each one
# connects (NVLink or InfiniBand); scripts/parse_nccl_comms.py turns it into a table.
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
MODEL=${MODEL:-gpt1.3b}               # gpt1.3b or gpt2.7b (see MODEL_ARGS below)
GBS=${GBS:-64}                        # global batch: sequences per optimizer step
# Parallel layout of mock, train and resume:
TP=${TP:-1}                           # tensor parallel size (inside a node: 1, 2 or 4)
PP=${PP:-1}                           # pipeline parallel size (stages, may span nodes)
MBS=${MBS:-4}                         # micro-batch: sequences per GPU per forward/backward
RECOMPUTE=${RECOMPUTE:-none}          # none, or full: recompute activations in the backward pass
# MoE models only (MODEL=moe8x1.3b):
EP=${EP:-1}                           # expert parallel size: GPUs that share the 8 experts
DISPATCHER=${DISPATCHER:-alltoall}    # how tokens travel to their experts: alltoall or allgather
CAPACITY=${CAPACITY:-dropless}        # dropless, or a capacity factor such as 1.0 (drops tokens)
# Layouts of "sweep", one "TP,PP,MBS,RECOMPUTE" per entry. Default: the Day 6 list for GPT 2.7B on
# 4 nodes: the 8 layouts scripts/estimate.py shortlists, the best one again with recompute (its
# cost), and TP=8, whose TP group spans 2 nodes (the InfiniBand-instead-of-NVLink penalty).
CONFIGS=${CONFIGS:-"1,1,4,none 2,1,4,none 1,2,4,none 2,2,4,none 1,4,4,none 2,4,4,none
                    4,1,4,none 4,2,4,none 1,1,4,full 8,1,4,none"}
SWEEP_ITERS=${SWEEP_ITERS:-60}        # steps per sweep run (steady speed from about step 10;
                                      # must stay above the 50 warm-up steps)
SWEEP_DATA=${SWEEP_DATA:-real}        # real or mock data for the sweep
# Layouts of "moe_sweep", one "TP,EP,DISPATCHER,MBS,CAPACITY" per entry. Default: the Day 8 list for
# the MoE model on 4 nodes. TP1 EP4 alltoall (the estimator's best) comes first: if MoE does not
# start at all, it fails within minutes and the job's other runs fail the same way quickly.
#   EP1   every GPU holds all 8 experts: no token exchange, most memory (may not fit)
#   EP2/4 the experts are spread over 2/4 GPUs of one node: token exchange over NVLink
#   EP8   the experts are spread over 2 nodes: token exchange over InfiniBand
#   allgather instead of alltoall: every GPU gets all tokens and keeps its experts' ones
#   capacity 1.0: each expert takes at most its fair share of tokens, the rest are dropped
MOE_CONFIGS=${MOE_CONFIGS:-"1,4,alltoall,4,dropless 1,4,allgather,4,dropless 1,2,alltoall,4,dropless
                            1,1,alltoall,4,dropless 1,8,alltoall,4,dropless 1,8,allgather,4,dropless
                            2,2,alltoall,4,dropless 1,4,alltoall,4,1.0"}
# Entries of "variants" (Day 11), names explained at variant_args below. "base" first: the run
# without the change, on the same nodes, to compare with.
VARIANTS=${VARIANTS:-"base overlap overlap_bf16"}
# Day 11 result: overlap the data-parallel sync with compute (1.09-1.49x faster). Off by default so
# that the commands of Days 5-11 still mean what they meant; Day 12 on sets OVERLAP=1.
OVERLAP=${OVERLAP:-0}
# Checkpoint runs (Day 12):
CKPT_VARIANTS=${CKPT_VARIANTS:-"none sync async"}   # entries of "ckpt", explained at that mode below
CKPT_EVERY=${CKPT_EVERY:-20}          # save a checkpoint every this many steps ("ckpt" and "fault")
CKPT_ITERS=${CKPT_ITERS:-100}         # steps per "ckpt" run (5 saves at the default CKPT_EVERY)
FAULT_AT=${FAULT_AT:-65}              # "fault": kill the last node's training processes at this step
FAULT_RESTARTS=${FAULT_RESTARTS:-2}   # "fault": requeue at most this many times (no endless loop)
PROFILE=${PROFILE:-0}                 # 1: Nsight Systems on rank 0, steps 40-45 of every run;
                                      # all: on every rank
METRICS=${METRICS:-0}                 # 1: + GPU metrics and InfiniBand counters (with PROFILE)
NCCL_LOG=${NCCL_LOG:-0}               # 1: NCCL start-up log (communicators, transports) per rank
# Global batches of "scale" (Day 7), two ways to add nodes:
#   256          strong scaling: the same batch on every node count, so each GPU gets less work per
#                step (gradient accumulation 16 on 1 node ... 1 on 16 nodes) but still sends all its
#                gradients once per step: shows when communication starts to dominate.
#   64 x nodes   weak scaling: 4 micro-batches per GPU on every node count, the same work per GPU;
#                this is how large training runs grow.
# On 4 nodes both are 256: that run is done only once.
WEAK_GBS=$((64 * SLURM_NNODES))
if [ "$WEAK_GBS" -eq 256 ]; then
  SCALE_GBS=${SCALE_GBS:-"256"}
else
  SCALE_GBS=${SCALE_GBS:-"256 $WEAK_GBS"}
fi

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
# Triton (used by Transformer Engine's MoE token-sorting kernels) compiles kernels on first use and
# caches them, by default in ~/.triton on the home file system (NFS). 16 processes writing and
# reading that cache at once failed with "Stale file handle" (job 29495075). Each node's own /tmp
# avoids that; the cache is a few MB.
export TRITON_CACHE_DIR=/tmp/$USER-triton-$SLURM_JOB_ID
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
# Nsight Systems recordings (PROFILE=1) are tens to hundreds of MB each: /scratch as well. Only the
# small kernel table (CSV) goes next to the log.
NSYS_DIR=$SCRATCH/nsys/$SLURM_JOB_ID

# ----- The model and training settings -----
# Sequence 2048 tokens; GPT-2's vocabulary (50257).
case $MODEL in
  # Same shape as Day 4: ~1.3B parameters (GPT-3 "XL" shape).
  gpt1.3b) MODEL_ARGS=(--num-layers 24 --hidden-size 2048 --num-attention-heads 16) ;;
  # GPT-3 2.7B shape: the Day 6-7 dense model (scripts/estimate.py).
  gpt2.7b) MODEL_ARGS=(--num-layers 32 --hidden-size 2560 --num-attention-heads 32) ;;
  # Mixture of Experts (Day 8): the 1.3B shape, but every MLP is replaced by 8 expert MLPs of the
  # same size and a router that sends each token to 2 of them. 7.0B parameters in total, about
  # 1.3B + one extra MLP per layer used per token (scripts/estimate.py).
  moe8x1.3b)
    MODEL_ARGS=(--num-layers 24 --hidden-size 2048 --num-attention-heads 16
                --num-experts 8 --moe-router-topk 2
                # Load balancing: a small extra loss that is lowest when the router spreads tokens
                # evenly over the experts (otherwise a few experts get most tokens and their GPUs
                # become the bottleneck). 1e-2 is the usual weight.
                --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-2
                # Speed: run all local experts in one grouped matrix multiplication (Transformer
                # Engine). The fused token-sorting kernel is added in set_layout (alltoall only).
                --moe-grouped-gemm
                # No bias vectors in the linear layers (as in common MoE models such as Mixtral).
                # Megatron's grouped expert MLP does not support biases together with its fused
                # bias+dropout kernel, nor expert biases with TP > 1: job 29493711 stopped at
                # start-up with exactly these two errors. A bias is ~0.01% of the parameters.
                --disable-bias-linear) ;;
  *) echo "unknown MODEL=$MODEL"; exit 1 ;;
esac
MODEL_ARGS+=(--seq-length 2048 --max-position-embeddings 2048)
# The global batch is not in this list: run_megatron adds it from GBS, so "scale" can change it
# from one run to the next.
TRAIN_ARGS=(
  --lr 3e-4 --min-lr 3e-5 --lr-decay-style cosine
  --lr-warmup-iters 50                  # real data: ramp the learning rate up slowly at the start
  --weight-decay 0.1 --clip-grad 1.0 --adam-beta1 0.9 --adam-beta2 0.95 --init-method-std 0.02
  --bf16                                # A100 has fast bfloat16 math
  --use-distributed-optimizer           # split optimizer state across the data-parallel copies
)
# Overlap the data-parallel sync with the backward and forward passes (Day 11, war story #6).
[ "$OVERLAP" = 1 ] && TRAIN_ARGS+=(--overlap-grad-reduce --overlap-param-gather)

# set_layout <tp> <pp> <mbs> <recompute> [<ep> <dispatcher> <capacity>]: fill LAYOUT_ARGS, the
# parallel settings of one run. The last three are used only for MoE models.
set_layout() {
  LAYOUT_ARGS=(--tensor-model-parallel-size "$1" --pipeline-model-parallel-size "$2"
               --micro-batch-size "$3")
  # Sequence parallel splits the remaining per-token work (layer norm, dropout) over the TP GPUs.
  [ "$1" -gt 1 ] && LAYOUT_ARGS+=(--sequence-parallel)
  # Full recompute: keep only each layer's input during the forward pass and compute the rest
  # again in the backward pass. Saves activation memory, costs about one extra forward pass.
  [ "$4" = full ] && LAYOUT_ARGS+=(--recompute-granularity full --recompute-method uniform
                                   --recompute-num-layers 1)
  if [ "${MODEL:0:3}" = moe ]; then
    LAYOUT_ARGS+=(--expert-model-parallel-size "${5:-1}" --moe-token-dispatcher-type "${6:-alltoall}")
    # Capacity factor c: each expert takes at most c x (its fair share of the tokens); tokens over
    # that are dropped (they skip the MLP and only keep their residual path). Without it the MoE
    # is "dropless": every token is computed, however uneven the routing.
    [ "${7:-dropless}" != dropless ] && LAYOUT_ARGS+=(--moe-expert-capacity-factor "$7")
    # Sort tokens by expert with one fused kernel (Transformer Engine). Only with alltoall: with
    # the allgather dispatcher it stops when a GPU's experts receive no tokens at all
    # ("moe_permute (mask map) requires num_out_tokens > 0", job 29495733), which happens early in
    # training while the router is still uneven. Allgather then sorts with plain PyTorch.
    [ "${6:-alltoall}" = alltoall ] && LAYOUT_ARGS+=(--moe-permute-fusion)
  fi
  return 0
}
set_layout "$TP" "$PP" "$MBS" "$RECOMPUTE" "$EP" "$DISPATCHER" "$CAPACITY"   # mock, train, resume, scale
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
# Nsight Systems (PROFILE=1 or all): Megatron switches the recording on at step 40 and off at step
# 45, on the ranks in --profile-ranks; run_megatron starts those ranks under "nsys profile" waiting
# for that signal. 5 steps keep the files small; step 40 is well past the start-up steps.
# --nvtx-ranges: Megatron marks its phases (forward, backward, optimizer, ...) as named NVTX ranges,
# so the timeline shows which phase each kernel belongs to. NCCL marks its collectives itself.
PROFILE_ARGS=()
if [ "$PROFILE" = 1 ]; then
  PROFILE_ARGS=(--profile --profile-step-start 40 --profile-step-end 45 --nvtx-ranges
                --profile-ranks 0)
elif [ "$PROFILE" = all ]; then
  PROFILE_ARGS=(--profile --profile-step-start 40 --profile-step-end 45 --nvtx-ranges
                --profile-ranks $(seq 0 $((SLURM_NTASKS - 1))))
fi

out="results/raw/megatron/$SLURM_JOB_ID"
mkdir -p "$out" "$CACHE_DIR"
[ "$PROFILE" != 0 ] && mkdir -p "$NSYS_DIR"
# InfiniBand counters (METRICS=1): nsys reads them with libibmad, which the host has but the
# container does not ("libibmad.so.5 ... not installed", job 29518600). Copy the host's two small
# libraries (~190 KB) into deps/iblibs; only the nsys processes put that folder on their library
# path. (The container's own libibumad, which libibmad needs, is newer and is used as is.)
IBLIBS=$PWD/deps/iblibs
if [ "$METRICS" = 1 ]; then
  mkdir -p "$IBLIBS"
  cp -L /usr/lib64/libibmad.so.5 /usr/lib64/libibnetdisc.so.5 "$IBLIBS/"
fi
{
  echo "job=$SLURM_JOB_ID nodes=$SLURM_NNODES gpus=$SLURM_NTASKS date=$(date -Is)"
  echo "megatron=$(git -C "$MEGATRON" describe --tags) sif=$SIF MODEL=$MODEL GBS=$GBS"
  env | grep '^NCCL_' | sort          # the NCCL settings used
  scripts/show_placement.sh           # one line per node: its leaf switch
} | tee "$out/placement.txt"

# variant_args <name>: fill VARIANT_ARGS, the extra Megatron flags of one "variants" entry.
# Day 10 found that no communication overlapped compute: the data-parallel sync (gradient
# reduce-scatter + weight all-gather of the distributed optimizer) ran after the backward pass while
# the GPU waited (0.46 s of 3.26 s per step for GPT 2.7B on 4 nodes, 1.25 of 5.06 s for the MoE).
#   base          Megatron defaults: no overlap
#   overlap       --overlap-grad-reduce: gradients are grouped into buckets; as soon as the backward
#                 pass of the LAST micro-batch has finished a bucket, its reduce-scatter starts,
#                 while the backward pass goes on with earlier layers.
#                 --overlap-param-gather: the all-gather of the updated weights is not done after
#                 the optimizer but bucket by bucket during the next forward pass, just before
#                 each layer needs its weights. (Needs the distributed optimizer, which we use.)
#   overlap_bf16  as overlap, and --grad-reduce-in-bf16: gradients are sent in bf16 instead of fp32,
#                 half the bytes on the wire (slightly less precise sums).
variant_args() {
  case $1 in
    base)         VARIANT_ARGS=() ;;
    overlap)      VARIANT_ARGS=(--overlap-grad-reduce --overlap-param-gather) ;;
    overlap_bf16) VARIANT_ARGS=(--overlap-grad-reduce --overlap-param-gather --grad-reduce-in-bf16) ;;
    *) echo "unknown variant $1"; return 1 ;;
  esac
}

# run_megatron <name> <arguments...>: one training run on all GPUs of the job.
run_megatron() {
  local name=$1; shift
  echo "== $name ($(date +%T))"
  # srun starts one process per GPU; each sets the rank variables Megatron (torch.distributed)
  # reads, then runs Megatron's GPT training script inside the container.
  #   --cpu-bind=map_ldom:3,1,7,5  each process on the CPU part (NUMA domain) closest to its GPU
  #   With PROFILE=1 (rank 0) or PROFILE=all (every rank), those ranks run under Nsight Systems
  #   ("nsys profile"): it records CUDA kernels and NVTX ranges only between Megatron's start and
  #   stop signals (cudaProfilerApi) and writes <name>_rank<N>.nsys-rep (in NSYS_DIR).
  #   METRICS=1: each process also samples its own GPU's counters (--gpu-metrics-devices: one
  #   process per GPU, two cannot sample the same GPU), and the first process of each node the
  #   node's InfiniBand counters (--nic-metrics, one per node is enough; "lf" = all counters at a
  #   lower sampling rate; nsys 2026.5 in the container, older versions took "true").
  #   NCCL_LOG=1: NCCL writes its start-up log (INIT: each communicator, its ranks and nodes;
  #   GRAPH: the rings/trees it builds and the link each hop uses) to one file per rank.
  export PROFILE METRICS NCCL_LOG IBLIBS NSYS_OUT="$NSYS_DIR/$name" NCCL_OUT="$PWD/$out/${name}_nccl"
  srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=map_ldom:3,1,7,5 \
    "${CONTAINER[@]}" bash -c '
      export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
      if [ "$NCCL_LOG" = 1 ]; then
        export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH NCCL_DEBUG_FILE="${NCCL_OUT}_rank$RANK.log"
        # NCCL 2.32 connects the GPUs of a communicator only at its first collective, so the lines
        # that say how each hop connects ("via P2P/..." or "via NET/IB/...") come later and do not
        # say which communicator they belong to (job 29518651). Connect at start-up instead: the
        # lines then sit between "Init START" and "Init COMPLETE" of their communicator.
        # (No apostrophes in comments here: this code is inside a single-quoted string.)
        export NCCL_RUNTIME_CONNECT=0
      fi
      if [ "$PROFILE" = all ] || { [ "$PROFILE" = 1 ] && [ "$RANK" = 0 ]; }; then
        NSYS_ARGS=(--sample=none --trace=cuda,nvtx --capture-range=cudaProfilerApi
                   --capture-range-end=stop --force-overwrite=true --output="${NSYS_OUT}_rank$RANK")
        if [ "$METRICS" = 1 ]; then
          NSYS_ARGS+=(--gpu-metrics-devices="$LOCAL_RANK")
          export LD_LIBRARY_PATH=$IBLIBS:$LD_LIBRARY_PATH
          [ "$LOCAL_RANK" = 0 ] && NSYS_ARGS+=(--nic-metrics=lf)
        fi
        exec nsys profile "${NSYS_ARGS[@]}" python -u '"$MEGATRON"'/pretrain_gpt.py "$@"
      fi
      exec python -u '"$MEGATRON"'/pretrain_gpt.py "$@"' _ \
      "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" --global-batch-size "$GBS" \
      "${LAYOUT_ARGS[@]}" "${LOG_ARGS[@]}" "${PROFILE_ARGS[@]}" "$@" \
    > "$out/$name.log" 2>&1
  local rc=$?                         # exit code of the training (0 = all ranks finished)
  echo "exit code $rc ($(date +%T))"
  # Kernel table of rank 0's recording: total GPU time per kernel name (NCCL kernels included), as
  # CSV. Runs on this (first) node inside the container, which has nsys; needs no GPU.
  if [ -f "${NSYS_OUT}_rank0.nsys-rep" ]; then
    "${CONTAINER[@]}" nsys stats --report cuda_gpu_kern_sum --format csv --force-export=true \
      --output "${NSYS_OUT}_rank0" "${NSYS_OUT}_rank0.nsys-rep" > /dev/null 2>&1
    cp "${NSYS_OUT}_rank0_cuda_gpu_kern_sum.csv" "$out/${name}_kernels.csv" \
      || echo "no kernel table for $name"
  fi
  # Short summary in the job log: last progress line, peak memory, checkpoint times.
  grep 'elapsed time per iteration' "$out/$name.log" | tail -1
  grep 'max allocated' "$out/$name.log" | tail -1     # later reports include later peaks
  grep -E 'save-checkpoint|load-checkpoint' "$out/$name.log" | grep -v '^ *$' | head -4
  return $rc
}

for run in $RUNS; do
  case $run in
    mock)
      # No evaluation, no checkpoints: speed only. 60 steps: Megatron needs more steps than the
      # 50 learning-rate warm-up steps, or it stops at start-up (job 29469588).
      run_megatron mock "${MOCK_DATA_ARGS[@]}" --train-iters 60 \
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
    sweep)
      data_args=("${REAL_DATA_ARGS[@]}")
      [ "$SWEEP_DATA" = mock ] && data_args=("${MOCK_DATA_ARGS[@]}")
      for config in $CONFIGS; do
        IFS=, read -r tp pp mbs recompute <<< "$config"     # "2,1,4,none" -> 4 variables
        set_layout "$tp" "$pp" "$mbs" "$recompute"
        # Speed only: no evaluation, no checkpoints. A layout that does not fit in memory fails
        # alone (exit code in the job log); the loop goes on with the next one.
        run_megatron "sweep_tp${tp}_pp${pp}_mbs${mbs}_${recompute}" "${data_args[@]}" \
          --train-iters "$SWEEP_ITERS" --eval-iters 0 --eval-interval 100000
      done ;;
    scale)
      # Same layout (TP, PP, MBS, and EP for MoE) every time; only the global batch changes.
      # Speed only, like sweep.
      set_layout "$TP" "$PP" "$MBS" "$RECOMPUTE" "$EP" "$DISPATCHER" "$CAPACITY"
      for GBS in $SCALE_GBS; do
        run_megatron "scale_gbs${GBS}" "${REAL_DATA_ARGS[@]}" \
          --train-iters "$SWEEP_ITERS" --eval-iters 0 --eval-interval 100000
      done ;;
    variants)
      # Same layout as "scale" (TP, PP, MBS, and EP/DISPATCHER for MoE) and the same batch every
      # time; only the communication settings change. Speed only, real data. A variant that fails
      # (for example a flag Megatron refuses) fails alone; the loop goes on.
      set_layout "$TP" "$PP" "$MBS" "$RECOMPUTE" "$EP" "$DISPATCHER" "$CAPACITY"
      for variant in $VARIANTS; do
        variant_args "$variant" || continue
        run_megatron "var_${variant}_gbs${GBS}" "${REAL_DATA_ARGS[@]}" "${VARIANT_ARGS[@]}" \
          --train-iters "$SWEEP_ITERS" --eval-iters 0 --eval-interval 100000
      done ;;
    ckpt)
      # What does saving a checkpoint cost? The same 100 steps three times, real data, a log line
      # per step (--log-interval 1) so that the steps around each save can be timed:
      #   none   no saving: the step time to compare with
      #   sync   Megatron's default: every rank writes its share of the checkpoint (torch_dist
      #          format, fully parallel) and training waits until the files are written
      #          (Day 5: 15-26 s per save for GPT 1.3B)
      #   async  --async-save: each rank only copies its share from GPU to CPU memory, then
      #          training goes on while a separate process writes the files; the checkpoint
      #          becomes valid (latest_checkpointed_iteration.txt) when the write has finished, at a
      #          later step. --use-persistent-ckpt-worker keeps that process alive between saves
      #          (Megatron refuses async saving without it). Uses nvidia_resiliency_ext (0.7.0 in
      #          the container).
      set_layout "$TP" "$PP" "$MBS" "$RECOMPUTE" "$EP" "$DISPATCHER" "$CAPACITY"
      for variant in $CKPT_VARIANTS; do
        dir="$CKPT_DIR/ckpt_$variant"
        case $variant in
          none)  CKPT_ARGS=() ;;
          sync)  CKPT_ARGS=(--save "$dir" --save-interval "$CKPT_EVERY") ;;
          async) CKPT_ARGS=(--save "$dir" --save-interval "$CKPT_EVERY"
                            --async-save --use-persistent-ckpt-worker) ;;
          *) echo "unknown checkpoint variant $variant"; continue ;;
        esac
        run_megatron "ckpt_${variant}" "${REAL_DATA_ARGS[@]}" "${CKPT_ARGS[@]}" \
          --train-iters "$CKPT_ITERS" --eval-iters 0 --eval-interval 100000 --log-interval 1
        # Size of each saved checkpoint and the last valid one, then delete them (~37 GB each
        # for GPT 2.7B; only the timings are kept).
        if [ -d "$dir" ]; then
          du -sh "$dir"/iter_* | tee "$out/ckpt_${variant}_sizes.txt"
          echo "latest: $(cat "$dir/latest_checkpointed_iteration.txt")" | tee -a "$out/ckpt_${variant}_sizes.txt"
          rm -rf "$dir"
        fi
      done ;;
    fault)
      # Fault injection with automatic resume. The same command serves every attempt: --save and
      # --load point to the same folder; Megatron loads the latest valid checkpoint there, or starts
      # from scratch when there is none (first attempt). Times go to fault_events.txt.
      set_layout "$TP" "$PP" "$MBS" "$RECOMPUTE" "$EP" "$DISPATCHER" "$CAPACITY"
      attempt=${SLURM_RESTART_COUNT:-0}             # 0 on the first run, 1 after one requeue, ...
      events="$out/fault_events.txt"
      echo "attempt $attempt start $(date '+%F %T.%N') nodes $SLURM_JOB_NODELIST" >> "$events"
      if [ "$attempt" -eq 0 ]; then
        # The "fault": a background watcher waits until the training log shows step FAULT_AT,
        # then kills (SIGKILL, no chance to clean up) every training process on the job's last
        # node, as if that node had crashed. srun --overlap runs this small step next to the
        # training step. Slurm (KillOnBadExit=1 on Levante) then ends the whole training step,
        # so the ranks on the other node do not hang in NCCL waiting for the dead ones.
        victim=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tail -1)
        (
          until grep -q "iteration \+${FAULT_AT}/" "$out/fault_try0.log" 2>/dev/null; do sleep 1; done
          echo "kill $(date '+%F %T.%N') at step $FAULT_AT on $victim" >> "$events"
          srun --overlap --nodes=1 --ntasks=1 --nodelist="$victim" --cpus-per-task=1 \
            pkill -9 -f pretrain_gpt.py
        ) &
      fi
      run_megatron "fault_try$attempt" "${REAL_DATA_ARGS[@]}" --train-iters "$ITERS" \
        --save "$CKPT_DIR" --load "$CKPT_DIR" --save-interval "$CKPT_EVERY" \
        --async-save --use-persistent-ckpt-worker \
        --eval-iters 0 --eval-interval 100000 --log-interval 1
      rc=$?
      echo "attempt $attempt end $(date '+%F %T.%N') exit $rc" >> "$events"
      if [ "$rc" -ne 0 ] && [ "$attempt" -lt "$FAULT_RESTARTS" ]; then
        # Automatic resume: put this job back into the queue. Slurm ends this attempt at once
        # (seen in scripts/experiments/requeue_check.sbatch), so free the nodes' memory first
        # (the unpacked container in /tmp) instead of relying on the exit trap.
        container_cleanup
        echo "requeue $(date '+%F %T.%N')" >> "$events"
        # A requeued job is held for 10 minutes (Reason=BeginTime) before it may start again
        # (scripts/experiments/requeue_check.sbatch, job 29525605). Its owner may lift that hold
        # with "scontrol update ... StartTime=now"; try it right after the requeue, before Slurm
        # stops this attempt (if it comes too late, the job simply waits the 10 minutes).
        scontrol requeue "$SLURM_JOB_ID" && scontrol update JobId="$SLURM_JOB_ID" StartTime=now \
          && echo "hold lifted $(date '+%F %T.%N')" >> "$events"
        sleep 120                                   # Slurm stops the job during this wait
      fi
      du -sh "$CKPT_DIR"/iter_* 2>/dev/null ;;
    moe_sweep)
      for config in $MOE_CONFIGS; do
        IFS=, read -r tp ep dispatcher mbs capacity <<< "$config"   # "1,4,alltoall,4,dropless"
        set_layout "$tp" 1 "$mbs" none "$ep" "$dispatcher" "$capacity"
        # Speed only, real data. A layout that does not fit fails alone; the loop goes on.
        run_megatron "moe_tp${tp}_ep${ep}_${dispatcher}_mbs${mbs}_${capacity}" "${REAL_DATA_ARGS[@]}" \
          --train-iters "$SWEEP_ITERS" --eval-iters 0 --eval-interval 100000
      done ;;
  esac
done
