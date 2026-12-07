#!/bin/bash
# Serve an LLM with vLLM on one GPU node and measure it under load (Day 13).
#
#   sbatch --exclude=l50060,l50151 scripts/vllm_serve.sbatch                        # full: TP4 and TP1
#   RUNS=tp4 CONC="1 16" sbatch -t 00:20:00 --exclude=l50060,l50151 scripts/vllm_serve.sbatch  # smoke test
#
# Needs (once, login node): scripts/pull_container.sh 26.11 vllm   and   scripts/get_model.sh
#
# What one job does:
#   1. unpack the vLLM container to node memory (/tmp), as for training (scripts/container.sh);
#   2. for each run in RUNS:
#        tp4  one server on all 4 GPUs, tensor parallel 4 (each GPU holds 1/4 of every layer);
#        tp1  one server on GPU 0 only (the model, 61 GB, fits on one 80 GB A100);
#      start the server, wait until it answers, then send load at each concurrency in CONC:
#      C users, each sending its next request as soon as the previous answer is complete;
#   3. keep vLLM's result file per run and concurrency in results/raw/vllm/<job>/
#      (scripts/parse_vllm_bench.py turns them into results/day13_serving.csv).
#
# Load: random prompts of 1024 tokens, answers of exactly 256 tokens (--ignore-eos: the model may
# not stop early, so every concurrency does the same amount of work). The server and the load
# generator run on the same node and talk over localhost: no network in the measurement.
#
# Measured per request (vLLM's names):
#   TTFT  time to first token: queueing + prefill of the 1024-token prompt
#   TPOT  time per output token after the first one (one request's decode speed)
#   ITL   inter-token latency: the gap between two tokens of one request (TPOT shows its mean)
# and for the whole node: requests/s and output tokens/s.

#SBATCH --job-name=vllm-serve
#SBATCH --partition=gpu
#SBATCH --account=bm1233_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # one task: the server and the load generator start from it
#SBATCH --cpus-per-task=256          # the whole node's CPU threads (the load generator needs some too)
#SBATCH --gpus-per-node=a100_80:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
set -o pipefail

RUNS=${RUNS:-"tp4 tp1"}
CONC=${CONC:-"1 2 4 8 16 32 64 128 256"}
INPUT_LEN=${INPUT_LEN:-1024}
OUTPUT_LEN=${OUTPUT_LEN:-256}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}      # longest sequence the server accepts (prompt + answer)
MODEL_DIR=${MODEL_DIR:-/scratch/${USER:0:1}/$USER/models/Qwen3-30B-A3B}
SIF=${SIF:-containers/vllm_26.11.sif}
PORT=8000
OUT_DIR="results/raw/vllm/$SLURM_JOB_ID"
mkdir -p "$OUT_DIR"

source scripts/container.sh           # defines CONTAINER, ONE_TASK_PER_NODE, container_unpack

# Compute nodes have no internet: vLLM and the HuggingFace libraries must use only local files.
# Without these they try to reach huggingface.co for the tokenizer/config and wait for timeouts.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1          # vLLM otherwise tries to send anonymous usage statistics
export DO_NOT_TRACK=1
# vLLM compiles parts of the model (torch.compile, Triton kernels) and caches the result under
# ~/.cache by default. /home is small, so keep these caches in node memory for this job.
export XDG_CACHE_HOME="/tmp/$USER-cache-$SLURM_JOB_ID"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
# Single node only: all GPU-to-GPU traffic of TP4 is over NVLink (vLLM's own all-reduce kernel
# for small messages, NCCL for large ones), so configs/nccl.env (InfiniBand settings) is not needed.

echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME sif=$SIF model=$MODEL_DIR runs='$RUNS' conc='$CONC'"
echo "load: input $INPUT_LEN tokens, output $OUTPUT_LEN tokens, max model len $MAX_MODEL_LEN"
scripts/show_placement.sh
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

container_unpack
"${CONTAINER[@]}" python -c 'import vllm, torch; print(f"vllm {vllm.__version__}, torch {torch.__version__}")'

# Copy the weights from /scratch (Lustre) to node memory (/tmp) once, for all runs of this job.
# Why: in the smoke test (job 29558631) the TP4 server read the 61 GB straight from /scratch and
# needed 282 s, ~0.2 GB/s, 10-38 s per 4 GB file (vLLM's own page-cache prefetch did not help).
# One copy with 8 files at a time reads them in parallel; every later server start then reads
# from memory. The node has 512 GB; the model takes 57 GiB of it, the container 25 GB.
# STAGE=0 keeps loading from /scratch (to measure the cold start from Lustre again).
if [ "${STAGE:-1}" = 1 ]; then
  LOCAL_MODEL="/tmp/$USER-model-$SLURM_JOB_ID"
  mkdir -p "$LOCAL_MODEL"
  echo "copying weights to $LOCAL_MODEL ($(date +%T))"
  t0=$(date +%s)
  # xargs -P 8: run up to 8 cp commands at once, one file each.
  ls "$MODEL_DIR" | xargs -P 8 -I{} cp "$MODEL_DIR/{}" "$LOCAL_MODEL/"
  seconds=$(( $(date +%s) - t0 ))
  gb=$(du -sb "$LOCAL_MODEL" | awk '{printf "%.1f", $1 / 1e9}')
  echo "copied $gb GB in $seconds s ($(awk -v g="$gb" -v s="$seconds" 'BEGIN {printf "%.2f", g / (s > 0 ? s : 1)}') GB/s)"
  MODEL_DIR="$LOCAL_MODEL"
fi

# ---------------------------------------------------------------------------------------------
# start_server <run> <tp>: start vLLM in the background and wait until it answers.
#   setsid puts the server and all its worker processes (one per GPU for TP4) into a new process
#   group, so stop_server can end all of them with one kill.
# ---------------------------------------------------------------------------------------------
start_server() {
  local run=$1 tp=$2
  local log="$OUT_DIR/${run}_server.log"
  echo "=== $run: starting server (TP $tp, GPUs $CUDA_VISIBLE_DEVICES) $(date +%T)"
  local t0=$(date +%s)
  setsid "${CONTAINER[@]}" vllm serve "$MODEL_DIR" \
      --tensor-parallel-size "$tp" \
      --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization 0.90 \
      --no-enable-prefix-caching \
      --host 127.0.0.1 --port "$PORT" > "$log" 2>&1 &
  SERVER_PID=$!

  # The server is ready when /health answers. Loading 61 GB from /scratch, compiling and capturing
  # CUDA graphs takes a few minutes; give up after 20 minutes or if the server process died.
  until curl -s -f "http://127.0.0.1:$PORT/health" > /dev/null; do
    if ! kill -0 "$SERVER_PID" 2> /dev/null; then
      echo "$run: server died during start, last lines of $log:"; tail -30 "$log"; return 1
    fi
    if [ $(( $(date +%s) - t0 )) -gt 1200 ]; then
      echo "$run: server not ready after 20 min"; stop_server; return 1
    fi
    sleep 5
  done
  echo "$run: server ready after $(( $(date +%s) - t0 )) s (loaded offline from $MODEL_DIR)"
  # Where the start-up time went, and how many tokens of KV cache fit (the number the Day 13
  # estimate predicts, notes.md). Only rank 0's lines: the other ranks print the same.
  grep -E "Loading weights took|Model loading took|torch.compile took|Graph capturing finished|Available KV cache memory|GPU KV cache size|init engine" "$log" |
    grep -v "Worker_TP[123]" | sed 's/^.*\] //'
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
}

# stop_server: end the server's process group and wait until the GPUs are free again,
# so the next run starts with all memory available.
stop_server() {
  kill -TERM -- "-$SERVER_PID" 2> /dev/null
  wait "$SERVER_PID" 2> /dev/null
  for i in $(seq 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 2
  done
}

# bench <label> <concurrency> <prompts> [extra options]: one load test with vLLM's own client.
#   --max-concurrency C keeps exactly C requests in flight (the request rate is unlimited).
bench() {
  local label=$1 c=$2 n=$3; shift 3
  "${CONTAINER[@]}" vllm bench serve \
      --backend vllm --base-url "http://127.0.0.1:$PORT" --model "$MODEL_DIR" \
      --dataset-name random --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" \
      --ignore-eos --num-prompts "$n" --max-concurrency "$c" \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
      --seed 0 "$@" 2>&1 | grep -v "it/s\]$"     # drop the progress bar lines
}

# ---------------------------------------------------------------------------------------------
# The runs.
# ---------------------------------------------------------------------------------------------
for run in $RUNS; do
  case $run in
    tp4) export CUDA_VISIBLE_DEVICES=0,1,2,3; tp=4 ;;
    tp1) export CUDA_VISIBLE_DEVICES=0;       tp=1 ;;
    *)   echo "unknown run $run"; continue ;;
  esac
  start_server "$run" "$tp" || continue

  # Warm-up (not saved) at the largest concurrency of the sweep, so every batch size the sweep
  # will see has been run once. Why: the MoE kernel (Triton fused_moe) is compiled the first time
  # it meets a new batch-size range; in the smoke test a warm-up at 4 users was too small and the
  # compile happened during the 16-user test (a latency spike, job 29558631).
  max_c=$(echo $CONC | tr ' ' '\n' | sort -n | tail -1)
  echo "warm-up: $max_c users, $max_c requests $(date +%T)"
  bench warmup "$max_c" "$max_c" > /dev/null
  log_lines_after_warmup=$(wc -l < "$OUT_DIR/${run}_server.log")

  for c in $CONC; do
    # At least 32 requests, and 4 per concurrent user, so each point averages over enough
    # requests and the end of the test (when fewer than C requests are left) is a small part.
    n=$(( 4 * c > 32 ? 4 * c : 32 ))
    echo "--- $run concurrency $c ($n requests) $(date +%T)"
    bench "$run" "$c" "$n" --save-result --result-dir "$OUT_DIR" --result-filename "${run}_c${c}.json" |
      grep -E "throughput|TTFT|TPOT|ITL|Successful|Benchmark duration"
  done
  # vLLM warns each time it compiles a kernel while serving: there should be none after the
  # warm-up. A non-zero count means some latencies above include compile time.
  # (Only the log lines written after the warm-up count.)
  compiles=$(tail -n +"$log_lines_after_warmup" "$OUT_DIR/${run}_server.log" | grep -c "JIT compilation during inference")
  echo "$run: kernel compiles during the sweep: $compiles"
  stop_server
done

# Clean up node memory (container + caches): nodes are shared with later jobs.
rm -rf "$XDG_CACHE_HOME" "${LOCAL_MODEL:-}"
container_cleanup
echo "done $(date +%T); results in $OUT_DIR"
