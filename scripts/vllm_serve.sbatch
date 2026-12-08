#!/bin/bash
# Serve an LLM on one or two GPU nodes and measure it under load (Days 13-14).
#
#   sbatch --exclude=l50060,l50151 scripts/vllm_serve.sbatch                        # Day 13: TP4 and TP1
#   RUNS=tp4 CONC="1 16" sbatch -t 00:20:00 --exclude=l50060,l50151 scripts/vllm_serve.sbatch  # smoke test
#   RUNS="tp4pp2 tp8" sbatch -N2 --exclude=l50060,l50151 scripts/vllm_serve.sbatch    # Day 14: 2 nodes
#   RUNS=sglang_tp4 sbatch -t 00:40:00 --exclude=l50060,l50151 scripts/vllm_serve.sbatch  # Day 14: SGLang
#
# Needs (once, login node): scripts/pull_container.sh 26.11 vllm, scripts/get_model.sh,
# and for sglang_tp4 also scripts/pull_container.sh 26.11 sglang.
#
# What one job does:
#   1. unpack the container(s) to node memory (/tmp) on every node (scripts/container.sh) and copy
#      the model weights there too;
#   2. for each run in RUNS:
#        tp4         1 node:  vLLM, tensor parallel 4 (each GPU holds 1/4 of every layer)
#        tp1         1 node:  vLLM on GPU 0 only (the model, 61 GB, fits on one 80 GB A100)
#        tp4pp2      2 nodes: vLLM, tensor parallel 4 inside each node, pipeline parallel 2 across
#                             (node 0 runs layers 1-24, node 1 layers 25-48)
#        tp8         2 nodes: vLLM, tensor parallel 8 across both nodes (every layer split over 8 GPUs)
#        sglang_tp4  1 node:  SGLang instead of vLLM, tensor parallel 4 (the same test as tp4)
#      start the server, wait until it answers, then send load at each concurrency in CONC:
#      C users, each sending its next request as soon as the previous answer is complete;
#   3. keep the load generator's result file per run and concurrency in results/raw/vllm/<job>/
#      (scripts/parse_vllm_bench.py turns them into results/day13_serving.csv / day14_serving.csv).
#
# Load: random prompts of 1024 tokens, answers of exactly 256 tokens (--ignore-eos: the model may
# not stop early, so every concurrency does the same amount of work). The load generator is always
# vLLM's (`vllm bench serve`), also for SGLang, so both servers get exactly the same test. It runs on
# node 0 and talks to the server over localhost: the network is only used between the GPUs.
#
# Measured per request (vLLM's names):
#   TTFT  time to first token: queueing + prefill of the 1024-token prompt
#   TPOT  time per output token after the first one (one request's decode speed)
#   ITL   inter-token latency: the gap between two tokens of one request (TPOT shows its mean)
# and for the whole server: requests/s and output tokens/s.

#SBATCH --job-name=vllm-serve
#SBATCH --partition=gpu
#SBATCH --account=bm1233_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1          # one task per node: the server (and on node 0 the load generator)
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
VLLM_SIF=${VLLM_SIF:-containers/vllm_26.11.sif}
SGLANG_SIF=${SGLANG_SIF:-containers/sglang_26.11.sif}
PORT=8000
OUT_DIR="results/raw/vllm/$SLURM_JOB_ID"
mkdir -p "$OUT_DIR"

# The job's nodes: node 0 runs this script, the API server and the load generator.
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
NODE0=${NODES[0]}
NODE1=${NODES[1]:-}

# Compute nodes have no internet: vLLM, SGLang and the HuggingFace libraries must use only local
# files. Without these they try to reach huggingface.co for the tokenizer/config and wait for timeouts.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1          # vLLM otherwise tries to send anonymous usage statistics
export DO_NOT_TRACK=1
# Both servers compile parts of the model (torch.compile, Triton kernels) and cache the result under
# ~/.cache by default. /home is small, so keep these caches in node memory for this job.
export XDG_CACHE_HOME="/tmp/$USER-cache-$SLURM_JOB_ID"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"

# Network settings for runs across 2 nodes (harmless on 1 node):
# - configs/nccl.env: NCCL uses both InfiniBand ports of each node (as in training).
# - NCCL and Gloo first exchange addresses over a normal network interface before NCCL switches to
#   InfiniBand. Use ib0 (IP over InfiniBand) for that too, not the slower Ethernet.
set -a; source configs/nccl.env; set +a
export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0
# ib0_address: this node's IP address on ib0, the address the nodes use to find each other. vLLM
# also needs it per node in VLLM_HOST_IP (it would otherwise guess an interface).
# ib0 on Levante GPU nodes carries TWO IPv4 addresses (a 10.x one first, a second one after it).
# Without `head -n 1` both came back joined by a newline, and vLLM failed to bind to that
# two-line "address" (ZMQError: No such device, job 29560029). The first one is the internal 10.x
# address of the InfiniBand network: use that one.
ib0_address() { ip -4 -o addr show ib0 | awk '{print $4}' | cut -d/ -f1 | head -n 1; }
HEAD_IP=$(ib0_address)

echo "job=$SLURM_JOB_ID nodes=${NODES[*]} model=$MODEL_DIR runs='$RUNS' conc='$CONC'"
echo "load: input $INPUT_LEN tokens, output $OUTPUT_LEN tokens, max model len $MAX_MODEL_LEN"
scripts/show_placement.sh
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

# ---------------------------------------------------------------------------------------------
# Containers. scripts/container.sh unpacks the image named by SIF on every node and defines
# CONTAINER, the command that enters it. For SGLang runs it is used twice: first for the SGLang
# image (its CONTAINER is kept as SGLANG_CONTAINER), then for the vLLM image, which also provides
# the load generator.
# ---------------------------------------------------------------------------------------------
if [[ " $RUNS " == *" sglang_tp4 "* ]]; then
  SIF=$SGLANG_SIF
  source scripts/container.sh
  container_unpack
  SGLANG_CONTAINER=("${CONTAINER[@]}")
  SGLANG_SANDBOX=$SANDBOX
  "${SGLANG_CONTAINER[@]}" python -c 'import sglang, torch; print(f"sglang {sglang.__version__}, torch {torch.__version__}")'
fi
SIF=$VLLM_SIF
source scripts/container.sh           # defines CONTAINER, ONE_TASK_PER_NODE, container_unpack
container_unpack
"${CONTAINER[@]}" python -c 'import vllm, torch; print(f"vllm {vllm.__version__}, torch {torch.__version__}")'

# Copy the weights from /scratch (Lustre) to node memory (/tmp) once, on every node, for all runs.
# Why: in the smoke test (job 29558631) the TP4 server read the 61 GB straight from /scratch and
# needed 282 s, ~0.2 GB/s, 10-38 s per 4 GB file (vLLM's own page-cache prefetch did not help).
# A plain copy with 8 files at a time took 5 s (12 GB/s, job 29559165); every server start then
# reads from memory. The node has 512 GB; the model takes 57 GiB of it, each container 25 GB.
# On 2 nodes both need all files: each node loads its own share of every weight file.
# STAGE=0 keeps loading from /scratch (to measure the cold start from Lustre again).
if [ "${STAGE:-1}" = 1 ]; then
  LOCAL_MODEL="/tmp/$USER-model-$SLURM_JOB_ID"
  echo "copying weights to $LOCAL_MODEL on every node ($(date +%T))"
  srun "${ONE_TASK_PER_NODE[@]}" bash -c "
    t0=\$(date +%s)
    mkdir -p '$LOCAL_MODEL'
    # xargs -P 8: run up to 8 cp commands at once, one file each.
    ls '$MODEL_DIR' | xargs -P 8 -I{} cp '$MODEL_DIR/{}' '$LOCAL_MODEL/'
    seconds=\$(( \$(date +%s) - t0 ))
    gb=\$(du -sb '$LOCAL_MODEL' | awk '{printf \"%.1f\", \$1 / 1e9}')
    echo \"\$(hostname -s): copied \$gb GB in \$seconds s\""
  MODEL_DIR="$LOCAL_MODEL"
fi

# ---------------------------------------------------------------------------------------------
# start_server <run>: start the server for this run in the background and wait until it answers.
#   setsid puts the server and all its worker processes (one per GPU) into a new process group,
#   so stop_server can end all of them with one kill.
#
# Two nodes, without Ray: the NGC vLLM image has no Ray (checked 2026-12-07), but vLLM can spread
# one server over several nodes by itself. Node 0 runs `vllm serve` with --nnodes 2 --node-rank 0:
# the API server, the scheduler and the workers of GPUs 0-3. Node 1 runs the same command with
# --node-rank 1 --headless: only the workers of its 4 GPUs, which join node 0 at
# --master-addr:--master-port (torch.distributed; then NCCL over InfiniBand for the GPU traffic).
# ---------------------------------------------------------------------------------------------
start_server() {
  local run=$1
  local log="$OUT_DIR/${run}_server.log"
  local t0=$(date +%s)
  # A new port for every run, so a port left over from the previous run cannot get in the way.
  MASTER_PORT=$(( 20000 + SLURM_JOB_ID % 20000 + RUN_INDEX ))
  WORKER_PID=""
  BENCH_BACKEND=vllm

  # Settings common to all vLLM runs (the same as Day 13).
  local vllm_args=(--max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.90
                   --no-enable-prefix-caching)
  case $run in
    tp4)    export CUDA_VISIBLE_DEVICES=0,1,2,3; vllm_args+=(--tensor-parallel-size 4) ;;
    tp1)    export CUDA_VISIBLE_DEVICES=0;       vllm_args+=(--tensor-parallel-size 1) ;;
    tp4pp2) export CUDA_VISIBLE_DEVICES=0,1,2,3; vllm_args+=(--tensor-parallel-size 4 --pipeline-parallel-size 2) ;;
    tp8)    export CUDA_VISIBLE_DEVICES=0,1,2,3; vllm_args+=(--tensor-parallel-size 8) ;;
  esac
  echo "=== $run: starting server $(date +%T)"

  case $run in
    tp4|tp1)
      setsid "${CONTAINER[@]}" vllm serve "$MODEL_DIR" "${vllm_args[@]}" \
          --host 127.0.0.1 --port "$PORT" > "$log" 2>&1 &
      SERVER_PID=$! ;;

    tp4pp2|tp8)
      local multi_node=(--distributed-executor-backend mp --nnodes 2
                        --master-addr "$HEAD_IP" --master-port "$MASTER_PORT")
      # Node 1 first: its workers wait for node 0. srun starts them on node 1 (one task, all
      # 4 GPUs; --cpus-per-task must be given, srun does not take it from the job).
      srun --nodes=1 --ntasks=1 --nodelist="$NODE1" --cpus-per-task="$SLURM_CPUS_PER_TASK" bash -c "
        export VLLM_HOST_IP=\$(ip -4 -o addr show ib0 | awk '{print \$4}' | cut -d/ -f1 | head -n 1)   # first address only (see ib0_address)
        exec ${CONTAINER[*]} vllm serve '$MODEL_DIR' ${vllm_args[*]} ${multi_node[*]} --node-rank 1 --headless" \
        > "$OUT_DIR/${run}_node1.log" 2>&1 &
      WORKER_PID=$!
      VLLM_HOST_IP=$HEAD_IP setsid "${CONTAINER[@]}" vllm serve "$MODEL_DIR" "${vllm_args[@]}" \
          "${multi_node[@]}" --node-rank 0 --host 127.0.0.1 --port "$PORT" > "$log" 2>&1 &
      SERVER_PID=$! ;;

    sglang_tp4)
      # SGLang's options with the same meaning as vLLM's above:
      #   --mem-fraction-static 0.90   share of GPU memory for weights + KV cache
      #   --context-length             longest sequence (prompt + answer)
      #   --disable-radix-cache        no prefix caching (SGLang's "radix cache"), as for vLLM
      #   --cuda-graph-max-bs-decode 256  record decode CUDA graphs up to 256 running requests (the largest
      #                                load of the sweep), like vLLM does by default
      export CUDA_VISIBLE_DEVICES=0,1,2,3
      BENCH_BACKEND=openai               # SGLang speaks the same OpenAI API as vLLM's server
      setsid "${SGLANG_CONTAINER[@]}" python3 -m sglang.launch_server --model-path "$MODEL_DIR" \
          --tp-size 4 --mem-fraction-static 0.90 --context-length "$MAX_MODEL_LEN" \
          --disable-radix-cache --cuda-graph-max-bs-decode 256 \
          --host 127.0.0.1 --port "$PORT" > "$log" 2>&1 &
      SERVER_PID=$! ;;
  esac

  # The server is ready when /health answers. Loading, compiling and capturing CUDA graphs take a
  # few minutes; give up after 20 minutes or if a server process died.
  until curl -s -f "http://127.0.0.1:$PORT/health" > /dev/null; do
    if ! kill -0 "$SERVER_PID" 2> /dev/null; then
      echo "$run: server died during start, last lines of $log:"; tail -30 "$log"; stop_server; return 1
    fi
    if [ -n "$WORKER_PID" ] && ! kill -0 "$WORKER_PID" 2> /dev/null; then
      echo "$run: node 1 workers died during start, last lines:"; tail -30 "$OUT_DIR/${run}_node1.log"
      stop_server; return 1
    fi
    if [ $(( $(date +%s) - t0 )) -gt 1200 ]; then
      echo "$run: server not ready after 20 min"; stop_server; return 1
    fi
    sleep 5
  done
  echo "$run: server ready after $(( $(date +%s) - t0 )) s (loaded offline from $MODEL_DIR)"
  # Where the start-up time went, and how much KV cache fits (the numbers the estimates in
  # notes.md predict). vLLM: only rank 0's lines (the other ranks print the same). SGLang: its own
  # wording for the same things.
  grep -E "Loading weights took|Model loading took|torch.compile took|Graph capturing finished|Available KV cache memory|GPU KV cache size|init engine|KV Cache is allocated|max_total_num_tokens|Load weight end|Capture cuda graph end" "$log" |
    grep -v -E "Worker_(PP[0-9]+_)?TP[1-9]" | sed 's/^.*\] //' | head -12
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
}

# stop_server: end the server (and on 2 nodes the workers on node 1), then wait until the GPUs are
# free again, so the next run starts with all memory available.
stop_server() {
  kill -TERM -- "-$SERVER_PID" 2> /dev/null
  wait "$SERVER_PID" 2> /dev/null
  if [ -n "$WORKER_PID" ]; then
    # Ending srun ends its task on node 1; then make sure no vLLM process is left there (it would
    # still hold GPU memory) and wait until they are gone. (Processes, not GPUs, are checked: this
    # small extra step on node 1 does not get the GPUs, so nvidia-smi would not see them.)
    kill -TERM "$WORKER_PID" 2> /dev/null
    wait "$WORKER_PID" 2> /dev/null
    srun --overlap --nodes=1 --ntasks=1 --nodelist="$NODE1" --cpus-per-task=1 bash -c '
      pkill -f "vllm serve"
      for i in $(seq 60); do pgrep -f "vllm serve" > /dev/null || break; sleep 2; done' 2> /dev/null
  fi
  for i in $(seq 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 2
  done
}

# bench <label> <concurrency> <prompts> [extra options]: one load test with vLLM's own client.
#   --max-concurrency C keeps exactly C requests in flight (the request rate is unlimited).
#   BENCH_BACKEND: "vllm" for vLLM; "openai" for SGLang (the same OpenAI completions requests;
#   vLLM's client has no separate SGLang setting).
bench() {
  local label=$1 c=$2 n=$3; shift 3
  "${CONTAINER[@]}" vllm bench serve \
      --backend "$BENCH_BACKEND" --base-url "http://127.0.0.1:$PORT" --model "$MODEL_DIR" \
      --dataset-name random --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" \
      --ignore-eos --num-prompts "$n" --max-concurrency "$c" \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
      --seed 0 "$@" 2>&1 | grep -v "it/s\]$"     # drop the progress bar lines
}

# ---------------------------------------------------------------------------------------------
# The runs.
# ---------------------------------------------------------------------------------------------
RUN_INDEX=0
for run in $RUNS; do
  RUN_INDEX=$(( RUN_INDEX + 1 ))
  # Each run needs a given number of nodes.
  case $run in
    tp4|tp1|sglang_tp4) need=1 ;;
    tp4pp2|tp8)         need=2 ;;
    *) echo "unknown run $run"; continue ;;
  esac
  if [ "$SLURM_JOB_NUM_NODES" -ne "$need" ]; then
    echo "skipping $run: needs $need node(s), the job has $SLURM_JOB_NUM_NODES"; continue
  fi
  start_server "$run" || continue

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
  # (Only the log lines written after the warm-up count; SGLang does not print this warning.)
  compiles=$(tail -n +"$log_lines_after_warmup" "$OUT_DIR/${run}_server.log" | grep -c "JIT compilation during inference")
  echo "$run: kernel compiles during the sweep: $compiles"
  stop_server
done

# Clean up node memory (containers, weights, caches) on every node: nodes are shared with later jobs.
srun "${ONE_TASK_PER_NODE[@]}" rm -rf "$XDG_CACHE_HOME" "${LOCAL_MODEL:-}" "${SGLANG_SANDBOX:-}"
container_cleanup
echo "done $(date +%T); results in $OUT_DIR"
