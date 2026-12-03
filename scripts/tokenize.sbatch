#!/bin/bash
# Tokenize the FineWeb-Edu files from scripts/get_data.sh into Megatron's indexed format, on one
# CPU node (no GPU needed, so it runs on the CPU account and does not use GPU node-hours):
#
#   sbatch scripts/tokenize.sbatch
#
# Output: data/fineweb_edu_gpt2_text_document.bin  (all token ids, one after another)
#         data/fineweb_edu_gpt2_text_document.idx  (where each document starts and how long it is)
# Training jobs read these two files with --data-path data/fineweb_edu_gpt2_text_document.
#
# Steps: parquet -> JSON lines (scripts/parquet_to_jsonl.py) -> Megatron's tools/preprocess_data.py,
# both inside the NGC container (same Python and Megatron as training, so the files match).

#SBATCH --job-name=tokenize
#SBATCH --partition=compute
#SBATCH --account=bm1233              # CPU account (GPU jobs use bm1233_gpu)
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=256           # the whole node: 128 cores x 2 hardware threads
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"

RAW_DIR="/scratch/${USER:0:1}/$USER/fineweb-edu"     # parquet files from get_data.sh
TOK_DIR="$PWD/data/tokenizer/gpt2"                    # vocab.json, merges.txt
OUT_PREFIX="$PWD/data/fineweb_edu_gpt2"               # Megatron adds "_text_document"
WORKERS=${WORKERS:-120}                               # tokenizer processes (128 cores, keep a few free)

# ----- Software: the NGC container (pyarrow, transformers, Megatron's Python) -----
SIF=${SIF:-containers/pytorch_26.11.sif}
source scripts/container.sh           # defines CONTAINER, ONE_TASK_PER_NODE, container_unpack
container_unpack                      # --nv only prints a warning here: CPU nodes have no GPU
trap container_cleanup EXIT
export PYTHONPATH=$PWD/deps/Megatron-LM:$PWD/deps/pylibs   # + HuggingFace transformers (scripts/get_data.sh)
export PYTHONNOUSERSITE=1             # ignore ~/.local packages (built for another Python)
# Megatron's GPT-2 tokenizer is HuggingFace's "gpt2" tokenizer. get_data.sh stored its files in
# this cache on the login node; compute nodes have no internet, so never try to download.
export HF_HOME=$PWD/data/hf_home
export HF_HUB_OFFLINE=1

# The JSON-lines file is temporary (~9 GB): write it to the node's /tmp (memory, fast) and
# delete it at the end, instead of putting it on Lustre.
JSONL="/tmp/$USER-fineweb-$SLURM_JOB_ID.jsonl"
mkdir -p data

echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME workers=$WORKERS ($(date +%T))"
# Environment variables pass into the container, so the commands below (in single quotes: they
# are expanded inside the container, not here) can use these names directly.
export RAW_DIR TOK_DIR OUT_PREFIX WORKERS JSONL
# One task on the node; everything below runs inside the container.
srun "${ONE_TASK_PER_NODE[@]}" "${CONTAINER[@]}" bash -c '
  set -e
  # Megatron always imports Transformer Engine, which loads the GPU driver library libcuda.so.1.
  # CPU nodes have no GPU driver, so the import fails (job 29469504). CUDA ships a "stub" libcuda
  # for machines without GPUs: it loads, and every GPU call returns "no GPU". Tokenizing never
  # uses the GPU, so that is enough. Only this CPU job uses the stub; GPU jobs get the real one.
  mkdir -p /tmp/$USER-cuda-stub
  ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/$USER-cuda-stub/libcuda.so.1
  export LD_LIBRARY_PATH=/tmp/$USER-cuda-stub:$LD_LIBRARY_PATH

  echo "== parquet -> jsonl ($(date +%T))"
  python scripts/parquet_to_jsonl.py "$JSONL" "$RAW_DIR"/*.parquet

  echo "== tokenize ($(date +%T))"
  # --append-eod adds an end-of-document token after every document, so the model sees where
  # one document stops and the next begins (training packs documents back to back).
  python deps/Megatron-LM/tools/preprocess_data.py \
    --input "$JSONL" --json-keys text \
    --tokenizer-type GPT2BPETokenizer \
    --vocab-file "$TOK_DIR/vocab.json" --merge-file "$TOK_DIR/merges.txt" \
    --append-eod --workers "$WORKERS" \
    --output-prefix "$OUT_PREFIX"
  rm -f "$JSONL"

  echo "== check ($(date +%T))"
  python scripts/check_dataset.py "${OUT_PREFIX}_text_document"
'
echo "exit code $? ($(date +%T))"
rm -rf "$JSONL" /tmp/$USER-cuda-stub   # also when a step above failed
ls -lh "${OUT_PREFIX}"_text_document.*
