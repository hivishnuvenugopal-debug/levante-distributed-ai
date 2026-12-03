#!/bin/bash
# Download the training corpus and the tokenizer files. Run once on a login node (compute nodes
# have no internet):
#
#   scripts/get_data.sh
#
# What and why:
# - Corpus: FineWeb-Edu "sample-10BT" (HuggingFace, public): English web pages filtered for
#   educational content. We take only the first 2 of its parquet files (~2.2 GB each, roughly
#   0.7B GPT-2 tokens each): enough for the short runs of Day 5-8 without repeating data.
#   Raw files go to /scratch (temporary; /work is nearly full). Only the tokenized result,
#   made by scripts/tokenize.sbatch, is kept on /work.
# - Tokenizer: GPT-2's byte-pair encoding (vocabulary 50257). Megatron has it built in
#   (GPT2BPETokenizer) and only needs its two files, vocab.json and merges.txt (~1.5 MB).
#
# The tokenize job converts the parquet files to text lines with pyarrow, so this script also
# checks that the container's Python has pyarrow (the pytorch/2.5.1 module does not).
set -eo pipefail   # no -u: the module function uses unset vars

repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
RAW_DIR="/scratch/${USER:0:1}/$USER/fineweb-edu"     # raw parquet files
TOK_DIR="$repo_dir/data/tokenizer/gpt2"               # tokenizer files (git-ignored data/)
SIF="$repo_dir/containers/pytorch_26.11.sif"
mkdir -p "$RAW_DIR" "$TOK_DIR"

# download <url> <file>: fetch a file unless it is already there.
#   curl -L follows HuggingFace's redirect to its download server; --fail stops on HTTP errors
#   instead of saving an error page; the .part name means a broken download is never mistaken
#   for a finished one on the next run.
download() {
  if [ -s "$2" ]; then
    echo "have  $2"
  else
    echo "get   $2"
    curl -L --fail --silent --show-error -o "$2.part" "$1"
    mv "$2.part" "$2"
  fi
}

# 1. The corpus: 2 parquet files.
HF=https://huggingface.co
for shard in 000_00000 001_00000; do
  download "$HF/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/$shard.parquet" \
           "$RAW_DIR/$shard.parquet"
done

# 2. The GPT-2 tokenizer files.
for f in vocab.json merges.txt; do
  download "$HF/openai-community/gpt2/resolve/main/$f" "$TOK_DIR/$f"
done
ls -lh "$RAW_DIR" "$TOK_DIR"

# 3. Steps 4 and 5 run inside the container. Singularity unpacks the image first (~1 min); use
#    the login node's local /tmp for that, as in get_megatron.sh. (pyarrow, needed to read parquet,
#    is in the container: 26.0.1.)
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load singularity/3.8.5-gcc-11.2.0
export SINGULARITY_TMPDIR="$(mktemp -d /tmp/singularity-$USER-XXXX)"
trap 'rm -rf "$SINGULARITY_TMPDIR"' EXIT
#
# 4. Megatron's GPT2BPETokenizer is HuggingFace's AutoTokenizer.from_pretrained("gpt2"), given our
#    vocab.json and merges.txt. The container has HuggingFace's "tokenizers" library but not
#    "transformers" and "huggingface_hub" (checked 2026-12-03). Install only the missing packages,
#    at the versions pip chose to fit the container's own (pip install --dry-run transformers
#    inside the container), into deps/pylibs; job scripts add that folder to PYTHONPATH.
#    --no-deps: never install a second copy of something the container already has (numpy, torch).
PYLIBS="$repo_dir/deps/pylibs"
MISSING="transformers==5.25.1 huggingface_hub==2.5.0 kernels==0.19.1 tomlkit==0.15.3
         typer==0.29.3 shellingham==1.5.4"
#
# 5. Store the "gpt2" tokenizer's small config files in data/hf_home. AutoTokenizer asks the
#    HuggingFace website for them even when vocab.json and merges.txt are given. Compute nodes
#    have no internet, so jobs set HF_HOME to this folder and HF_HUB_OFFLINE=1 (use only what is
#    stored). Check: GPT-2's vocabulary has 50257 tokens.
export HF_HOME="$repo_dir/data/hf_home"
export PYTHONNOUSERSITE=1             # ignore ~/.local packages (built for another Python)
export PYLIBS MISSING                 # environment variables pass into the container
# The commands between <<'EOF' and EOF run inside the container ('EOF' in quotes: the variables
# are expanded there, not here).
singularity exec -B "$repo_dir" "$SIF" bash -s <<'EOF'
set -e
if [ ! -d "$PYLIBS/transformers" ]; then
  pip install --quiet --no-deps --target "$PYLIBS" $MISSING
fi
export PYTHONPATH="$PYLIBS"
python - <<'PY'
import pyarrow, transformers
from transformers import AutoTokenizer
print("container pyarrow", pyarrow.__version__, "transformers", transformers.__version__)
tokenizer = AutoTokenizer.from_pretrained("gpt2")
print("gpt2 tokenizer cached, vocabulary", len(tokenizer))
PY
EOF
