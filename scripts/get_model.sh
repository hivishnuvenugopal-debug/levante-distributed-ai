#!/bin/bash
# Download the model served on Day 13. Run once on a login node (compute nodes have no internet):
#
#   scripts/get_model.sh
#
# What and why:
# - Model: Qwen3-30B-A3B (HuggingFace, public, Apache 2.0, no login needed). A Mixture-of-Experts
#   model: 30.5B parameters in total, 3.3B used per token (128 experts per layer, each token goes
#   to 8 of them), 48 layers, grouped-query attention with only 4 key/value heads.
#   In bf16 it is ~61 GB: it fits on one A100 80GB (so TP1 and TP4 can be compared on one node).
# - The files go to /scratch (/work is ~99% full). vLLM is given this folder as --model, so no
#   HuggingFace cache layout is needed.
# - REVISION pins the exact commit of the model repository: a later upload cannot change what we
#   measure. The file list comes from HuggingFace's API (a JSON answer, read with python3's json
#   module; the login node's python3 is 3.6, so nothing newer is used).
set -eo pipefail

REPO="Qwen/Qwen3-30B-A3B"
REVISION="ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"    # main on 2026-12-07
MODEL_DIR="/scratch/${USER:0:1}/$USER/models/Qwen3-30B-A3B"
HF=https://huggingface.co
mkdir -p "$MODEL_DIR"

# download <url> <file>: fetch a file unless it is already there (same as scripts/get_data.sh).
#   curl -L follows HuggingFace's redirect to its download server; --fail stops on HTTP errors
#   instead of saving an error page; the .part name means a broken download is never mistaken
#   for a finished one on the next run.
download() {
  if [ -s "$2" ]; then
    echo "have  $(basename "$2")"
  else
    echo "get   $(basename "$2")"
    curl -L --fail --silent --show-error -o "$2.part" "$1"
    mv "$2.part" "$2"
  fi
}

# 1. Ask HuggingFace which files this revision has (16 weight files of ~4 GB, the tokenizer,
#    the config and a few small text files).
FILES=$(curl -L --fail --silent --show-error "$HF/api/models/$REPO/revision/$REVISION" |
        python3 -c 'import sys, json
for f in json.load(sys.stdin)["siblings"]:
    print(f["rfilename"])')

# 2. Download them one by one (~61 GB; roughly 10-20 min from a login node).
for f in $FILES; do
  download "$HF/$REPO/resolve/$REVISION/$f" "$MODEL_DIR/$f"
done

# 3. Report the total size and the config values the Day 13 estimates use (notes.md):
#    KV cache per token = 2 (K and V) x layers x KV heads x head dim x 2 bytes (bf16).
du -sh "$MODEL_DIR"
python3 - "$MODEL_DIR/config.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
kv = 2 * c["num_hidden_layers"] * c["num_key_value_heads"] * c["head_dim"] * 2
print("layers %d, hidden %d, heads %d, KV heads %d, head dim %d, experts %d, top-k %d"
      % (c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"],
         c["head_dim"], c["num_experts"], c["num_experts_per_tok"]))
print("KV cache per token: %d bytes (%.0f KB)" % (kv, kv / 1000.0))
EOF
echo "MODEL_DIR=$MODEL_DIR"
