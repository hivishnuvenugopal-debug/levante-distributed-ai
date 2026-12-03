"""Check a Megatron indexed dataset: count documents and tokens, and decode the start of the
first document. The text must read as normal English; if it is garbage, the tokenizer used for
reading does not match the one used for writing. Runs inside the container:

    python scripts/check_dataset.py data/fineweb_edu_gpt2_text_document

Needs PYTHONPATH=deps/Megatron-LM, and HF_HOME pointing at the cached "gpt2" tokenizer
(see scripts/get_data.sh).
"""
import sys

from megatron.core.datasets.indexed_dataset import IndexedDataset
from transformers import AutoTokenizer

prefix = sys.argv[1]
data = IndexedDataset(prefix)                  # reads <prefix>.idx and maps <prefix>.bin
lengths = data.index.sequence_lengths          # number of tokens in each document
print(f"documents: {len(data):,}")
print(f"tokens:    {int(lengths.sum()):,}  (mean {lengths.mean():.0f} per document)")

tokenizer = AutoTokenizer.from_pretrained("gpt2")
first_tokens = data[0][:50].tolist()           # token ids of the start of document 0
print("document 0 starts:", repr(tokenizer.decode(first_tokens)))
