"""Convert FineWeb-Edu parquet files into one JSON-lines file for Megatron's tokenizer tool.

Megatron's tools/preprocess_data.py reads only JSON lines: one document per line, like
    {"text": "The water cycle describes ..."}
The corpus comes as parquet (a column-based table format), so this script copies the "text"
column of every input file into such lines. Runs inside the container (it has pyarrow).

    python scripts/parquet_to_jsonl.py OUT.jsonl IN1.parquet [IN2.parquet ...]
"""
import json
import sys

import pyarrow.parquet as pq

out_path = sys.argv[1]
in_paths = sys.argv[2:]

documents = 0
with open(out_path, "w", encoding="utf-8") as out:
    for path in in_paths:
        parquet_file = pq.ParquetFile(path)
        # Read one "row group" (a block of rows, ~100k documents) at a time, so memory use stays
        # small, and only the "text" column (the files also hold URLs, scores, dates, ...).
        for group in range(parquet_file.num_row_groups):
            texts = parquet_file.read_row_group(group, columns=["text"]).column("text").to_pylist()
            for text in texts:
                # ensure_ascii=False keeps non-English characters as they are (smaller file).
                out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            documents += len(texts)
        print(f"{path}: {documents} documents so far", flush=True)

print(f"wrote {documents} documents to {out_path}")
