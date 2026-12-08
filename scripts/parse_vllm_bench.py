"""Days 13-14: collect the load tests of one or more serving jobs into one table.

scripts/vllm_serve.sbatch runs one load test per server layout (tp4, tp1, tp4pp2, tp8, sglang_tp4)
and concurrency C, and
vLLM's load generator (`vllm bench serve --save-result`) writes one JSON file for each:
    results/raw/vllm/<jobid>/<run>_c<C>.json
This script reads them and writes
    results/<name>.csv   one row per run and concurrency (name: day13_serving, day14_serving)
and prints a Markdown table for notes.md.

What the columns mean (all latencies in milliseconds):
    req_s            completed requests per second, whole server
    out_tok_s        generated tokens per second, whole server
    out_tok_s_gpu    the same per GPU (TP4 uses 4 GPUs, TP1 one): what each GPU is worth
    ttft_*           time to first token: waiting in the queue + prefill of the whole prompt
    tpot_*           time per output token of one request, after its first token (its decode speed)
    itl_*            inter-token latency: the time between two tokens of one request
    p50 = median, p99 = 99 of 100 requests were faster (the "tail" a user notices)

Plain Python 3.6 (no extra packages), so it runs with the login node's python3:
    python3 scripts/parse_vllm_bench.py <name> <jobid> [<jobid> ...]
    python3 scripts/parse_vllm_bench.py day13_serving 29559165                    # Day 13
    python3 scripts/parse_vllm_bench.py day14_serving 29559165 <2-node job> <sglang job>   # Day 14
"""
import csv
import glob
import json
import os
import re
import sys

# Nodes and GPUs used by each run of scripts/vllm_serve.sbatch.
NODES = {"tp4": 1, "tp1": 1, "tp4pp2": 2, "tp8": 2, "sglang_tp4": 1}
GPUS = {"tp4": 4, "tp1": 1, "tp4pp2": 8, "tp8": 8, "sglang_tp4": 4}

# The file name gives the run and the concurrency, e.g. "tp4_c64.json" -> ("tp4", 64).
NAME = re.compile(r"^(\w+?)_c(\d+)\.json$")

# Columns of the CSV and, for each, the key in vLLM's result JSON it comes from.
# (--metric-percentiles 50,99 in the job gives the p50_* and p99_* keys.)
FIELDS = [
    ("completed", "completed"),
    ("duration_s", "duration"),
    ("req_s", "request_throughput"),
    ("out_tok_s", "output_throughput"),
    ("ttft_mean", "mean_ttft_ms"), ("ttft_p50", "p50_ttft_ms"), ("ttft_p99", "p99_ttft_ms"),
    ("tpot_mean", "mean_tpot_ms"), ("tpot_p50", "p50_tpot_ms"), ("tpot_p99", "p99_tpot_ms"),
    ("itl_mean", "mean_itl_ms"), ("itl_p50", "p50_itl_ms"), ("itl_p99", "p99_itl_ms"),
]


def read_job(job):
    """One row per result file of this job, sorted by run and concurrency."""
    rows = []
    for path in glob.glob("results/raw/vllm/%s/*.json" % job):
        m = NAME.match(os.path.basename(path))
        if not m:
            continue
        run, conc = m.group(1), int(m.group(2))
        with open(path) as f:
            result = json.load(f)
        row = {"job": job, "run": run, "nodes": NODES.get(run, ""), "gpus": GPUS.get(run, ""),
               "concurrency": conc}
        for column, key in FIELDS:
            row[column] = result.get(key, "")       # empty if this vLLM version lacks the key
        # Failed requests do not count in the throughput: report them so they are not missed.
        row["failed"] = result.get("num_prompts", row["completed"]) - row["completed"]
        if row["gpus"] and row["out_tok_s"] != "":
            row["out_tok_s_gpu"] = row["out_tok_s"] / row["gpus"]
        rows.append(row)
    rows.sort(key=lambda r: (r["run"], r["concurrency"]))
    return rows


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    csv_path = "results/%s.csv" % sys.argv[1]
    rows = []
    for job in sys.argv[2:]:
        found = read_job(job)
        if not found:
            print("no result files in results/raw/vllm/%s/" % job)
        rows += found
    if not rows:
        sys.exit(1)

    columns = ["job", "run", "nodes", "gpus", "concurrency", "failed", "out_tok_s_gpu"] + [c for c, _ in FIELDS]
    with open(csv_path, "w") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(dict((k, round(v, 2) if isinstance(v, float) else v) for k, v in r.items()))
    print("wrote %s (%d rows)\n" % (csv_path, len(rows)))

    # Markdown table for notes.md: the numbers a reader compares.
    print("| run | C | req/s | out tok/s | per GPU | TTFT p50 | TTFT p99 | TPOT p50 | ITL p99 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| %s | %d | %.2f | %.0f | %.0f | %.0f | %.0f | %.1f | %.1f |" % (
            r["run"], r["concurrency"], r["req_s"], r["out_tok_s"], r.get("out_tok_s_gpu", 0),
            r["ttft_p50"], r["ttft_p99"], r["tpot_p50"], r["itl_p99"]))


main()
