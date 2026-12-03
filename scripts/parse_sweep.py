"""Day 6: turn the logs of a parallelism sweep into one table.

A sweep job (RUNS=sweep in scripts/megatron_train.sbatch) writes one log per parallel layout:
    results/raw/megatron/<jobid>/sweep_tp<T>_pp<P>_mbs<M>_<recompute>.log
This script reads each log and writes
    results/day6_sweep.csv   one row per layout
and prints the same as a Markdown table for notes.md.

Plain Python 3.6 (no extra packages), so it runs with the login node's python3:
    python3 scripts/parse_sweep.py <jobid>
"""
import csv
import glob
import os
import re
import sys

job = sys.argv[1]
LOG_DIR = "results/raw/megatron/" + job
CSV = "results/day6_sweep.csv"
WARMUP_STEPS = 20        # leave the first steps out of the averages (start-up, first kernels)
A100_PEAK_TFLOPS = 312   # bf16 Tensor Core peak of one A100; MFU = achieved / peak

# Megatron prints all its settings at start-up, one per line, e.g.
#   tensor_model_parallel_size ...................... 2
SETTING = re.compile(r"^\s+(\w+) \.+ (\S+)\s*$")
# One progress line every 10 steps, e.g.
#   [..] iteration   30/   60 | ... | elapsed time per iteration (ms): 3512.4 |
#        throughput per GPU (TFLOP/s/GPU): 171.2 | ...
PROGRESS = re.compile(r" iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([\d.]+)"
                      r".*?throughput per GPU \(TFLOP/s/GPU\): ([\d.]+)")
# Memory reports, one per rank that prints them, e.g.
#   [Rank 0] (after 10 iterations) memory (MB) | allocated: ... | max allocated: 15213.62 | ...
MEMORY = re.compile(r"max allocated: ([\d.]+)")


def read_sweep_log(path):
    """Return one table row (dict) for one sweep log."""
    settings, steps, peak_mib = {}, [], 0.0
    failed_reason = ""
    for line in open(path, errors="replace"):
        match = SETTING.match(line)
        if match:
            settings[match.group(1)] = match.group(2)
        match = PROGRESS.search(line)
        if match:
            steps.append((int(match.group(1)), float(match.group(2)), float(match.group(3))))
        match = MEMORY.search(line)
        if match:
            # Several ranks report (one per pipeline stage / TP rank): the largest is what had
            # to fit into one GPU's 80 GB.
            peak_mib = max(peak_mib, float(match.group(1)))
        if "OutOfMemoryError" in line or "CUDA out of memory" in line:
            failed_reason = "out of memory"

    # The layout is also in the file name (e.g. sweep_tp2_pp1_mbs4_none.log): use it when a run
    # failed before Megatron printed its settings.
    name = os.path.basename(path)[len("sweep_"):-len(".log")]       # e.g. tp2_pp1_mbs4_none
    tp_name, pp_name, mbs_name, recompute_name = re.match(r"tp(\d+)_pp(\d+)_mbs(\d+)_(\w+)",
                                                          name).groups()
    tp = int(settings.get("tensor_model_parallel_size", tp_name))
    pp = int(settings.get("pipeline_model_parallel_size", pp_name))
    world = int(settings.get("world_size", 0))
    row = {"layout": name, "tp": tp, "pp": pp, "dp": world // (tp * pp) if world else "",
           "mbs": settings.get("micro_batch_size", mbs_name),
           "recompute": recompute_name,                # "none" or "full", as given in CONFIGS
           "gpus": world or ""}

    steady = [s for s in steps if s[0] > WARMUP_STEPS]
    if not steady:
        row["status"] = failed_reason or "no steps logged"
        return row
    step_s = sum(s[1] for s in steady) / len(steady) / 1000
    tflops = sum(s[2] for s in steady) / len(steady)
    tokens_per_step = int(settings["global_batch_size"]) * int(settings["seq_length"])
    row.update({
        "status": "ok",
        "step_s": round(step_s, 3),
        "tokens_per_s_per_gpu": round(tokens_per_step / step_s / world),
        "tflops_per_gpu": round(tflops, 1),
        "mfu": round(tflops / A100_PEAK_TFLOPS, 3),
        # Megatron's "MB" are MiB (2^20 bytes); 1 GiB = 1024 MiB.
        "peak_memory_gib": round(peak_mib / 1024, 1),
        "steps_averaged": len(steady),
    })
    return row


rows = [read_sweep_log(path) for path in sorted(glob.glob(LOG_DIR + "/sweep_*.log"))]
if not rows:
    sys.exit("no sweep logs in " + LOG_DIR)
# Fastest first; failed layouts at the end.
rows.sort(key=lambda r: -r.get("tokens_per_s_per_gpu", -1))

columns = ["layout", "tp", "pp", "dp", "mbs", "recompute", "gpus", "status", "step_s",
           "tokens_per_s_per_gpu", "tflops_per_gpu", "mfu", "peak_memory_gib", "steps_averaged"]
with open(CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns, restval="")
    writer.writeheader()
    writer.writerows(rows)
print("wrote", CSV, "\n")

print("| TP | PP | DP | MBS | recompute | step s | tokens/s/GPU | TFLOP/s/GPU | MFU | peak memory GiB |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["status"] != "ok":
        print("| %s | %s | %s | %s | %s | %s | | | | |" % (r["tp"], r["pp"], r["dp"], r["mbs"],
                                                         r["recompute"], r["status"]))
        continue
    print("| %d | %d | %d | %s | %s | %.2f | %d | %.0f | %.0f%% | %.1f |" % (
        r["tp"], r["pp"], r["dp"], r["mbs"], r["recompute"], r["step_s"],
        r["tokens_per_s_per_gpu"], r["tflops_per_gpu"], 100 * r["mfu"], r["peak_memory_gib"]))
