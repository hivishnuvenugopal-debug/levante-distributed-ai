"""Day 11: before/after table of an optimization (RUNS=variants in scripts/megatron_train.sbatch).

A variants job runs the same training (same layout, batch and nodes) once per entry of VARIANTS,
with different communication settings, and writes one log per entry:
    results/raw/megatron/<jobid>/var_<variant>_gbs<GBS>.log
This script reads the logs of one or more such jobs and writes
    results/day11_overlap.csv   one row per run
and prints a Markdown table for notes.md. Per run: step time, tokens/s per GPU, MFU, peak memory,
loss at the last step, speed-up against the job's own "base" run (same nodes, so node-to-node
differences do not count), and strong-scaling efficiency against the 1-node run of Day 7 (dense)
or Day 8 (MoE) at the same global batch.

Plain Python 3.6 (no extra packages), so it runs with the login node's python3:
    python3 scripts/parse_variants.py <jobid> [<jobid> ...]
"""
import csv
import glob
import os
import re
import sys

CSV = "results/day11_overlap.csv"
WARMUP_STEPS = 20        # leave the first steps out of the averages (start-up, first kernels)
PROFILED_INTERVAL = 50   # with PROFILE, steps 40-45 are recorded by Nsight Systems and run slower;
                         # Megatron's progress line "iteration 50" averages steps 41-50, so it is
                         # left out in every run (profiled or not), which keeps all runs comparable
A100_PEAK_TFLOPS = 312   # bf16 Tensor Core peak of one A100; MFU = achieved / peak
GPUS_PER_NODE = 4

# Megatron's settings printout, e.g. "  overlap_grad_reduce ........ True"
SETTING = re.compile(r"^\s+(\w+) \.+ (\S+)\s*$")
# One progress line every 10 steps (the same format as in scripts/parse_sweep.py), with the loss:
#   [..] iteration   30/   60 | ... | elapsed time per iteration (ms): 3512.4 |
#        throughput per GPU (TFLOP/s/GPU): 171.2 | ... | lm loss: 7.2353E+00 | ...
PROGRESS = re.compile(r" iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([\d.]+)"
                      r".*?throughput per GPU \(TFLOP/s/GPU\): ([\d.]+)")
LOSS = re.compile(r"lm loss: ([\d.E+-]+)")
MEMORY = re.compile(r"max allocated: ([\d.]+)")


def one_node_tokens_per_gpu():
    """{(model, global batch): tokens/s per GPU on 1 node}: the reference of scaling efficiency.
    From the strong-scaling 1-node runs of Day 7 (dense) and Day 8 (MoE; that run used micro-batch
    2 because 4 did not fit on one node, see notes.md: its efficiency numbers are ~9% too high)."""
    reference = {}
    for path in ("results/day7_scaling.csv", "results/day8_moe_vs_dense.csv"):
        for row in csv.DictReader(open(path)):
            if row["nodes"] == "1" and row["kind"] == "strong":
                model = "MoE" if row["model"].startswith("MoE") else "dense"
                reference[(model, int(row["gbs"]))] = float(row["tokens_per_s_per_gpu"])
    return reference


def read_variant_log(job, path):
    """One table row (dict) for one variants log."""
    settings, steps, losses, peak_mib = {}, [], [], 0.0
    for line in open(path, errors="replace"):
        match = SETTING.match(line)
        if match:
            settings[match.group(1)] = match.group(2)
        match = PROGRESS.search(line)
        if match:
            steps.append((int(match.group(1)), float(match.group(2)), float(match.group(3))))
            loss = LOSS.search(line)
            if loss:
                losses.append(float(loss.group(1)))
        match = MEMORY.search(line)
        if match:
            peak_mib = max(peak_mib, float(match.group(1)))

    variant = re.match(r"var_(\w+?)_gbs\d+\.log$", os.path.basename(path)).group(1)
    world = int(settings.get("world_size", 0))
    model = "MoE" if settings.get("num_experts", "None") != "None" else "dense"
    row = {"job": job, "variant": variant, "model": model, "nodes": world // GPUS_PER_NODE,
           "gbs": int(settings.get("global_batch_size", 0)),
           "overlap_grad_reduce": settings.get("overlap_grad_reduce", ""),
           "overlap_param_gather": settings.get("overlap_param_gather", ""),
           "grad_reduce_in_bf16": settings.get("grad_reduce_in_bf16", "")}
    steady = [s for s in steps if s[0] > WARMUP_STEPS and s[0] != PROFILED_INTERVAL]
    if not steady:
        row["status"] = "failed (no steps logged; see the log)"
        return row
    step_s = sum(s[1] for s in steady) / len(steady) / 1000
    tflops = sum(s[2] for s in steady) / len(steady)
    tokens_per_step = row["gbs"] * int(settings["seq_length"])
    row.update({
        "status": "ok",
        "step_s": round(step_s, 3),
        "tokens_per_s_per_gpu": round(tokens_per_step / step_s / world),
        "tflops_per_gpu": round(tflops, 1),
        "mfu": round(tflops / A100_PEAK_TFLOPS, 3),
        "peak_memory_gib": round(peak_mib / 1024, 1),   # Megatron's "MB" are MiB
        "loss_last": losses[-1] if losses else "",
    })
    return row


reference = one_node_tokens_per_gpu()
rows = []
for job in sys.argv[1:]:
    # Logs in the order the job ran them (oldest file first): base, overlap, overlap_bf16.
    paths = sorted(glob.glob("results/raw/megatron/%s/var_*.log" % job), key=os.path.getmtime)
    job_rows = [read_variant_log(job, path) for path in paths]
    if not job_rows:
        sys.exit("no var_*.log in results/raw/megatron/%s" % job)
    # Speed-up against this job's own base run (same nodes, same batch).
    base = [r for r in job_rows if r["variant"] == "base" and r["status"] == "ok"]
    for r in job_rows:
        if r["status"] != "ok":
            continue
        if base:
            r["speedup_vs_base"] = round(base[0]["step_s"] / r["step_s"], 3)
        one_node = reference.get((r["model"], r["gbs"]))
        if one_node:
            r["efficiency_vs_1_node"] = round(r["tokens_per_s_per_gpu"] / one_node, 3)
    rows += job_rows

columns = ["job", "model", "nodes", "gbs", "variant", "status", "overlap_grad_reduce",
           "overlap_param_gather", "grad_reduce_in_bf16", "step_s", "tokens_per_s_per_gpu",
           "tflops_per_gpu", "mfu", "peak_memory_gib", "loss_last", "speedup_vs_base",
           "efficiency_vs_1_node"]
with open(CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns, restval="")
    writer.writeheader()
    writer.writerows(rows)
print("wrote", CSV, "\n")

print("| Model | Nodes | Variant | step s | tokens/s/GPU | MFU | speed-up | efficiency vs 1 node "
      "| memory GiB | loss at 60 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["status"] != "ok":
        print("| %s | %d | %s | %s | | | | | | |" % (r["model"], r["nodes"], r["variant"], r["status"]))
        continue
    print("| %s | %d | %s | %.2f | %d | %.0f%% | %s | %s | %.1f | %s |" % (
        r["model"], r["nodes"], r["variant"], r["step_s"], r["tokens_per_s_per_gpu"], 100 * r["mfu"],
        "%.2fx" % r["speedup_vs_base"] if "speedup_vs_base" in r else "",
        "%.0f%%" % (100 * r["efficiency_vs_1_node"]) if "efficiency_vs_1_node" in r else "",
        r["peak_memory_gib"], "%.3f" % r["loss_last"] if r["loss_last"] != "" else ""))
