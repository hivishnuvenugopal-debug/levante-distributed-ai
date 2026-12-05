"""Day 8: turn the logs of a Mixture-of-Experts sweep into one table.

A MoE sweep job (RUNS=moe_sweep MODEL=moe8x1.3b PROFILE=1 in scripts/megatron_train.sbatch) writes
per layout
    results/raw/megatron/<jobid>/moe_tp<T>_ep<E>_<dispatcher>_mbs<M>_<capacity>.log
    results/raw/megatron/<jobid>/moe_..._kernels.csv   GPU time per kernel name, rank 0, steps 40-45
This script reads them and writes
    results/day8_moe_sweep.csv   one row per layout
and prints the same as a Markdown table for notes.md.

Token-exchange ("all-to-all") share of the step, from the kernel table:
  - alltoall dispatcher: PyTorch's all_to_all runs in NCCL as send/receive kernels
    (ncclDevKernel_SendRecv). Only expert parallelism uses them here (no pipeline), so their
    total time is the token-exchange time.
  - allgather dispatcher: tokens travel with AllGather and come back with ReduceScatter, the same
    kernels the data-parallel gradient sync uses. Token time = all AllGather + ReduceScatter kernel
    time minus the data-parallel sync time from Megatron's timers (all-grads-sync +
    params-all-gather, for the 5 recorded steps).
  share = token-exchange time / (5 steps x step time). NCCL kernels also count the time they wait
  for the slowest GPU (e.g. one with more tokens), so this is "time spent in token exchange".

Plain Python 3.6 (no extra packages), so it runs with the login node's python3:
    python3 scripts/parse_moe_sweep.py <jobid> [<jobid> ...]
Several jobs can be given (e.g. a rerun of the layouts that failed): for a layout found in more
than one job, the one that ran ("ok") wins, else the later job.
"""
import csv
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimate                  # noqa: E402  (scripts/estimate.py, for the expected step time)

jobs = sys.argv[1:]
CSV = "results/day8_moe_sweep.csv"
WARMUP_STEPS = 20        # leave the first steps out of the averages (start-up, first kernels)
PROFILED_STEPS = 5       # Megatron records steps 40-45 (PROFILE_ARGS in the job script)
A100_PEAK_TFLOPS = 312   # bf16 Tensor Core peak of one A100; MFU = achieved / peak
GPUS_PER_NODE = 4

# Log patterns, as in scripts/parse_sweep.py (Megatron core_v0.20.1).
SETTING = re.compile(r"^\s+(\w+) \.+ (\S+)\s*$")
PROGRESS = re.compile(r" iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([\d.]+)"
                      r".*?throughput per GPU \(TFLOP/s/GPU\): ([\d.]+)")
LOSS = re.compile(r" iteration\s+(\d+)/.*?lm loss: ([\d.E+-]+)")
MEMORY = re.compile(r"max allocated: ([\d.]+)")
# Timer lines, e.g. "    all-grads-sync ..........: (245.56, 245.97)" = (min, max) over ranks, in ms.
TIMER = re.compile(r"^\s+(all-grads-sync|params-all-gather) \.+: \(([\d.]+), ([\d.]+)\)")

# The model as the estimator knows it (MODEL=moe8x1.3b in the job script).
MODEL = estimate.gpt("MoE 8x (1.3B base), top-2", layers=24, hidden=2048, heads=16, experts=8,
                     topk=2, vocab=estimate.GPT2_VOCAB)


def kernel_times_ms(path):
    """Kernel table (nsys stats cuda_gpu_kern_sum) -> {kernel name: total ms}, or {} if missing."""
    if not os.path.exists(path):
        return {}
    times = {}
    for row in csv.DictReader(open(path)):
        times[row["Name"]] = times.get(row["Name"], 0.0) + float(row["Total Time (ns)"]) / 1e6
    return times


def token_exchange_ms(kernels, dispatcher, dp_sync_ms_per_step):
    """Time in token-exchange kernels during the recorded steps (see the top of this file)."""
    if dispatcher == "alltoall":
        return sum(t for name, t in kernels.items() if "SendRecv" in name)
    collective = sum(t for name, t in kernels.items()
                     if "AllGather" in name or "ReduceScatter" in name)
    return max(collective - PROFILED_STEPS * dp_sync_ms_per_step, 0.0)


def read_moe_log(path):
    """Return one table row (dict) for one MoE sweep log."""
    settings, steps, losses, timers, peak_mib = {}, [], [], {}, 0.0
    failed_reason = ""
    for line in open(path, errors="replace"):
        match = SETTING.match(line)
        if match:
            settings[match.group(1)] = match.group(2)
        match = PROGRESS.search(line)
        if match:
            steps.append((int(match.group(1)), float(match.group(2)), float(match.group(3))))
        match = LOSS.search(line)
        if match:
            losses.append(float(match.group(2)))
        match = TIMER.match(line)
        if match:
            timers[match.group(1)] = float(match.group(3))     # the last report wins
        match = MEMORY.search(line)
        if match:
            peak_mib = max(peak_mib, float(match.group(1)))
        if "OutOfMemoryError" in line or "CUDA out of memory" in line:
            failed_reason = "out of memory"

    # The layout is in the file name, e.g. moe_tp1_ep4_alltoall_mbs4_dropless.log
    name = os.path.basename(path)[len("moe_"):-len(".log")]
    tp, ep, dispatcher, mbs, capacity = re.match(r"tp(\d+)_ep(\d+)_(\w+?)_mbs(\d+)_(.+)", name).groups()
    tp, ep, mbs = int(tp), int(ep), int(mbs)
    row = {"layout": name, "tp": tp, "ep": ep, "dispatcher": dispatcher, "mbs": mbs,
           "capacity": capacity}

    steady = [s for s in steps if s[0] > WARMUP_STEPS]
    if not steady:
        row["status"] = failed_reason or "no steps logged"
        return row
    gpus = int(settings["world_size"])
    gbs = int(settings["global_batch_size"])
    step_s = sum(s[1] for s in steady) / len(steady) / 1000
    tflops = sum(s[2] for s in steady) / len(steady)
    tokens_per_step = gbs * int(settings["seq_length"])

    kernels = kernel_times_ms(path[:-len(".log")] + "_kernels.csv")
    dp_sync_ms = timers.get("all-grads-sync", 0.0) + timers.get("params-all-gather", 0.0)
    exchange_ms = token_exchange_ms(kernels, dispatcher, dp_sync_ms) if kernels else None

    # The estimator models the alltoall dispatcher with dropless routing.
    est = estimate.estimate(MODEL, gpus // GPUS_PER_NODE, tp, 1, ep, mbs, "none", gbs)
    row.update({
        "status": "ok", "dp": gpus // tp, "gpus": gpus,
        "step_s": round(step_s, 3),
        "tokens_per_s_per_gpu": round(tokens_per_step / step_s / gpus),
        # Megatron counts the FLOPs of the top-2 experts each token uses (active parameters).
        "tflops_per_gpu": round(tflops, 1), "mfu": round(tflops / A100_PEAK_TFLOPS, 3),
        "peak_memory_gib": round(peak_mib / 1024, 1),
        "dp_sync_ms": round(dp_sync_ms),
        "token_exchange_share": (round(exchange_ms / (PROFILED_STEPS * step_s * 1000), 3)
                                 if exchange_ms is not None else ""),
        "loss_last": losses[-1] if losses else "",
        "est_step_s": round(est["step_s"], 2) if est else "",
        "est_ep_comm_s": round(est["comm"]["EP"][2], 2) if est and "EP" in est["comm"] else "",
        "est_memory_gb": round(est["mem_gb"]) if est else "",
    })
    return row


by_layout = {}
for job in jobs:
    for path in sorted(glob.glob("results/raw/megatron/%s/moe_*.log" % job)):
        row = read_moe_log(path)
        row["job"] = job
        earlier = by_layout.get(row["layout"])
        if earlier is None or row["status"] == "ok" or earlier["status"] != "ok":
            by_layout[row["layout"]] = row
rows = list(by_layout.values())
if not rows:
    sys.exit("no MoE sweep logs in jobs " + " ".join(jobs))
rows.sort(key=lambda r: -r.get("tokens_per_s_per_gpu", -1))    # fastest first, failed last

columns = ["job", "layout", "tp", "ep", "dp", "dispatcher", "mbs", "capacity", "gpus", "status", "step_s",
           "tokens_per_s_per_gpu", "tflops_per_gpu", "mfu", "peak_memory_gib", "dp_sync_ms",
           "token_exchange_share", "loss_last", "est_step_s", "est_ep_comm_s", "est_memory_gb"]
with open(CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns, restval="")
    writer.writeheader()
    writer.writerows(rows)
print("wrote", CSV, "\n")

print("| TP | EP | DP | dispatcher | MBS | capacity | step s | est. s | tokens/s/GPU | TFLOP/s/GPU | MFU "
      "| token exchange | memory GiB (est. GB) | loss at 60 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if r["status"] != "ok":
        print("| %d | %d | | %s | %d | %s | %s | | | | | | | |" % (
            r["tp"], r["ep"], r["dispatcher"], r["mbs"], r["capacity"], r["status"]))
        continue
    share = "%.0f%%" % (100 * r["token_exchange_share"]) if r["token_exchange_share"] != "" else "-"
    print("| %d | %d | %d | %s | %d | %s | %.2f | %s | %d | %.0f | %.0f%% | %s | %.1f (%s) | %.2f |" % (
        r["tp"], r["ep"], r["dp"], r["dispatcher"], r["mbs"], r["capacity"], r["step_s"], r["est_step_s"],
        r["tokens_per_s_per_gpu"], r["tflops_per_gpu"], 100 * r["mfu"], share,
        r["peak_memory_gib"], r["est_memory_gb"], r["loss_last"]))
