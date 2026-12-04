"""Day 7: scaling of the best Day 6 layout (GPT 2.7B, TP1 PP1, pure data parallelism), 1 to 16 nodes.

One job per node count (RUNS=scale in scripts/megatron_train.sbatch) writes
    results/raw/megatron/<jobid>/scale_gbs<global batch>.log
with two kinds of run:
    strong scaling   global batch 256 on every node count (less work per GPU as nodes are added)
    weak scaling     global batch 64 x nodes (the same work per GPU on every node count)
This script reads the logs of all given jobs and writes
    results/day7_scaling.csv     one row per run, measured and estimated
    plots/day7_scaling.png       Plot 2: scaling efficiency (top) and MFU (bottom) vs nodes
and prints a Markdown table for notes.md.

Run with the module's python (it has pandas + matplotlib):
    module load pytorch/2.5.1
    python scripts/plot_scaling.py <jobid> <jobid> ...
"""
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")            # draw to a file, no screen needed (we are on a cluster)
import matplotlib.pyplot as plt
import pandas as pd

# The estimator (scripts/estimate.py) gives the expected speed of the same runs, to compare with.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimate                  # noqa: E402  (needs the path line above)

jobs = sys.argv[1:]
CSV = "results/day7_scaling.csv"
OUT = "plots/day7_scaling.png"
WARMUP_STEPS = 20                # leave the first steps out of the averages (start-up, first kernels)
A100_PEAK_TFLOPS = 312           # bf16 Tensor Core peak of one A100; MFU = achieved / peak
GPUS_PER_NODE = 4
STRONG_GBS = 256                 # the fixed global batch of strong scaling (Day 6's batch)

# Log patterns, the same as in scripts/parse_sweep.py (Megatron core_v0.20.1):
#   settings at start-up:  "  global_batch_size ............... 256"
#   progress every 10 steps: "... iteration  30/  60 | ... elapsed time per iteration (ms): 3120.4 |
#                             throughput per GPU (TFLOP/s/GPU): 177.0 | ..."
SETTING = re.compile(r"^\s+(\w+) \.+ (\S+)\s*$")
PROGRESS = re.compile(r" iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([\d.]+)"
                      r".*?throughput per GPU \(TFLOP/s/GPU\): ([\d.]+)")
MEMORY = re.compile(r"max allocated: ([\d.]+)")

# The model of the runs, as the estimator knows it (same shape as MODEL=gpt2.7b in the job script).
MODEL = estimate.gpt("GPT 2.7B", layers=32, hidden=2560, heads=32, vocab=estimate.GPT2_VOCAB)


def read_scale_log(job, path):
    """Return one row (dict) for one scale_gbs*.log, or None if the run logged no steady steps."""
    settings, steps, peak_mib = {}, [], 0.0
    for line in open(path, errors="replace"):
        match = SETTING.match(line)
        if match:
            settings[match.group(1)] = match.group(2)
        match = PROGRESS.search(line)
        if match:
            steps.append((int(match.group(1)), float(match.group(2)), float(match.group(3))))
        match = MEMORY.search(line)
        if match:
            peak_mib = max(peak_mib, float(match.group(1)))
    steady = [s for s in steps if s[0] > WARMUP_STEPS]
    if not steady:
        print("no steady steps in", path)
        return None

    gpus = int(settings["world_size"])
    gbs = int(settings["global_batch_size"])
    mbs = int(settings["micro_batch_size"])
    nodes = gpus // GPUS_PER_NODE
    step_s = sum(s[1] for s in steady) / len(steady) / 1000
    tflops = sum(s[2] for s in steady) / len(steady)
    tokens_per_step = gbs * int(settings["seq_length"])

    # What the estimator expects for the same run (TP1 PP1, no recompute).
    est = estimate.estimate(MODEL, nodes, 1, 1, 1, mbs, "none", gbs)
    est_tflops = tokens_per_step * estimate.flops_per_token(MODEL, "none") / gpus / est["step_s"] / 1e12
    return {
        "job": job, "kind": "strong" if gbs == STRONG_GBS else "weak", "nodes": nodes, "gpus": gpus,
        "gbs": gbs, "grad_accumulation": gbs // (mbs * gpus),
        "step_s": round(step_s, 3),
        "tokens_per_s_per_gpu": round(tokens_per_step / step_s / gpus),
        "tflops_per_gpu": round(tflops, 1), "mfu": round(tflops / A100_PEAK_TFLOPS, 3),
        "peak_memory_gib": round(peak_mib / 1024, 1),
        "est_step_s": round(est["step_s"], 3), "est_mfu": round(est_tflops / A100_PEAK_TFLOPS, 3),
        "est_tokens_per_s_per_gpu": round(est["tok_s_gpu"]),
    }


rows = []
for job in jobs:
    for path in sorted(glob.glob("results/raw/megatron/%s/scale_gbs*.log" % job)):
        row = read_scale_log(job, path)
        if row:
            rows.append(row)
data = pd.DataFrame(rows)
if data.empty:
    sys.exit("no scale logs in the given jobs")

# GBS 256 on 4 nodes is both strong (batch 256) and weak (64 x 4): copy that row into the weak series.
four_nodes = data[(data.kind == "strong") & (data.gbs == 64 * data.nodes)].copy()
four_nodes["kind"] = "weak"
data = pd.concat([data, four_nodes]).sort_values(["kind", "nodes"]).reset_index(drop=True)

# Scaling efficiency: tokens/s per GPU on N nodes divided by the same on 1 node, per kind.
# 100% = adding nodes costs nothing per GPU. The estimate gets the same treatment.
for column, base in (("efficiency", "tokens_per_s_per_gpu"),
                     ("est_efficiency", "est_tokens_per_s_per_gpu")):
    one_node = data[data.nodes == 1].set_index("kind")[base]
    data[column] = (data[base] / data.kind.map(one_node)).round(3)

data.to_csv(CSV, index=False)
print("wrote", CSV, "\n")

print("| Kind | Nodes | GBS | Accum. | step s | est. s | tokens/s/GPU | TFLOP/s/GPU | MFU | efficiency | est. efficiency |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in data.itertuples():
    print("| %s | %d | %d | %d | %.2f | %.2f | %d | %.0f | %.0f%% | %.0f%% | %.0f%% |" % (
        r.kind, r.nodes, r.gbs, r.grad_accumulation, r.step_s, r.est_step_s, r.tokens_per_s_per_gpu,
        r.tflops_per_gpu, 100 * r.mfu, 100 * r.efficiency, 100 * r.est_efficiency))

# ----- Plot -----
# Colours from plot_nccl_tests.py / plot_loss.py (checked for colour-blind readers). Measured =
# solid line with markers, estimate = dashed line in the same colour, so colour is not the only cue.
COLORS = {"weak": "#257de0", "strong": "#f47230"}
LABELS = {"weak": "weak scaling (batch 64 x nodes)", "strong": "strong scaling (batch 256)"}
TEXT, TEXT_2ND, GRID = "#191919", "#666666", "#e6e6e6"

fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
for kind in ("weak", "strong"):
    part = data[data.kind == kind]
    for ax, measured, estimated in ((top, "efficiency", "est_efficiency"), (bottom, "mfu", "est_mfu")):
        ax.plot(part.nodes, 100 * part[measured], "o-", color=COLORS[kind], linewidth=2, markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=LABELS[kind])
        ax.plot(part.nodes, 100 * part[estimated], "--", color=COLORS[kind], linewidth=1.5,
                label=LABELS[kind].split(" (")[0] + ", estimate")
        # Direct label at the right end of each measured line (value in text colour).
        last = part.iloc[-1]
        ax.annotate("%s %.0f%%" % (kind, 100 * last[measured]), (last.nodes, 100 * last[measured]),
                    xytext=(8, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)

top.set_ylabel("scaling efficiency (%)\ntokens/s per GPU vs 1 node", color=TEXT)
bottom.set_ylabel("MFU (% of 312 TFLOP/s)", color=TEXT)
bottom.set_xlabel("nodes (4 A100 each)", color=TEXT)
bottom.set_xscale("log", base=2)
bottom.set_xticks([1, 2, 4, 8, 16])
bottom.set_xticklabels(["1", "2", "4", "8", "16"])
bottom.set_xlim(0.8, 24)                       # room for the direct labels on the right
top.legend(frameon=False, labelcolor=TEXT, fontsize=9, loc="lower left")
top.set_title("GPT 2.7B, TP1 PP1 (pure data parallelism), FineWeb-Edu", color=TEXT, loc="left")
for ax in (top, bottom):
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_2ND)

fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("\nwrote", OUT)
