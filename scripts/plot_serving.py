"""Days 13-14: serving curves against the number of concurrent users, from results/<name>.csv.

Make the CSV first with scripts/parse_vllm_bench.py. Three panels, all against the number of
concurrent users C (log scale: 1, 2, 4, ... 256):
    left    output tokens/s per GPU    what one GPU is worth at that load (TP4 = server total / 4)
    middle  time to first token, p50   how long a user waits before the answer starts
    right   time per output token, p50 how fast the answer then streams

Two plots (see PLOTS below):
    day13_serving   one node: TP4 vs TP1. The right panel also shows the hand estimate of the fastest
                    possible decode at C = 1 (notes.md, Day 13): each step must read the active weights
                    (3.3B parameters x 2 bytes = 6.6 GB) from GPU memory at ~2 TB/s, so 3.2 ms per token
                    on one GPU and 0.8 ms with the weights split over 4 GPUs.
    day14_serving   Plot 4, one node vs two: TP4 (1 node) vs TP4+PP2 and TP8 (2 nodes). The dashed
                    line is the simple alternative: two independent TP4 servers, one per node, each
                    serving half of the users. It needs no new measurement: at C users each server
                    sees C/2, so its numbers are the 1-node TP4 numbers at C/2.

Run with the module's python (it has pandas + matplotlib):
    module load pytorch/2.5.1
    python scripts/plot_serving.py day13_serving
    python scripts/plot_serving.py day14_serving
"""
import sys

import matplotlib
matplotlib.use("Agg")            # draw to a file, no screen needed (we are on a cluster)
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

name = sys.argv[1] if len(sys.argv) > 1 else "day13_serving"
CSV = "results/%s.csv" % name
OUT = "plots/%s.png" % name

# What each plot shows: which runs, whether to draw the bandwidth floors (Day 13) and the
# "2 x TP4, one server per node" line (Day 14), and its title.
PLOTS = {
    "day13_serving": dict(runs=["tp4", "tp1"], floors=True, replicas=False,
                          title="Qwen3-30B-A3B on one Levante node (4 x A100 80GB), vLLM, "
                                "1024 tokens in / 256 out"),
    "day14_serving": dict(runs=["tp4", "tp4pp2", "tp8"], floors=False, replicas=True,
                          title="Qwen3-30B-A3B on 1 vs 2 Levante nodes, vLLM, 1024 tokens in / 256 out"),
}
plot = PLOTS[name]

# One fixed color and marker per server layout, the same in every plot (so a layout keeps its
# color from Day 13 to Day 14), and a different marker shape so lines differ without color too.
STYLE = {"tp4":    dict(color="#257de0", marker="o", label="TP4, 1 node (4 GPUs)"),
         "tp1":    dict(color="#f47230", marker="s", label="TP1, 1 GPU"),
         "tp4pp2": dict(color="#00b894", marker="^", label="TP4 + PP2, 2 nodes (8 GPUs)"),
         "tp8":    dict(color="#f2a600", marker="D", label="TP8, 2 nodes (8 GPUs)")}
# Bandwidth floor of decode at C = 1 (see the docstring): milliseconds per token.
FLOOR_MS = {"tp4": 0.8, "tp1": 3.2}

df = pd.read_csv(CSV)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
panels = [("out_tok_s_gpu", "output tokens/s per GPU", False),
          ("ttft_p50", "time to first token, p50 (ms)", True),
          ("tpot_p50", "time per output token, p50 (ms)", True)]

for ax, (column, title, log_y) in zip(axes, panels):
    for run in plot["runs"]:
        part = df[df.run == run].sort_values("concurrency")
        if part.empty:
            continue
        ax.plot(part.concurrency, part[column], linewidth=2, markersize=6, **STYLE[run])
        if plot["floors"] and column == "tpot_p50" and run in FLOOR_MS:
            # The estimate as a short dashed line at C = 1-2, in the same color.
            ax.plot([1, 2], [FLOOR_MS[run]] * 2, linestyle="--", color=STYLE[run]["color"], linewidth=1.5)
            ax.annotate("bandwidth floor %.1f ms" % FLOOR_MS[run], (2, FLOOR_MS[run]),
                        textcoords="offset points", xytext=(4, -3), fontsize=8, color="#555555")
    if plot["replicas"]:
        # Two TP4 servers, one per node: at C users each serves C/2, so take TP4 at C/2 and draw
        # it at C (per GPU and per user the numbers are the same as for one server at C/2).
        tp4 = df[df.run == "tp4"].sort_values("concurrency")
        ax.plot(tp4.concurrency * 2, tp4[column], linestyle="--", color="#257de0", linewidth=1.5,
                label="2 x TP4, one server per node (from 1-node TP4 at C/2)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256"])
    ax.set_xlim(0.8, 300)
    if log_y:
        ax.set_yscale("log")
        # A few round numbers as ticks (1, 2, 5, 10, ...), written plainly instead of
        # matplotlib's "10^1", and no labels on the minor ticks (they overlap).
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, position: "%g" % value))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    else:
        ax.set_ylim(bottom=0)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("concurrent users C")
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

# One legend for all panels, in a row under the plots, so it never covers a curve.
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
fig.suptitle(plot["title"], fontsize=12)
fig.tight_layout(rect=(0, 0.07, 1, 1))     # leave the bottom 7% of the figure for the legend
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
