"""Day 13: serving curves of one node, TP4 vs TP1, from results/day13_serving.csv.

Make the CSV first with scripts/parse_vllm_bench.py. Three panels, all against the number of
concurrent users C (log scale: 1, 2, 4, ... 256):
    left    output tokens/s per GPU    what one GPU is worth at that load (TP4 = node total / 4)
    middle  time to first token, p50   how long a user waits before the answer starts
    right   time per output token, p50 how fast the answer then streams
The right panel also shows the hand estimate of the fastest possible decode at C = 1 (notes.md, Day 13):
each step must read the active weights (3.3B parameters x 2 bytes = 6.6 GB) from GPU memory at
~2 TB/s, so 3.2 ms per token on one GPU and 0.8 ms with the weights split over 4 GPUs.

Run with the module's python (it has pandas + matplotlib):
    module load pytorch/2.5.1
    python scripts/plot_serving.py
"""
import matplotlib
matplotlib.use("Agg")            # draw to a file, no screen needed (we are on a cluster)
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

CSV = "results/day13_serving.csv"
OUT = "plots/day13_serving.png"

# One fixed color per server layout (the same in every panel), and a different marker shape,
# so the two lines can be told apart without color too.
STYLE = {"tp4": dict(color="#257de0", marker="o", label="TP4 (4 GPUs, one server)"),
         "tp1": dict(color="#f47230", marker="s", label="TP1 (1 GPU)")}
# Bandwidth floor of decode at C = 1 (see the docstring): milliseconds per token.
FLOOR_MS = {"tp4": 0.8, "tp1": 3.2}

df = pd.read_csv(CSV)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
panels = [("out_tok_s_gpu", "output tokens/s per GPU", False),
          ("ttft_p50", "time to first token, p50 (ms)", True),
          ("tpot_p50", "time per output token, p50 (ms)", True)]

for ax, (column, title, log_y) in zip(axes, panels):
    for run, style in STYLE.items():
        part = df[df.run == run].sort_values("concurrency")
        if part.empty:
            continue
        ax.plot(part.concurrency, part[column], linewidth=2, markersize=6, **style)
        if column == "tpot_p50":
            # The estimate as a short dashed line at C = 1-2, in the same color.
            ax.plot([1, 2], [FLOOR_MS[run]] * 2, linestyle="--", color=style["color"], linewidth=1.5)
            ax.annotate("bandwidth floor %.1f ms" % FLOOR_MS[run], (2, FLOOR_MS[run]),
                        textcoords="offset points", xytext=(4, -3), fontsize=8, color="#555555")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256"])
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

axes[0].legend(frameon=False, fontsize=9)
fig.suptitle("Qwen3-30B-A3B on one Levante node (4 x A100 80GB), vLLM, 1024 tokens in / 256 out",
             fontsize=12)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
