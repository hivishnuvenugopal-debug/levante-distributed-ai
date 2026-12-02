"""Plot 1: NCCL bus bandwidth vs message size, one line per node count, one panel per collective.

Reads results/nccl_tests.csv (made by scripts/parse_nccl_tests.py) and writes
plots/nccl_busbw_vs_size.png.

Run with the module's python (it has pandas + matplotlib):
    module load pytorch/2.5.1
    python scripts/plot_nccl_tests.py
"""
import matplotlib
matplotlib.use("Agg")            # draw to a file, no screen needed (we are on a cluster)
import matplotlib.pyplot as plt
import pandas as pd

CSV = "results/nccl_tests.csv"
OUT = "plots/nccl_busbw_vs_size.png"

# Which run to show for each node count. Chosen by hand, because some runs are not comparable:
#   - job 29443271 (4 nodes) included l50060, the node with a faulty InfiniBand port -> left out
#   - job 29443422 (2 nodes) was the cross-leaf check; it matches 29443213 within 1%
#   - job 29443272 (8 nodes) reached only ~26 GB/s; the rerun 29444639 on other nodes reached
#     ~44 GB/s like every other node count, so the first run had a node/link problem
#     (most likely l50151, the only node of it not in a healthy run; war_stories.md #3)
RUNS = {2: 29443213, 4: 29443421, 8: 29444639, 16: 29443273}

# The 1-node run (job 29443191) uses only NVLink inside one node and reaches ~230 GB/s.
# On the same axis it would squash the multi-node lines into the bottom fifth, so its
# peak values go into the subtitle instead.
ONE_NODE_JOB = 29443191

PANELS = ["all_reduce", "reduce_scatter", "all_gather", "alltoall"]

# One fixed colour per node count (same colour in every panel), from a palette checked
# for colour-blind readers. Text stays dark grey; only the lines carry colour.
COLORS = {2: "#257de0", 4: "#f47230", 8: "#00b894", 16: "#f2a600"}
LABEL_NUDGE = {4: 5, 16: -8}     # vertical shift (points) of the alltoall end labels
TEXT, TEXT_2ND, GRID = "#191919", "#666666", "#e6e6e6"

data = pd.read_csv(CSV)

# Peak (8 GB) busbw of the 1-node run, for the subtitle.
one = data[(data.job == ONE_NODE_JOB) & (data.bytes == data.bytes.max())]
one_node_text = ", ".join(f"{r.collective} {r.busbw_gbs:.0f}" for r in one.itertuples())

fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)

for ax, collective in zip(axes.flat, PANELS):
    for nodes, job in RUNS.items():
        run = data[(data.job == job) & (data.collective == collective)].sort_values("bytes")
        ax.plot(run.bytes, run.busbw_gbs, color=COLORS[nodes], linewidth=2,
                label=f"{nodes} nodes ({nodes * 4} GPUs)")
        # Direct labels only in the alltoall panel: there the lines are well apart.
        # In the other panels the 2- and 4-node lines lie on top of each other.
        if collective == "alltoall":
            # The 8- and 16-node lines end only 0.6 GB/s apart, so their labels are nudged
            # up/down by a few points (LABEL_NUDGE) to keep them from overlapping.
            last = run.iloc[-1]
            ax.annotate(f"{nodes} nodes", (last.bytes, last.busbw_gbs), xytext=(6, LABEL_NUDGE.get(nodes, 0)),
                        textcoords="offset points", va="center", fontsize=9, color=TEXT)

    ax.set_title(collective, loc="left", fontsize=11, color=TEXT)
    ax.set_xscale("log", base=2)
    # Readable size ticks instead of powers of two.
    ticks = [2**10, 2**20, 2**30, 2**33]
    ax.set_xticks(ticks, ["1 KB", "1 MB", "1 GB", "8 GB"])
    ax.set_ylim(0, 50)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_2ND, labelsize=9)

for ax in axes[1]:
    ax.set_xlabel("message size", color=TEXT_2ND)
for ax in axes[:, 0]:
    ax.set_ylabel("bus bandwidth (GB/s)", color=TEXT_2ND)

fig.suptitle("Inter-node bandwidth holds at ~44 GB/s from 2 to 16 nodes; only alltoall drops",
             x=0.06, ha="left", fontsize=13, color=TEXT)
fig.text(0.06, 0.93, f"nccl-tests busbw on Levante A100 nodes. 1 node (NVLink only), 8 GB: {one_node_text} GB/s.",
         fontsize=9.5, color=TEXT_2ND)
handles, labels = axes[0, 0].get_legend_handles_labels()
# Legend on its own row under the subtitle, so it does not cover any text.
fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 0.915), ncol=len(RUNS),
           frameon=False, fontsize=9.5, labelcolor=TEXT)
fig.text(0.06, 0.01, "NCCL 2.26.2, PXN off, both HDR200 ports per node; nodes l50060 (faulty IB port) and l50151 (suspect) not used.\n"
         "Jobs: " + ", ".join(f"{n} nodes {j}" for n, j in RUNS.items()) + ". Data: results/nccl_tests.csv",
         fontsize=8, color=TEXT_2ND)

fig.tight_layout(rect=(0.03, 0.04, 1, 0.88))
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
