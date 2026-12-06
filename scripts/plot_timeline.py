"""Day 11: before/after picture of one training step on one GPU (the "Nsight screenshot").

There is no Nsight Systems GUI on the cluster, so this script draws the part of the timeline that
matters from the SQLite export of a recording (scripts/export_sqlite.sh): one full training step of
one rank, as two lanes:
    compute   every non-NCCL kernel and memory copy (blue)
    NCCL      every NCCL kernel, coloured by what it does (same rules as scripts/time_breakdown.py):
              data-parallel gradient sync, MoE token exchange, small reductions
One panel per run (e.g. before = "base", after = "overlap"), on the same time scale, so the panels
show directly whether communication runs while compute runs (overlap) or after it (waiting).

Which step: the optimizer update runs as a burst of `multi_tensor_apply_kernel` kernels at the end
of every step (seen in the Day 9/10 traces). The picture shows the third recorded step: from the end
of the second burst to the end of the third (with overlap, the next step's weight all-gather sits at
the start of this window).

Run with the module's python (needs matplotlib):
    module load pytorch/2.5.1
    python scripts/plot_timeline.py <name> <label>=<jobid>:<run> [<label>=<jobid>:<run> ...] [--rank R]
    e.g. python scripts/plot_timeline.py day11_timeline_dense \\
             "before (no overlap)=<jobid>:var_base_gbs256" "after (overlap)=<jobid>:var_overlap_gbs256"
Writes plots/<name>.png.
"""
import os
import sqlite3
import sys

import matplotlib
matplotlib.use("Agg")            # draw to a file, no screen needed (we are on a cluster)
import matplotlib.pyplot as plt

# The functions that read a recording and sort NCCL kernels live in time_breakdown.py.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time_breakdown as tb      # noqa: E402  (needs the path line above)

STEP_SHOWN = 3                   # which recorded step to draw (1-5)
BURST_GAP_NS = 200e6             # optimizer kernels closer than 0.2 s belong to the same burst

# Colours: compute = slot 1 of our palette (as in Plot 3); NCCL roles = the next slots in order.
COLORS = {"compute": "#257de0", "DP gradient sync": "#00b894", "EP token exchange": "#f47230",
          "small reductions": "#f2a600"}
TEXT, TEXT_2ND, GRID = "#191919", "#666666", "#e6e6e6"


def step_window(path):
    """(start ns, end ns) of the STEP_SHOWN-th recorded step: between two optimizer bursts."""
    db = sqlite3.connect(path)
    ends = [row[0] for row in db.execute(
        "select k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName "
        "where s.value = 'multi_tensor_apply_kernel' order by k.end")]
    db.close()
    # Group the optimizer kernels into bursts (one per step); keep each burst's last end time.
    burst_ends = []
    for end in ends:
        if burst_ends and end - burst_ends[-1] < BURST_GAP_NS:
            burst_ends[-1] = end
        else:
            burst_ends.append(end)
    if len(burst_ends) < STEP_SHOWN:
        sys.exit("%s: only %d optimizer bursts found" % (path, len(burst_ends)))
    return burst_ends[STEP_SHOWN - 2], burst_ends[STEP_SHOWN - 1]


def read_run(job, run, rank):
    """Compute and NCCL intervals of one rank, in seconds from the start of the shown step."""
    layout = tb.layout_from_log("results/raw/megatron/%s/%s.log" % (job, run))
    path = os.path.join(tb.SCRATCH, "nsys", job, "%s_rank%d.sqlite" % (run, rank))
    if not os.path.exists(path):
        sys.exit("missing %s (run scripts/export_sqlite.sh %s)" % (path, job))
    start, end = step_window(path)
    intervals, _, nccl_kernels = tb.read_intervals(path, layout)

    def inside(a, b):
        return b > start and a < end

    compute = [((a - start) / 1e9, (b - a) / 1e9) for a, b, kind in intervals
               if kind == "compute" and inside(a, b)]
    nccl = {}
    for a, b, role in nccl_kernels:
        if inside(a, b):
            nccl.setdefault(role, []).append(((a - start) / 1e9, (b - a) / 1e9))
    return compute, nccl, (end - start) / 1e9


# ----- Arguments -----
args = sys.argv[1:]
rank = 0
if "--rank" in args:
    i = args.index("--rank")
    rank = int(args[i + 1])
    del args[i:i + 2]
name, runs = args[0], args[1:]

# ----- One panel per run, same time axis -----
data = []
for item in runs:
    label, job_run = item.split("=")
    job, run = job_run.split(":")
    data.append((label,) + read_run(job, run, rank))
longest = max(d[3] for d in data)

fig, axes = plt.subplots(len(data), 1, figsize=(11, 1.0 + 1.5 * len(data)), sharex=True)
if len(data) == 1:
    axes = [axes]
roles_seen = []
for ax, (label, compute, nccl, length) in zip(axes, data):
    # Lane y = 1: compute; lane y = 0: NCCL. broken_barh draws many thin bars at once.
    ax.broken_barh(compute, (0.6, 0.8), facecolors=COLORS["compute"])
    for role, bars in sorted(nccl.items()):
        ax.broken_barh(bars, (-0.4, 0.8), facecolors=COLORS[role])
        if role not in roles_seen:
            roles_seen.append(role)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["NCCL", "compute"], color=TEXT)
    ax.set_ylim(-0.7, 1.7)
    ax.set_title("%s: step %.2f s (rank %d)" % (label, length, rank), color=TEXT, loc="left", fontsize=10)
    ax.axvline(length, color=TEXT_2ND, linewidth=1, linestyle="--")   # end of this step
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_2ND)

axes[-1].set_xlim(0, longest * 1.02)
axes[-1].set_xlabel("seconds from the end of the previous optimizer step (dashed line: end of this step)",
                    color=TEXT)
handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS["compute"])] + \
          [plt.Rectangle((0, 0), 1, 1, color=COLORS[r]) for r in roles_seen]
fig.legend(handles, ["compute"] + ["NCCL: " + r for r in roles_seen], loc="lower center",
           ncol=4, frameon=False, fontsize=8, labelcolor=TEXT)
fig.tight_layout(rect=(0, 0.06, 1, 1))
out = "plots/%s.png" % name
fig.savefig(out, dpi=150)
print("wrote", out)
