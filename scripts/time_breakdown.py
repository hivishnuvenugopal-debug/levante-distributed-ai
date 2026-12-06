"""Day 10: where does a training step's time go? Compute, communication, idle (Plot 3).

Input: Nsight Systems recordings of 5 training steps (steps 40-45, PROFILE=1 or PROFILE=all in
scripts/megatron_train.sbatch), turned into SQLite with scripts/export_sqlite.sh:
    $SCRATCH/nsys/<jobid>/<run>_rank<R>.sqlite     PROFILE=all, one file per rank (Day 9 on)
    $SCRATCH/nsys/<jobid>/<run>.sqlite             PROFILE=1, rank 0 only (Day 8)
and Megatron's log results/raw/megatron/<jobid>/<run>.log for the layout (TP, PP, EP, nodes).

For every rank, each moment of the 5 steps goes into exactly one of these buckets:
    compute                 some non-NCCL kernel or memory copy runs on the GPU
    exposed intranode comm  only NCCL kernels run, and all of them talk inside the node (NVLink)
    exposed internode comm  only NCCL kernels run, at least one of them talks to other nodes
    idle                    nothing runs on the GPU (CPU too slow to launch, data loading, ...)
These four add up to the recorded time. Separately:
    hidden comm             NCCL kernels that run while compute runs too (overlapped: free)
"Exposed" communication is what a faster network or better overlap could win back.

Caveat: an NCCL kernel starts when this GPU arrives at the collective and ends when the last GPU
of the group has arrived and the data has moved. So exposed communication includes WAITING for
slower ranks. The per-rank numbers show it: the rank that waits least is the slow one.

Which NCCL kernels talk across nodes? The SQLite export does not say which communicator a kernel
used (NCCL marks it in its NVTX ranges, but those values are not exported, checked on Day 10).
So kernels are sorted by name and the run's layout. This works for TP1 PP1 runs (all of Day 9 and
the Day 8/10 MoE EP runs), which is all this script accepts:
    ncclDevKernel_SendRecv        MoE token exchange (all-to-all) in the EP group:
                                  inside a node if TP x EP <= 4, else across nodes
    ReduceScatter                 data-parallel gradient sync (distributed optimizer) for the dense
                                  weights (all GPUs) and the expert weights (expert-DP group)
    AllGather after the           the other half of that sync: after the ReduceScatter the
      ReduceScatter               distributed optimizer updates its share of the weights and
                                  all-gathers them, before the next step's first token exchange
                                  (trace of job 29524457). Both halves cross nodes whenever the run
                                  has more than one node. Also counted here: the one small count
                                  gather of the next step that comes before its first SendRecv
                                  (~2 ms per step, negligible).
    other AllGather (MoE)         the alltoall dispatcher's gather of tokens-per-expert counts, in
                                  the EP group (~100 small ones per step)
    (A first version told the two AllGathers apart by NCCL's channel count, 1 for the small ones.
    It failed in job 29524457: NCCL ran the expert-weight AllGather of GPU1/GPU2 on 1 channel too.)
    With --overlap-grad-reduce/--overlap-param-gather (Day 11) the sync runs on its own CUDA
    stream, in buckets, during the backward and forward passes (job 29524794: stream 27, while
    compute and the token exchange stay on stream 7). Then every AllGather on that stream is
    weight sync, wherever it sits in the step.
    AllReduce, Broadcast, other   small reductions over the data-parallel ranks (loss, gradient
                                  norm, MoE router statistics): across nodes when nodes > 1
On one node everything is intranode.

Run with the module's python (pandas is not needed; matplotlib is):
    module load pytorch/2.5.1
    python scripts/time_breakdown.py [<name>] <jobid>:<run> [<jobid>:<run> ...]
    e.g. python scripts/time_breakdown.py 29518651:scale_gbs64 29518781:scale_gbs128 29518782:scale_gbs256
Writes results/day10_breakdown.csv (one row per run and rank), plots/day10_time_breakdown.png
(one bar per run, averaged over ranks) and prints Markdown tables for notes.md. With a <name>
first: results/<name>.csv and plots/<name>.png instead.
"""
import csv
import glob
import os
import re
import sqlite3
import sys

import matplotlib
matplotlib.use("Agg")            # draw to a file, no screen needed (we are on a cluster)
import matplotlib.pyplot as plt

CSV = "results/day10_breakdown.csv"
OUT = "plots/day10_time_breakdown.png"
GPUS_PER_NODE = 4
STEPS = 5                        # the recording covers steps 40-45 (--profile-step-start/end)
SCRATCH = os.environ.get("SCRATCH") or "/scratch/%s/%s" % (os.environ["USER"][0], os.environ["USER"])
BUCKETS = ["compute", "exposed_intranode", "exposed_internode", "idle"]

# Megatron prints its settings as "  name ........ value" at the start of the log.
SETTING = re.compile(r"^\s+(\w+) \.+ (\S+)\s*$")


def layout_from_log(path):
    """World size, TP, PP, EP and whether it is a MoE model, from Megatron's settings printout."""
    settings = {}
    for line in open(path, errors="replace"):
        match = SETTING.match(line)
        if match:
            settings[match.group(1)] = match.group(2)
    return {"world": int(settings["world_size"]),
            "tp": int(settings["tensor_model_parallel_size"]),
            "pp": int(settings["pipeline_model_parallel_size"]),
            "ep": int(settings.get("expert_model_parallel_size", 1)),
            "moe": settings.get("num_experts", "None") != "None"}


def classify_nccl(name, after_optimizer, layout, on_dp_stream=False):
    """(role, where) of one NCCL kernel: role for the summary, where = 'intra' or 'inter'.
    after_optimizer: the kernel comes after this step's ReduceScatter (the start of the gradient
    sync at the end of the step) and before the next step's first token exchange.
    on_dp_stream: the kernel runs on the separate stream of the overlapped DP sync (Day 11). See the module docstring for the rules and why they hold for TP1 PP1 runs."""
    nodes = layout["world"] // GPUS_PER_NODE
    ep_where = "inter" if layout["tp"] * layout["ep"] > GPUS_PER_NODE else "intra"
    dp_where = "inter" if nodes > 1 else "intra"
    if "SendRecv" in name:
        return "EP token exchange", ep_where
    if "ReduceScatter" in name:
        return "DP gradient sync", dp_where
    if "AllGather" in name:
        if after_optimizer or on_dp_stream or not layout["moe"]:
            return "DP gradient sync", dp_where
        return "EP token exchange", ep_where
    return "small reductions", dp_where


def read_intervals(path, layout):
    """All GPU activity of one rank: [(start ns, end ns, bucket)], bucket 'compute'/'intra'/'inter',
    the summed NCCL kernel time per role (in ns, overlaps counted once per kernel), and the NCCL
    kernels with their role [(start ns, end ns, role)] (for the timeline, scripts/plot_timeline.py)."""
    db = sqlite3.connect(path)
    tables = set(row[0] for row in db.execute("select name from sqlite_master where type='table'"))
    intervals = []
    nccl_by_role = {}
    nccl_kernels = []
    # Kernels in time order (shortName points into the string table). after_optimizer is switched
    # on by the gradient ReduceScatter at the end of a step and off by the next step's first token
    # exchange (SendRecv). (The Adam update is not a kernel named "adam": only its NVTX range is.)
    # The stream of the overlapped DP sync: a stream with ReduceScatter kernels that is not the
    # main stream (the one with the most kernels: compute). Without overlap there is none.
    main_stream = db.execute("select streamId from CUPTI_ACTIVITY_KIND_KERNEL group by streamId "
                             "order by count(*) desc limit 1").fetchone()[0]
    dp_streams = set(row[0] for row in db.execute(
        "select distinct k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s "
        "on s.id = k.shortName where s.value like '%ReduceScatter%'")) - {main_stream}
    query = ("select k.start, k.end, s.value, k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k "
             "join StringIds s on s.id = k.shortName order by k.start")
    after_optimizer = False
    for start, end, name, stream in db.execute(query):
        if "ReduceScatter" in name:
            after_optimizer = True
        if name.startswith("ncclDevKernel") or name.startswith("ncclKernel"):
            if "SendRecv" in name:
                after_optimizer = False
            role, where = classify_nccl(name, after_optimizer, layout, stream in dp_streams)
            intervals.append((start, end, where))
            nccl_by_role[role] = nccl_by_role.get(role, 0) + (end - start)
            nccl_kernels.append((start, end, role))
        else:
            intervals.append((start, end, "compute"))
    # Memory copies and memsets keep the GPU busy too (e.g. moving tokens, zeroing buffers).
    for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if table in tables:
            for start, end in db.execute("select start, end from %s" % table):
                intervals.append((start, end, "compute"))
    db.close()
    return intervals, nccl_by_role, nccl_kernels


def buckets_of(intervals):
    """Sweep along time and put every nanosecond of the recording into one bucket.

    At each start/end of an interval the set of running activities changes; between two such
    moments it is constant, so the length of that piece goes to one bucket (compute wins, then
    internode, then intranode communication, else idle)."""
    events = []
    for start, end, kind in intervals:
        events.append((start, 1, kind))
        events.append((end, -1, kind))
    events.sort(key=lambda e: e[0])
    running = {"compute": 0, "intra": 0, "inter": 0}
    total = dict((b, 0) for b in BUCKETS)
    total["hidden_comm"] = 0
    previous = events[0][0]
    for time, change, kind in events:
        piece = time - previous
        if piece > 0:
            if running["compute"]:
                total["compute"] += piece
                if running["intra"] or running["inter"]:
                    total["hidden_comm"] += piece
            elif running["inter"]:
                total["exposed_internode"] += piece
            elif running["intra"]:
                total["exposed_intranode"] += piece
            else:
                total["idle"] += piece
        running[kind] += change
        previous = time
    total["wall"] = events[-1][0] - events[0][0]
    return total


def run_label(layout, run):
    nodes = layout["world"] // GPUS_PER_NODE
    model = "MoE EP%d" % layout["ep"] if layout["moe"] else "dense 2.7B"
    label = "%s, %d node%s" % (model, nodes, "" if nodes == 1 else "s")
    # Runs of RUNS=variants (Day 11) are named var_<variant>_gbs<GBS>: add the variant.
    variant = re.match(r"var_(\w+?)_gbs\d+$", run)
    return label + (", " + variant.group(1) if variant else "")


def parse_run(job, run):
    """One row per rank of this run (seconds per step)."""
    layout = layout_from_log("results/raw/megatron/%s/%s.log" % (job, run))
    if layout["tp"] != 1 or layout["pp"] != 1:
        sys.exit("%s:%s has TP%d PP%d: the kernel rules only hold for TP1 PP1 (see the docstring)"
                 % (job, run, layout["tp"], layout["pp"]))
    folder = os.path.join(SCRATCH, "nsys", job)
    files = glob.glob(os.path.join(folder, run + "_rank*.sqlite"))
    if not files and os.path.exists(os.path.join(folder, run + ".sqlite")):
        files = [os.path.join(folder, run + ".sqlite")]          # Day 8: rank 0 only
    if not files:
        sys.exit("no .sqlite for %s:%s in %s (run scripts/export_sqlite.sh %s)" % (job, run, folder, job))

    rows = []
    for path in files:
        match = re.search(r"_rank(\d+)\.sqlite$", path)
        rank = int(match.group(1)) if match else 0
        intervals, nccl_by_role, _ = read_intervals(path, layout)
        total = buckets_of(intervals)
        row = {"job": job, "run": run, "label": run_label(layout, run), "rank": rank,
               "nodes": layout["world"] // GPUS_PER_NODE, "ep": layout["ep"]}
        for key in BUCKETS + ["hidden_comm", "wall"]:
            row[key + "_s"] = total[key] / 1e9 / STEPS
        for role in ("EP token exchange", "DP gradient sync", "small reductions"):
            row["nccl_" + role.split()[0].lower() + "_s"] = nccl_by_role.get(role, 0) / 1e9 / STEPS
        rows.append(row)
    rows.sort(key=lambda r: r["rank"])
    return rows


def mean(values):
    return sum(values) / len(values)


def main(args):
    """Read the runs given as <jobid>:<run> (optionally after an output name), write CSV and plot."""
    # An optional first argument without ":" names the outputs: results/<name>.csv and
    # plots/<name>.png (Day 11 compares before/after without overwriting Day 10's files).
    csv_path, plot_path = CSV, OUT
    if args and ":" not in args[0]:
        name = args.pop(0)
        csv_path, plot_path = "results/%s.csv" % name, "plots/%s.png" % name

    # ----- Read every run -----
    all_rows, runs = [], []
    for arg in args:
        job, run = arg.split(":")
        rows = parse_run(job, run)
        all_rows += rows
        runs.append(rows)

    columns = ["job", "run", "label", "nodes", "ep", "rank", "wall_s"] + [b + "_s" for b in BUCKETS] + \
              ["hidden_comm_s", "nccl_ep_s", "nccl_dp_s", "nccl_small_s"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in all_rows:
            writer.writerow(dict((k, round(v, 4) if isinstance(v, float) else v) for k, v in r.items()))
    print("wrote %s: %d rows\n" % (csv_path, len(all_rows)))

    # ----- Tables for notes.md -----
    print("Seconds per step, mean over the recorded ranks (share of the step in brackets):\n")
    print("| Run | ranks | step s | compute | exposed intranode | exposed internode | idle | hidden comm |")
    print("|---|---|---|---|---|---|---|---|")
    for rows in runs:
        wall = mean([r["wall_s"] for r in rows])
        cells = ["%.2f (%.0f%%)" % (mean([r[b + "_s"] for r in rows]), 100 * mean([r[b + "_s"] for r in rows]) / wall)
                 for b in BUCKETS]
        print("| %s | %d | %.2f | %s | %.2f |" % (rows[0]["label"], len(rows), wall, " | ".join(cells),
                                                mean([r["hidden_comm_s"] for r in rows])))

    print("\nPer rank, exposed communication per step (s); the rank that waits least is the slowest:\n")
    for rows in runs:
        if len(rows) == 1:
            continue
        print("%s (%s:%s):" % (rows[0]["label"], rows[0]["job"], rows[0]["run"]))
        print("  " + "  ".join("r%d %.3f" % (r["rank"], r["exposed_intranode_s"] + r["exposed_internode_s"])
                              for r in rows))
        least = min(rows, key=lambda r: r["exposed_intranode_s"] + r["exposed_internode_s"])
        print("  waits least: rank %d (node %d, GPU %d)\n" % (least["rank"], least["rank"] // GPUS_PER_NODE,
                                                             least["rank"] % GPUS_PER_NODE))

    # ----- Plot 3: one horizontal stacked bar per run -----
    # Colours: the first three slots of the categorical palette used by all our plots (blue, orange,
    # aqua; checked for colour-blind readers), idle in neutral grey. Every segment wide enough also
    # carries its name and value, so colour is not the only cue.
    COLORS = {"compute": "#257de0", "exposed_intranode": "#f47230", "exposed_internode": "#00b894",
              "idle": "#c4c4c4"}
    NAMES = {"compute": "compute", "exposed_intranode": "exposed comm, inside node",
             "exposed_internode": "exposed comm, across nodes", "idle": "idle"}
    TEXT, TEXT_2ND, GRID = "#191919", "#666666", "#e6e6e6"

    fig, ax = plt.subplots(figsize=(10, 1.0 + 0.7 * len(runs)))
    longest = max(mean([r["wall_s"] for r in rows]) for rows in runs)
    for y, rows in enumerate(runs):
        left = 0.0
        for bucket in BUCKETS:
            width = mean([r[bucket + "_s"] for r in rows])
            # 2 px white edge between segments, so adjacent colours stay apart.
            ax.barh(y, width, left=left, height=0.6, color=COLORS[bucket], edgecolor="white", linewidth=2,
                    label=NAMES[bucket] if y == 0 else None)
            if width > 0.05 * longest:              # label only segments with room for it
                ax.text(left + width / 2, y, "%.2f s" % width, ha="center", va="center", fontsize=8,
                        color="white" if bucket in ("compute",) else TEXT)
            left += width
        hidden = mean([r["hidden_comm_s"] for r in rows])
        note = "%.2f s/step" % left + (", %.2f s comm hidden" % hidden if hidden > 0.005 else "")
        note += "" if len(rows) > 1 else ", rank 0 only"
        ax.text(left + 0.01 * longest, y, note, va="center", fontsize=8, color=TEXT_2ND)

    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([rows[0]["label"] for rows in runs], color=TEXT)
    ax.invert_yaxis()                               # first run on top
    ax.set_xlim(0, longest * 1.35)                  # room for the notes on the right
    ax.set_xlabel("seconds per training step (mean over ranks, steps 40-45 recorded with Nsight Systems)",
                  color=TEXT)
    ax.set_title("Where a step's time goes: compute vs communication the GPU waits for", color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.25 - 0.1 / len(runs)),
              labelcolor=TEXT)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_2ND)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    print("wrote", plot_path)


if __name__ == "__main__":       # run as a script (not when another script imports the functions)
    main(sys.argv[1:])
