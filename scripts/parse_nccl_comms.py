"""Day 9: which NCCL communicators a Megatron run creates, and how each one connects its GPUs.

A run with NCCL_LOG=1 (scripts/megatron_train.sbatch) writes NCCL's start-up log, one file per rank:
    results/raw/megatron/<jobid>/<run>_nccl_rank<R>.log
This script reads all of them and writes
    results/day9_communicators.csv   one row per communicator
and prints a Markdown table (communicators of the same kind on one line) for notes.md.

What NCCL prints per communicator (NCCL 2.32, NCCL_DEBUG_SUBSYS=INIT,GRAPH):
    ... ncclCommSplit comm 0x1d1d6e90 rank 0 nranks 4 ... commId 0x63664fc8c4299769 ... - Init START
    ... comm 0x1d1d6e90 rank 0 nRanks 4 nNodes 1 localRanks 4 localRank 0 MNNVL 0
    ... Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM/read           one hop inside a node (NVLink)
    ... Channel 00/0 : 3[3] -> 4[0] [send] via NET/IB/0/GDRDMA    one hop to another node (InfiniBand,
                                                                  GPUDirect RDMA: GPU memory to NIC directly)
    ... ncclCommInitRankConfig / ncclCommSplit ... commId 0x... - Init COMPLETE
The commId is the same on every member, so collecting it from all rank files gives the members.
The job sets NCCL_RUNTIME_CONNECT=0 so that the "via" lines of a communicator come between its
Init START and Init COMPLETE (otherwise NCCL connects later and the lines cannot be assigned).

Which Megatron group is it? Megatron orders the ranks tp-dp-pp for the dense weights and tp-ep-edp-pp
for the expert weights (TP fastest). From the layout in the run log this script computes the rank
sets of TP, DP, PP, EP and expert-DP groups (and a few combinations Megatron also creates) and names
each communicator by the groups whose rank set it equals. Several names can share one rank set
(e.g. with EP = DP, the EP group equals the DP group): then all are listed.

Plain Python 3.6 (no extra packages), so it runs with the login node's python3:
    python3 scripts/parse_nccl_comms.py [<output>.csv] <jobid>:<run> [<jobid>:<run> ...]
    e.g.  python3 scripts/parse_nccl_comms.py 29518651:scale_gbs64 29518781:scale_gbs128
          python3 scripts/parse_nccl_comms.py results/day10_communicators.csv 29524457:moe_tp1_ep8_alltoall_mbs4_dropless
All runs go into one CSV (default results/day9_communicators.csv); the Markdown table is printed
per run.
"""
import csv
import glob
import os
import re
import sys

CSV = "results/day9_communicators.csv"
GPUS_PER_NODE = 4

INIT = re.compile(r"comm (0x[0-9a-f]+) rank (\d+) nranks (\d+) .*commId (0x[0-9a-f]+).* - Init (START|COMPLETE)")
SHAPE = re.compile(r"comm (0x[0-9a-f]+) rank \d+ nRanks \d+ nNodes (\d+) localRanks (\d+)")
VIA = re.compile(r"Channel \d+/\d+ : .* via (\S+)")
SETTING = re.compile(r"^\s+(\w+) \.+ (\S+)\s*$")


def layout_from_log(folder, run):
    """TP, PP, EP and world size from Megatron's settings printout in the run log."""
    settings = {}
    for line in open(os.path.join(folder, run + ".log"), errors="replace"):
        match = SETTING.match(line)
        if match:
            settings[match.group(1)] = match.group(2)
    return (int(settings["world_size"]), int(settings["tensor_model_parallel_size"]),
            int(settings["pipeline_model_parallel_size"]),
            int(settings.get("expert_model_parallel_size", 1)),
            settings.get("num_experts", "None") != "None")


def megatron_groups(world, tp, pp, ep, moe):
    """{frozenset of global ranks: [group names]} for the groups Megatron builds."""
    dp = world // (tp * pp)
    groups = {}

    def add(name, ranks):
        groups.setdefault(frozenset(ranks), []).append(name)

    for r in range(world):
        tp_rank, dp_rank, pp_rank = r % tp, (r // tp) % dp, r // (tp * dp)
        stage = pp_rank * tp * dp                       # first rank of this pipeline stage
        add("TP", [stage + dp_rank * tp + i for i in range(tp)])
        add("DP", [stage + tp_rank + tp * i for i in range(dp)])
        add("PP", [tp_rank + tp * dp_rank + tp * dp * k for k in range(pp)])
        add("TP+DP", [stage + i for i in range(tp * dp)])
        add("TP+PP (model parallel)", [dp_rank * tp + i + tp * dp * k for k in range(pp) for i in range(tp)])
        if moe:
            # Expert layout inside a stage: tp fastest, then ep, then expert-DP (edp).
            x = r - stage
            ep_rank, edp_rank = (x // tp) % ep, x // (tp * ep)
            add("EP", [stage + tp_rank + tp * (j + ep * edp_rank) for j in range(ep)])
            add("expert-DP", [stage + tp_rank + tp * (ep_rank + ep * k) for k in range(dp // ep)])
            add("TP+EP", [stage + tp * ep * edp_rank + i for i in range(tp * ep)])
            add("TP+EP+PP", [tp * ep * edp_rank + i + tp * dp * k for k in range(pp) for i in range(tp * ep)])
    add("all ranks", range(world))
    for r in range(world):
        # Groups of one GPU (e.g. context parallel, unused here) need no communication.
        groups.setdefault(frozenset([r]), []).append("single-GPU groups")
    # Each group was added once per member: keep each name once.
    return {ranks: sorted(set(names), key=names.index) for ranks, names in groups.items()}


def read_rank_file(path, rank, comms):
    """Add this rank's view of every communicator to comms (keyed by commId)."""
    open_comm = {}                                      # comm pointer -> commId, between START/COMPLETE
    current = None                                      # commId whose "via" lines are coming
    for line in open(path, errors="replace"):
        match = INIT.search(line)
        if match:
            pointer, comm_rank, size, comm_id, phase = match.groups()
            info = comms.setdefault(comm_id, {"size": int(size), "members": {}, "nodes": 0,
                                              "p2p": 0, "net": 0, "gdr": 0})
            info["members"][rank] = int(comm_rank)
            if phase == "START":
                open_comm[pointer] = comm_id
                current = comm_id
            else:
                open_comm.pop(pointer, None)
                current = None
            continue
        match = SHAPE.search(line)
        if match and match.group(1) in open_comm:
            info = comms[open_comm[match.group(1)]]
            info["nodes"] = max(info["nodes"], int(match.group(2)))
            continue
        match = VIA.search(line)
        if match and current:
            transport = match.group(1)                  # e.g. P2P/CUMEM/read or NET/IB/0/GDRDMA
            info = comms[current]
            if transport.startswith("P2P") or transport.startswith("SHM"):
                info["p2p"] += 1
            elif transport.startswith("NET"):
                info["net"] += 1
                if "GDRDMA" in transport:
                    info["gdr"] += 1


def short_ranks(ranks):
    """[0, 4, 8, 12] -> '0,4,8,12'; long lists shortened."""
    ranks = sorted(ranks)
    if len(ranks) <= 8:
        return ",".join(str(r) for r in ranks)
    return "%s,...,%s (%d)" % (",".join(str(r) for r in ranks[:4]), ranks[-1], len(ranks))


def transport_text(info):
    """How the hops of this communicator connect, from the 'via' lines (or the node count)."""
    if info["size"] == 1:
        return "none (1 GPU)"
    parts = []
    if info["p2p"]:
        parts.append("NVLink (P2P)")
    if info["net"]:
        parts.append("InfiniBand" + (" + GPUDirect RDMA" if info["gdr"] == info["net"] else
                                     " (GDR on %d of %d hops)" % (info["gdr"], info["net"])))
    if parts:
        return " + ".join(parts)
    # No "via" lines (connections not logged): fall back to where the members are.
    return "NVLink (from node count)" if info["nodes"] == 1 else "NVLink + InfiniBand (from node count)"


def parse_run(job, run):
    """Rows (one per communicator) of one run, and its Markdown table printed."""
    folder = "results/raw/megatron/%s" % job
    world, tp, pp, ep, moe = layout_from_log(folder, run)
    names_by_ranks = megatron_groups(world, tp, pp, ep, moe)
    comms = {}
    for path in glob.glob(os.path.join(folder, run + "_nccl_rank*.log")):
        rank = int(re.search(r"_rank(\d+)\.log$", path).group(1))
        read_rank_file(path, rank, comms)
    if not comms:
        sys.exit("no NCCL logs for %s in %s" % (run, folder))

    rows = []
    for comm_id, info in comms.items():
        ranks = frozenset(info["members"])
        nodes = len(set(r // GPUS_PER_NODE for r in ranks))  # ranks are placed 4 per node, in order
        rows.append({
            "job": job, "run": run, "layout": "TP%d PP%d EP%d DP%d" % (tp, pp, ep, world // (tp * pp)),
            "comm_id": comm_id, "size": info["size"], "members_seen": len(ranks), "nodes": nodes,
            "group": " = ".join(names_by_ranks.get(ranks, ["other"])),
            "ranks": short_ranks(ranks), "transport": transport_text(info),
            "p2p_hops": info["p2p"], "ib_hops": info["net"], "gdr_hops": info["gdr"],
        })
    rows.sort(key=lambda r: (-r["size"], r["group"], r["ranks"]))

    print("### Job %s, %s: %s on %d GPUs, %d communicators\n" % (job, run, rows[0]["layout"], world, len(rows)))
    # One line per kind: same group name(s), size, node count and transport.
    kinds = {}
    for r in rows:
        key = (r["group"], r["size"], r["nodes"], r["transport"])
        kinds.setdefault(key, []).append(r)
    print("| Megatron group | GPUs | nodes | how many | e.g. ranks | transport |")
    print("|---|---|---|---|---|---|")
    for (group, size, nodes, transport), members in sorted(kinds.items(),
                                                           key=lambda kv: (-kv[0][1], kv[0][0])):
        print("| %s | %d | %d | %d | %s | %s |" % (group, size, nodes, len(members),
                                                  members[0]["ranks"], transport))
    incomplete = [r for r in rows if r["members_seen"] != r["size"]]
    if incomplete:
        print("\nwarning: %d communicators with members missing (rank files missing?)" % len(incomplete))
    print()
    return rows


# An optional first argument ending in .csv names the output file (so a later day does not
# overwrite Day 9's table).
args = sys.argv[1:]
if args and args[0].endswith(".csv"):
    CSV = args.pop(0)

all_rows = []
for arg in args:
    job, run = arg.split(":")
    all_rows += parse_run(job, run)

columns = ["job", "run", "layout", "comm_id", "size", "members_seen", "nodes", "group", "ranks",
           "transport", "p2p_hops", "ib_hops", "gdr_hops"]
with open(CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(all_rows)
print("wrote %s: %d communicators" % (CSV, len(all_rows)))
