"""Day 12: goodput (useful training time / wall time) and how the checkpoint interval changes it.

Two things take time away from training:
  1. Saving checkpoints: every save stalls training by s seconds (measured, scripts/parse_ckpt.py:
     sync ~26 s, async ~1.3 s for GPT 2.7B on 2 nodes). More frequent saves = more stalls.
  2. Failures: when a node fails, the job restarts from the last checkpoint. Each failure costs
     a restart R (detect, requeue, start up, load the checkpoint; measured in the fault run) plus
     the work done since the last checkpoint, on average half a checkpoint interval.
     Less frequent saves = more work to redo.
The best interval balances the two.

The model (one checkpoint every I steps, steps of t seconds, failures every M seconds on average):
    one interval of work        T = I*t + s                    (I steps plus one save)
    share lost to saving        s / T
    expected loss per failure   R + T/2                        (restart + half an interval redone)
    share lost to failures      (R + T/2) / M
    goodput                     (I*t / T) * (1 - (R + T/2) / M)
    best interval (Young 1974, Daly 2006): T* = sqrt(2 * s * M), i.e. I* = (T* - s) / t
The approximation holds while failures are rare compared with an interval (T << M).

Inputs: results/day12_checkpoint.csv (t and s) and results/day12_fault.csv (R; if missing, a
placeholder). M is a scenario, not a measurement: how often a job of that size fails. A single node
might fail every few months; a job on N nodes fails N times as often, so a long run on hundreds of
nodes sees a failure every few hours.

    python3 scripts/goodput.py        (login node python3, 3.6; prints Markdown tables)
"""
import csv
import math
import os

INTERVALS = [10, 25, 50, 100, 250, 500, 1000]      # steps between checkpoints
MTBF_HOURS = [24, 6, 1]                              # mean time between failures of the whole job


def measured():
    """Step time t, stall per save s (sync and async), restart cost R from the Day 12 CSVs."""
    rows = dict((r["variant"], r) for r in csv.DictReader(open("results/day12_checkpoint.csv")))
    t = float(rows["none"]["normal_step_s"])
    stall = {"sync": float(rows["sync"]["stall_s_mean"]), "async": float(rows["async"]["stall_s_mean"])}
    restart = {"default (10 min requeue hold)": 900.0, "hold lifted": 300.0}   # placeholders
    if os.path.exists("results/day12_fault.csv"):
        fault = next(csv.DictReader(open("results/day12_fault.csv")))
        restart = {"measured, with Slurm's 10 min requeue hold and the queue wait": float(fault["restart_s"]),
                   "measured, without hold and queue wait (hold lifted, free nodes)":
                       float(fault["restart_without_hold_and_queue_s"])}
    return t, stall, restart


def goodput(steps_between, t, s, r, mtbf_s):
    """Share of wall time spent on useful training steps (see the module docstring)."""
    interval = steps_between * t + s
    return (steps_between * t / interval) * (1 - (r + interval / 2) / mtbf_s)


t, stall, restart = measured()
print("Measured: step %.2f s; stall per save: sync %.1f s, async %.1f s; restart cost: %s\n" % (
    t, stall["sync"], stall["async"],
    ", ".join("%s %.0f s" % (k, v) for k, v in restart.items())))

for r_name, r in restart.items():
    print("### Restart cost %.0f s (%s)\n" % (r, r_name))
    head = "| Checkpoint every | " + " | ".join("sync, MTBF %d h | async, MTBF %d h" % (m, m)
                                                for m in MTBF_HOURS) + " |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for steps in INTERVALS:
        cells = []
        for m in MTBF_HOURS:
            for kind in ("sync", "async"):
                cells.append("%.1f%%" % (100 * goodput(steps, t, stall[kind], r, m * 3600)))
        print("| %d steps (%.0f min) | %s |" % (steps, steps * t / 60, " | ".join(cells)))
    # The best interval for each case (Young/Daly) and the goodput there.
    cells = []
    for m in MTBF_HOURS:
        for kind in ("sync", "async"):
            best_t = math.sqrt(2 * stall[kind] * m * 3600)
            best_steps = max(1, int(round((best_t - stall[kind]) / t)))
            cells.append("%d: %.1f%%" % (best_steps, 100 * goodput(best_steps, t, stall[kind], r, m * 3600)))
    print("| **best interval** (steps: goodput) | %s |\n" % " | ".join(cells))
