"""Day 12: what checkpoints cost (RUNS=ckpt) and what a failure costs (RUNS=fault).

Both modes of scripts/megatron_train.sbatch log every step (--log-interval 1) with a time stamp:
    [2026-12-06 10:55:54.593756] iteration   20/  100 | ... | elapsed time per iteration (ms): 2855.0 | ...
Megatron's "elapsed time per iteration" leaves the checkpoint save OUT (step 21 after a 33 s save shows
2.9 s), so this script measures with the time stamps: the gap between two step lines is what the
step really cost, save included.

    python3 scripts/parse_ckpt.py ckpt <jobid>     results/day12_checkpoint.csv (row 31 of the sheet)
    python3 scripts/parse_ckpt.py fault <jobid>    results/day12_fault.csv      (row 32)

Plain Python 3.6 (no extra packages), so it runs with the login node's python3.
"""
import csv
import datetime
import os
import re
import sys

# A step line: time stamp, step number, Megatron's step time, loss.
STEP = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\] iteration\s+(\d+)/\s*\d+ \|"
                  r".*?elapsed time per iteration \(ms\): ([\d.]+).*?lm loss: ([\d.E+-]+)")
# Save messages. Sync: "saving checkpoint at iteration 20" ... "successfully saved checkpoint from
# iteration 20". Async: "saving ..." -> "scheduled an async checkpoint save at iteration 20" (training
# goes on) -> later "successfully saved checkpoint from iteration 20" when the background write is done.
SAVING = re.compile(r"\[(\d{4}-[\d: .-]+)\] saving checkpoint at iteration\s+(\d+)")
SCHEDULED = re.compile(r"\[(\d{4}-[\d: .-]+)\] scheduled an async checkpoint save at iteration\s+(\d+)")
SAVED = re.compile(r"\[(\d{4}-[\d: .-]+)\] successfully saved checkpoint from iteration\s+(\d+)")
# Megatron's timer of the part of a save that blocks training: (fastest rank, slowest rank) in ms.
SAVE_TIMER = re.compile(r"save-checkpoint \.+: \(([\d.]+), ([\d.]+)\)")
SKIP_STEPS = 10          # leave the first steps out (start-up, first kernels, learning-rate warm-up)


def when(text):
    """'2026-12-06 10:55:54.593756' -> datetime."""
    return datetime.datetime.strptime(text.strip(), "%Y-%m-%d %H:%M:%S.%f")


def median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else 0.0


def read_log(path):
    """Steps {step: (time, megatron_ms, loss)} and save events {step: {kind: time}} of one log."""
    steps, saves, blocking_ms = {}, {}, []
    for line in open(path, errors="replace"):
        match = STEP.search(line)
        if match:
            steps[int(match.group(2))] = (when(match.group(1)), float(match.group(3)),
                                          float(match.group(4)))
            continue
        for kind, pattern in (("saving", SAVING), ("scheduled", SCHEDULED), ("saved", SAVED)):
            match = pattern.search(line)
            if match:
                saves.setdefault(int(match.group(2)), {})[kind] = when(match.group(1))
        match = SAVE_TIMER.search(line)
        if match:
            blocking_ms.append(float(match.group(2)))            # slowest rank: everyone waits for it
    return steps, saves, blocking_ms


def gaps(steps):
    """{step: seconds from the previous step's line to this one} = what step N really took."""
    return dict((n, (steps[n][0] - steps[n - 1][0]).total_seconds())
                for n in steps if n - 1 in steps)


# ----------------------------------------------------------------------------------------------
# Row 31: checkpoint cost per save
# ----------------------------------------------------------------------------------------------
def checkpoint_cost(job):
    folder = "results/raw/megatron/%s" % job
    rows = []
    for variant in ("none", "sync", "async"):
        path = os.path.join(folder, "ckpt_%s.log" % variant)
        if not os.path.exists(path):
            continue
        steps, saves, blocking_ms = read_log(path)
        gap = gaps(steps)
        save_steps = sorted(saves)
        # A save at step N happens after step N's line, so it shows up in the gap to step N+1.
        after_save = set(n + 1 for n in save_steps)
        normal = median([g for n, g in gap.items() if n > SKIP_STEPS and n not in after_save])
        # Stall: the extra time of the steps right after a save (the last save, at the final step,
        # has no step after it; it is waited for when the job ends).
        stalls = [gap[n + 1] - normal for n in save_steps if n + 1 in gap]
        # Async only: how long the background write took (scheduled -> successfully saved) and
        # whether the steps during it got slower (the write competes for CPU and PCIe).
        write_s = [(e["saved"] - e["scheduled"]).total_seconds() for e in saves.values()
                   if "scheduled" in e and "saved" in e]
        during = []
        for e in saves.values():
            if "scheduled" in e and "saved" in e:
                during += [gap[n] for n in gap if n > SKIP_STEPS and n not in after_save
                           and e["scheduled"] < steps[n][0] <= e["saved"]]
        last = max(steps)
        wall = (steps[last][0] - steps[SKIP_STEPS][0]).total_seconds()
        sizes = open(os.path.join(folder, "ckpt_%s_sizes.txt" % variant)).read().split() \
            if os.path.exists(os.path.join(folder, "ckpt_%s_sizes.txt" % variant)) else []
        rows.append({
            "job": job, "variant": variant, "saves": len(save_steps),
            "size_gb": sizes[0].rstrip("G") if sizes else "",
            "normal_step_s": round(normal, 3),
            "blocking_s_mean": round(sum(blocking_ms) / len(blocking_ms) / 1000, 2) if blocking_ms else 0,
            "stall_s_mean": round(sum(stalls) / len(stalls), 2) if stalls else 0,
            "background_write_s_mean": round(sum(write_s) / len(write_s), 1) if write_s else "",
            "step_s_during_write": round(sum(during) / len(during), 3) if during else "",
            "wall_steps_%d_%d_s" % (SKIP_STEPS, last): round(wall, 1),
            "loss_last": steps[last][2],
        })
    # Overall cost per save: the run's extra wall time over "none", divided by its saves in that span.
    base = [r for r in rows if r["variant"] == "none"]
    for r in rows:
        key = [k for k in r if k.startswith("wall_")][0]
        if base and r["saves"]:
            saves_in_span = len([1 for n in range(SKIP_STEPS + 1, 101) if n % 20 == 0 and n < 100])
            r["extra_wall_per_save_s"] = round((r[key] - base[0][key]) / max(saves_in_span, 1), 1)
    return rows


def print_ckpt(rows):
    print("| Saving | saves | size | normal step s | blocking per save s | stall per save s | "
          "background write s | step s during write | extra wall per save s | loss at 100 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| %s | %d | %s | %.2f | %s | %s | %s | %s | %s | %.3f |" % (
            r["variant"], r["saves"], (r["size_gb"] + " GB") if r["size_gb"] else "-", r["normal_step_s"],
            r["blocking_s_mean"] or "-", r["stall_s_mean"] or "-", r["background_write_s_mean"] or "-",
            r["step_s_during_write"] or "-", r.get("extra_wall_per_save_s", "-"), r["loss_last"]))


# ----------------------------------------------------------------------------------------------
# Row 32: what one failure costs (RUNS=fault)
# ----------------------------------------------------------------------------------------------
EVENT = re.compile(r"^(attempt \d+ start|kill|attempt \d+ end|requeue|hold lifted)\D*?"
                   r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)")
LOADED = re.compile(r"successfully loaded checkpoint from .* at iteration\s+(\d+)")
LOAD_TIMER = re.compile(r"load-checkpoint \.+: \(([\d.]+), ([\d.]+)\)")


def event_time(text):
    """Time stamps from `date +%T.%N` have 9 digits after the second; datetime takes 6."""
    day, clock = text.split(" ")
    seconds, fraction = clock.split(".")
    return when("%s %s.%s" % (day, seconds, fraction[:6]))


def slurm_times(job):
    """(eligible, start) of the job's last attempt, from sacct: when the requeue hold ended and
    when the job got its nodes again."""
    import subprocess
    out = subprocess.check_output(["sacct", "-j", job, "-X", "-n", "-P", "--format=Eligible,Start"],
                                  universal_newlines=True).split()
    eligible, start = out[-1].split("|")
    parse = lambda x: datetime.datetime.strptime(x, "%Y-%m-%dT%H:%M:%S")
    return parse(eligible), parse(start)


def fault_cost(job):
    folder = "results/raw/megatron/%s" % job
    events = {}
    for line in open(os.path.join(folder, "fault_events.txt")):
        match = EVENT.match(line)
        if match:
            events.setdefault(match.group(1), event_time(match.group(2)))
    steps0, saves0, _ = read_log(os.path.join(folder, "fault_try0.log"))
    steps1, _, _ = read_log(os.path.join(folder, "fault_try1.log"))
    loaded, load_s = None, None
    for line in open(os.path.join(folder, "fault_try1.log"), errors="replace"):
        match = LOADED.search(line)
        if match:
            loaded = int(match.group(1))
        match = LOAD_TIMER.search(line)
        if match:
            load_s = float(match.group(2)) / 1000
    eligible, slurm_start = slurm_times(job)

    kill = events["kill"]
    killed_at = max(steps0)                         # last step the first attempt logged
    first_resumed = min(steps1)                     # = loaded + 1
    t = median(list(gaps(steps1).values()))         # normal step time
    # Lost time: from the kill (right after step killed_at was logged) until the second attempt has
    # logged that step again. The parts below add up to it exactly.
    back = steps1[killed_at][0]
    parts = [
        ("detection: kill -> training step ended", (events["attempt 0 end"] - kill).total_seconds()),
        ("requeue: step ended -> job requeued", (events["requeue"] - events["attempt 0 end"]).total_seconds()),
        ("requeue hold (Slurm BeginTime)", (eligible - events["requeue"]).total_seconds()),
        ("queue wait for nodes", (slurm_start - eligible).total_seconds()),
        ("start-up: job start -> first resumed step done (container, init, load, 1 step)",
         (steps1[first_resumed][0] - slurm_start).total_seconds()),
        ("redo steps %d-%d" % (first_resumed + 1, killed_at),
         (back - steps1[first_resumed][0]).total_seconds()),
    ]
    lost = (back - kill).total_seconds()
    wall = (steps1[max(steps1)][0] - events["attempt 0 start"]).total_seconds()
    useful = max(steps1) * t
    # Resume check: same steps in both attempts should give the same loss (Day 5: within 0.0004).
    common = [n for n in steps1 if n in steps0]
    max_diff = max(abs(steps1[n][2] - steps0[n][2]) for n in common) if common else None
    hold_and_queue = parts[2][1] + parts[3][1]
    row = {"job": job, "killed_at_step": killed_at, "resumed_from_step": loaded,
           "last_completed_save_before_kill": max(n for n, e in saves0.items() if "saved" in e
                                                  and e["saved"] < kill),
           "step_s": round(t, 3), "load_checkpoint_s": round(load_s, 1) if load_s else "",
           "lost_total_s": round(lost, 1),
           "restart_s": round(lost - parts[5][1], 1),             # everything except redone steps
           "restart_without_hold_and_queue_s": round(lost - parts[5][1] - hold_and_queue, 1),
           "hold_lifted": "hold lifted" in events,
           "resume_steps_compared": len(common),
           "resume_max_loss_diff": round(max_diff, 5) if max_diff is not None else "",
           "wall_s": round(wall, 1), "useful_s": round(useful, 1),
           "goodput_measured": round(useful / wall, 3),
           "goodput_without_hold_and_queue": round(useful / (wall - hold_and_queue), 3)}
    for name, seconds in parts:
        row[name] = round(seconds, 1)
    return row, parts


def print_fault(row, parts):
    print("Killed at step %d; last completed save before the kill: step %d; resumed from step %s."
          % (row["killed_at_step"], row["last_completed_save_before_kill"], row["resumed_from_step"]))
    print("Resume check: %d steps in both attempts, largest loss difference %s.\n"
          % (row["resume_steps_compared"], row["resume_max_loss_diff"]))
    print("| Part of the lost time | seconds |")
    print("|---|---|")
    for name, seconds in parts:
        print("| %s | %.1f |" % (name, seconds))
    print("| **total lost** | **%.1f** |\n" % row["lost_total_s"])
    print("Goodput of the whole run: %.1f%% (%.1f%% without the requeue hold and queue wait)"
          % (100 * row["goodput_measured"], 100 * row["goodput_without_hold_and_queue"]))


def write_csv(path, rows):
    columns = []
    for r in rows:
        columns += [k for k in r if k not in columns]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print("\nwrote", path)


if __name__ == "__main__":
    mode, job = sys.argv[1], sys.argv[2]
    if mode == "ckpt":
        rows = checkpoint_cost(job)
        print_ckpt(rows)
        write_csv("results/day12_checkpoint.csv", rows)
    elif mode == "fault":
        row, parts = fault_cost(job)
        print_fault(row, parts)
        write_csv("results/day12_fault.csv", [row])
    else:
        sys.exit("unknown mode " + mode)
