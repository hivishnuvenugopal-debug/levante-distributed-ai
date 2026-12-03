"""Day 5: loss curve of the first real-data run, and the checkpoint-resume check.

Reads the logs of one scripts/megatron_train.sbatch job:
    results/raw/megatron/<jobid>/train.log    400 steps, checkpoints at 200 and 400
    results/raw/megatron/<jobid>/resume.log   loads the step-200 checkpoint, runs 201-400 again
    results/raw/megatron/<jobid>/mock.log     random data, speed only (optional)
and writes
    results/day5_loss.csv   one row per logged step: run, step, kind (train/validation), loss, ms/step
    plots/day5_loss.png     top: training + validation loss; bottom: resume minus train, per step

Run with the module's python (it has pandas + matplotlib):
    module load pytorch/2.5.1
    python scripts/plot_loss.py <jobid>
"""
import re
import sys

import matplotlib
matplotlib.use("Agg")            # draw to a file, no screen needed (we are on a cluster)
import matplotlib.pyplot as plt
import pandas as pd

job = sys.argv[1]
LOG_DIR = "results/raw/megatron/" + job
CSV = "results/day5_loss.csv"
OUT = "plots/day5_loss.png"
WARMUP_STEPS = 20                # leave these out of the speed average (start-up, first kernels)

# The two kinds of log line we need (Megatron core_v0.20.1), e.g.
#  [..] iteration      10/     400 | ... | elapsed time per iteration (ms): 912.3 | ... | lm loss: 9.81E+00 | ...
#  validation loss at iteration 100 on validation set | lm loss value: 6.12E+00 | lm loss PPL: ...
TRAIN_LINE = re.compile(r" iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([\d.]+)"
                        r".*?lm loss: ([\d.E+-]+)")
VALID_LINE = re.compile(r"validation loss at iteration (\d+).*?lm loss value: ([\d.E+-]+)")


def read_log(run):
    """Return the logged steps of one run as a list of dicts (empty if the log is missing)."""
    rows = []
    try:
        lines = open(LOG_DIR + "/" + run + ".log", errors="replace").readlines()
    except FileNotFoundError:
        print("no log for run", run)
        return rows
    for line in lines:
        match = TRAIN_LINE.search(line)
        if match:
            rows.append({"run": run, "step": int(match.group(1)), "kind": "train",
                         "loss": float(match.group(3)), "ms_per_step": float(match.group(2))})
            continue
        match = VALID_LINE.search(line)
        if match:
            rows.append({"run": run, "step": int(match.group(1)), "kind": "validation",
                         "loss": float(match.group(2)), "ms_per_step": None})
    return rows


rows = read_log("mock") + read_log("train") + read_log("resume")
data = pd.DataFrame(rows)
data.to_csv(CSV, index=False)
print("wrote", CSV, "with", len(data), "rows")

# ----- Numbers for notes.md -----
train_steps = data[data.kind == "train"]
for run, steps in train_steps.groupby("run"):
    # The first steps of every run (also "resume", which starts at step 201) include start-up
    # work, so average only the steps after the run's first WARMUP_STEPS.
    steady = steps[steps.step > steps.step.min() + WARMUP_STEPS]
    print("{:7s} mean {:7.1f} ms/step over {} logged steps, last train loss {:.3f}".format(
        run, steady.ms_per_step.mean(), len(steady), steps.loss.iloc[-1]))

train = data[(data.run == "train") & (data.kind == "train")].set_index("step").loss
resume = data[(data.run == "resume") & (data.kind == "train")].set_index("step").loss
both = pd.concat({"train": train, "resume": resume}, axis=1).dropna()   # steps in both runs
difference = both.resume - both.train
if len(both):
    print("resume vs train, steps {}-{}: largest difference {:.4f} ({:.2%} of the loss)".format(
        both.index.min(), both.index.max(), difference.abs().max(),
        (difference.abs() / both.train).max()))

# ----- Plot -----
# Colours from the palette used in plot_nccl_tests.py (checked for colour-blind readers).
# Text stays grey; colour only marks which run a line belongs to.
TRAIN_COLOR, RESUME_COLOR = "#257de0", "#f47230"
TEXT, TEXT_2ND, GRID = "#191919", "#666666", "#e6e6e6"

fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.2]})

valid = data[(data.run == "train") & (data.kind == "validation")]
top.plot(train.index, train.values, color=TRAIN_COLOR, linewidth=2, label="train: training loss")
top.plot(valid.step, valid.loss, "o", color=TRAIN_COLOR, markersize=8,
         markeredgecolor="white", markeredgewidth=2, label="train: validation loss (held-back 2%)")
top.plot(resume.index, resume.values, color=RESUME_COLOR, linewidth=2, linestyle="--",
         label="resume: from step-200 checkpoint")
top.set_ylabel("loss (cross-entropy)", color=TEXT)
top.legend(frameon=False, labelcolor=TEXT)
top.set_title("GPT 1.3B on FineWeb-Edu, 2 nodes x 4 A100 (job {})".format(job), color=TEXT,
              loc="left")

# Bottom panel: if save + load are correct, resume repeats train's steps 201-400 almost exactly.
bottom.axhline(0, color=TEXT_2ND, linewidth=1)
bottom.plot(difference.index, difference.values, color=RESUME_COLOR, linewidth=2)
bottom.set_ylabel("resume - train", color=TEXT)
bottom.set_xlabel("training step (64 sequences x 2048 tokens = 131k tokens per step)", color=TEXT)

for ax in (top, bottom):
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_2ND)

fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
