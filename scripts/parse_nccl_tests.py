"""Collect the output of all nccl-tests runs into one CSV table.

Input  (one folder per Slurm job, written by scripts/nccl_tests.sbatch):
    results/raw/nccl-tests/<jobid>/placement.txt      job id, node/GPU count, leaf switch per node
    results/raw/nccl-tests/<jobid>/<collective>.txt   nccl-tests output, e.g. all_reduce.txt
Output:
    results/nccl_tests.csv   one row per (job, collective, message size)

Run:  python scripts/parse_nccl_tests.py
"""
import csv
import glob
import os
import re

RAW_DIR = "results/raw/nccl-tests"
OUT_CSV = "results/nccl_tests.csv"

rows = []

# One folder per job.
for job_dir in sorted(glob.glob(f"{RAW_DIR}/*/")):

    # --- placement.txt: first line "job=29443191 nodes=1 gpus=4 date=...", then "node l50075 leaf=isw50002"
    placement = open(os.path.join(job_dir, "placement.txt")).read()
    job = re.search(r"job=(\d+)", placement).group(1)
    nodes = int(re.search(r"nodes=(\d+)", placement).group(1))
    gpus = int(re.search(r"gpus=(\d+)", placement).group(1))
    leaf_switches = sorted(set(re.findall(r"leaf=(\S+)", placement)))

    # --- one output file per collective
    for path in sorted(glob.glob(os.path.join(job_dir, "*.txt"))):
        collective = os.path.splitext(os.path.basename(path))[0]   # "all_reduce.txt" -> "all_reduce"
        if collective == "placement":
            continue

        nccl_version = "?"
        for line in open(path):
            # The first line names the NCCL library that was actually loaded:
            #   # nccl-tests version 2.22.0 (826b3e6) nccl-headers=22602 nccl-library=22602
            # 22602 means 2.26.2 (major*10000 + minor*100 + patch).
            found = re.search(r"nccl-library=(\d+)", line)
            if found:
                code = int(found.group(1))
                nccl_version = f"{code // 10000}.{code // 100 % 100}.{code % 100}"

            # A result line looks like (out-of-place numbers come first, then in-place):
            #   size  count  type  redop  root  time  algbw  busbw  #wrong  time  algbw  busbw  #wrong
            #   67108864  16777216  float  sum  -1  550.87  121.82  182.74  0  ...
            # Header and comment lines start with "#", so we keep only lines starting with a number.
            fields = line.split()
            if len(fields) < 9 or not fields[0].isdigit():
                continue
            size_bytes = int(fields[0])
            if size_bytes == 0:          # tiny all_gather sizes are rounded down to 0: not a real test
                continue

            rows.append({
                "job": job,
                "nodes": nodes,
                "gpus": gpus,
                "nccl": nccl_version,
                "leaf_switches": " ".join(leaf_switches),
                "same_leaf": len(leaf_switches) == 1,     # all nodes on one leaf switch?
                "collective": collective,
                "bytes": size_bytes,
                "time_us": float(fields[5]),     # time per operation, microseconds (out-of-place)
                "algbw_gbs": float(fields[6]),   # bytes / time
                "busbw_gbs": float(fields[7]),   # algbw scaled so different collectives compare fairly
                "wrong_values": fields[8],       # 0 = correct; "N/A" when run with CHECK=0
            })

with open(OUT_CSV, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"{OUT_CSV}: {len(rows)} rows from {len(glob.glob(f'{RAW_DIR}/*/'))} jobs")
