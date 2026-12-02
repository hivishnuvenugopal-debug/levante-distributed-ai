"""The simplest AllReduce example: every GPU adds its number, everyone gets the total.

Run with one Slurm task per GPU (the launcher sets MASTER_ADDR / MASTER_PORT):
    sbatch -N2 scripts/launch.sbatch scripts/allreduce.py
"""
import os
import time

import torch
import torch.distributed as dist

# 1. Who am I? Slurm starts one copy of this script per GPU and tells each copy:
rank = int(os.environ["SLURM_PROCID"])        # my id across ALL nodes: 0, 1, ..., world_size-1
world_size = int(os.environ["SLURM_NTASKS"])  # how many copies (GPUs) there are in total
local_rank = int(os.environ["SLURM_LOCALID"]) # my id on THIS node: 0..3 (Levante has 4 GPUs/node)

# 2. Use "my" GPU on this node.
torch.cuda.set_device(local_rank)

# 3. Join the group. NCCL is NVIDIA's library that moves data between GPUs
#    (NVLink inside a node, InfiniBand between nodes). All copies meet at MASTER_ADDR:MASTER_PORT.
dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

# 4. Correctness check: each GPU holds one number (its rank + 1).
#    all_reduce adds them up and puts the sum back on EVERY GPU.
#    With 8 GPUs: 1 + 2 + ... + 8 = 36 on every GPU.
x = torch.tensor([rank + 1.0], device="cuda")
dist.all_reduce(x, op=dist.ReduceOp.SUM)
expected = world_size * (world_size + 1) / 2
print(f"rank {rank} on {os.uname().nodename}, GPU {local_rank}: got {x.item():.0f}, expected {expected:.0f}")
assert x.item() == expected, "AllReduce gave the wrong sum"  # stop with an error if it is wrong

# 5. Speed check: AllReduce a big tensor (64 MiB of float32) a few times.
#    AVG instead of SUM so the values stay 1.0 and never overflow.
big = torch.ones(16 * 1024 * 1024, device="cuda")
for _ in range(5):                       # warm-up: the first calls set up connections
    dist.all_reduce(big, op=dist.ReduceOp.AVG)
torch.cuda.synchronize()                 # GPU work runs asynchronously: wait until it is done

steps = 20
start = time.perf_counter()
for _ in range(steps):
    dist.all_reduce(big, op=dist.ReduceOp.AVG)
torch.cuda.synchronize()
seconds = (time.perf_counter() - start) / steps

if rank == 0:                            # print the summary only once
    mib = big.numel() * big.element_size() / 2**20
    print(f"\n{world_size} GPUs, {mib:.0f} MiB per AllReduce: {seconds * 1000:.2f} ms each")

# 6. Leave the group cleanly.
dist.destroy_process_group()
