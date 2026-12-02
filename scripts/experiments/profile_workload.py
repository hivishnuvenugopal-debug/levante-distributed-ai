"""A tiny GPU workload to try the profilers on (no NCCL, one GPU).

It does a few matrix multiplications inside named NVTX ranges. NVTX ranges are labels
that show up as coloured bars on the Nsight Systems timeline, which is how we will later
mark "forward", "backward", ... in real training code.

    python scripts/experiments/profile_workload.py
"""
import torch

device = torch.device("cuda", 0)
a = torch.randn(4096, 4096, device=device)
b = torch.randn(4096, 4096, device=device)

# Warm-up: the first calls load GPU code and set up libraries, which we don't want to measure.
with torch.cuda.nvtx.range("warmup"):
    for _ in range(3):
        c = a @ b
    torch.cuda.synchronize()

# The part we want to see: 10 steps, each a labelled NVTX range.
for step in range(10):
    with torch.cuda.nvtx.range(f"step {step}"):
        c = a @ b                  # one matrix multiplication = one GPU kernel (GEMM)
        c = torch.relu(c)          # a second, small kernel
torch.cuda.synchronize()           # wait until the GPU has finished everything

print("workload done, result checksum:", float(c.sum()))
