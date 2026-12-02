# War stories

Running log of things that broke and how they were fixed (symptom → cause → fix → evidence).

## 1. 2-node NCCL crash: PXN + NCCL 2.26.2 (2026-12-02)
- **Symptom:** 1 node fine (busbw 180.6 GB/s). On 2 nodes every rank fails at the first collective: `graph/topo.h:234 NCCL WARN Could not find NET with id 0` → `ncclInternalError` (job 29441471).
- **Clue:** with `NCCL_DEBUG=INFO`, NCCL registers mlx5_0/mlx5_1 as net devices 0,1 and then *again* as 2,3 during communicator init. Runtime NCCL is 2.26.2 from the `pytorch/2.5.1` conda env, not the 2.25.1 that `torch.cuda.nccl.version()` reports at build time.
- **Isolation (job 29441523, one allocation, 6 srun steps):** both HCAs / autodetect / mlx5_0 only × eager or lazy PyTorch init all fail while PXN is on. Only `NCCL_PXN_DISABLE=1` passes (mlx5_0 only: busbw 35.9 GB/s, 64 MiB, ~3.3 ms per call).
- **Fix:** `NCCL_PXN_DISABLE=1` in `configs/nccl.env`. The old setup script had it already, without saying why. Cost: GPU0/GPU3 cannot route through the NIC-local GPU (see notes.md topology).
- **Follow-up (job 29441874, PXN off):** mlx5_0 only 3.32 ms, mlx5_1 only 3.29 ms, both 2.84 ms (twice), autodetect 2.83 ms per 64 MiB. Both ports are now the default.
- **NCCL 2.32.7 (preloaded into the module, job 29442555):** PXN no longer crashes. All cases took 6.7 ms, PXN on or off.
- **Same-leaf comparison (job 29442847, l50063+l50078 on isw50002, each case twice):** 2.26.2 PXN off 2.86/2.85 ms; 2.32.7 PXN on 2.79/2.83 ms; 2.32.7 PXN off 4.41/4.47 ms.
- **Outcome:** newer NCCL + PXN on matches the old setup (within ~2%, run-to-run noise); no real gain for this test. PXN off is now set only for the module's NCCL 2.26.2 (`launch.sbatch`, `env_module.sh`), not in `configs/nccl.env`.

## 2. Same test, 2.3x slower: nodes on different leaf switches (2026-12-02)
- **Symptom:** NCCL 2.32.7 looked 2.4x slower than 2.26.2 (6.7 ms vs 2.84 ms per 64 MiB, 2 nodes).
- **Check (job 29442806):** both versions back to back on the same nodes: 2.26.2 6.50 ms, 2.32.7 6.69 ms. The version was not the cause.
- **Cause:** placement. Fast runs had both nodes on one leaf switch (l50118+l50121 on isw50101: 2.84 ms). Slow runs crossed the spine (l50060 on isw50002, l50145 on isw50101: 6.5-6.7 ms). The spine links are shared with other jobs.
- **Fix for tests:** `sbatch --switches=1@01:00:00 ...` (same leaf; wait at most 1 h). The matrix log now prints each node's leaf switch. GPU leaves hold 9-11 nodes, so 16-node runs will always cross the spine: record placement with every scaling result.
- **Side note, explained by job 29442847:** with 2.32.7, PXN off also means `use ring PXN 0 GDR 0`: no GPUDirect RDMA on the rings, ~55% slower (4.4 vs 2.8 ms). PXN on gives `PXN 1 GDR 1`. 2.26.2 keeps `GDR 1` with PXN off.

## (minor) allreduce benchmark overflowed (2026-12-02)
- **Symptom:** the benchmark summed `torch.ones` in place 60 times, so values grew as world_size^60. That is `inf` in fp32 from 8 GPUs up.
- **Fix:** `ReduceOp.AVG` in the timed loop, so values stay 1.0 (kept in `scripts/allreduce.py`).
