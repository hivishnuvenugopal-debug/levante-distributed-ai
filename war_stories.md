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

## 2. Same test, 2.3x slower: bad port on l50060 (first blamed on leaf switches) (2026-12-02)
- **Symptom:** NCCL 2.32.7 looked 2.4x slower than 2.26.2 (6.7 ms vs 2.84 ms per 64 MiB, 2 nodes).
- **Check (job 29442806):** both versions back to back on the same nodes: 2.26.2 6.50 ms, 2.32.7 6.69 ms. The version was not the cause.
- **First explanation (placement):** fast runs had both nodes on one leaf switch (l50118+l50121 on isw50101: 2.84 ms). Slow runs crossed the spine (l50060 on isw50002, l50145 on isw50101: 6.5-6.7 ms).
- **Revised (nccl-tests, job 29443271):** 4 nodes on ONE leaf (l50060, l50063, l50075, l50078) were also slow: all_reduce busbw 18 GB/s vs 44 GB/s on 2 nodes. The common factor in every slow run is **l50060**. Its `mlx5_1` port showed `port_rcv_errors`=549, rising to 550 during the run, plus 2 `port_xmit_discards`. Every other port read 0. Receive errors force retransmissions, slowing any NCCL ring through that node.
- **How it was read:** compute nodes refuse ssh, so a tiny extra step ran inside the job: `srun --jobid=<job> --overlap ... cat /sys/class/infiniband/*/ports/1/counters/port_rcv_errors`.
- **Spine ruled out (job 29443422):** l50063 (isw50002) + l50118 (isw50101), two nodes that were fast before, on different leaves. Large messages are within 1% of the same-leaf pair (all_reduce 8 GB: 43.8 vs 44.2 GB/s). 1 MB messages are 6-12% slower (one extra switch hop). So l50060 caused the slowdown, not the spine.
- **Confirmed (job 29443421):** 4 nodes without l50060 (3 on isw50002 + 1 on isw50102, so also across the spine) reach 43.8 GB/s all_reduce busbw, the same as 2 nodes. alltoall was 12.4 GB/s with and without l50060, so the bad port only slowed the ring collectives.
- **Fix:** exclude the node (`sbatch --exclude=l50060 ...`) and report the port to DKRZ support. `--switches=1` is not needed; keep recording placement with every result.
- **Side note, explained by job 29442847:** with 2.32.7, PXN off also means `use ring PXN 0 GDR 0`: no GPUDirect RDMA on the rings, ~55% slower (4.4 vs 2.8 ms). PXN on gives `PXN 1 GDR 1`. 2.26.2 keeps `GDR 1` with PXN off.

## 3. 8 nodes looked 42% slower than 4: slow node l50151, not scale (2026-12-02/03)
- **Symptom (job 29443272):** ring collectives (all_reduce, reduce_scatter, all_gather) reached ~26 GB/s busbw at 8 GB on 8 nodes, vs ~44 GB/s on 2 and 4 nodes. alltoall 8.8 GB/s.
- **Suspected first:** leaf-to-spine links shared by many streams, another faulty port, or PXN off hurting at scale.
- **16 nodes (job 29443273, 3 leaf switches):** ~44 GB/s again (all_reduce 43.7). All 32 IB ports read 0 errors at the start. So it is not scale or the spine.
- **8-node rerun (job 29444639, 2 leaf switches):** 43.5 GB/s all_reduce, alltoall 10.4. All 16 ports clean.
- **Which node:** the slow run used l50063, l50075, l50078, l50118, l50121, l50151, l50154, l50157. All but **l50151** were in one of the two fast runs. So l50151 was the prime suspect. Its counters could not be read: the job had ended (counters can only be read through a running job on that node).
- **Confirmed (job 29444703, 2026-12-03):** l50151 + l50154 (l50154 was fast in the rerun) reach 25.8 GB/s all_reduce / reduce_scatter / all_gather and 13.0 GB/s alltoall at 8 GB, vs 44 and 17 GB/s for good pairs (jobs 29443213, 29443422). Same ~26 GB/s as the slow 8-node run: one slow node caps the whole ring.
- **Different from l50060:** all IB counters on l50151 stayed at 0 during the whole run (read every 30 s, `results/raw/ib-counters/29444703.txt`), both links at 200 Gb/s, all results correct. So no bad cable/port; something caps it at ~58% (possible: degraded PCIe link to NIC or GPU, or no GPUDirect RDMA on that node). Not diagnosed further.
- **Fix:** `--exclude=l50060,l50151` for all jobs; report l50151 to DKRZ support together with l50060.
- **Lesson:** a single run per node count is not enough; a result that breaks the trend gets rerun on other nodes before it is explained.

## 4. Tokenizing on a CPU node: Megatron needs a GPU driver to import (2026-12-03)
- **Symptom (job 29469504):** the parquet -> JSON-lines step worked, then `tools/preprocess_data.py` died at import:
  `OSError: libcuda.so.1: cannot open shared object file`, raised from `import transformer_engine`.
- **Cause:** importing `megatron.core` imports Transformer Engine (TE), and TE loads the GPU driver library libcuda.
  On GPU nodes `singularity --nv` provides it; CPU nodes have no driver. `megatron/core/utils.py` catches only
  `ImportError`, not this `OSError`.
- **First idea, failed:** a fake `transformer_engine` package that raises `ImportError`. Megatron imports TE a second
  time without a `try` (`tensor_parallel/random.py`), so that only moved the crash.
- **Fix:** CUDA's stub libcuda (`/usr/local/cuda/lib64/stubs/libcuda.so`, shipped for building on machines without GPUs),
  linked as `libcuda.so.1` into a folder on `LD_LIBRARY_PATH`, only in the CPU job. It loads, and every GPU call answers
  "no GPU". Tested on 1,000 documents on the login node, then job 29469587 tokenized all 1.46M documents in 7 min.
- **Also found on the way:** the container lacks `transformers` / `huggingface_hub`, which Megatron's GPT-2 tokenizer
  needs (installed to `deps/pylibs`, `scripts/get_data.sh`). The dependent training job was cancelled by Slurm when
  the tokenize job failed (`afterok`), so it cost no GPU time.
- **Lesson:** dry-run the exact command on a small sample on a machine like the target (here: no GPU) before the full job;
  the login node has no GPU either, so it is a free test bed for CPU-only steps.

## (minor) allreduce benchmark overflowed (2026-12-02)
- **Symptom:** the benchmark summed `torch.ones` in place 60 times, so values grew as world_size^60. That is `inf` in fp32 from 8 GPUs up.
- **Fix:** `ReduceOp.AVG` in the timed loop, so values stay 1.0 (kept in `scripts/allreduce.py`).

## (minor) Day 5 mock run stopped at start-up (2026-12-03)
- **Symptom (job 29469588):** the 50-step random-data run failed with an `AssertionError` in `OptimizerParamScheduler`.
- **Cause:** Megatron asserts that the warm-up steps (50) are fewer than the learning-rate decay steps (= training steps, 50).
- **Fix:** the mock run now takes 60 steps; the sweep's `SWEEP_ITERS` (60) is commented with the same rule. Cost ~3 min on
  2 nodes; the train and resume runs in the same job were not affected.
