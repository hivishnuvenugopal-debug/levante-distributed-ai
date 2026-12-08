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

## 5. MoE sweep: 6 of 8 runs died with "Stale file handle" (Triton cache on NFS) (2026-12-04)
- **Symptom (job 29495075, 4 nodes):** only the first two MoE layouts ran. The other six stopped within a minute with
  `OSError: [Errno 116] Stale file handle`, raised inside Triton's compiler while reading a cached kernel's metadata
  in `~/.triton/cache`.
- **Cause:** Transformer Engine's MoE token-sorting kernels are written in Triton, which compiles them on first use
  and caches the result, by default in the home directory. On Levante home is on NFS. 16 processes on 4 nodes write
  and read the same cache files at once; NFS does not keep such files consistent between nodes, so a file one node
  had replaced was still seen by another under its old handle. Which runs hit it depends on timing.
- **Fix:** `export TRITON_CACHE_DIR=/tmp/$USER-triton-$SLURM_JOB_ID` in `scripts/megatron_train.sbatch`: each node
  compiles into its own local `/tmp` (a few MB, a few seconds). Only the six failed layouts were rerun (job 29495733),
  all started cleanly.
- **Cost:** ~1.3 node-hours, partly wasted (the two good runs were kept).
- **Lesson:** anything that caches to `$HOME` (Triton, torch.compile/inductor, CUDA's JIT cache, HuggingFace) is a
  shared-file-system race on a multi-node job. Point caches at node-local storage before scaling out.

## 6. Communication that never overlapped: two default flags cost up to a third of each step (2026-12-06)
- **Symptom:** strong scaling fell to 79% (dense GPT 2.7B) and 62% (MoE) at 8 nodes (Days 7-8), with the network at
  line rate and no congestion (Day 9 NIC counters). The Day 10 time breakdown showed "hidden communication" = 0 in
  every run: the GPU computed, then stopped and waited for the data-parallel sync, every step (0.44 s of 3.21 s
  dense, 1.15 of 4.70 s MoE, 4 nodes).
- **Cause:** not the network, not the nodes: two Megatron flags. `overlap_grad_reduce` and `overlap_param_gather` are
  off by default (the run logs say so), so the gradient reduce-scatter waits for the whole backward pass and the
  weight all-gather for the optimizer, all on the compute stream. The trace showed one solid block of NCCL at the end
  of each step and one at the start, with nothing on the compute lane (`plots/day11_timeline_dense.png`, top).
- **Fix:** `--overlap-grad-reduce --overlap-param-gather` (`RUNS=variants`, `variant_args` in
  `scripts/megatron_train.sbatch`). The sync moves to its own CUDA stream, in ~50 buckets per step, during the last
  micro-batch's backward pass and the next forward pass (timelines, bottom).
- **Evidence (jobs 29524794, 29525006-29525008, same nodes before/after):** dense 1.09x (4 nodes) and 1.19x (8 nodes),
  efficiency 89 -> 97% and 79 -> 93%; MoE 1.21x and 1.49x, 81 -> 98% and 62 -> 93%. Dense loss identical; exposed
  sync 0.44 -> 0.08 s. MoE gained more than hidden time alone explains: without overlap every GPU also queued for
  the slowest one at the sync.
- **Lessons:** check a framework's defaults before blaming hardware: the expensive problem was a flag. A time
  breakdown with a "hidden" column finds this in minutes; step times and bandwidth tests cannot. Overlap matters
  most where communication matters most: few micro-batches per GPU (strong scaling) and big syncs (MoE experts).

## 7. Automatic resume worked, then waited 10 minutes for nothing: Slurm's requeue hold (2026-12-06)
- **Symptom:** the fault-injection run (job 29525979) did everything right: one node's ranks killed at step 65,
  Slurm ended the training step 6.7 s later, the job requeued itself 2.4 s after that, and the second attempt resumed
  exactly from the step-50 checkpoint. But between the requeue (11:13:42) and the second start (11:24:29) nothing
  happened: 645 s of the 825 s lost to the failure.
- **Cause:** Slurm holds a requeued job before it may start again (`Reason=BeginTime`, `EligibleTime` = requeue +
  10 min; seen first in the CPU test job 29525605). Not a Levante limit on resources: the 2 nodes were free (queue wait
  after the hold: 2 s).
- **Tried:** the owner may lift the hold (`scontrol update JobId=<id> StartTime=now`; `BeginTime=now` is refused): the
  test job restarted 5 s later. The fault job ran it right after `scontrol requeue`, but Slurm stops the attempt
  within a second of the requeue, before the next command, so the hold stayed (no "hold lifted" in
  `fault_events.txt`).
- **What it means:** with the hold, a failure costs ~13 min instead of ~3; for a job that fails every hour, goodput is
  capped near 76% whatever the checkpoint interval (`scripts/goodput.py`).
- **Ways around it (not yet tested):** restart inside the same allocation (a retry loop around `srun` in the job script,
  optionally with a spare node), or let a process outside the job (login node) lift the hold.
  **Lesson:** measure each part of a recovery; the slowest part was a scheduler default, not the GPUs or the filesystem.

## (minor) MoE model stopped at start-up: biases (2026-12-04)
- **Symptom (job 29493711):** all 8 MoE layouts failed at start-up. 7 with `bias_dropout_fusion is not supported in
  TEGroupedMLP when add_bias_linear=True`, TP2 EP2 with `Bias in Moe is only supported when ETP==1`.
- **Fix:** `--disable-bias-linear` for the MoE model (no biases in the linear layers, as in Mixtral; ~0.01% of the
  parameters). 0.5 node-hours. **Lesson:** a new model type gets one short smoke run before a whole sweep job.

## (minor) MoE allgather dispatcher: "num_out_tokens > 0, got 0" (2026-12-04)
- **Symptom (job 29495733):** both allgather layouts stopped in the first steps with `AssertionError: moe_permute
  (mask map) requires num_out_tokens > 0, got 0`.
- **Cause:** early in training the router is so uneven that a GPU's experts sometimes get no tokens at all. Transformer
  Engine's fused permute kernel (`--moe-permute-fusion`) does not accept an empty batch on the allgather path.
- **Fix:** the fused permute only with the alltoall dispatcher (`set_layout` in `scripts/megatron_train.sbatch`).
  Allgather EP4 then ran (job 29509562), 3.5% slower than alltoall.

## (minor) MoE on 1 node: out of memory although the estimate said 57 GB (2026-12-05)
- **Symptom (job 29505210):** both scaling runs on 1 node (EP4, MBS 4) ran out of memory on one GPU at 67 GiB allocated
  + ~12 GiB reserved and outside PyTorch. The same layout used 50 GiB on 4 nodes.
- **Cause:** on 1 node the expert weights have no data-parallel copy, so their optimizer state is not shared (~18
  instead of ~9 bytes per expert parameter, +15 GB). On top, uneven routing in the first steps puts many more tokens on
  some GPUs (dropless), and the estimator counts neither imbalance nor the reserved memory.
- **Fix:** the 1-node point ran at MBS 2 (job 29505474, 49.7 GiB). MBS 2 is 9% slower (measured at 4 nodes), noted
  with the scaling results. 0.1 node-hours.

## (minor) InfiniBand counters in the container: libibmad missing (2026-12-05)
- **Symptom (job 29518600):** every rank stopped within seconds: `The libibmad.so.5 library(ies) are not installed;
  they are required by network profiling capabilities`, from `nsys profile --nic-metrics` inside the container.
- **Cause:** the NGC container has nsys but not `libibmad` (InfiniBand management datagrams), which nsys needs to read
  the NIC counters. The host has it, which is why the Day 0 profiler check (host nsys) worked. Also, nsys 2026.5 takes
  `--nic-metrics=lf` instead of `true`. `nsys status --network` inside the container shows both.
- **Fix:** with `METRICS=1` the job copies the host's `libibmad.so.5` and `libibnetdisc.so.5` (~190 KB) to
  `deps/iblibs` and puts that folder on the library path of the nsys processes only. 0.01 node-hours.

## (minor) An apostrophe in a comment broke the job script (2026-12-05)
- **Symptom:** `bash -n scripts/megatron_train.sbatch`: `syntax error near unexpected token 'fi'`, right after adding
  a comment inside the `srun ... bash -c '...'` block.
- **Cause:** the code run on every rank is one single-quoted string; the word "communicator's" in a comment closed it.
- **Fix:** no apostrophes in that block (noted in a comment there). Caught by `bash -n` before submitting; no cost.
  **Lesson:** `bash -n` and `sbatch --test-only` after every edit of a job script.

## (minor) Sorting NCCL kernels by channel count worked once, then failed (2026-12-06)
- **Symptom:** in the MoE EP4 time breakdown (job 29524457) the GPU0 ranks showed 1.09 s of data-parallel sync per
  step, the GPU1/GPU2 ranks only the ReduceScatter: their expert-weight AllGather was missing from the sync and
  counted as token exchange instead.
- **Cause:** `scripts/time_breakdown.py` told the big weight AllGathers from the dispatcher's tiny token-count
  AllGathers by NCCL's channel count (1 channel = tiny). True in the Day 8 traces, but NCCL ran the expert-weight
  AllGather of GPU1/GPU2 (rings with GPUDirect RDMA) on 1 channel too. The channel count is NCCL's tuning choice, not
  what the kernel is.
- **Fix:** classify by position in the step: the AllGathers after the gradient ReduceScatter, until the next token
  exchange, are the weight sync. (A first attempt keyed on an "adam" kernel found none: the optimizer's name is only
  in an NVTX range.) Caught by checking each rank's sums against the raw kernel table; no GPU cost.
  **Lesson:** classify by what a kernel is and where it sits, and check per-rank totals against raw sums.

## (minor) ib0 has two IPv4 addresses: the 2-node vLLM server did not start (2026-12-07)
- **Symptom (job 29560029):** the 2-node serving smoke job stopped after 2 minutes: `ZMQError: No such device
  (addr='tcp://<address 1>\n<address 2>:0')`.
- **Cause:** on Levante GPU nodes `ip -4 addr show ib0` lists two IPv4 addresses. The script took the address with
  `ip ... | awk ... | cut ...` and so put both, joined by a newline, into `VLLM_HOST_IP`.
- **Fix:** `| head -n 1` (the first address is the one the other node reaches) in `ib0_address()` and in node 1's
  own lookup in `scripts/vllm_serve.sbatch`. Rerun 29561383 worked. Cost ~0.07 node-h.
  **Lesson:** print what a lookup returns before using it; a node can have more than one address on an interface.

## (minor) allreduce benchmark overflowed (2026-12-02)
- **Symptom:** the benchmark summed `torch.ones` in place 60 times, so values grew as world_size^60. That is `inf` in fp32 from 8 GPUs up.
- **Fix:** `ReduceOp.AVG` in the timed loop, so values stay 1.0 (kept in `scripts/allreduce.py`).

## (minor) Day 5 mock run stopped at start-up (2026-12-03)
- **Symptom (job 29469588):** the 50-step random-data run failed with an `AssertionError` in `OptimizerParamScheduler`.
- **Cause:** Megatron asserts that the warm-up steps (50) are fewer than the learning-rate decay steps (= training steps, 50).
- **Fix:** the mock run now takes 60 steps; the sweep's `SWEEP_ITERS` (60) is commented with the same rule. Cost ~3 min on
  2 nodes; the train and resume runs in the same job were not affected.
