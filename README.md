# levante-distributed-ai

Distributed GPU training and inference experiments on the DKRZ Levante GPU partition
(4 × NVIDIA A100-SXM4-80GB per node, 2 × HDR200 InfiniBand per node).

A 15-day study of distributed LLM training and serving: NCCL collectives on 1-16 nodes, Megatron-LM parallel
layouts and scaling (dense GPT 2.7B and an 8-expert MoE), per-rank traces and a time breakdown of each step, one
optimization (communication overlap), checkpointing and automatic recovery from a node failure, and serving an MoE
model with vLLM and SGLang on 1-2 nodes. About 35 GPU node-hours in total.

**Start with [WRITEUP.md](WRITEUP.md)** (one page, 4 plots). Main results:
- Ring collectives hold ~44 GB/s bus bandwidth from 2 to 16 nodes; all-to-all falls to ~10 GB/s.
- GPT 2.7B: pure data parallelism wins; 16 nodes keep 91% (weak) and 64% (strong) scaling efficiency, predicted
  within 2 points by a hand estimator (`scripts/estimate.py`).
- MoE: keep expert parallelism inside a node; its scaling limit is the expert-weight sync, not the token exchange.
- Overlapping the data-parallel sync with compute: 1.09-1.49x faster steps.
- Async checkpoints: 1.3 s stall instead of 26.5 s; a killed node is recovered unattended with identical losses.
- Serving: one server per node beats spanning two nodes; if a model must span nodes, TP inside, PP across.

Every number has a job id, a CSV in `results/` and a script that rebuilds it (see "Reproduce").
Problems met on the way: [war_stories.md](war_stories.md). System facts and full tables: [notes.md](notes.md).

## Requirements

- A Levante GPU allocation. Job scripts use `--partition=gpu --account=bm1233_gpu` (`bm1233` for CPU jobs):
  replace the account with yours, or pass `-A <account>` to `sbatch`.
- Exclude two known-bad nodes in every job: `--exclude=l50060,l50151` (war stories #2, #3).
- Software, downloaded once on a login node: NGC containers (`scripts/pull_container.sh 26.11`, `... 26.11 vllm`,
  `... 26.11 sglang`), Megatron-LM (`scripts/get_megatron.sh`), data and tokenizer (`scripts/get_data.sh`, then
  `scripts/tokenize.sbatch`), model weights for serving (`scripts/get_model.sh`). Large files go to
  `/scratch/<letter>/$USER` (Levante's layout); containers, data and `deps/` stay out of git.
- Login-node `python3` (3.6) runs the parse scripts and the estimator; plot scripts need matplotlib
  (`source scripts/env_module.sh`, then `python`).

## Layout

```
configs/nccl.env              NCCL settings shared by all launchers
scripts/allreduce.py          AllReduce correctness check + timing (commented, minimal)
scripts/launch.sbatch         Slurm launcher, one task per GPU, NUMA-aware CPU binding
scripts/inspect_node.sh       Records GPU/NIC/NUMA topology of a GPU node
scripts/env_module.sh         Environment for the Levante pytorch/2.5.1 module
scripts/pull_container.sh     Pulls an NGC PyTorch image to a Singularity .sif
scripts/get_nccl.sh           Downloads a newer NCCL build to preload into the module
scripts/experiments/          One-off checks: 2-node NCCL settings matrix, NCCL version comparison, FUSE check,
                              profiler permissions (profiler_check), Slurm requeue (requeue_check)
scripts/build_nccl_tests.sh   Builds NVIDIA nccl-tests against the module's NCCL (once, login node)
scripts/nccl_tests.sbatch     nccl-tests sweep (8 B - 8 GB) for all_reduce, all_gather, reduce_scatter, alltoall
scripts/parse_nccl_tests.py   Collects nccl-tests output into results/nccl_tests.csv
scripts/plot_nccl_tests.py    Bandwidth plot -> plots/nccl_busbw_vs_size.png
scripts/show_placement.sh     Prints each job node's leaf switch
scripts/container.sh          Unpacks the NGC container once per node; defines the command that enters it
scripts/get_megatron.sh       Megatron-LM core_v0.20.1 into deps/ (once, login node)
scripts/megatron_gpt.sbatch   1-node GPT 1.3B on random data, one run per TP size
scripts/estimate.py           Memory / communication / step-time estimate per parallel layout
scripts/get_data.sh           FineWeb-Edu files, GPT-2 tokenizer, missing Python packages (once, login node)
scripts/parquet_to_jsonl.py   Parquet files -> JSON lines for Megatron's tokenizer (used by tokenize.sbatch)
scripts/tokenize.sbatch       Tokenizes the corpus into Megatron's format on a CPU node
scripts/check_dataset.py      Checks the tokenized dataset: counts documents and tokens, decodes samples
scripts/megatron_train.sbatch Multi-node training on real data: mock / train / resume runs, parallelism sweeps
                              (dense and MoE), scaling runs; optional Nsight Systems kernel table per run
scripts/plot_loss.py          Loss curve + checkpoint-resume check -> plots/day5_loss.png
scripts/plot_scaling.py       Scaling runs (1-16 nodes), dense and/or MoE -> results/<name>.csv, plots/<name>.png
scripts/parse_sweep.py        Sweep logs -> results/day6_sweep.csv and a Markdown table
scripts/parse_moe_sweep.py    MoE sweep logs + kernel tables -> results/day8_moe_sweep.csv (token-exchange share)
scripts/parse_nccl_comms.py   NCCL start-up logs -> which communicator uses NVLink / InfiniBand (results/day9_communicators.csv)
scripts/export_sqlite.sh      Nsight Systems recordings -> SQLite, with the container's nsys (login node)
scripts/time_breakdown.py     SQLite traces -> compute / exposed communication / idle per step
                              (results/day10_breakdown.csv, plots/day10_time_breakdown.png)
scripts/parse_variants.py     Before/after runs (RUNS=variants) -> results/day11_overlap.csv
scripts/plot_timeline.py      One training step of one GPU, before vs after -> plots/day11_timeline_*.png
scripts/parse_ckpt.py         Checkpoint cost per save, lost time of a failure -> results/day12_*.csv
scripts/goodput.py            Goodput vs checkpoint interval, from the measured costs
scripts/get_model.sh          Qwen3-30B-A3B weights from HuggingFace to /scratch (once, login node)
scripts/vllm_serve.sbatch     LLM server (vLLM on 1 or 2 nodes, or SGLang) + load test at 1-256 concurrent users
scripts/parse_vllm_bench.py   Load-test results -> results/day13_serving.csv, results/day14_serving.csv
scripts/plot_serving.py       Throughput, time to first token, time per token vs users -> plots/day1[34]_serving.png
results/                     One CSV per result (see "Reproduce"); raw job output stays local (results/raw/, git-ignored)
results/topology/             Raw node topology output
plots/                        All plots
WRITEUP.md                    One-page summary of the study
notes.md                      System facts, topology, full result tables, estimator checks
war_stories.md                Problems found and how they were fixed
LICENSE                       MIT
```

## Reproduce

One-time setup (login node): see "Requirements". `X=--exclude=l50060,l50151` below. Job output goes to `logs/`, raw
results to `results/raw/<tool>/<jobid>/` (git-ignored); the parse and plot scripts turn those into `results/*.csv`
and `plots/*.png`. All committed CSVs and plots were rebuilt from the raw output with the commands below and came
out identical.

```bash
X=--exclude=l50060,l50151
# Day 1-3: node topology, AllReduce check, NCCL settings, nccl-tests on 2-16 nodes
sbatch scripts/inspect_node.sh                                    # -> results/topology/
sbatch -N2 $X scripts/launch.sbatch scripts/allreduce.py
sbatch $X scripts/experiments/nccl_2node_matrix.sbatch
for N in 2 4 8 16; do sbatch -N$N $X scripts/nccl_tests.sbatch; done
python3 scripts/parse_nccl_tests.py && python scripts/plot_nccl_tests.py
# Day 4: 1-node GPT 1.3B, one run per TP size; estimator
sbatch $X scripts/megatron_gpt.sbatch
python3 scripts/estimate.py
# Day 5: tokenize, 2-node training with checkpoint save + resume
sbatch scripts/tokenize.sbatch
sbatch $X scripts/megatron_train.sbatch && python scripts/plot_loss.py <jobid>
# Day 6: 10 parallel layouts of GPT 2.7B on 4 nodes
RUNS=sweep MODEL=gpt2.7b GBS=256 sbatch -N4 -t 01:30:00 $X scripts/megatron_train.sbatch
python3 scripts/parse_sweep.py <jobid>
# Day 7: scaling 1-16 nodes (strong: batch 256, weak: batch 64 x nodes)
for N in 1 2 4 8 16; do RUNS=scale MODEL=gpt2.7b sbatch -N$N -t 00:40:00 $X scripts/megatron_train.sbatch; done
python scripts/plot_scaling.py day7_scaling <5 job ids>
# Day 8: MoE layouts on 4 nodes, then MoE scaling (1 node needs MBS=2)
RUNS=moe_sweep MODEL=moe8x1.3b GBS=256 PROFILE=1 sbatch -N4 -t 01:30:00 $X scripts/megatron_train.sbatch
python3 scripts/parse_moe_sweep.py <jobid> [...]
for N in 2 4 8 16; do RUNS=scale MODEL=moe8x1.3b EP=4 sbatch -N$N -t 00:40:00 $X scripts/megatron_train.sbatch; done
RUNS=scale MODEL=moe8x1.3b EP=4 MBS=2 sbatch -N1 -t 00:40:00 $X scripts/megatron_train.sbatch
python scripts/plot_scaling.py day8_moe_vs_dense <5 dense ids> <5 MoE ids>
# Day 9: traces on every rank with GPU/NIC counters; communicator map
RUNS=scale SCALE_GBS=64 PROFILE=all METRICS=1 NCCL_LOG=1 MODEL=gpt2.7b sbatch -N1 -t 00:30:00 $X scripts/megatron_train.sbatch
#   (same with -N2 SCALE_GBS=128 and -N4 SCALE_GBS=256)
RUNS=scale SCALE_GBS=256 NCCL_LOG=1 MODEL=moe8x1.3b TP=2 PP=2 EP=2 sbatch -N4 -t 00:30:00 $X scripts/megatron_train.sbatch
python3 scripts/parse_nccl_comms.py <job>:scale_gbs64 <job>:scale_gbs128 <job>:scale_gbs256 <moe job>:scale_gbs256
# Day 10: MoE EP4 and EP8 traces, time breakdown (export the recordings to SQLite first)
RUNS=moe_sweep MODEL=moe8x1.3b GBS=256 MOE_CONFIGS="1,4,alltoall,4,dropless 1,8,alltoall,4,dropless" \
    PROFILE=all METRICS=1 NCCL_LOG=1 sbatch -N4 -t 00:40:00 $X scripts/megatron_train.sbatch
scripts/export_sqlite.sh <jobid>
python scripts/time_breakdown.py <job>:<run> [...]
# Day 11: overlap before/after (base / overlap / overlap_bf16), dense and MoE, 4 and 8 nodes
RUNS=variants GBS=256 PROFILE=all MODEL=gpt2.7b sbatch -N4 -t 00:40:00 $X scripts/megatron_train.sbatch
#   (same with MODEL=moe8x1.3b EP=4, and with -N8 without PROFILE=all)
python3 scripts/parse_variants.py <jobids>
python scripts/time_breakdown.py day11_breakdown <job>:var_base_gbs256 <job>:var_overlap_gbs256 [...]
python scripts/plot_timeline.py day11_timeline_dense "before: base (no overlap)=<job>:var_base_gbs256" \
    "after: --overlap-grad-reduce --overlap-param-gather=<job>:var_overlap_gbs256"
# Day 12: checkpoint cost, node failure with automatic resume, goodput
RUNS=ckpt OVERLAP=1 MODEL=gpt2.7b GBS=128 sbatch -N2 -t 00:45:00 $X scripts/megatron_train.sbatch
RUNS=fault OVERLAP=1 MODEL=gpt2.7b GBS=128 ITERS=150 CKPT_EVERY=25 sbatch -N2 -t 00:40:00 --requeue \
    --open-mode=append $X scripts/megatron_train.sbatch
python3 scripts/parse_ckpt.py ckpt <jobid> && python3 scripts/parse_ckpt.py fault <jobid> && python3 scripts/goodput.py
# Day 13-14: serving Qwen3-30B-A3B (1 node TP4/TP1; 2 nodes TP4+PP2/TP8; SGLang)
sbatch $X scripts/vllm_serve.sbatch
RUNS="tp4pp2 tp8" sbatch -N2 $X scripts/vllm_serve.sbatch
RUNS=sglang_tp4 sbatch -t 00:40:00 $X scripts/vllm_serve.sbatch
python3 scripts/parse_vllm_bench.py day13_serving <1-node job> && python scripts/plot_serving.py day13_serving
python3 scripts/parse_vllm_bench.py day14_serving <1-node job> <2-node job> <sglang job> && python scripts/plot_serving.py day14_serving
```

Which job made which result:

| Result | Jobs | Built by |
|---|---|---|
| `results/nccl_tests.csv`, `plots/nccl_busbw_vs_size.png` | 29443191-29444703 | `parse_nccl_tests.py`, `plot_nccl_tests.py` |
| `results/day5_loss.csv`, `plots/day5_loss.png` | 29469588 | `plot_loss.py` |
| `results/day6_sweep.csv` | 29470746 | `parse_sweep.py` |
| `results/day7_scaling.csv`, `plots/day7_scaling.png` | 29492014-29492018 | `plot_scaling.py` |
| `results/day8_moe_sweep.csv` | 29495075, 29495733, 29509562 | `parse_moe_sweep.py` |
| `results/day8_moe_vs_dense.csv`, `plots/day8_moe_vs_dense.png` | Day 7 + 29505474, 29505211-29505214 | `plot_scaling.py` |
| `results/day9_communicators.csv` | 29518651, 29518781, 29518782, 29518783 | `parse_nccl_comms.py` |
| `results/day10_breakdown.csv`, `plots/day10_time_breakdown.png` | 29518651, 29518781, 29518782, 29524457 | `time_breakdown.py` |
| `results/day10_communicators.csv` | 29524457 | `parse_nccl_comms.py` |
| `results/day11_overlap.csv` | 29524794, 29525006-29525008 | `parse_variants.py` |
| `results/day11_breakdown.csv`, `plots/day11_*.png` | 29524794, 29525007 | `time_breakdown.py`, `plot_timeline.py` |
| `results/day12_checkpoint.csv`, `results/day12_fault.csv` | 29525668, 29525979 | `parse_ckpt.py`, `goodput.py` |
| `results/day13_serving.csv`, `plots/day13_serving.png` | 29559165 | `parse_vllm_bench.py`, `plot_serving.py` |
| `results/day14_serving.csv`, `plots/day14_serving.png` | 29559165, 29565915, 29565916 | `parse_vllm_bench.py`, `plot_serving.py` |

Container instead of the module for the NCCL scripts: `SIF=containers/pytorch_26.11.sif sbatch ...`.

## Results

64 MiB float32 AllReduce, PyTorch 2.5.1 module (NCCL 2.32.7 rows: newer NCCL preloaded with `scripts/get_nccl.sh`):

| Setup | NCCL | Time per AllReduce |
|---|---|---|
| 1 node, 4 GPUs (NVLink) | 2.26.2 | 0.56 ms |
| 2 nodes, same leaf switch, one IB port, PXN off | 2.26.2 | 3.3 ms |
| 2 nodes, same leaf switch, both IB ports, PXN off | 2.26.2 | 2.85 ms |
| 2 nodes, same leaf switch, both IB ports, PXN on | 2.32.7 | 2.81 ms |
| 2 nodes, same leaf switch, both IB ports, PXN off | 2.32.7 | 4.4 ms |
| 2 nodes, different leaf switches (through the spine) | 2.26.2 | 2.82 ms |
| 2 nodes, one of them l50060 (faulty IB port, see war story #2) | either | 6.5 ms |

Findings:
- NCCL 2.26.2 crashes on 2 nodes with PXN enabled, so the module path sets `NCCL_PXN_DISABLE=1`. NCCL 2.32.7 works with PXN on; turning PXN off there also disables GPUDirect RDMA.
- Using both IB ports is about 15% faster than one.
- One node (l50060) has an InfiniBand port with receive errors; runs that include it are 2-2.5x slower. It is excluded from benchmarks.
- nccl-tests (8 GB messages): all_reduce/reduce_scatter/all_gather hold ~44 GB/s bus bandwidth from 2 to 16 nodes; alltoall falls from 17 to 10 GB/s. See `plots/nccl_busbw_vs_size.png`.
- Runtimes: the `pytorch/2.5.1` module (NCCL 2.26.2, PXN off) for the NCCL tests; the NGC 26.11 container
  (NCCL 2.32.6, PXN on) with Megatron-LM for training.

Megatron-LM, GPT 1.3B, global batch 64 x 2048 tokens:

| Setup | Time per step | TFLOP/s per GPU | Peak memory per GPU |
|---|---|---|---|
| 1 node, TP1 (random data) | 1.44 s | 187 | 26.0 GiB |
| 1 node, TP2 | 2.01 s | 135 | 14.9 GiB |
| 1 node, TP4 | 2.29 s | 118 | 9.3 GiB |
| 2 nodes, TP1 DP8, FineWeb-Edu | 0.90 s | 154 | 25.4 GiB |

- 2 nodes keep 82% of the 1-node speed per GPU; the rest is gradient/weight communication, not
  overlapped with compute in this run (Megatron's default; see "Optimization").
- Loss on real data falls from 11.2 to 5.97 in 400 steps; resuming from a checkpoint reproduces the run within 0.01%.
- Data loading costs nothing measurable: the same run on random tokens takes 0.896 s per step.

Megatron-LM, GPT 2.7B on 4 nodes (16 GPUs), global batch 256 x 2048 tokens, FineWeb-Edu (best and notable layouts;
all 10 in `results/day6_sweep.csv` and notes.md):

| Layout | Time per step | TFLOP/s per GPU | Peak memory per GPU |
|---|---|---|---|
| TP1 PP1 DP16 | 3.12 s | 177 | 42.0 GiB |
| TP1 PP2 DP8 | 3.48 s | 159 | 32.7 GiB |
| TP2 PP1 DP8 | 3.94 s | 140 | 22.0 GiB |
| TP1 DP16, full recompute | 3.98 s | 139 | 20.7 GiB |
| TP4 PP1 DP4 | 4.33 s | 128 | 12.0 GiB |
| TP8 (across 2 nodes) DP2 | 11.85 s | 47 | 7.0 GiB |

- A model that fits on one GPU trains fastest with pure data parallelism; tensor parallelism across nodes is 2.7x
  slower than within a node.

Scaling of that layout from 1 to 16 nodes (`plots/day7_scaling.png`):

| Nodes | Weak scaling (batch 64 x nodes): efficiency | Strong scaling (batch 256): efficiency |
|---|---|---|
| 2 | 92% | 95% |
| 4 | 91% | 89% |
| 8 | 91% | 79% |
| 16 | 91% | 64% |

- With the work per GPU fixed, 16 nodes keep 91% of the 1-node speed per GPU; the only loss is the gradient
  communication moving from NVLink to InfiniBand. With a fixed batch, that communication (not overlapped with
  compute in these runs; see "Optimization" below) becomes a third of the step at 16 nodes. The estimator
  predicted every efficiency within 2 points.

Mixture of Experts (GPT 1.3B shape, 8 experts, top-2, 7.0B parameters), 4 nodes, global batch 256 (all layouts in
`results/day8_moe_sweep.csv`):

| Layout | Time per step | Tokens/s per GPU | Token exchange share | Peak memory per GPU |
|---|---|---|---|---|
| EP4 (inside a node), alltoall, capacity 1.0 (drops tokens) | 3.75 s | 8,727 | 12% | 43.4 GiB |
| EP2, alltoall | 4.34 s | 7,546 | 18% | 58.6 GiB |
| EP4, alltoall | 4.79 s | 6,842 | 22% | 50.3 GiB |
| EP4, allgather | 4.96 s | 6,606 | 19% | 50.9 GiB |
| EP8 (across 2 nodes), alltoall | 6.99 s | 4,685 | 53% | 50.1 GiB |

EP4 alltoall (dropless) from 1 to 16 nodes, vs dense GPT 2.7B (`plots/day8_moe_vs_dense.png`):

| Nodes | MoE weak | Dense weak | MoE strong | Dense strong |
|---|---|---|---|---|
| 2 | 92% | 92% | 97% | 95% |
| 4 | 86% | 91% | 83% | 89% |
| 8 | 79% | 91% | 64% | 79% |
| 16 | 81% | 91% | 43% | 64% |

- Keep expert parallelism inside a node: across nodes, token exchange takes half the step.
- MoE scales worse than dense because of the data-parallel sync of the expert weights: copies of an expert sit on
  one GPU per node, so their gradients cross InfiniBand without being combined over NVLink first (1.35 s per step
  at 16 nodes vs 0.38 s for dense 2.7B). The 1-node MoE point ran at micro-batch 2 (MBS 4 did not fit), which makes
  the MoE efficiencies ~9% too high.

Traces (Nsight Systems on every rank, with GPU metrics and InfiniBand counters), GPT 2.7B, same work per GPU:

| Nodes | NCCL share of GPU time | InfiniBand bytes sent per node and step |
|---|---|---|
| 1 | 2.3% | - |
| 2 | 10.9% | 14.1 GB |
| 4 | 15.1% | 15.1 GB |

- The NIC counters match the ring model within 1.5%, and both ports run at their 25 GB/s line rate during the gradient
  sync, without congestion.
- Communicator map (`results/day9_communicators.csv`): TP and EP stay on NVLink; DP and PP use InfiniBand with
  GPUDirect RDMA, except in groups with one GPU per node, where the two GPUs without a nearby NIC (GPU0, GPU3) send
  through host memory.

Time breakdown from the traces (seconds per step, mean over ranks; "exposed" = communication with no compute running
at the same time), `plots/day10_time_breakdown.png`:

| Run (4 nodes unless noted) | Step | Compute | Exposed comm, inside node | Exposed comm, across nodes | Idle |
|---|---|---|---|---|---|
| GPT 2.7B, 1 node | 2.94 | 2.78 (95%) | 0.13 | 0 | 0.02 |
| GPT 2.7B, 2 nodes | 3.20 | 2.78 (87%) | 0 | 0.39 | 0.02 |
| GPT 2.7B | 3.26 | 2.78 (85%) | 0 | 0.46 | 0.03 |
| MoE, experts inside a node (EP4) | 5.06 | 2.32 (46%) | 1.32 | 1.25 | 0.17 |
| MoE, experts across 2 nodes (EP8) | 6.46 | 2.28 (35%) | 0 | 4.12 | 0.05 |

- No communication overlaps compute: all of it adds to the step (Megatron's gradient-sync overlap was off).
- Groups with one GPU per node: the rings without GPUDirect RDMA (GPU0, GPU3) take ~15% longer for the expert-weight
  sync (0.15-0.2 s per MoE step).

Optimization: overlap the data-parallel sync with compute (`--overlap-grad-reduce --overlap-param-gather`), global
batch 256, same nodes before and after (`plots/day11_timeline_dense.png`, `plots/day11_timeline_moe.png`):

| Model | Nodes | Step before | Step after | Speed-up | Scaling efficiency vs 1 node |
|---|---|---|---|---|---|
| GPT 2.7B | 4 | 3.13 s | 2.87 s | 1.09x | 89% -> 97% |
| GPT 2.7B | 8 | 1.77 s | 1.49 s | 1.19x | 79% -> 93% |
| MoE 8x1.3B, EP4 | 4 | 4.78 s | 3.96 s | 1.21x | 81% -> 98% |
| MoE 8x1.3B, EP4 | 8 | 3.12 s | 2.10 s | 1.49x | 62% -> 93% |

- The sync now runs during the backward and forward passes; for GPT 2.7B only 0.08 s of 0.44 s stays exposed.
- The gain grows with nodes (fewer micro-batches per GPU leave a longer window to hide the sync in), and is largest
  for MoE, whose expert-weight sync was the main scaling problem (Day 8). Sending gradients in bf16 adds 1-5%.

Resiliency, GPT 2.7B on 2 nodes, 35 GB checkpoints:

| | Result |
|---|---|
| Synchronous save | training stops 26.5 s per save |
| Asynchronous save (`--async-save`) | training stops 1.3 s per save; the write (32 s) runs in the background |
| Node failure at step 65 | job requeued itself, resumed from the step-50 checkpoint, same losses; 13.7 min lost |
| Of that | 10.75 min Slurm's requeue hold, 2.1 min start-up and checkpoint load, 40 s redone steps |
| Goodput, failure every 6 h | 95.3% with async saves every 82 steps (91.6% at best with sync) |

Serving Qwen3-30B-A3B (Mixture of Experts: 30.5B parameters, 3.3B per token) with vLLM on one node, bf16, prompts of
1024 tokens, answers of 256 tokens, C users each sending a new request when the last one is answered
(`plots/day13_serving.png`, all points in `results/day13_serving.csv`):

| Server | Users | Output tokens/s | Per GPU | Time to first token (median) | Time per output token (median) |
|---|---|---|---|---|---|
| TP4 (4 GPUs) | 1 | 196 | 49 | 66 ms | 4.9 ms |
| TP4 (4 GPUs) | 64 | 2,882 | 720 | 247 ms | 20.0 ms |
| TP4 (4 GPUs) | 256 | 4,280 | 1,070 | 350 ms | 57.2 ms |
| TP1 (1 GPU) | 1 | 130 | 130 | 73 ms | 7.4 ms |
| TP1 (1 GPU) | 64 | 1,377 | 1,377 | 500 ms | 44.7 ms |
| TP1 (1 GPU) | 256 | 1,512 | 1,512 | 22.9 s | 75.8 ms |

- One GPU holds the KV cache of ~110 requests (141,712 tokens, as estimated by hand); beyond that, requests wait and
  the time to first token grows from 0.5 s to 23 s. TP4 has room for 2.4M tokens and runs all 256 users at once.
- Per GPU, single-GPU servers produce more tokens (1,512 vs 1,070 tokens/s); TP4 answers each user faster.
- Decoding one token takes ~4 ms longer than reading the weights from memory alone would, on both layouts: a fixed
  cost per step, not communication. Serving uses ~11% of the GPUs' compute at most.
- Loading the weights straight from Lustre took 282 s; copying them to node memory first takes 5 s.

The same model and load across 2 nodes (8 GPUs; `plots/day14_serving.png`, `results/day14_serving.csv`):

| Server | Time per output token, 1 user | Output tokens/s, 256 users | Per GPU |
|---|---|---|---|
| TP4, 1 node | 4.9 ms | 4,280 | 1,070 |
| TP4 + PP2, 2 nodes | 5.1 ms | 6,558 | 820 |
| TP8, 2 nodes | 6.8 ms | 3,590 | 449 |
| 2 x TP4, one server per node (from 1-node TP4 at 128 users) | 4.9 ms | 7,910 | 989 |

- Splitting across nodes gives no faster answers. TP4 + PP2 reaches 83-90% of two independent servers under load;
  TP8 puts InfiniBand into every layer and is slower than one node with half the GPUs.
- A model that fits in one node is served best by one server per node. If it must span nodes: TP inside, PP across.
- TP8 stores each of the model's 4 KV heads twice, so it holds half the KV cache of TP4 + PP2 (2.7M vs 5.5M tokens).

SGLang vs vLLM, TP4 on one node: within 10% up to 64 users; at 256 users SGLang gives 5,862 vs 4,280 tokens/s with the
same decode step speed. SGLang runs prompts as separate prefill batches (time to first token 2.2 s vs 0.35 s, steady
token stream), vLLM mixes them into decode steps (fast first token, uneven stream). A design note on separating
prefill and decode onto different nodes (disaggregation) is in notes.md.

Details in [war_stories.md](war_stories.md) and [notes.md](notes.md).
