# levante-distributed-ai

Distributed GPU training and inference experiments on the DKRZ Levante GPU partition
(4 × NVIDIA A100-SXM4-80GB per node, 2 × HDR200 InfiniBand per node).

Done: environment, NCCL tests on 1-16 nodes, Megatron-LM in the NGC container (1-node GPT 1.3B),
memory/communication estimator, real data (FineWeb-Edu, GPT-2 tokenizer) and a first 2-node training run
with checkpoint save/resume, a 10-layout parallelism sweep of GPT 2.7B on 4 nodes, scaling from 1 to 16 nodes,
a Mixture-of-Experts model (expert-parallel sweep, scaling vs dense), Nsight Systems traces on every rank with GPU and
InfiniBand counters, a map of NCCL communicators to transports, and a breakdown of each step into compute and
exposed communication from the traces, and one optimization: overlapping the data-parallel sync with compute
(1.09-1.49x faster steps), checkpoint cost (sync vs async), a node failure with automatic resume, and goodput;
serving a Mixture-of-Experts model (Qwen3-30B-A3B) with vLLM on one node under load, then across 2 nodes
(TP4 + PP2 vs TP8 vs one server per node), and vLLM vs SGLang.
Next: lessons, then remaining open questions in notes.md.

## Layout

```
configs/nccl.env              NCCL settings shared by all launchers
scripts/allreduce.py          AllReduce correctness check + timing (commented, minimal)
scripts/launch.sbatch         Slurm launcher, one task per GPU, NUMA-aware CPU binding
scripts/inspect_node.sh       Records GPU/NIC/NUMA topology of a GPU node
scripts/env_module.sh         Environment for the Levante pytorch/2.5.1 module
scripts/pull_container.sh     Pulls an NGC PyTorch image to a Singularity .sif
scripts/get_nccl.sh           Downloads a newer NCCL build to preload into the module
scripts/experiments/          2-node NCCL settings matrix, NCCL version comparison, FUSE check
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
scripts/tokenize.sbatch       Tokenizes the corpus into Megatron's format on a CPU node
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
results/topology/             Raw node topology output
notes.md                      System facts, topology, open questions
war_stories.md                Problems found and how they were fixed
```

## Running

```bash
sbatch scripts/inspect_node.sh                                    # node topology -> results/topology/
sbatch -N1 scripts/launch.sbatch scripts/allreduce.py             # 1 node, 4 GPUs
sbatch -N2 scripts/launch.sbatch scripts/allreduce.py             # 2 nodes, 8 GPUs
sbatch --exclude=l50060 scripts/experiments/nccl_2node_matrix.sbatch  # NCCL settings comparison
sbatch -N8 --exclude=l50060,l50151 scripts/nccl_tests.sbatch    # nccl-tests sweep on 8 nodes
python3 scripts/parse_nccl_tests.py && python scripts/plot_nccl_tests.py
scripts/get_megatron.sh && scripts/get_data.sh                    # once, login node
sbatch scripts/tokenize.sbatch                                    # CPU node -> data/
sbatch --exclude=l50060,l50151 scripts/megatron_train.sbatch      # 2 nodes: train + resume
python scripts/plot_loss.py <jobid>
scripts/pull_container.sh 26.11 vllm && scripts/get_model.sh     # once, login node
sbatch --exclude=l50060,l50151 scripts/vllm_serve.sbatch         # 1 node: serving load test
python3 scripts/parse_vllm_bench.py day13_serving <jobid> && python scripts/plot_serving.py day13_serving
RUNS="tp4pp2 tp8" sbatch -N2 --exclude=l50060,l50151 scripts/vllm_serve.sbatch   # 2 nodes
scripts/pull_container.sh 26.11 sglang                                          # once, login node
RUNS=sglang_tp4 sbatch --exclude=l50060,l50151 scripts/vllm_serve.sbatch        # 1 node, SGLang
python3 scripts/parse_vllm_bench.py day14_serving <day13 job> <2-node job> <sglang job>
python scripts/plot_serving.py day14_serving
```

Container instead of the module: `scripts/pull_container.sh 26.11` on a login node, then
`SIF=containers/pytorch_26.11.sif sbatch ...`. Logs go to `logs/`.

## Results so far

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

Findings so far:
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

- 2 nodes keep 82% of the 1-node speed per GPU; the rest is gradient/weight communication that is not overlapped yet.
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
  communication moving from NVLink to InfiniBand. With a fixed batch, that communication (not yet overlapped with
  compute) becomes a third of the step at 16 nodes. The estimator predicted every efficiency within 2 points.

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
