# Training and serving LLMs on Levante's A100 nodes: what scales, what doesn't, and why

**Setup.** DKRZ Levante GPU partition: 4 × A100-SXM4-80GB per node, NVLink inside the node, 2 × HDR200 InfiniBand
per node (12.5 GB/s per GPU). Megatron-LM core 0.20.1 in the NGC PyTorch 26.11 container, FineWeb-Edu with the
GPT-2 tokenizer, vLLM 0.33 and SGLang for serving. About 35 GPU node-hours in total. Every number below has a job id,
a CSV in `results/` and a script that rebuilds it (README, "Reproduce").

## 1. The network sets the budget

![NCCL bus bandwidth](plots/nccl_busbw_vs_size.png)

Ring collectives (all-reduce, reduce-scatter, all-gather) hold ~44 GB/s bus bandwidth at large messages from 2 to
16 nodes, crossing leaf switches included. All-to-all falls from 17 to 10 GB/s. Two rules followed from this and
held for the rest of the study: rings across nodes are cheap and flat in node count; anything all-to-all across
nodes is expensive.

## 2. Dense training: data parallelism wins, and the estimator predicts it

A 10-layout sweep of GPT 2.7B on 4 nodes (16 GPUs, 0.5M tokens per step): pure data parallelism (TP1 PP1 DP16)
was fastest at 3.12 s per step, 177 TFLOP/s per GPU (57% MFU). Pipeline parallelism cost 12-23%, tensor
parallelism inside a node 26-39%, and TP8 across 2 nodes was 2.7x slower than TP4 inside one. A model that fits on one GPU should not
be split.

![Scaling, GPT 2.7B](plots/day7_scaling.png)

From 1 to 16 nodes, weak scaling (64 sequences per node) keeps **91%** efficiency, losing it once, when gradients
leave NVLink. Strong scaling (fixed batch of 256) falls to **64%**: compute per GPU halves with every doubling, the
~0.5 s of gradient sync and optimizer does not (Amdahl). A first-principles estimator (memory, ring traffic,
measured bandwidths; `scripts/estimate.py`) predicted every efficiency within 2 points. Its memory estimate runs
~6% low, all of it in activation-sized temporaries.

## 3. Mixture of Experts: the token exchange was not the problem

A 7.0B MoE (GPT 1.3B shape, 8 experts per layer, top-2; ~2.1B active per token):

- Expert parallelism must stay inside the NVLink domain. EP4 (one node) spends 22% of the step on token exchange;
  EP8 across 2 nodes spends 53%.
- Dropping tokens above a capacity factor of 1.0 makes the step 22% shorter than dropless: an untrained router is uneven and the
  busiest GPU sets the pace.

![MoE vs dense scaling](plots/day8_moe_vs_dense.png)

MoE strong scaling fell to 43% at 16 nodes (dense: 64%). The cause was the data-parallel sync of the **expert
weights**: each expert's copies sit on one GPU per node, so four rings per node share the node's two NICs, get ~11
GB/s each and cannot pre-reduce over NVLink. 1.35 s per step at 16 nodes vs 0.38 s for the dense model.

## 4. One optimization: overlap

Per-rank Nsight Systems traces showed zero communication overlapping compute in every run: Megatron's
`overlap_grad_reduce` and `overlap_param_gather` are off by default. Turning them on hid the sync behind the
backward and forward passes:

| Model | Nodes | Speed-up | Scaling efficiency |
|---|---|---|---|
| GPT 2.7B | 4 / 8 | 1.09x / 1.19x | 89 → 97% / 79 → 93% |
| MoE 8×1.3B, EP4 | 4 / 8 | 1.21x / 1.49x | 81 → 98% / 62 → 93% |

## 5. Failures

Asynchronous checkpointing cut the training stall per 35 GB save from 26.5 s to 1.3 s. A node killed mid-run
(`--requeue`, resume from the latest checkpoint) recovered unattended with identical losses, but lost 13.7 minutes,
10.75 of them in Slurm's fixed requeue hold, which the job cannot lift itself. Goodput at one failure per 6 h:
95.3% with async saves every 82 steps.

## 6. Serving an MoE model

Qwen3-30B-A3B (30.5B parameters, 3.3B active), bf16, 1024-token prompts, 256-token answers, 1-256 concurrent users.

![Serving, 1 vs 2 nodes](plots/day14_serving.png)

- On one node, TP4 serves 4,280 tokens/s at 256 users. A single GPU (TP1) produces more tokens per GPU (1,512 vs
  1,070) but fills its KV cache at ~110 requests, after which time to first token climbs to 23 s.
- Spanning two nodes buys capacity, not speed: TP4 + PP2 reaches 83-90% of two independent servers; TP8 puts
  InfiniBand into every layer and is slower than one node. Rule: one server per node; if a model must span nodes,
  TP inside, PP across.
- SGLang matches vLLM up to 64 users and gives 1.37x at 256 by batching prefills separately (slower first token,
  steadier stream).

## 7. Two war stories

**One slow node looked like a scaling wall.** 8 nodes reached 26 GB/s where 4 reached 44. Reruns on 16 nodes and
on other 8 nodes were fast; the one node common to the slow runs (l50151) capped every ring it joined at 58%, with
clean InfiniBand counters. *Benchmark nodes before trusting a scaling curve, and rerun any point that breaks the
trend on different nodes before explaining it.*

**The expensive problem was a flag.** Days of scaling analysis blamed the network for 79% (dense) and 62% (MoE)
efficiency at 8 nodes, while NIC counters showed line rate and no congestion. A time breakdown with a "hidden
communication" column showed zero overlap: the two default-off flags of section 4. *Read the trace, and check
the framework's defaults, before tuning hardware.*

## 8. What changes on Hopper and Blackwell

Per-GPU figures (dense, no sparsity; NVIDIA datasheets):

| | A100 (Levante) | H100 SXM | B200 |
|---|---|---|---|
| BF16 / FP8 TFLOP/s | 312 / - | 989 / 1,979 | 2,250 / 4,500 |
| HBM | 80 GB, 2.0 TB/s | 80 GB, 3.35 TB/s | 180 GB, 8 TB/s |
| NVLink domain | 4 GPUs | 8 GPUs | 8 (HGX), 72 (GB200 NVL72) |
| Network per GPU | 12.5 GB/s | typically 50 GB/s (one 400 Gb/s NIC each) | 50-100 GB/s |

- **Compute outgrows the network.** Our dense step at 4 nodes was 2.78 s compute + 0.46 s sync. At the same MFU,
  H100 bf16 makes that ~0.9 s + ~0.12 s; FP8 roughly halves the compute again while gradients stay bf16/fp32, so
  the sync share doubles. Overlap goes from a 1.1-1.5x win to a requirement.
- **One NIC per GPU removes the MoE problem of section 3**: each expert-DP ring gets a full NIC instead of a
  quarter of two.
- **Bigger NVLink domains move every "inside a node" rule.** The limit TP × EP ≤ 4 becomes 8, or 72 on NVL72:
  EP8 runs on NVLink, and TP8 serving, the loser on Day 14, becomes the natural layout for a model of this size.
- **More memory changes which layouts fit.** A 7B model needs full recompute or a smaller micro-batch to train
  data-parallel on 80 GB; at 180 GB it fits plainly, and pure DP stays the answer for longer.

## Takeaways

1. Measure the network first; one bad node or port changes every later conclusion.
2. A model that fits on one GPU trains fastest with data parallelism; split it only when memory forces you to, and
   keep TP and EP inside the NVLink domain.
3. A hand estimator built on ring traffic and measured bandwidths is accurate to a few percent and tells you
   *why*, which a sweep alone does not.
4. Turn on communication overlap; check framework defaults before blaming hardware.
5. For serving, replicate per node rather than span nodes, unless the model does not fit.
