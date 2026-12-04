# Notes

## Levante limits (checked 2026-12-02 from a login node)

| Item | Value | Effect |
|---|---|---|
| GPU nodes | 63 in `gpu`: 59 × 4×A100-80GB (`a100_80`), 4 × 4×A100-40GB (`a100_40`); 256 CPUs, ~515 GB RAM each | Request `--gpus-per-node=a100_80:4`. 4 GPUs/node, so TP>4 always crosses nodes |
| Wall time | 12 h max; no MaxNodes limit | 16-node runs are allowed; queue wait is the risk |
| Account | GPU jobs: `--account=bm1233_gpu` | `bm1233` is the CPU account |
| Billing | GPU weight 64, CPU 1.0: 1 node-h = 4×64 + 256 = 512 units | ~150 node-h ≈ 77k units |
| Containers | no apptainer; `module load singularity/3.8.5-gcc-11.2.0` | old release: test `--nv` early |
| /work | filesystem ~99% full (~16 TB free) | keep .sif + caches small; cache on /scratch |
| Login-node NICs | mlx5_0 = 25G Ethernet, mlx5_1 = Ethernet (down), mlx5_2 = HDR IB 100G | GPU nodes may differ: see `results/topology/` |
| Module PyTorch | `pytorch/2.5.1`: torch 2.5.1, CUDA 12.6, NCCL 2.25.1, no MPI backend | fine for smoke tests; Megatron work uses the NGC container |

## GPU node topology (l50024, a100_80, job 29441307, 2026-12-02)

Raw output: `results/topology/l50024.txt`.

```
            socket 0 (NUMA 0-3)                     socket 1 (NUMA 4-7)
   NUMA1: cpus 16-31,144-159           NUMA3: 48-63     NUMA5: 80-95      NUMA7: cpus 112-127,240-255
   [mlx5_0 ib0 HDR200]--PIX--[GPU1]    [GPU0]           [GPU3]    [GPU2]--PIX--[mlx5_1 ib1 HDR200]
                               \__________\_______NVLink all-to-all_____/________/
                                   NV4 per pair = 4 links x 25 GB/s = 100 GB/s per direction
```

| Item | Value |
|---|---|
| GPUs | 4 × A100-SXM4-80GB, 12 NVLink3 links each (300 GB/s per direction per GPU), all pairs NV4 |
| Driver | 580.178.04, CUDA 13.0. Any NGC container with CUDA 12.x or 13.x runs natively |
| NICs | mlx5_0 (ib0) + mlx5_1 (ib1), both InfiniBand 4X HDR 200 Gb/s, so 2 × 25 GB/s per node |
| GPU → NUMA | GPU0→3, GPU1→1, GPU2→7, GPU3→5 (matches Slurm GRES sockets 1,3,5,7) |
| GPU ↔ NIC | GPU1–mlx5_0 PIX, GPU2–mlx5_1 PIX; GPU0 and GPU3 are SYS to both NICs |
| GPUDirect RDMA | `nvidia_peermem` and `gdrdrv` loaded |
| CPU | 2 × EPYC 7763, 64 cores each, SMT 2, 8 NUMA domains of 16 cores |
| Missing on node | `ibv_devinfo` (rdma-core tools not installed; sysfs was used instead) |

What follows from this:
- **`NCCL_IB_HCA=mlx5_0:1` (old setup script) uses one of the two HDR ports**, which costs ~15%: 3.3 ms vs 2.84 ms per 64 MiB AllReduce on 2 nodes with both ports (job 29441874). `configs/nccl.env` now lists both.
- **Only 2 of 4 GPUs have a local NIC.** PXN would route GPU0/GPU3 over NVLink to GPU1/GPU2. PXN crashes the module's NCCL 2.26.2 on 2 nodes, so the module path sets `NCCL_PXN_DISABLE=1`. With NCCL 2.32.x, PXN must stay on: turning it off also disables GPUDirect RDMA (war stories #1, #2).
- **CPU binding:** `launch.sbatch` binds local rank i to NUMA domain [3,1,7,5][i] (`--cpu-bind=map_ldom`). The previous block binding put rank 1 (GPU1, NUMA1) on the wrong socket.
- **Reading 2-node busbw:** the nccl-tests busbw formula 2(n-1)/n assumes a flat ring over all 8 GPUs. NCCL actually keeps most traffic on NVLink, so busbw can exceed one NIC's 25 GB/s (mlx5_0 only gave 35.9 GB/s). Compare settings against each other, not against the NIC line rate.

## Network placement (from `scontrol show topology`)
- GPU nodes sit on 6 leaf switches (isw50000-50002, isw50100-50102), 9-11 nodes each, joined by spine isw50105.
- 2-node AllReduce of 64 MiB: 2.84 ms on good nodes. The 6.5 ms runs all included **l50060**, whose `mlx5_1` port logs receive errors (war story #2). Exclude it with `--exclude=l50060`; also exclude l50151, which is slow without port errors (war story #3). Crossing the spine costs <1% for large messages and 6-12% at 1 MB (job 29443422), so `--switches=1` is not needed. Still log the leaf switches.

## Decision (2026-12-02): runtime for the next steps
- Use the Levante `pytorch/2.5.1` module with its NCCL 2.26.2 (PXN off, both IB ports).
  NCCL 2.32.7 with PXN on was not faster (2.81 vs 2.85 ms per 64 MiB, same leaf; job 29442847).
- Keep `containers/pytorch_26.11.sif` (PyTorch 2.15, CUDA 13.5, NCCL 2.32.6) for later, e.g. when Megatron-LM or
  Transformer Engine need it. Running it needs a once-per-node unpack (Singularity 3.8 here cannot mount .sif).
- **Update 2026-12-03:** training (Megatron-LM, from Day 4) uses the container, see the next section.
  nccl-tests and `allreduce.py` results above stay the baseline: both NCCL versions gave the same speed.

## Training stack: container + Megatron-LM (2026-12-03)

| Part | Version | Where |
|---|---|---|
| Container | NGC PyTorch 26.11: PyTorch 2.15, CUDA 13.5, NCCL 2.32.6, Transformer Engine 2.21, Apex, Python 3.12 | `containers/pytorch_26.11.sif` (9.9 GB, git-ignored) |
| Megatron-LM | tag `core_v0.20.1` (2026-11-19, last release before the container; needs modelopt >= 0.47, container has 0.47.1) | `deps/Megatron-LM` (96 MB, git-ignored), from `scripts/get_megatron.sh` |
| Not in the module | Megatron, Transformer Engine, Apex, FlashAttention are all missing from `pytorch/2.5.1` | reason for the container |

How a training job runs (`scripts/megatron_gpt.sbatch`, container steps in `scripts/container.sh`):

```
 LOGIN NODE (once)                                  SHARED LUSTRE: /work (repo)
 ─────────────────                                  ───────────────────────────
 scripts/get_megatron.sh ──── git clone ─────────►  deps/Megatron-LM/            (Python code + compiled
   └─ make helpers_cpp (inside the container)                                    C++ data helper)
 scripts/pull_container.sh ── singularity pull ──►  containers/pytorch_26.11.sif (9.9 GB, read-only)
 sbatch scripts/megatron_gpt.sbatch                 results/raw/megatron/<job>/tp<N>.log  (output)
                                                              ▲            │
 GPU NODE (per job, repeated on every node)                   │ writes     │ reads .sif + Megatron code
 ──────────────────────────────────────────                   │            ▼
 step 1  srun, 1 task per node                       ┌──────────────────────────────────────────────┐
         singularity build --sandbox  .sif ────────► │ /tmp/$USER-pytorch-<job>/  (25 GB unpacked)    │
         ~1 min, once per node                       │ /tmp is RAM (tmpfs): uses 25 of 512 GB         │
                                                     └──────────────────────────────────────────────┘
 step 2  srun, 4 tasks per node, --cpu-bind=map_ldom:3,1,7,5                  │ all 4 tasks start
         each task: singularity exec --nv -B /work,/scratch <sandbox>         │ from it in ~3 s
                    RANK=SLURM_PROCID  WORLD_SIZE=SLURM_NTASKS  LOCAL_RANK=SLURM_LOCALID
                    python pretrain_gpt.py   (PYTHONPATH=deps/Megatron-LM, PYTHONNOUSERSITE=1)
         ┌────────────────┬────────────────┬────────────────┬────────────────┐
         │ rank 0         │ rank 1         │ rank 2         │ rank 3         │  local rank = GPU
         │ CPUs NUMA 3    │ CPUs NUMA 1    │ CPUs NUMA 7    │ CPUs NUMA 5    │
         │ GPU0           │ GPU1           │ GPU2           │ GPU3           │
         └───────┬────────┴───────┬────────┴───────┬────────┴───────┬────────┘
                 └──── NVLink (NV4 every pair): TP and same-node traffic ───┘
                                  │ GPU1 ── mlx5_0     GPU2 ── mlx5_1   (PIX)
                                  ▼ NCCL 2.32.6 in the container: PXN on (GPU0/GPU3 send via GPU1/GPU2),
                   InfiniBand HDR200 x 2 ── to the other nodes (DP / PP traffic from 2 nodes up)
 step 3  srun, 1 task per node: rm -rf the sandbox (frees the 25 GB of RAM)
```

How Megatron places the 4 ranks of one node into groups (rank order tp-cp-ep-dp-pp: TP groups are
consecutive ranks, so they always sit on one node and use NVLink):

| TP | TP groups (split each layer) | DP groups (same weights, different data) | Grad. accumulation (64 / (4 × DP)) |
|---|---|---|---|
| 1 | {0} {1} {2} {3} | {0,1,2,3} | 4 |
| 2 | {0,1} {2,3} | {0,2} {1,3} | 8 |
| 4 | {0,1,2,3} | each rank alone | 16 |

Settings that come from the hardware or Megatron, not from tuning:
- `CUDA_DEVICE_MAX_CONNECTIONS=1`: Megatron needs it for TP (communication runs in the order it is issued).
- No `NCCL_PXN_DISABLE` in the container: with NCCL 2.32.x it would also turn off GPUDirect RDMA (war story #1).
- The job env (Slurm, NCCL_*, PYTHONPATH) passes into the container; `/home` is visible too, hence `PYTHONNOUSERSITE=1`.
- `TRITON_LIBCUDA_PATH=/.singularity.d/libs` (in `container.sh`): without it, Triton (`torch.compile`) cannot find the
  driver library and every run stops at the first compiled kernel (job 29452075).

## Megatron GPT ~1.3B on 1 node (job 29452172, 2026-12-03)
24 layers, hidden 2048, 16 heads, seq 2048, 1.28B parameters; global batch 64 x 2048 = 131k tokens per step, micro-batch 4,
bf16, distributed optimizer, mock data. Mean of steps 15-50 (steps settle from step 10). Logs: `results/raw/megatron/29452172/`.

| TP | DP | Time per step | Tokens/s (node) | Tokens/s per GPU | TFLOP/s per GPU | MFU (of 312) | Peak memory per GPU |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 1.44 s | 90,800 | 22,700 | 187 | 60% | 26.0 GiB |
| 2 | 2 | 2.01 s | 65,400 | 16,300 | 135 | 43% | 14.9 GiB |
| 4 | 1 | 2.29 s | 57,300 | 14,300 | 118 | 38% | 9.3 GiB |

Peak memory corrected 2026-12-03: the first version of this table used the first memory report (after step 1, MiB / 1000:
24.2 / 12.8 / 7.0). The peak over the whole run is higher; Megatron's "MB" are MiB, so 1 GiB = 1024 of them.
`scripts/parse_sweep.py` takes the largest report of all ranks.

- TP=1 is fastest: the 1.3B model fits one 80 GB GPU easily, so splitting layers only adds communication
  (TP all-reduces in every layer over NVLink) and smaller, less efficient matrix multiplications.
- TFLOP/s is Megatron's count. A hand count (6 x params + attention, per token) gives ~200 TFLOP/s for TP=1, so 187 is plausible.
- Loss on mock data is not meaningful (random-but-repeating tokens can be memorised). TP=2 stayed at ~8.0 while TP=1/4
  fell to ~1.2-1.6; only worth a look if it shows up again with real data (Day 5).

## Estimator: picking the sweep configs (`scripts/estimate.py`, 2026-12-03)
`python3 scripts/estimate.py` (login node, no module) estimates per GPU: memory (weights, fp32 grads, distributed-optimizer
state, activations with sequence parallel and fused attention, fp32 logits), bytes per step sent by each group (TP, PP, EP,
DP) and over which link (Megatron rank order tp-cp-ep-dp-pp: a group spanning <= 4 consecutive ranks stays on NVLink), and
a step time from our measured 187 TFLOP/s/GPU and nccl-tests bandwidths (NVLink ~140, IB ~40, IB alltoall ~12 GB/s).
No overlap is assumed, so step times are upper bounds meant for ranking.

Check against job 29452172 (1.3B, 1 node): parameter counts exact; memory 26.2 / 15.1 / 9.5 GB vs the corrected peaks
26.0 / 14.9 / 9.3 GiB; TP=2/4 step time 1.64/2.00 s vs 2.01/2.29 s measured. Smaller matrix multiplications under TP are not modelled, so TP > 1 looks better than it is.

Shortlists below use GPT-2's vocabulary (50257), the tokenizer of the real data from Day 5 on. With the first version's
32000 the same configs came out in the same order, ~1.7% faster and up to 1 GB smaller (bigger logits layer now).

Shortlist, dense GPT 2.7B (32 layers, hidden 2560) on 4 nodes, global batch 256 x 2048, micro-batch 4, no recompute
(all fit; recompute only needed if memory turns out higher):

| TP | PP | DP | Memory GB | Main communication | Est. tok/s/GPU |
|---|---|---|---|---|---|
| 1 | 1 | 16 | 42 | DP 14.9 GB over IB | 9,800 |
| 2 | 1 | 8 | 22 | TP 43 GB NVLink, DP 7.0 GB IB | 9,500 |
| 1 | 2 | 8 | 35 | DP 7.3 GB IB; bubble 12% | 9,300 |
| 2 | 2 | 4 | 19 | TP 43 GB NVLink; bubble 6% | 9,200 |
| 1 | 4 | 4 | 31 | DP stays on NVLink; bubble 19% | 9,200 |
| 2 | 4 | 2 | 17 | TP 43 GB NVLink; bubble 9% | 9,100 |
| 4 | 1 | 4 | 12 | TP 129 GB NVLink | 8,300 |
| 4 | 2 | 2 | 10 | TP 129 GB NVLink | 8,200 |

Plus the plan's deliberate TP=8 run (TP across 2 nodes over IB) to measure the NVLink vs IB penalty: estimated 10.5 s
per step (TP 301 GB over IB) vs 3.95 s for TP=4, i.e. ~2.7x slower.

Shortlist, MoE (1.3B base, 8 experts, top-2, 7.0B parameters in total) on 4 nodes, same batch:

| TP | EP | DP | Memory GB | Main communication | Est. tok/s/GPU |
|---|---|---|---|---|---|
| 1 | 4 | 16 | 41 | EP all-to-all 19 GB NVLink, DP 10.1 GB IB | 12,100 |
| 2 | 2 | 8 | 28 | TP 26 GB + EP 13 GB NVLink | 11,600 |
| 1 | 2 | 16 | 51 | DP 19.8 GB IB | 11,200 |
| 2 | 1 | 8 | 38 | DP 18.3 GB IB | 11,000 |
| 1 | 1 | 16 | 70 | DP 39.1 GB IB; close to the memory limit | 9,900 |
| 2 | 4 | 8 | 23 | EP all-to-all over IB (TP x EP = 8 > 4 GPUs): 1.6 s | 7,800 |

What the estimates say: keep TP and EP groups inside a node (TP x EP <= 4); the last MoE row shows the cost of an
all-to-all over IB. For a 2.7B dense model, plain DP is expected to win; TP and PP only buy memory here.

## Real data + first 2-node run (Day 5, 2026-12-03)

### Data
| Step | What | Result |
|---|---|---|
| `scripts/get_data.sh` (login node) | FineWeb-Edu sample-10BT, first 2 parquet files (2 x 2.15 GB, to /scratch); GPT-2 `vocab.json` + `merges.txt` | |
| `scripts/tokenize.sbatch` (1 CPU node, account bm1233, job 29469587) | parquet -> JSON lines -> Megatron `preprocess_data.py` (120 workers), inside the container | 1,455,000 documents, **1,503,320,099 tokens** (1,033 per document), 7 min |
| Output (git-ignored `data/`) | `fineweb_edu_gpt2_text_document.bin` / `.idx` | 2.9 GB + 28 MB on /work |

Things the container needed (`scripts/get_data.sh`):
- Megatron's `GPT2BPETokenizer` is HuggingFace's `AutoTokenizer.from_pretrained("gpt2")`. The container has `tokenizers`
  but not `transformers` / `huggingface_hub`: those two (+4 small dependencies) are installed with `pip --no-deps --target
  deps/pylibs` at the versions pip picks to fit the container; jobs add `deps/pylibs` to PYTHONPATH.
- AutoTokenizer still asks huggingface.co for small config files; they are cached in `data/hf_home`, and jobs set
  `HF_HOME` to it plus `HF_HUB_OFFLINE=1` (compute nodes have no internet).
- On CPU nodes Megatron's import of Transformer Engine fails (no `libcuda.so.1`); the tokenize job uses CUDA's stub
  libcuda (war story #4).

### Training run (job 29469588, `scripts/megatron_train.sbatch`)
GPT 1.3B (24 layers, hidden 2048, 16 heads, seq 2048, GPT-2 vocabulary: 1.31B parameters), 2 nodes (l50054, l50069, same
leaf), TP1 DP8, micro-batch 4, global batch 64 (2 accumulation steps), lr 3e-4 cosine, 50 warm-up steps, 400 steps
(52M tokens). Wall time 13 min 38 s = **0.45 node-hours**.

| | Result |
|---|---|
| Loss | training 11.2 (step 1) -> 5.97 (step 400); validation 6.69 / 6.33 / 6.07 / 5.94 at steps 100-400 |
| Speed | 0.90 s per step, 154 TFLOP/s per GPU (49% MFU), 146k tokens/s in total, 18.2k per GPU |
| vs 1 node (Day 4, 187 TFLOP/s/GPU) | 82% per GPU |
| Peak memory | 25.4 GiB per GPU |
| Checkpoint | 18 GB per save (14 B/parameter: bf16 weights + fp32 master weights, Adam m and v; no gradients) |
| Save to /scratch | 25.7 s (step 200, 0.7 GB/s) and 14.6 s (step 400, 1.2 GB/s); training stops meanwhile |
| Load (resume) | 15.0 s (1.2 GB/s) |
| Resume check | load step 200, train 201-400 again: loss differs by at most 0.0004 (0.01%); final validation 5.9406 vs 5.9405 |

Plot: `plots/day5_loss.png` (`scripts/plot_loss.py 29469588`, data in `results/day5_loss.csv`).

Where a step goes (Megatron timers, slowest rank, mean of steps 30-400):
| Part | ms | Share | Estimator |
|---|---|---|---|
| Compute (forward-backward minus gradient sync) | ~725 | 81% | |
| Gradient reduce-scatter (`all-grads-sync`, 5.2 GB fp32) | 115 | 13% | 104 ms |
| Weight all-gather (`params-all-gather`, 2.6 GB bf16) | 53 | 6% | 52 ms |

- The 18% lost vs 1 node is the data-parallel communication, which runs after backward, not overlapped with it
  (Megatron's `--overlap-grad-reduce` / `--overlap-param-gather` are off). Candidate fix for Day 11.
- The estimator's DP times match the timers within 10%: nccl-tests busbw (~44 GB/s) predicts Megatron's collectives well.
- Data-loader time is not in the log: in core_v0.20.1 the `dataloader-next` timer listed for `--timing-log-level 1` is
  never started, and `batch-generator` needs level 2. Instead, Day 6 first repeats this run on random data (mock): the
  step-time difference is the data cost. The mock part of this job failed at start-up: 50 steps were not more than the
  50 warm-up steps (Megatron asserts warm-up < decay steps); the script now uses 60.
- Data-loader cost, measured on Day 6 (job 29470744, same run on random tokens, 60 steps, l50054 + l50072): 0.896 s
  per step and 154.9 TFLOP/s per GPU vs 0.90 s and 154 on real data. Under 0.5%, within noise: 2 loader workers per
  rank keep up, and reading data costs nothing measurable at this speed.
- Checkpoint saves block training for 15-26 s, i.e. ~16-28 steps each: async checkpointing (Day 12) should matter.

## Parallelism sweep: GPT 2.7B on 4 nodes (Day 6, job 29470746, 2026-12-04)
GPT 2.7B (32 layers, hidden 2560, GPT-2 vocabulary), 16 GPUs (l50115, l50118, l50121, l50133, all on leaf isw50101),
global batch 256 x 2048 tokens, micro-batch 4, FineWeb-Edu, 60 steps per layout, mean of steps 30-60.
`RUNS=sweep MODEL=gpt2.7b GBS=256 sbatch -N4 ... scripts/megatron_train.sbatch`; table by `scripts/parse_sweep.py 29470746`
(`results/day6_sweep.csv`). Wall time 55 min 46 s = **3.7 node-hours** for all 10 layouts.

| TP | PP | DP | recompute | step s | estimate s | est. error | tokens/s/GPU | TFLOP/s/GPU | MFU | peak memory GiB (est. GB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 16 | none | **3.12** | 3.33 | -6% | **10490** | **177** | 57% | 42.0 (42) |
| 1 | 2 | 8 | none | 3.48 | 3.53 | -1% | 9422 | 159 | 51% | 32.7 (35) |
| 1 | 4 | 4 | none | 3.83 | 3.57 | +7% | 8554 | 144 | 46% | 29.4 (31) |
| 2 | 1 | 8 | none | 3.94 | 3.44 | +15% | 8324 | 140 | 45% | 22.0 (22) |
| 1 | 1 | 16 | full | 3.98 | - | - | 8244 | 139 | 45% | 20.7 |
| 2 | 2 | 4 | none | 4.16 | 3.54 | +18% | 7883 | 133 | 43% | 17.4 (19) |
| 4 | 1 | 4 | none | 4.33 | 3.95 | +10% | 7570 | 128 | 41% | 12.0 (12) |
| 4 | 2 | 2 | none | 4.49 | 4.01 | +12% | 7306 | 123 | 40% | 9.7 (10) |
| 2 | 4 | 2 | none | 4.51 | 3.58 | +26% | 7270 | 123 | 39% | 15.8 (17) |
| 8 | 1 | 2 | none | 11.85 | 10.5 | +13% | 2765 | 47 | 15% | 7.0 |

- **Winner: TP1 PP1 DP16** (pure data parallelism). The 2.7B model fits on one GPU (42 of 80 GiB), so any model
  splitting only adds communication and makes the matrix multiplications smaller. Day 7 scales this layout.
- TP1 reaches 177 TFLOP/s per GPU, more than GPT 1.3B on 2 nodes (154): the bigger model does more compute per byte of
  gradient. Timers (slowest rank): gradient reduce-scatter 245 ms + weight all-gather 114 ms = 359 ms (11.5% of the
  step), estimator 0.37 s: the DP communication estimate holds at 4 nodes too.
- Memory estimates are right within 0-2 GB in every layout (slightly high only with PP > 1).
- Step-time estimates are 10-26% optimistic whenever TP > 1 (smaller matrix multiplications, not modelled; as on Day 4).
  Without TP the estimate is within 7%; PP costs a little more than its bubble as PP grows (PP4 +7%).
- **TP across nodes: TP8 is 2.7x slower than TP4** (11.85 vs 4.33 s, 15% MFU). TP sends activations every layer; over
  InfiniBand (~44 GB/s per ring instead of NVLink ~230) that dominates. Keep TP inside a node.
- Full recompute costs 28% step time (3.98 vs 3.12 s) and halves peak memory (20.7 vs 42.0 GiB): only worth it when a
  model does not fit otherwise.
- Losses at step 60 are 7.15-7.28 in all layouts (same data and seed), so every layout trains, not only runs.

## Scaling: GPT 2.7B, TP1 PP1, 1 to 16 nodes (Day 7, jobs 29492014-29492018, 2026-12-04)
The Day 6 winner (pure data parallelism, MBS 4, real data, 60 steps, mean of steps 21-60), one job per node count
(`RUNS=scale MODEL=gpt2.7b sbatch -N<n> ... scripts/megatron_train.sbatch`), two ways to add nodes:
- strong scaling: global batch 256 on every node count (gradient accumulation 16 on 1 node ... 1 on 16 nodes);
- weak scaling: global batch 64 x nodes (4 micro-batches per GPU everywhere, the same work per GPU).
Table and Plot 2 by `scripts/plot_scaling.py <5 job ids>` (`results/day7_scaling.csv`, `plots/day7_scaling.png`).
4.0 node-hours in total. Placement: 1-8 nodes each on one leaf switch, 16 nodes on two (isw50100 + isw50102).

| Nodes | Strong: step s | est. s | MFU | efficiency (est.) | Weak: GBS | step s | MFU | efficiency (est.) | DP comm ms |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 11.11 | 11.91 | 64% | 100% | 64 | 2.86 | 62% | 100% | 74 (NVLink) |
| 2 | 5.85 | 6.26 | 61% | 95% (95%) | 128 | 3.10 | 57% | 92% (92%) | 336 |
| 4 | 3.13 | 3.33 | 57% | 89% (89%) | 256 | 3.13 | 57% | 91% (91%) | 360 |
| 8 | 1.75 | 1.86 | 50% | 79% (80%) | 512 | 3.13 | 57% | 91% (91%) | 371 |
| 16 | 1.08 | 1.13 | 41% | **64%** (66%) | 1024 | 3.15 | 56% | **91%** (91%) | 381 |

Efficiency = tokens/s per GPU vs 1 node. DP comm = gradient reduce-scatter + weight all-gather timers (slowest rank),
the same in both kinds at a given node count.
- **Weak scaling loses 8% once, from 1 to 2 nodes, then stays flat to 16 nodes (91%).** The step-time increase is the
  DP communication moving from NVLink (74 ms) to InfiniBand (336 ms). From 2 to 16 nodes it grows only to 381 ms:
  ring collectives keep ~41-44 GB/s busbw at any node count (nccl-tests, Day 3), and the bytes per GPU,
  (DP-1)/DP x 6 B x 2.65B, barely change.
- **Strong scaling falls to 64% at 16 nodes.** Compute per GPU halves with each doubling (forward-backward 11.1 s on 1
  node, 0.95 s on 16), while the ~0.38 s of DP communication and ~0.12 s of optimizer per step stay. At 16 nodes they
  are a third of the step. This communication is not overlapped (`--overlap-grad-reduce`/`--overlap-param-gather`
  are off): the Day 11 candidate, worth most for strong scaling.
- The estimator's efficiencies match within 2 points everywhere; its absolute step times are 5-7% slow because its
  compute speed (187 TFLOP/s) comes from the 1.3B model, while 2.7B reaches 194-199 on 1 node.
- More gradient accumulation helps even on 1 node: 64% MFU at batch 256 (16 micro-batches) vs 62% at 64 (4): fixed
  per-step costs (DP sync, optimizer) are shared by more work.
- Run-to-run: the 4-node run repeats Day 6 (other nodes) within 0.3% (3.13 vs 3.12 s).

## Profilers (checked 2026-12-02, job 29443821)
- `module load nvhpc/26.1-gcc-13.4.0`: Nsight Systems 2025.6.1 (`nsys`), Nsight Compute 2025.4 (`ncu`). The `ncu` in the pytorch module is a broken stub.
- Driver setting `RmProfilingAdminOnly: 0`, so GPU counters are open to normal users.
- Tested on one GPU with `scripts/experiments/profiler_check.sbatch`: nsys timeline with NVTX, nsys `--gpu-metrics-devices` (627k samples), nsys `--nic-metrics` (IB counters of both ports), and ncu on one kernel all work.

## nccl-tests so far (8 GB messages, busbw GB/s, NCCL 2.26.2, PXN off, l50060 excluded)
| Nodes | all_reduce | reduce_scatter | all_gather | alltoall | Job |
|---|---|---|---|---|---|
| 1 | 229.7 | 221.2 | 203.5 | 211.0 | 29443191 |
| 2 | 44.2 | 44.3 | 43.9 | 17.2 | 29443213 |
| 4 | 43.8 | 43.9 | 43.6 | 12.4 | 29443421 |
| 8 | 43.5 | 43.8 | 43.4 | 10.4 | 29444639 |
| 16 | 43.7 | 43.8 | 43.6 | 9.8 | 29443273 |

All data in `results/nccl_tests.csv`, plot in `plots/nccl_busbw_vs_size.png` (`scripts/plot_nccl_tests.py`).
- Ring collectives hold ~44 GB/s busbw from 2 to 16 nodes; more nodes only need larger messages to get there.
- alltoall drops with node count (17 -> 12 -> 10 -> 10 GB/s): a larger share of its data leaves the node.
- The first 8-node run (job 29443272) reached only ~26 GB/s; the rerun on other nodes reached 43.5 (war story #3): node l50151 caps every ring at ~26 GB/s without any IB port errors (2-node check, job 29444703). Both runs are kept in the CSV but left out of the table and plot. Exclude it: `--exclude=l50060,l50151`.

## Open questions
- Is the layout the same on every a100_80 node? Spot-check another node's `nvidia-smi topo -m` in the 2-node run.
