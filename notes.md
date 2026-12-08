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

Check against job 29452172 (1.3B, 1 node): parameter counts exact; memory 26.2 / 15.1 / 9.5 GB = 24.4 / 14.0 / 8.8 GiB vs the
corrected peaks 26.0 / 14.9 / 9.3 GiB, i.e. ~6% low (corrected 2026-12-07: this line first compared GB with GiB); TP=2/4 step time 1.64/2.00 s vs 2.01/2.29 s measured. Smaller matrix multiplications under TP are not modelled, so TP > 1 looks better than it is.

**Fix after Day 8 (2026-12-05): DP rings that share a node share its InfiniBand ports.** A ring over nodes sends each
GPU's share through the node's IB ports once, so the ~40 GB/s nccl-tests bus bandwidth is the *node's*. With TP2 (or
TP4, or EP4 for expert weights) the 2 (4) GPUs of a node are in different DP groups whose rings run at the same time,
so each gets 1/2 (1/4) of it. Before, each ring got the full 40 GB/s. Measured DP sync on 4 nodes (Day 6, 2.7B):
TP1 0.36 s, TP2 0.33 s, TP4 0.31 s; estimate before 0.37 / 0.17 / 0.075 s, after 0.37 / 0.35 / 0.30 s.
Step-time error for Day 6 TP > 1: TP2 14 -> 9%, TP4 10 -> 4%, TP2 PP2 18 -> 15%, TP4 PP2 12 -> 10%, TP2 PP4
26% unchanged (its DP stays on NVLink); the rest is the small GEMMs. MoE expert sync on 1-16 nodes:
0.02-0.98 s estimated vs 0.03-1.35 s measured (was 0.25 s at 4 nodes vs 1.11). TP1 dense estimates are unchanged.
The shortlists below are from before the fix: TP > 1 rows and MoE rows would now be ~0.2-0.5 s slower.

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
Estimates from the estimator as fixed after Day 8 (DP rings sharing a node's IB ports, see Estimator section).

| TP | PP | DP | recompute | step s | estimate s | est. error | tokens/s/GPU | TFLOP/s/GPU | MFU | peak memory GiB (est. GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 16 | none | **3.12** | 3.33 | -6% | **10490** | **177** | 57% | 42.0 (39.5) |
| 1 | 2 | 8 | none | 3.48 | 3.53 | -1% | 9422 | 159 | 51% | 32.7 (32.5) |
| 1 | 4 | 4 | none | 3.83 | 3.57 | +7% | 8554 | 144 | 46% | 29.4 (29.2) |
| 2 | 1 | 8 | none | 3.94 | 3.61 | +9% | 8324 | 140 | 45% | 22.0 (20.7) |
| 1 | 1 | 16 | full | 3.98 | - | - | 8244 | 139 | 45% | 20.7 |
| 2 | 2 | 4 | none | 4.16 | 3.62 | +15% | 7883 | 133 | 43% | 17.4 (17.3) |
| 4 | 1 | 4 | none | 4.33 | 4.18 | +4% | 7570 | 128 | 41% | 12.0 (11.3) |
| 4 | 2 | 2 | none | 4.49 | 4.09 | +10% | 7306 | 123 | 40% | 9.7 (9.6) |
| 2 | 4 | 2 | none | 4.51 | 3.58 | +26% | 7270 | 123 | 39% | 15.8 (15.7) |
| 8 | 1 | 2 | none | 11.85 | 10.57 | +12% | 2765 | 47 | 15% | 7.0 (6.6) |

- **Winner: TP1 PP1 DP16** (pure data parallelism). The 2.7B model fits on one GPU (42 of 80 GiB), so any model
  splitting only adds communication and makes the matrix multiplications smaller. Day 7 scales this layout.
- TP1 reaches 177 TFLOP/s per GPU, more than GPT 1.3B on 2 nodes (154): the bigger model does more compute per byte of
  gradient. Timers (slowest rank): gradient reduce-scatter 245 ms + weight all-gather 114 ms = 359 ms (11.5% of the
  step), estimator 0.37 s: the DP communication estimate holds at 4 nodes too.
- Memory estimates (in GiB, like the measured peaks) are 6% low with PP = 1 (0.4-2.5 GiB) and within 0.2 GiB with
  PP > 1, where counting the logits on the first stage (which does not hold them) happens to fill the gap.
  Corrected 2026-12-07: this line first compared the estimator's GB with Megatron's GiB and read as "within 0-2 GB".
- Step-time estimates are 4-26% optimistic whenever TP > 1 (smaller matrix multiplications, not modelled; as on Day 4).
  Before the Day 8 fix it was 10-26%: with TP2/TP4 the 2/4 DP rings of a node share its IB ports, so the DP sync stays
  ~0.31-0.33 s instead of shrinking with TP (the old estimate gave 0.17 / 0.075 s).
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

## Mixture of Experts: expert-parallel sweep and scaling (Day 8, 2026-12-04/05)
Model `MODEL=moe8x1.3b`: the 1.3B shape (24 layers, hidden 2048) with 8 experts per MLP layer, top-2 routing,
load-balancing loss 1e-2, grouped GEMM, no biases; 7.0B parameters in total, ~1.3B + 2 experts' worth active per
token. Dropless unless a capacity factor is given. Real data, 60 steps, mean of steps 21-60.

### Phase A: layouts on 4 nodes (jobs 29495075, 29495733, 29509562; `RUNS=moe_sweep PROFILE=1`)
Global batch 256 x 2048. Token-exchange share from an Nsight Systems kernel table of rank 0, steps 40-45
(`scripts/parse_moe_sweep.py`, `results/day8_moe_sweep.csv`): alltoall = NCCL SendRecv kernel time; allgather =
AllGather + ReduceScatter kernel time minus Megatron's DP sync timers. Includes time spent waiting for the slowest GPU.

| TP | EP | Dispatcher | MBS | Capacity | Step s (est.) | tokens/s/GPU | MFU | Token exchange | Memory GiB (est. GiB) | Loss at 60 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | alltoall | 4 | 1.0 (drops) | 3.75 (2.72) | 8,727 | 37% | 12% | 43.4 (38.5) | 7.09 |
| 1 | 2 | alltoall | 4 | dropless | 4.34 (2.91) | 7,546 | 32% | 18% | 58.6 (47.5) | 7.30 |
| 1 | 4 | alltoall | 4 | dropless | 4.79 (2.72) | 6,842 | 29% | 22% | 50.3 (38.5) | 7.21 |
| 1 | 4 | allgather | 4 | dropless | 4.96 (2.72) | 6,606 | 28% | 19% | 50.9 (38.5) | 7.24 |
| 1 | 4 | alltoall | 2 | dropless | 5.21 (2.72) | 6,290 | 27% | 21% | 34.0 (27.6) | 7.23 |
| 2 | 2 | alltoall | 4 | dropless | 5.51 (2.82) | 5,943 | 26% | 14% | 32.4 (26.2) | 7.22 |
| 1 | 8 | alltoall | 4 | dropless | 6.99 (4.34) | 4,685 | 20% | **53%** | 50.1 (34.0) | 7.25 |
| 1 | 1 | alltoall | 4 | dropless | out of memory (71 GiB allocated) | | | | | |
| 1 | 8 | allgather | 4 | dropless | crashed (fused permute, see below); not rerun | | | | | |

MFU counts the FLOPs of the 2 active experts per token (Megatron's count). Dense GPT 2.7B on the same nodes: 57%.
- **EP across nodes is the expensive choice:** EP8 spends 53% of the step in token exchange over InfiniBand (alltoall
  ~10-12 GB/s busbw, Day 3) vs 18-22% when the experts stay in one node (NVLink). As the estimator predicted.
- **Dropping tokens is 22% faster** (capacity 1.0: 3.75 vs 4.79 s), slightly better loss at step 60 (7.09 vs 7.21).
  Early in training the router is uneven (load-balancing loss 1.42 at step 10, 1.06 at 60; 1.0 = even): without a
  capacity limit the busiest GPU's experts set the pace. The gap should shrink as routing evens out.
- **The step time keeps falling during the 60 steps** (EP4 alltoall: 6.4 s at step 10, 4.2 s at 60) for the same
  reason. 60-step numbers overstate MoE's steady cost; every layout and node count averages the same steps.
- **Dispatchers inside a node are close:** allgather 3.5% slower than alltoall (and without the fused permute kernel,
  which crashes with allgather). Allgather sends every token to every GPU, so it should lose more across nodes.
- **MBS 2 costs 9%** vs MBS 4 (smaller GEMMs); memory 34 vs 50 GiB.
- **The estimator is 40-90% optimistic for MoE** (11-32% low on memory: 5-16 GiB; corrected 2026-12-07, first given as 2-13 GB by
  comparing GB with GiB). It leaves out: router imbalance, small
  per-expert GEMMs, and (fixed since) the expert-weight DP sync cost (below). Ranking: right about EP8 last, wrong
  about EP4 > EP2. The est. column above is from the fixed estimator (still 15-45% optimistic).
- Profiling cost: the step with Nsight recording (steps 40-45) is ~0.7 s slower; the 4-node scaling run without
  Nsight took 4.69 s vs 4.79 s here.

### Phase B: TP1 EP4 alltoall dropless, 1 to 16 nodes (jobs 29505474, 29505211-29505214; `RUNS=scale`)
Same runs as Day 7 (strong: batch 256, weak: batch 64 x nodes). On 1 node MBS 4 ran out of memory (job 29505210, see
below), so the 1-node point uses MBS 2 (29505474); everything else MBS 4. `scripts/plot_scaling.py day8_moe_vs_dense
<Day 7 ids> <Day 8 ids>` -> `results/day8_moe_vs_dense.csv`, `plots/day8_moe_vs_dense.png`.

| Nodes | MoE strong: step s | efficiency (est.) | MoE weak: step s | efficiency (est.) | Dense strong | Dense weak | MoE DP sync s |
|---|---|---|---|---|---|---|---|
| 1 | 15.57 (MBS 2) | 100% | 4.02 (MBS 2) | 100% | 100% | 100% | 0.03 |
| 2 | 8.03 | 97% (96%) | 4.34 | 92% (94%) | 95% | 92% | 0.76 |
| 4 | 4.69 | 83% (91%) | 4.69 | 86% (91%) | 89% | 91% | 1.11 |
| 8 | 3.06 | 64% (81%) | 5.06 | 79% (90%) | 79% | 91% | 1.26 |
| 16 | 2.28 | **43%** (67%) | 4.97 | **81%** (90%) | 64% | 91% | 1.35 |

MoE DP sync = all-grads-sync + params-all-gather (slowest rank, last report, weak run). The 1-node MBS 2 baseline is
~9% slower than MBS 4 would be, so the MoE efficiencies above are ~9% too high: corrected ~74% weak and ~39% strong at
16 nodes. Peak memory 49.7 (1 node, MBS 2), 58.4, 51.6, 49.2, 47.1 GiB (2-16 nodes). 1-node throughput: MoE 8,416
tokens/s/GPU (36% MFU) vs dense 2.7B 11,797 (64%).
- **MoE scales worse than dense, and the cause is the DP sync of the expert weights,** not the token exchange (EP4
  stays in each node) and not imbalance: forward-backward grows only 3.47 -> 3.76 s from 1 to 16 nodes (weak), while
  the DP sync grows from 0.03 to 1.35 s (dense 2.7B: 0.38 s at 16 nodes).
- **Why:** each GPU holds 2 experts x 24 layers = 1.61B expert parameters (+ 0.5B shared). Copies of one expert sit on
  one GPU per node (the GPU with the same EP rank), so the expert gradients are reduced in 4 separate rings with one
  GPU per node each. Nothing is combined over NVLink first: the 4 rings share the node's 2 IB ports, ~11 GB/s each
  instead of ~44 GB/s for a dense ring. The ring factor (N-1)/N (0.5 at 2 nodes, 0.94 at 16) explains why it grows
  to 8 nodes and then flattens; weak efficiency follows (79% at 8, 81% at 16).
  Rough check: 1.61B x 6 B x 15/16 / 11 GB/s = 0.82 s + shared part 0.07 s = 0.9 s vs 1.35 s measured.
- **Strong scaling at 16 nodes:** ~1.4 s fixed DP sync vs ~0.8 s compute per step: 43%.
- **The estimator missed this** (0.25 s predicted at 4 nodes, 1.1 s measured): it gave expert bytes the full ring
  bandwidth. Fixed on 2026-12-05 (Estimator section above): now 0.80 s at 4 nodes, 0.98 s at 16 (measured 1.11,
  1.35). With the fix, estimated efficiencies are 72% weak / 39% strong at 16 nodes, matching the MBS-corrected
  measurements (~74% / ~39%); the plot's estimate lines are from the fixed estimator.
- What could help: overlapping the DP sync with backward (`--overlap-grad-reduce`/`--overlap-param-gather`, Day 11),
  reducing gradients in bf16 instead of fp32 (`--grad-reduce-in-bf16`, half the gradient bytes), or fewer experts per
  GPU. EP cannot grow inside a node beyond 4 GPUs.
- Placement: the 16 nodes spanned 3 leaf switches (9 + 4 + 3); Day 7 showed crossing leaves costs <1% for large
  messages.
- 10.4 node-hours for all of Day 8 (sheet budget 22): first start failed 0.5, phase A 3.7, phase B 6.2 (incl. the
  1-node out-of-memory run, 0.1).

## Traces, communicators and network counters (Day 9, 2026-12-05/06)
Dense GPT 2.7B, TP1 PP1 (the Day 6/7 winner), weak-scaling batch 64 x nodes, 60 steps, Nsight Systems on every rank
for steps 40-45 (`RUNS=scale PROFILE=all METRICS=1 NCCL_LOG=1`, `scripts/megatron_train.sbatch`):
- `PROFILE=all`: every rank under `nsys profile --capture-range=cudaProfilerApi`, Megatron's `--profile-ranks <all>
  --nvtx-ranges`; one report per rank, `/scratch/.../nsys/<job>/scale_gbs<B>_rank<R>.nsys-rep` (~9 MB each).
- `METRICS=1`: `--gpu-metrics-devices=<local rank>` (each process samples its own GPU) and `--nic-metrics=lf` on the
  first process of each node. nsys in the container needs the host's `libibmad` (copied to `deps/iblibs`, see war
  stories). High-frequency NIC sampling is not supported by these cards; `lf` is.
- `NCCL_LOG=1`: `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH`, one file per rank, and `NCCL_RUNTIME_CONNECT=0`
  (NCCL 2.32 otherwise connects lazily and the transport lines cannot be assigned to a communicator).

| Nodes | Job | Step s | Compute kernels (5 steps, rank 0) | NCCL kernels | NCCL share | IB sent per node and step |
|---|---|---|---|---|---|---|
| 1 | 29518651 | 2.84 | 13.9 s | 0.33 s | 2.3% | - |
| 2 | 29518781 | 3.10 | 13.9 s | 1.70 s | 10.9% | 14.1 GB (model 13.9) |
| 4 | 29518782 | 3.14 | 13.9 s | 2.48 s | 15.1% | 15.1 GB (model 14.9) |

Step times match Day 7 (2.86 / 3.10 / 3.13 s); recorded steps are ~0.8-0.9 s slower (profiling cost). 1.1 node-hours.
- **Same work per GPU, more communication:** compute kernel time is identical on 1, 2 and 4 nodes; the NCCL share
  grows 2.3 -> 10.9 -> 15.1%.
- **Ring model confirmed by the NIC counters:** bytes leaving a node per step = one GPU's ring traffic,
  (n-1)/n x 6 B x 2.65B (within 1.5%). The node's two ports share it exactly evenly (both `NCCL_IB_HCA` ports used).
- **The network is saturated during the DP sync:** both ports peak at 24.9-25.4 GB/s, the HDR200 line rate. Send waits
  (ticks with data but no credits) are 0: no congestion, the link itself is the limit.
- NCCL AllReduce time on rank 0 grows 0.12 s (2 nodes) -> 0.76 s (4 nodes) per 5 steps, more than its few bytes
  explain: mostly one wait at the start of the recording, plus a slightly slow rank (explained in the Day 10 section).
- **Multi-report view:** `nsys recipe nccl_sum --input <folder of 16 reports>` (in the container) reads all ranks as one
  set and writes `recipe_nccl_sum.nsys-analysis`, which opens in the Nsight Systems GUI. Other recipes there:
  `nccl_gpu_overlap_trace`, `nccl_straggler`, `gpu_metric_util_map`, `cuda_gpu_kern_sum`. The parquet outputs need
  the container's Python (the module's pandas has no pyarrow).

### Communicator -> transport (`scripts/parse_nccl_comms.py`, `results/day9_communicators.csv`)
MoE 8x1.3B, TP2 PP2 EP2 DP4 on 4 nodes (job 29518783, NCCL log only, 4.9 s/step): every group kind exists, TP and EP
inside a node, DP and PP across nodes. 138 communicators; the parser names each by matching its ranks with Megatron's
rank order (tp-dp-pp dense, tp-ep-edp-pp experts). One line per kind:

| Megatron group | GPUs | nodes | how many | e.g. ranks | transport |
|---|---|---|---|---|---|
| all ranks | 16 | 4 | 2 | 0-15 | NVLink + InfiniBand + GPUDirect RDMA |
| TP+DP | 8 | 2 | 4 | 0-7 | NVLink + InfiniBand + GPUDirect RDMA |
| TP+EP+PP | 8 | 2 | 4 | 0-3, 8-11 | NVLink + InfiniBand + GPUDirect RDMA |
| DP | 4 | 2 | 8 | 0,2,4,6 | NVLink + InfiniBand + GPUDirect RDMA |
| TP+PP (model parallel) | 4 | 2 | 4 | 0,1,8,9 | NVLink + InfiniBand + GPUDirect RDMA |
| TP+EP | 4 | 1 | 4 | 0-3 | NVLink |
| TP | 2 | 1 | 24 | 0,1 | NVLink |
| EP | 2 | 1 | 8 | 0,2 | NVLink |
| PP | 2 | 2 | 8 | 1,9 / 2,10 | InfiniBand + GPUDirect RDMA |
| PP | 2 | 2 | 8 | 0,8 / 3,11 | **InfiniBand without GPUDirect RDMA** |
| expert-DP | 2 | 2 | 4 | 1,5 / 2,6 | InfiniBand + GPUDirect RDMA |
| expert-DP | 2 | 2 | 4 | 0,4 / 3,7 | **InfiniBand without GPUDirect RDMA** |
| single-GPU groups | 1 | 1 | 56 | 0 | none |

Dense TP1 runs (1/2/4 nodes): 7 communicators over all GPUs (DP, TP+DP, world; Megatron makes several with the same
ranks), NVLink on 1 node, NVLink + InfiniBand + GPUDirect RDMA on 2 and 4.
- **TP and EP stay on NVLink** as intended (TP x EP = 4 = one node).
- **Groups with one GPU per node lose GPUDirect RDMA on GPU0 and GPU3.** Only GPU1 and GPU2 have a NIC on their PCIe
  switch; GPU0/GPU3 are SYS to both NICs (topology section). In groups with several GPUs per node NCCL uses PXN: GPU0
  hands its data over NVLink to GPU1, which sends it with GDR (log: `via NET/SPCX/0(1)/GDRDMA`, "(1)" = through
  rank 1's NIC). A group with one GPU per node has no partner to hand off to, so GPU0/GPU3 send through a distant NIC
  via host memory (`via NET/SPCX/1`, no GDRDMA). This hits PP and, on Day 8 (EP4: expert-DP rings with one GPU per
  node), the expert-weight sync of half the GPUs: a likely part of the gap between the fixed estimate (0.98 s) and the
  measurement (1.35 s) at 16 nodes.
- Network plugin: NCCL uses the container's Spectrum-X plugin (`NET/SPCX`) for InfiniBand.
- An EP group across nodes (EP8) was added on Day 10: NVLink inside each node + InfiniBand with GPUDirect RDMA.

## Time breakdown from the traces (Day 10, 2026-12-06)
Question: of a step's time, how much is compute, how much is communication the GPU waits for (inside the node or
across nodes), how much is idle? From the per-rank Nsight Systems recordings (5 steps, 40-45):
`scripts/export_sqlite.sh <jobid>` (container nsys, login node) -> `scripts/time_breakdown.py <job>:<run> ...`
-> `results/day10_breakdown.csv` (one row per rank), `plots/day10_time_breakdown.png` (Plot 3).

How it works: every kernel and memory copy of a rank is an interval on its GPU. Sweeping along time, each moment goes
to one bucket: **compute** (a non-NCCL kernel or copy runs), **exposed internode / intranode comm** (only NCCL
kernels run), **idle** (nothing runs). The four add up to the recorded time. NCCL kernels running during compute
count as **hidden comm**. Which NCCL kernels cross nodes comes from the kernel name and the run's layout (the SQLite
export does not keep NCCL's communicator IDs), valid for TP1 PP1 runs:
- `SendRecv`: MoE token exchange in the EP group (inside a node if TP x EP <= 4).
- ReduceScatter, and the AllGathers after it until the next token exchange: data-parallel sync of dense and expert
  weights (distributed optimizer). Other AllGathers (MoE): the dispatcher's small token-count gathers (EP group).
- AllReduce, Broadcast: small reductions over all data-parallel ranks.
- A first version separated the two AllGather kinds by NCCL's channel count (1 = small). It failed: NCCL ran the
  expert-weight AllGather of GPU1/GPU2 on 1 channel as well (job 29524457), so the rule uses position in the step.

New run: job 29524457 (4 nodes, MoE 8x1.3B, TP1 EP4 and EP8, alltoall, dropless, GBS 256; every rank recorded, GPU and
NIC counters, NCCL log; 17 min, 1.2 node-hours). Dense runs: the Day 9 traces (jobs 29518651/29518781/29518782).

| Run | Step s | Compute | Exposed intranode | Exposed internode | Idle | Hidden comm |
|---|---|---|---|---|---|---|
| dense 2.7B, 1 node | 2.94 | 2.78 (95%) | 0.13 (4%) | 0 | 0.02 (1%) | 0 |
| dense 2.7B, 2 nodes | 3.20 | 2.78 (87%) | 0 | 0.39 (12%) | 0.02 (1%) | 0 |
| dense 2.7B, 4 nodes | 3.26 | 2.78 (85%) | 0 | 0.46 (14%) | 0.03 (1%) | 0 |
| MoE EP4, 4 nodes | 5.06 | 2.32 (46%) | 1.32 (26%) | 1.25 (25%) | 0.17 (3%) | 0 |
| MoE EP8, 4 nodes | 6.46 | 2.28 (35%) | 0 | 4.12 (64%) | 0.05 (1%) | 0 |

Mean over all ranks of a run; recorded steps (profiling makes them slower than unprofiled steps).
- **Nothing overlaps.** Hidden communication is 0 in every run: Megatron ran with `overlap_grad_reduce` and
  `overlap_param_gather` off (the default), so the whole data-parallel sync waits after the backward pass. Day 11
  candidate: turning overlap on could hide most of the dense 0.46 s and part of the MoE sync.
- **Dense:** compute is identical on 1-4 nodes (2.78 s); scaling loss = exposed internode comm, 0.39 -> 0.46 s.
  On 1 node the sync (NVLink) costs 0.13 s.
- **MoE EP4:** token exchange inside the node 1.32 s (`SendRecv` 1.06-1.55 s per rank) and gradient sync across nodes
  1.25 s, about equal. **EP8:** token exchange across nodes 3.6 s per step (57% of it; Day 8 rank 0: 53%); compute
  is the same as EP4, so all of EP8's extra 1.4 s is network.
- **Uneven waits in EP4 come from routing, not hardware.** At steps 40-45 the GPU2 ranks compute 2.58 s per step,
  GPU0 ranks 2.09 s (their experts get more tokens; dropless). Everyone waits for GPU2 in the token exchange
  (GPU0 waits 1.54 s, GPU2 1.07 s).

**The 4-node AllReduce (Day 9 open question):** rank 0's AllReduce time (0.76 s per 5 steps vs 0.12 s on 2 nodes):
- 0.63 s of it is one wait in the first AllReduce of the recording: each rank's recording starts when that rank
  reaches step 40, and rank 13's started 0.6 s after rank 0's (recorded span 15.94 vs 16.57 s). A recording effect.
- After that the AllReduces take 20-38 ms each, like on 2 nodes. Rank 13 (node l50181, GPU1) spends only 9 ms in
  AllReduce over 5 steps: it always arrives last, everyone else waits for it. It has the most compute of the 16 ranks
  (2.81 s per step vs 2.74-2.80 s): normal GPU-to-GPU variation (1-2%), not a faulty node like l50151.
- Lesson: in a trace, the rank with the LEAST collective time is the slow one.

**GPUDirect RDMA in groups with one GPU per node (Day 9 open question):** in EP4 each expert-DP ring has one GPU per
node (4 GPUs; the communicator table confirms: GDR on 0 of 48 hops for the GPU0 and GPU3 rings). Expert-weight sync
per step (ReduceScatter + AllGather on the expert-DP ring):

| Ring of | GDR | ReduceScatter | Data-parallel sync total |
|---|---|---|---|
| GPU0 | no | 0.495 s | 1.09 s |
| GPU1 | yes | 0.409 s | 0.96 s |
| GPU2 | yes | 0.415 s | 0.94 s |
| GPU3 | no | 0.497 s | 1.14 s |

The rings without GDR are ~20% slower in the ReduceScatter, 0.15-0.2 s per step in total. All ranks wait for the
slowest ring at the next collective (GPU1/GPU2 ranks then spend more time in the following small AllReduce), so the
step pays it: ~3% of the EP4 step. In EP8 (expert-DP rings of 2) the same gap appears (0.42 vs 0.36 s) on a smaller
sync. Fixes to try: EP2 (expert-DP rings then hold 2 GPUs per node, e.g. GPU0 + GPU2, so NCCL can use PXN through the
GPU next to a NIC; Day 8: EP2 was 4.34 s vs EP4 4.79 s), or allow GDR over the CPU path
(`NCCL_NET_GDR_LEVEL=SYS`, may be slower on this topology). Part of the Day 8 gap
between estimate (0.98 s) and measurement (1.35 s) at 16 nodes.

**EP group across nodes (Day 9 reminder), `results/day10_communicators.csv`:**

| Run | Megatron group | GPUs | nodes | transport |
|---|---|---|---|---|
| EP4 | EP | 4 | 1 | NVLink |
| EP4 | expert-DP (GPU1, GPU2 rings) | 4 | 4 | InfiniBand + GPUDirect RDMA |
| EP4 | expert-DP (GPU0, GPU3 rings) | 4 | 4 | InfiniBand without GPUDirect RDMA |
| EP8 | EP | 8 | 2 | NVLink + InfiniBand + GPUDirect RDMA |
| EP8 | expert-DP (GPU1, GPU2 rings) | 2 | 2 | InfiniBand + GPUDirect RDMA |
| EP8 | expert-DP (GPU0, GPU3 rings) | 2 | 2 | InfiniBand without GPUDirect RDMA |

The EP8 group has 4 GPUs per node, so NCCL uses PXN and every GPU's data leaves through a NIC with GDR. The cost of
EP8 is bandwidth (alltoall busbw ~12 GB/s on 4 nodes in nccl-tests, vs ~44 GB/s for rings), not a missing GDR.

## Overlapping the data-parallel sync with compute (Day 11, 2026-12-06)
Bottleneck (Day 10): no communication overlapped compute. Megatron's `overlap_grad_reduce` and `overlap_param_gather`
are off by default, so the whole data-parallel sync of the distributed optimizer (gradient reduce-scatter + weight
all-gather) ran after the backward pass with the GPU waiting: 0.44 s of 3.21 s (dense, 4 nodes), 1.15 of 4.70 s
(MoE EP4, 4 nodes; profiled steps).

Fix: `--overlap-grad-reduce --overlap-param-gather` (needs the distributed optimizer). Gradients are grouped into
buckets; a bucket's reduce-scatter starts as soon as the last micro-batch's backward pass has produced it, while the
backward pass goes on with earlier layers. The updated weights are all-gathered bucket by bucket during the next
forward pass, just before each layer needs them. Extra variant: `--grad-reduce-in-bf16` (gradients sent in bf16,
half the bytes). `RUNS=variants` in `scripts/megatron_train.sbatch` runs base / overlap / overlap_bf16 on the same
nodes in one job; `scripts/parse_variants.py` -> `results/day11_overlap.csv`.

Jobs: 29524794 (dense, 4 nodes, every rank recorded), 29525006 (dense, 8 nodes), 29525007 (MoE EP4, 4 nodes, every
rank recorded), 29525008 (MoE EP4, 8 nodes). GBS 256, TP1 PP1 MBS 4, real data, 60 steps; step time = mean of
steps 21-60 without the interval holding the recorded steps. 4.6 node-hours.

| Model | Nodes | Micro-batches | base s | overlap s | gain (estimate) | overlap + bf16 grads | efficiency vs 1 node: base -> overlap |
|---|---|---|---|---|---|---|---|
| dense GPT 2.7B | 4 | 4 | 3.13 | 2.87 | 1.09x (1.13x) | 2.84 s, 1.10x | 89% -> 97% |
| dense GPT 2.7B | 8 | 2 | 1.77 | 1.49 | 1.19x (1.26x) | 1.46 s, 1.21x | 79% -> 93% |
| MoE 8x1.3B EP4 | 4 | 4 | 4.78 | 3.96 | 1.21x (1.22x) | 3.80 s, 1.26x | 81% -> 98% * |
| MoE 8x1.3B EP4 | 8 | 2 | 3.12 | 2.10 | 1.49x (1.37x) | 2.00 s, 1.56x | 62% -> 93% * |

\* the MoE 1-node reference ran at micro-batch 2 (Day 8), which makes MoE efficiencies ~9% too high.
MFU: dense 57 -> 62% (4 nodes), 50 -> 60% (8 nodes); MoE 30 -> 36%, 22 -> 34%. Memory unchanged with overlap;
bf16 gradients save 4-5 GiB. Estimate: `python3 scripts/estimate.py --overlap` (hidden = min(DP sync, one
micro-batch's compute)).

Time breakdown at 4 nodes (`scripts/time_breakdown.py day11_breakdown ...`, `plots/day11_breakdown.png`, seconds per
recorded step, mean over 16 ranks):

| Run | step | compute | exposed inside node | exposed across nodes | idle | hidden comm |
|---|---|---|---|---|---|---|
| dense, base | 3.21 | 2.75 | 0 | 0.44 | 0.02 | 0 |
| dense, overlap | 2.92 | 2.81 | 0 | 0.08 | 0.03 | 0.47 |
| MoE EP4, base | 4.70 | 2.31 | 1.07 | 1.15 | 0.17 | 0 |
| MoE EP4, overlap | 3.99 | 2.35 | 1.07 | 0.44 | 0.14 | 0.43 |

Before/after timelines of one step (rank 0): `plots/day11_timeline_dense.png`, `plots/day11_timeline_moe.png`
(`scripts/plot_timeline.py`, drawn from the SQLite export; no Nsight GUI on the cluster).
- **Dense: the sync is almost fully hidden.** Exposed 0.44 -> 0.08 s. Compute gets 2% slower (2.75 -> 2.81 s): NCCL
  kernels take GPU cores while they run. The overlapped collectives run on their own CUDA stream (27; compute on 7),
  in 49 buckets per step; their summed kernel time doubles (0.34 -> 0.58 s per step: small messages, sharing the
  GPU), which does not matter while compute covers it.
- **The gain grows with nodes** because the overlap window (one micro-batch's backward + forward) is larger when
  there are fewer micro-batches per GPU (GBS 256 on 8 nodes: 2), while the sync stays the same size. Strong scaling
  is where overlap matters most.
- **MoE gains more than the estimate.** Exposed cross-node comm fell by 0.71 s, but only 0.43 s was hidden. The rest
  was waiting: without overlap all GPUs queue at the sync for the slowest one (uneven routing gives some GPUs more
  tokens); the small AllReduce after the sync dropped from 0.13 to 0.01 s and the sync kernels got shorter. The
  estimator does not model waiting. The expert-weight sync gets its own stream (95) next to the dense-weight one (27).
- **MoE token exchange is not helped** (exposed 1.07 s in both) and its kernels get slower when the sync runs next to
  them (1.07 -> 1.27 s of SendRecv time per step; NVLink and GPU cores shared). It is now the largest exposed cost
  of MoE EP4: 27% of the step.
- **bf16 gradients add little once the sync is hidden** (1-5%), but save memory; precision of the gradient sums is
  lower (Megatron accumulates in fp32 locally).
- **Correctness:** dense losses identical to 3 decimals through step 50 (7.190 / 7.196 / 7.191 at 60). MoE losses
  drift apart from step 20 by up to +-0.05 in both directions (overlap_bf16 below base, overlap above): routing
  amplifies tiny rounding differences (one token switching expert changes everything after it); the load-balancing
  loss drifts the same way. Run-to-run noise of MoE, not an error.
- From now on all runs should use the overlap flags (Day 12 onward).

## Resiliency: checkpoint cost, a node failure, goodput (Day 12, 2026-12-06)
Setup: GPT 2.7B, 2 nodes, TP1 DP8, GBS 128, overlap on (`OVERLAP=1`), real data. Checkpoint format `torch_dist`, every
rank writes its share to /scratch. One checkpoint = 35 GB (14 B per parameter: bf16 weights, fp32 master weights,
Adam m and v). Parsers: `scripts/parse_ckpt.py ckpt|fault <job>`, `scripts/goodput.py`. 1.1 node-hours.

### Checkpoint cost per save (job 29525668, `RUNS=ckpt`: 100 steps each, a save every 20 steps)
Megatron's "elapsed time per iteration" leaves the save out, so the cost is taken from the time stamps of the step
lines (`--log-interval 1`): the gap between step N and N+1 after a save at step N.

| Saving | training waits per save | background write | step during the write | extra wall per save | loss at 100 |
|---|---|---|---|---|---|
| none | - | - | 2.88 s (normal step) | - | 6.765 |
| sync (default) | 26.5 s (33.4, 28.4, 22.3, 21.5, 18.9) | - | - | 26.4 s | 6.773 |
| async | **1.3 s** (0.9-1.8) | 32 s | 2.87 s (not slowed) | 2.3 s | 6.757 |

- **Async saving: 20x less stall.** `--async-save --use-persistent-ckpt-worker` (needs `nvidia_resiliency_ext`, 0.7.0
  in the container): each rank copies its shard to CPU memory (~1 s), training goes on, a separate process writes the
  files; the checkpoint counts (`latest_checkpointed_iteration.txt`) only when the write has finished, ~32 s later.
  The write does not slow the steps (CPU and PCIe are idle enough). The final save at the end of training is waited for.
- Sync saves get faster during the run (33 -> 19 s; Day 5: 26 -> 15 s): first writes to new /scratch files are slower.
  At ~1.1-1.8 GB/s for 8 writers, the filesystem, not the GPUs, sets the sync cost.

### One node failure with automatic resume (job 29525979, `RUNS=fault`, submitted with `--requeue`)
150 steps, async save every 25 steps. At step 65 a watcher killed every training process on the second node
(`pkill -9`, like a node crash). Slurm (`KillOnBadExit=1`) ended the whole step, the job requeued itself
(`scontrol requeue`), and the second attempt (`SLURM_RESTART_COUNT=1`) loaded the latest checkpoint and finished.

| Part of the lost time | seconds |
|---|---|
| detection: kill -> Slurm ended the training step (other node did not hang) | 6.7 |
| requeue: the job script requeues itself | 2.4 |
| **Slurm's requeue hold** (Reason=BeginTime) | **645** |
| queue wait for 2 nodes | 2 |
| start-up: container unpack 16 s, Megatron init ~70 s, checkpoint load 39 s (0.9 GB/s), first step 3 s | 129 |
| redo steps 52-65 (lost since the step-50 checkpoint) | 40 |
| **total** | **825 (13.7 min)** |

- **Unattended and exact:** resumed from step 50 (the save at 50 had finished 12 s before the kill), the 15 steps that
  both attempts ran agree within 0.00005 in loss, and the run reached step 150 with exit code 0.
- **The requeue hold dominates (78%).** Slurm holds a requeued job 10 minutes before it may start
  (`scripts/experiments/requeue_check.sbatch`, job 29525605). Its owner can lift it (`scontrol update JobId=<id>
  StartTime=now`, tested: restart 5 s later), but not from inside the job: Slurm stops the attempt before the next
  command runs. Without the hold and the queue, a failure costs 138 s + the redone steps. (War story #7.)
- Goodput of this short run: 32% (62% without the hold); most of it is the fixed start-up and hold over only 150 steps.

### Goodput vs checkpoint interval (`scripts/goodput.py`)
Model: a save every I steps (t = 2.88 s per step), stall s per save, restart cost R, a failure every M hours on
average: goodput = (I t / (I t + s)) x (1 - (R + (I t + s)/2) / M); best interval I t = sqrt(2 s M) (Young/Daly).

| Restart cost R | M | best sync: interval, goodput | best async: interval, goodput |
|---|---|---|---|
| 785 s (with the requeue hold) | 24 h | 735 steps, 96.6% | 164 steps, 98.5% |
| | 6 h | 363 steps, 91.6% | 82 steps, 95.3% |
| | 1 h | 143 steps, 67.8% | 33 steps, 75.8% |
| 138 s (hold lifted, nodes free) | 24 h | 735 steps, 97.4% | 164 steps, 99.3% |
| | 6 h | 363 steps, 94.5% | 82 steps, 98.3% |
| | 1 h | 143 steps, 84.6% | 33 steps, 93.6% |

- **Async saving lets you save 4-5x more often** for the same stall, so less work is redone after a failure: +4-8
  points of goodput when failures are frequent.
- **The restart cost sets the ceiling.** With the 10 min hold, a job that fails every hour cannot exceed ~76% whatever
  the interval; a fast restart (no hold, in-allocation retry, spare nodes) matters more than the save method then.
- M is a scenario: a job on N nodes fails N times as often as one node; large runs see failures every few hours.

## Serving an MoE model with vLLM on one node (Day 13, 2026-12-07, jobs 29558631 smoke, 29559165 full)
Setup: NGC vLLM container 26.11 (`scripts/pull_container.sh 26.11 vllm`, same release as the training container),
Qwen3-30B-A3B in bf16 (`scripts/get_model.sh`, weights on /scratch, loaded offline), one node,
`scripts/vllm_serve.sbatch`: one server with TP4 (4 GPUs) and one with TP1 (GPU 0). Load: random 1024-token
prompts, exactly 256 output tokens, concurrency C = 1-256, vLLM's own load generator on the same node.

Model (`config.json`): 48 layers, hidden 2048, 32 query heads, 4 KV heads, head dim 128, 128 experts per layer,
top-8, expert FFN 768. 30.5B parameters, of which 29.0B in experts (128 x 3 x 2048 x 768 x 48) and ~1.5B shared
(attention, embeddings, output layer); 3.3B active per token.

### Estimates (before the run)
- **KV cache per token:** 2 (K, V) x 48 layers x 4 KV heads x 128 x 2 B = 98,304 B (98 KB); a 1280-token request = 126 MB.
  - TP1: 0.90 x 80 GiB = 72 GiB for vLLM, minus 56.9 GiB weights, minus ~2-4 GiB activations and CUDA graphs:
    ~11-13 GiB of KV = 120-140k tokens = **~95-110 requests** of 1280 tokens. Above C ~100, requests queue.
  - TP4: each GPU holds 1 of the 4 KV heads (24.6 KB per token) and 14.2 GiB of weights, so ~55 GiB of KV per GPU,
    ~2.4M tokens: no limit in this sweep.
- **Decode is a memory read:** every decode step reads the weights of the experts in use, plus the KV cache, from HBM
  (A100: 2.04 TB/s). With B requests decoding together, an expert is used by none of them with probability
  (1 - 8/128)^B = 0.9375^B. So a step reads 2 B x (1.5B + 29.0B x (1 - 0.9375^B)) of weights:

  | B (requests decoding) | experts in use | weights read | step floor TP1 | step floor TP4 | tokens/s floor TP4 |
  |---|---|---|---|---|---|
  | 1 | 6% | 6.6 GB | 3.2 ms | 0.8 ms | 1,230 |
  | 8 | 40% | 26 GB | 13 ms | 3.2 ms | 2,500 |
  | 32 | 87% | 54 GB | 26 ms | 6.6 ms | 4,800 |
  | 64+ | ~100% | 61 GB | 30 ms | 7.5 ms | 8,500 at B 64 |

  (KV reads add B x ~1150 average tokens x 98 KB: 7 GB at B = 64.) Unlike a dense model, time per output token
  **grows 8x from B = 1 to 32** just because more experts are touched; after that it is nearly flat, and throughput
  rises with B again. Real steps are slower: 2 all-reduces per layer (TP4), kernel launches, small GEMMs.
- **Compute stays below the memory time** in decode: at B = 256 a step is 256 x 2 x 3.3B = 1.7 TFLOP, 2.7 ms on 4
  GPUs at 50% of 312 TFLOP/s, vs ~11 ms to read 61 GB weights + 29 GB KV. Decode stays memory-bound in the whole sweep.
- **Prefill** of one 1024-token prompt: 2 x 3.3B x 1024 = 6.8 TFLOP, ~30-55 ms on one GPU at 40-70% of peak. So TTFT
  at low C should be tens of ms (less on TP4), and grows at high C when prompts wait for each other.

### Results (job 29559165, `scripts/parse_vllm_bench.py`, `results/day13_serving.csv`, `plots/day13_serving.png`)
Prefix caching off (`--no-enable-prefix-caching`: with it on, the seeded random prompts hit the cache 38-42% in the
smoke test and made TTFT look better than it is), warm-up at 256 users, 0 kernel compiles during either sweep.
0.66 node-hours for both jobs.

| C | TP4 out tok/s (node) | TP4 TTFT p50 / p99 ms | TP4 TPOT p50 ms | TP1 out tok/s (1 GPU) | TP1 TTFT p50 / p99 ms | TP1 TPOT p50 ms |
|---|---|---|---|---|---|---|
| 1 | 196 | 66 / 72 | 4.9 | 130 | 73 / 76 | 7.4 |
| 4 | 546 | 126 / 196 | 6.8 | 280 | 145 / 243 | 13.7 |
| 16 | 1,443 | 238 / 576 | 10.5 | 688 | 312 / 872 | 22.0 |
| 64 | 2,882 | 247 / 1,993 | 20.0 | 1,377 | 500 / 3,549 | 44.7 |
| 128 | 3,955 | 261 / 4,069 | 29.9 | 1,512 | 1,884 / 8,364 | 73.2 |
| 256 | 4,280 | 350 / 9,069 | 57.2 | 1,512 | 22,871 / 38,069 | 75.8 |

- **Start-up.** vLLM read the weights straight from /scratch at ~0.2 GB/s (282 s in the smoke test, 10-38 s per 4 GB
  file, its own page-cache prefetch did not help): memory-mapped reads in small pieces are slow on Lustre. A plain
  parallel copy to node memory (`xargs -P 8 cp`, `STAGE=1`) took **5 s (12.2 GB/s)**, after which loading took 8 s.
  Server ready after 181 s (TP4) / 136 s (TP1): compile 25-27 s, CUDA graphs ~33 s, the rest process and engine start.
- **KV cache matches the estimate.** TP4: 2,415,584 tokens (est. 2.4M). TP1: 141,712 tokens = 110 requests of 1280
  tokens (est. 95-110). At C >= 128 TP1 is full: at most 131 requests running (they are on average part-way, so more
  than 110 fit), 124 waiting, KV usage 99.8%. Throughput stops at 5.91 req/s for both C = 128 and 256, and the wait
  shows up in TTFT: p50 1.9 s -> 22.9 s. TP4 runs all 256 at once, none waiting.
- **Decode at C = 1 is ~4 ms above the bandwidth floor, on both layouts.** TP4 4.9 ms (floor 0.8), TP1 7.4 ms (floor
  3.2). The same ~4 ms per step with and without tensor parallelism means it is not the all-reduces; it is a fixed
  per-step cost (scheduling, 48 layers of small MoE kernels, sampling). So 4x the GPUs give only 1.5x faster tokens
  for one user.
- **TPOT grows with load** (TP4: 4.9 -> 20 ms from C = 1 to 64): more experts are touched per step (estimate: floor
  0.8 -> 7.5 ms), and new prompts are prefilled in the same steps as the decodes (chunked prefill; each request brings
  1024 prompt tokens for 256 output tokens). ITL p99 of 50-90 ms at C >= 8 = steps that carried a prefill.
- **Per GPU, one-GPU servers give more tokens; TP4 gives lower latency.** At saturation TP1 makes 1,512 tok/s on one
  GPU, TP4 1,070 per GPU (4,280 per node). Four TP1 servers would give ~6,000 tok/s per node (1.4x TP4, not measured
  together), but each user waits longer (TPOT 7.4 vs 4.9 ms at C = 1, 76 vs 57 ms at full load), and each server's
  queue starts at ~110 requests.
- **Far from compute-bound.** TP4 at C = 256: 16.7 req/s x 1280 tokens x 2 x 3.3B FLOPs = 141 TFLOP/s on 4 GPUs =
  11% of peak. Serving this MoE is limited by memory reads and per-step overhead, not by FLOPs.
- **TTFT p99 at high C** is set by the start of each test, when all C requests arrive at once and their prefills queue
  (TP4 C = 256: p50 350 ms, p99 9.1 s). A real service with requests arriving over time would see a smaller tail.

## Serving across 2 nodes, and SGLang (Day 14, 2026-12-08)
Same model, load and settings as Day 13 (`scripts/vllm_serve.sbatch`). 2-node runs on vLLM's own multi-node launch:
the NGC vLLM image has no Ray, so node 0 runs `vllm serve --nnodes 2 --node-rank 0` (API server, scheduler, GPUs
0-3) and node 1 `--node-rank 1 --headless` (workers only). GPU traffic over NCCL with both IB ports
(`configs/nccl.env`); address exchange over ib0.
- `tp4pp2`: TP4 inside each node, PP2 across (node 0 has layers 1-24, node 1 layers 25-48).
- `tp8`: every layer split over all 8 GPUs, so its all-reduces cross InfiniBand.
- `sglang_tp4`: SGLang (NGC 26.11) on one node, TP4, radix (prefix) cache off, same load generator (vLLM's client
  with the plain OpenAI API).

### Estimates (before the runs)
Decode does 2 all-reduces per layer x 48 layers = 96 per step, of B x 2048 x 2 B (4 KB per token). nccl-tests
(NCCL 2.26.2, jobs 29443191, 29443213): 4 KB all-reduce ~14 µs in a node, ~28 µs across 2 nodes; 256 KB (64 tokens)
~17-31 µs vs ~46-110 µs.
- **TP8:** at C = 1, 96 x 28 µs = 2.7 ms of all-reduce per step (TP4 in a node: ~1.3 ms, less with vLLM's own
  all-reduce kernel); the weight floor halves (0.8 -> 0.4 ms). Expected TPOT ~6-7 ms, **slower than 1-node TP4
  (4.9 ms)** with twice the GPUs. At C = 64 the all-reduces add ~6.7 ms per step (96 x ~70 µs).
- **TP4+PP2:** a token still passes all 48 layers in order (half per node) plus one IB send of a few KB per step:
  TPOT at C = 1 ~ TP4's ~5 ms, no latency gain. Under load vLLM keeps one batch per stage in flight, so throughput
  can approach 2x one node, minus pipeline bubbles.
- **Upper bound, 2 x TP4 (one server per node):** each node serves C/2 users, so its numbers are 1-node TP4 at C/2
  (no new run): at 256 users 2 x 3,955 = 7,910 tok/s (989 per GPU), TPOT 30 ms. Expect TP4+PP2 below it and TP8 far
  below. A model that fits in a node should be served by replicas; split across nodes only when it does not fit.
- **KV room:** with 8 GPUs each holds 1/8 of the weights (7.1 GiB), so ~62 GiB of KV per GPU: never a limit.
- **SGLang TP4:** same GPUs, same class of kernels: expect within ~10-20% of vLLM; differences most likely in TTFT
  (scheduling and chunked prefill policy) and in the fixed per-step cost at C = 1.

### Results (jobs 29561383 smoke, 29565915 2-node, 29565916 SGLang; ~1.3 node-h)
`results/day14_serving.csv` (`parse_vllm_bench.py day14_serving 29559165 29565915 29565916`, TP4/TP1 rows from Day 13),
`plots/day14_serving.png` (Plot 4). Both 2-node jobs ran on one leaf switch. 0 kernel compiles after the warm-up.
NCCL: the groups that cross nodes (2 ranks on 2 nodes for PP, 8 ranks for TP8) use NET/IB on both ports with GPUDirect
RDMA (`GDRDMA`); the 4-GPU groups inside a node use NVLink. `ibv_query_port_speed ... errno 93` warnings are harmless
(NCCL falls back to 200 Gb/s).

| Users | | TP4, 1 node | TP4+PP2, 2 nodes | TP8, 2 nodes | 2 x TP4 (from TP4 at C/2) |
|---|---|---|---|---|---|
| 1 | TPOT p50 | 4.9 ms | 5.1 ms | 6.8 ms | - |
| 16 | tok/s (total) | 1,443 | 1,617 | 1,154 | 1,604 |
| 64 | tok/s | 2,882 | 2,891 | 2,429 | 3,760 |
| 128 | tok/s | 3,955 | 5,186 | 3,113 | 5,764 |
| 256 | tok/s | 4,280 | 6,558 | 3,590 | 7,910 |
| 256 | per GPU | 1,070 | 820 | 449 | 989 |
| 256 | TTFT / TPOT p50 | 350 / 57 ms | 587 / 32 ms | 380 / 68 ms | 261 / 30 ms |

- **TP4+PP2** matches the estimate: TPOT 5.1 ms at 1 user (no gain over one node, ~0.2 ms for the hand-over between
  nodes). Under load it reaches 83-91% of two independent TP4 servers (90% at 128 users, 83% at 256), 1.5x one node
  with 2x the GPUs. The 64-user point is low (77%, TTFT p99 2.8 s): not explained, one run only. TTFT stays flat at
  ~167 ms from 16 to 128 users, lower than TP4: a new prompt's prefill on node 0 overlaps decode on node 1.
- **TP8** matches the estimate too: TPOT 6.8 ms at 1 user (+2 ms = 96 all-reduces x ~20 µs extra across IB). It is
  slower than 1-node TP4 at every load and gives 0.84x its throughput with twice the GPUs: every layer waits for IB.
- **KV room, estimate wrong for TP8:** TP4+PP2 holds 5.48M tokens of KV, TP8 only 2.71M. The model has 4 KV heads; TP8
  cannot split 4 heads over 8 GPUs, so each head is stored twice and each GPU holds 1/4 of a token's KV, not 1/8.
  (Not a limit here, but it would be for long contexts: TP beyond the number of KV heads wastes memory.)
- **Conclusion:** a model that fits in one node is served best by one server per node (replicas, no traffic between
  nodes). If it must span nodes, TP inside the node and PP across, as in training; never TP across IB.

### SGLang vs vLLM, TP4 on one node (job 29565916)
| Users | vLLM tok/s | SGLang tok/s | vLLM TTFT p50 | SGLang TTFT p50 | vLLM TPOT p50 | SGLang TPOT p50 | vLLM ITL p50 / p99 | SGLang ITL p50 / p99 |
|---|---|---|---|---|---|---|---|---|
| 1 | 196 | 174 | 66 ms | 42 ms | 4.9 ms | 5.3 ms | 4.9 / 5.0 | 5.3 / 5.5 |
| 16 | 1,443 | 1,343 | 238 ms | 250 ms | 10.5 ms | 10.8 ms | 9.1 / 60 | 10.7 / 11.4 |
| 64 | 2,882 | 3,115 | 247 ms | 745 ms | 20.0 ms | 17.8 ms | 14.2 / 62 | 15.9 / 17.3 |
| 256 | 4,280 | 5,862 | 350 ms | 2,204 ms | 57 ms | 35 ms | 24.8 / 87 | 25.5 / 39 |

- Within ~10% up to 64 users, as estimated. At 256 users SGLang gives **1.37x** the throughput.
- The decode step itself is the same speed (ITL p50 24.8 vs 25.5 ms at 256 users). The difference is how new prompts
  (prefill) are mixed in. vLLM puts pieces of prefill into the running decode steps (chunked prefill): new users get
  their first token fast (TTFT 350 ms), but many decode steps get slower (ITL p99 87 ms, TPOT 57 ms). SGLang collects
  prompts into separate, larger prefill batches (chunk 8,192 tokens, up to 16,384 per batch): first tokens wait longer
  (TTFT 2.2 s) but decode runs undisturbed (ITL p99 39 ms) and the GPUs do more work per step.
- Neither is "faster": they pick different points on the TTFT vs TPOT trade-off. Both engines can be tuned toward
  the other (vLLM's token budget per step, SGLang's chunk size); we ran both with defaults.

### Design note: prefill/decode disaggregation (no measurement)
The trade-off above comes from prefill and decode sharing the same GPUs. Disaggregation (NVIDIA Dynamo, also built
into vLLM and SGLang) runs them on separate GPU pools: e.g. node 0 does only prefill, node 1 only decode, and each
request's KV cache moves from the prefill to the decode node (NIXL, GPUDirect RDMA over InfiniBand).

| Quantity | Value |
|---|---|
| KV per request (1,024 prompt tokens x 98,304 B) | 101 MB |
| Transfer at 25 / 44 GB/s (one HDR port / both, our nccl-tests) | 4 / 2.3 ms |
| Compared with TTFT at 1 user | 66 ms (3-6% added) |
| What it should remove (vLLM TP4, 256 users, expected) | ITL p99 87 ms -> ~p50 25 ms; TPOT 57 -> ~30 ms |

- **Gain:** decode steps never carry prefill, so ITL is steady (p99 ~ p50), and each pool can use its own layout
  (prefill wants compute and large batches, decode wants memory bandwidth and KV room).
- **Cost:** the KV transfer (small here), two pools to size (the right prefill:decode ratio depends on prompt vs
  answer length and moves with the traffic), and idle prefill GPUs at low load.
- **When it pays:** long prompts (RAG, code), strict ITL targets, steady high load on many nodes. For this model and
  load on 1-2 nodes, replicas with tuned chunked prefill are simpler and nearly as good.

## Profilers (checked 2026-12-02, job 29443821)
- `module load nvhpc/26.1-gcc-13.4.0`: Nsight Systems 2025.6.1 (`nsys`), Nsight Compute 2025.4 (`ncu`). The `ncu` in the pytorch module is a broken stub.
- Driver setting `RmProfilingAdminOnly: 0`, so GPU counters are open to normal users.
- Tested on one GPU with `scripts/experiments/profiler_check.sbatch`: nsys timeline with NVTX, nsys `--gpu-metrics-devices` (627k samples), nsys `--nic-metrics` (IB counters of both ports), and ncu on one kernel all work.
- In the container (Day 9): Nsight Systems 2026.5.2. `--nic-metrics` takes `lf`/`hf`/`hf-via-dts`/`none` (not
  `true`); needs the host's `libibmad.so.5` on the library path. `nsys recipe` (multi-report analysis) works there.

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
- Would an expert layout with 2 GPUs per node in each expert-DP ring (EP2) or `NCCL_NET_GDR_LEVEL=SYS` win back the
  ~3% lost to the missing GPUDirect RDMA? (Less important since Day 11: the expert sync is now mostly hidden.)
- MoE after overlap: the token exchange inside the node is the largest exposed cost (1.07 s of 3.99 s at 4 nodes).
  Megatron's EP communication overlap or a shared-expert overlap could hide it.
- MoE: does dropless routing catch up with capacity 1.0 once the router is balanced (longer run)? EP8 with allgather
  was not rerun. (Overlap answered on Day 11: MoE strong scaling at 8 nodes 62% -> 93%; 16 nodes not measured.)
- Resiliency: restart inside the same allocation (a retry loop in the job script, or spare nodes) instead of requeue
  would avoid the 10 min hold; measure it. Does the checkpoint load (39 s, 0.9 GB/s) get faster with more nodes reading
  in parallel?
- Is the layout the same on every a100_80 node? Spot-check another node's `nvidia-smi topo -m` in the 2-node run.
