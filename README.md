# levante-distributed-ai

Distributed GPU training and inference experiments on the DKRZ Levante GPU partition
(4 × NVIDIA A100-SXM4-80GB per node, 2 × HDR200 InfiniBand per node).

Current stage: environment setup and NCCL communication tests. Next: NCCL sweeps,
Megatron-LM dense/MoE scaling, profiling, fault tolerance, multi-node inference.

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
- Current runtime: the `pytorch/2.5.1` module (NCCL 2.26.2, PXN off). The NGC 26.11 image is kept for later use.

Details in [war_stories.md](war_stories.md) and [notes.md](notes.md).
