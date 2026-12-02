#!/bin/bash
# Record GPU / NIC / NUMA topology of a Levante GPU node.
#   sbatch scripts/inspect_node.sh      (writes results/topology/<host>.txt)
#SBATCH --job-name=inspect-node
#SBATCH --partition=gpu
#SBATCH --account=bm1233_gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=a100_80:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

set +e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p results/topology
out="results/topology/$(hostname -s).txt"

section() { printf '\n===== %s =====\n' "$*"; }
run() { section "$*"; "$@" 2>&1 || echo "(failed: exit $?)"; }

{
  section "host"; hostname; date -Is; uname -r
  run nvidia-smi
  run nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,memory.total --format=csv
  run nvidia-smi topo -m
  run nvidia-smi nvlink -s
  section "infiniband (device port link_layer state rate)"
  for d in /sys/class/infiniband/*; do
    for p in "$d"/ports/*; do
      echo "$(basename "$d") $(basename "$p") $(cat "$p/link_layer") $(cat "$p/state") $(cat "$p/rate")"
    done
  done
  section "infiniband -> netdev"
  for d in /sys/class/infiniband/*; do echo "$(basename "$d"): $(ls "$d/device/net" 2>/dev/null | tr '\n' ' ')"; done
  section "NIC NUMA nodes"
  for d in /sys/class/infiniband/*; do echo "$(basename "$d") numa=$(cat "$d/device/numa_node")"; done
  run ibv_devinfo
  section "network interfaces (name, state)"; ip -br link | awk '{print $1, $2}'
  run lscpu
  run numactl -H
  section "GPUDirect RDMA kernel modules"; lsmod | grep -E 'nvidia_peermem|nv_peer_mem|gdrdrv' || echo "none loaded"
} > "$out"

echo "wrote $out"
