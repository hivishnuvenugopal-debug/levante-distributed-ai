# Run the NGC PyTorch container (a Singularity .sif file) inside a Slurm job.
# Not run on its own: job scripts load it with
#
#   source scripts/container.sh            # needs SIF=containers/pytorch_26.11.sif
#   container_unpack                       # once per job, before the first srun
#   srun ... "${CONTAINER[@]}" python ...  # CONTAINER = the command that enters the container
#   container_cleanup                      # at the end of the job
#
# Why unpack by hand: Singularity 3.8 on Levante is not installed with root rights, so it cannot
# mount a .sif file directly. Instead every `singularity exec image.sif` unpacks the whole image
# (9.9 GB packed, 25 GB unpacked, ~1 minute) to a temporary folder first. With 4 tasks per node
# that would be 4 unpacks (100 GB of RAM, since /tmp on the GPU nodes is in memory).
# So we unpack once per node into a "sandbox" folder and let all 4 tasks run from it (~3 s start).

type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load singularity/3.8.5-gcc-11.2.0

# Node-local folder for the unpacked image; the job id keeps jobs apart.
# The name comes from the .sif file (pytorch_26.11.sif -> pytorch_26.11), so the same helper
# serves the training image (PyTorch) and the serving image (vLLM, Day 13).
SANDBOX="/tmp/$USER-$(basename "$SIF" .sif)-$SLURM_JOB_ID"

# The command that enters the container:
#   --nv              make the node's NVIDIA driver and GPUs visible inside
#   -B /work,/scratch make these file systems visible inside (/home is visible by default)
CONTAINER=(singularity exec --nv -B /work,/scratch "$SANDBOX")

# Triton (the GPU compiler behind torch.compile, which Megatron uses for some fused kernels) looks
# for the driver library libcuda.so.1 in the system library cache. In this image the cache only
# names /usr/local/cuda/compat/lib, which does not exist, so Triton fails with
# "libcuda.so cannot found!" (job 29452075). --nv puts the node's real driver library in
# /.singularity.d/libs; tell Triton to use it. (Variables set here pass into the container.)
export TRITON_LIBCUDA_PATH=/.singularity.d/libs

# srun options for "one task on each node of the job" (unpack and cleanup).
ONE_TASK_PER_NODE=(--nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1
                   --cpus-per-task="$SLURM_CPUS_PER_TASK")

container_unpack() {
  echo "unpacking $SIF to $SANDBOX on every node ($(date +%T))"
  # One task per node. --ntasks must be given too: with only --ntasks-per-node=1, Slurm keeps the
  # job's 4 tasks per node and all 4 would unpack into the same folder (seen in job 29452060).
  # SINGULARITY_TMPDIR: the build's own scratch space, also node-local /tmp.
  srun "${ONE_TASK_PER_NODE[@]}" bash -c "
    export SINGULARITY_TMPDIR=\$(mktemp -d /tmp/$USER-sing-XXXX)
    singularity build --sandbox '$SANDBOX' '$SIF' > /dev/null 2>&1
    ok=\$?
    rm -rf \"\$SINGULARITY_TMPDIR\"
    [ \$ok -eq 0 ] || { echo \"unpack FAILED on \$(hostname -s)\"; exit 1; }"
  # Stop the whole job if any node failed: nothing after this can run without the container.
  if [ $? -ne 0 ]; then echo "stopping: container unpack failed"; exit 1; fi
  echo "unpack done ($(date +%T))"
}

container_cleanup() {
  # Free the 25 GB of node memory again (nodes are shared with later jobs).
  srun "${ONE_TASK_PER_NODE[@]}" rm -rf "$SANDBOX"
}
