#!/bin/bash
# Can a GPU node mount images without root? Decides between:
#   - unprivileged Apptainer (mounts .sif via FUSE/squashfuse in a user namespace: seconds), or
#   - unpacking the image (Levante's Singularity 3.8 "Converting SIF file to temporary sandbox").
#   sbatch scripts/experiments/fuse_check.sbatch     (needs containers/alpine.sif)
#SBATCH --job-name=fuse-check
#SBATCH --partition=gpu
#SBATCH --account=bm1233_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=a100_80:1
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out

type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
cd "$SLURM_SUBMIT_DIR"
check() { printf '\n== %s\n' "$1"; shift; "$@" 2>&1; echo "-> exit $?"; }

echo "node: $(hostname -s)  kernel: $(uname -r)"
check "/dev/fuse exists and is world read/write (crw-rw-rw-)" ls -l /dev/fuse
check "fuse filesystem registered in kernel"                 grep -w fuse /proc/filesystems
check "squashfs filesystem registered in kernel"             grep -w squashfs /proc/filesystems
check "user namespaces allowed (max > 0)"                    cat /proc/sys/user/max_user_namespaces
check "can create a user namespace as this user"             unshare --user --map-root-user --mount true
check "can open /dev/fuse read/write"                        python3 -c 'import os; os.close(os.open("/dev/fuse", os.O_RDWR)); print("ok")'
check "FUSE helper tools present"                            bash -c 'which fusermount fusermount3 squashfuse fuse-overlayfs || true'
check "node-local /tmp space (for unpacking images)"         df -h /tmp

module load singularity/3.8.5-gcc-11.2.0
check "Singularity 3.8 on alpine.sif: mount or unpack? (time)" \
      bash -c 'time singularity exec containers/alpine.sif cat /etc/alpine-release'
