#!/bin/bash
# Day 12 check (CPU, ~2 minutes): can a job requeue itself on Levante, and what does it see after?
#
#   sbatch --requeue --open-mode=append scripts/experiments/requeue_check.sbatch
#
# Levante's Slurm has JobRequeue=0: jobs are not requeue-able unless submitted with --requeue.
# The fault-injection run (RUNS=fault in scripts/megatron_train.sbatch) relies on:
#   - a job may run "scontrol requeue" on itself,
#   - the requeued job keeps its id and gets SLURM_RESTART_COUNT = 1, 2, ...,
#   - with --open-mode=append the output file keeps the earlier attempts,
#   - how long the requeued job waits before it runs again.
# Result (job 29525605, 2026-12-06): all of the above work. Slurm ends the attempt within a second of
# "scontrol requeue"; the requeued job is then held 10 minutes (Reason=BeginTime, EligibleTime =
# requeue + 10 min). "scontrol update JobId=<id> StartTime=now" by the owner lifts the hold: the job
# ran again 5 s later with SLURM_RESTART_COUNT=1, output appended to the same file.
#SBATCH --job-name=requeue-check
#SBATCH --partition=shared
#SBATCH --account=bm1233
#SBATCH --ntasks=1
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out

echo "attempt start $(date '+%F %T')  job $SLURM_JOB_ID  SLURM_RESTART_COUNT=${SLURM_RESTART_COUNT:-unset}  node $(hostname -s)"
if [ "${SLURM_RESTART_COUNT:-0}" -eq 0 ]; then
  echo "first attempt: requeue myself at $(date '+%F %T')"
  scontrol requeue "$SLURM_JOB_ID"
  echo "scontrol requeue exit code $?"
  sleep 30            # Slurm should end this attempt now; if it does not, the next line shows it
  echo "still running 30 s after the requeue (unexpected)"
else
  echo "restarted attempt: done"
fi
