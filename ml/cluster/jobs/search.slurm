#!/bin/bash
# Stage 1 of the search: 8 shards, one GPU each, validation only. Finished configs are skipped on resubmit.
#SBATCH --job-name=aieq-search
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=06:00:00
#SBATCH --array=0-7
source ml/cluster/jobs/_env.sh
LOCAL="${TMPDIR:-/tmp}/aieq-$SLURM_JOB_ID"; mkdir -p "$LOCAL"; trap 'rm -rf "$LOCAL"' EXIT
rsync -a --exclude teacher "$AIEQ_WORK/cache/" "$LOCAL/"; export AIEQ_CACHE="$LOCAL"
python ml/search.py run --shard "$SLURM_ARRAY_TASK_ID" --of 8
