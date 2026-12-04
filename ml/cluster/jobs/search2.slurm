#!/bin/bash
# Round 2 (ml/search2.py): controlled one-change-at-a-time runs, 8 shards, validation only.
#SBATCH --job-name=aieq-search2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=06:00:00
#SBATCH --array=0-7
source ml/cluster/jobs/_env.sh
LOCAL="${TMPDIR:-/tmp}/aieq-$SLURM_JOB_ID"; mkdir -p "$LOCAL"; trap 'rm -rf "$LOCAL"' EXIT
rsync -a --exclude teacher "$AIEQ_WORK/cache/" "$LOCAL/"; export AIEQ_CACHE="$LOCAL"
python ml/search2.py run --shard "$SLURM_ARRAY_TASK_ID" --of 8
