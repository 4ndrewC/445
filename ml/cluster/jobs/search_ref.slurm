#!/bin/bash
# Sanity check of the search code: config 0 only (today's recipe; ml/study.py scored 0.582 +- 0.007 on validation).
#SBATCH --job-name=aieq-ref
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=00:30:00
source ml/cluster/jobs/_env.sh
LOCAL="${TMPDIR:-/tmp}/aieq-$SLURM_JOB_ID"; mkdir -p "$LOCAL"; trap 'rm -rf "$LOCAL"' EXIT
rsync -a --exclude teacher "$AIEQ_WORK/cache/" "$LOCAL/"; export AIEQ_CACHE="$LOCAL"
python ml/search.py run --shard 0 --of 183
