#!/bin/bash
# Stage 2: best configs by validation + the reference, 5 fresh seeds, song-level fine-tunes, winner by validation, test once.
#SBATCH --job-name=aieq-final
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=12:00:00
source ml/cluster/jobs/_env.sh
LOCAL="${TMPDIR:-/tmp}/aieq-$SLURM_JOB_ID"; mkdir -p "$LOCAL"; trap 'rm -rf "$LOCAL"' EXIT
rsync -a --exclude teacher "$AIEQ_WORK/cache/" "$LOCAL/"; export AIEQ_CACHE="$LOCAL"
python ml/search.py final
