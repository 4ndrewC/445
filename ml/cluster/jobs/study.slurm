#!/bin/bash
# The whole-song study (ml/study.py): window models (2 data x 3 seeds), then song models fine-tuned from them
# (4 song parts x 2 data x 3 seeds), then ml/results/RESULTS.md. Finished runs are skipped, interrupted runs
# resume from last.pt, so resubmitting continues where it stopped.
# Runs share one A40: 6 processes x 2 CPU threads; feature caches are copied to node-local disk first.
#SBATCH --job-name=aieq-study
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=10:00:00
source ml/cluster/jobs/_env.sh
LOCAL="${TMPDIR:-/tmp}/aieq-cache-${SLURM_JOB_ID:-local}"; mkdir -p "$LOCAL"; trap 'rm -rf "$LOCAL"' EXIT
t0=$(date +%s); rsync -a "$AIEQ_WORK/cache/" "$LOCAL/"; echo "cache copied to $LOCAL in $(( $(date +%s) - t0 )) s ($(du -sh "$LOCAL" | cut -f1))"
export AIEQ_CACHE="$LOCAL"
P="${PARALLEL:-6}"
rc=0
python ml/study.py grid --stage win --parallel "$P" --threads 2 || rc=1
python ml/study.py grid --stage song --parallel "$P" --threads 2 || rc=1
python ml/aggregate.py
exit $rc
