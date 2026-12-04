#!/bin/bash
# Download + prepare all data (idempotent: resubmit to resume; finished shards are kept).
#   GTZAN 1.2 GB + FMA 30 s clips 4.2 GB (kept, ~7.5 GB with caches) and ~9,100 FMA full-length songs
#   (~68 GB streamed through node-local disk, only ~12 GB of uint8 log-mel shards kept) in ml/work/.
# CPU work, but the account only has GPU partitions, so it holds one GPU (0.5 SU per hour on gpuA40x4).
#SBATCH --job-name=aieq-prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48g
#SBATCH --time=12:00:00
source ml/cluster/jobs/_env.sh
TMP="${TMPDIR:-/tmp}/aieq-prep-${SLURM_JOB_ID:-local}"; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
python ml/prep.py --workers "${SLURM_CPUS_PER_TASK:-8}" --tmp "$TMP"
du -sh "$AIEQ_WORK"/data/* "$AIEQ_WORK"/cache/* 2>/dev/null || true
