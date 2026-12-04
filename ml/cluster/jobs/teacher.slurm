#!/bin/bash
# Pretrained-model embeddings of every song (full songs streamed again, nothing kept but embeddings), then the probe
# whose out-of-fold predictions are the soft labels. Resumable.
#SBATCH --job-name=aieq-teacher
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --time=06:00:00
source ml/cluster/jobs/_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
LOCAL="${TMPDIR:-/tmp}/aieq-$SLURM_JOB_ID"; mkdir -p "$LOCAL/hf"; trap 'rm -rf "$LOCAL"' EXIT
export HF_HOME="$LOCAL/hf"
python ml/teacher.py embed --workers 15 --tmp "$LOCAL"
python ml/teacher.py probe
