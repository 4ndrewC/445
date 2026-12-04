#!/bin/bash
# Gate for the search: unit tests, then every training path for 1-2 epochs and the teacher on 6 songs (temp folder).
#SBATCH --job-name=aieq-ssmoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --time=00:40:00
source ml/cluster/jobs/_env.sh
NO_FIT=1 python -m pytest -q ml/tests
LOCAL="${TMPDIR:-/tmp}/aieq-$SLURM_JOB_ID"; mkdir -p "$LOCAL/cache" "$LOCAL/hf" "$LOCAL/teacher"; trap 'rm -rf "$LOCAL"' EXIT
export HF_HOME="$LOCAL/hf"
AIEQ_TEACHER_DIR="$LOCAL/teacher" python ml/teacher.py embed --limit 2 --workers 6 --tmp "$LOCAL"
ls -la "$LOCAL/teacher"; [ -f "$LOCAL/teacher/emb_000.npz" ]
rsync -a --exclude teacher "$AIEQ_WORK/cache/" "$LOCAL/cache/"; export AIEQ_CACHE="$LOCAL/cache"
python ml/search.py smoke
