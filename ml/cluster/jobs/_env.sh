# Source this at the top of every Slurm job script:
#   source ml/cluster/jobs/_env.sh
# Jobs are submitted from the project root (cluster.sh does this), so paths are relative to it.
# Loads the modules, activates the venv made by `cluster.sh setup`, and prints job metadata.

set -euo pipefail
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
[[ -d ml ]] || { echo "run jobs from the project root (got $PROJECT_ROOT)" >&2; exit 1; }

CLUSTER_MODULES="python"
# shellcheck disable=SC1091
[[ -f ml/cluster/site.env ]] && source ml/cluster/site.env

module reset >/dev/null 2>&1 || true
# shellcheck disable=SC2086
module load $CLUSTER_MODULES
[[ -f .venv/bin/activate ]] || { echo "no .venv: run 'cluster.sh setup' (or see CLAUDE.md) first" >&2; exit 1; }
# shellcheck disable=SC1091
source .venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1

echo "job ${SLURM_JOB_ID:-local} '${SLURM_JOB_NAME:-}' on $(hostname) at $(date -u +%FT%TZ)"
echo "cpus=${SLURM_CPUS_PER_TASK:-?} mem=${SLURM_MEM_PER_NODE:-?}MB python=$(python --version 2>&1)"
module list 2>&1 | tail -n +2 || true

# --- project additions (genre classifier) ---
# Data, feature caches and in-progress runs live in ml/work on the cluster (never pushed from the laptop).
export AIEQ_WORK="${AIEQ_WORK:-$PROJECT_ROOT/ml/work}"
mkdir -p "$AIEQ_WORK"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU visible"
