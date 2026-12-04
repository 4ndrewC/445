# Shared helpers for cluster.sh, pull_checkpoints.sh and pull_results.sh. Source this file; don't run it.
#
# Provides: FT_DIR, PROJECT_ROOT, LOCAL_CKPT, load_cluster_env, remote_bash, remote_rsync_target,
#           RSYNC_SSH, SYNC_EXCLUDES, master_alive, need_master.

COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FT_DIR="$(dirname "$COMMON_DIR")"                       # ml/
PROJECT_ROOT="$(cd "$FT_DIR/.." && pwd)"                # the project root (parent of ml/)
LOCAL_CKPT="$FT_DIR/checkpoints"
DEFAULT_ENV_FILE="$FT_DIR/cluster.env"

die() { echo "error: $*" >&2; exit 1; }

# What never goes to the cluster (rsync filter syntax, relative to PROJECT_ROOT).
SYNC_EXCLUDES=(
  --exclude '/.git/' --exclude '/.venv/' --exclude '/build/'
  --exclude '/ml/cluster.env'            # personal settings
  --exclude '/ml/checkpoints/*/'         # local copies of pulled runs (the README is kept)
  --exclude '/ml/results/preds/'         # large pulled prediction files
  --exclude '/ml/cluster/logs/'
  --exclude '__pycache__/' --exclude '*.pyc' --exclude '*.o' --exclude '*.d'
  # Laptop-only folders of this project (data lives on the cluster; prep.slurm downloads it there).
  --exclude '/ml/.venv/' --exclude '/ml/work/' --exclude '/ml/legacy/'
  --exclude '/stm32-fft/' --exclude '/stm32-blink/' --exclude '/esp32-genre/' --exclude '/pres/' --exclude '/data/' --exclude '/checkpoints/'
  --exclude '/.vscode/' --exclude '/*.ipynb' --exclude '/*.zip' --exclude '/*.docx' --exclude '/*.pdf'
  --exclude '/ml/*.ipynb' --exclude '.pytest_cache/'
)

load_cluster_env() {
  local env_file="${1:-$DEFAULT_ENV_FILE}"
  [[ -f "$env_file" ]] || die "no settings file at $env_file
  Copy $FT_DIR/cluster.env.example to cluster.env and fill it in."
  # shellcheck disable=SC1090
  source "$env_file"
  : "${CLUSTER_HOST:=}" "${CLUSTER_USER:=}" "${CLUSTER_PORT:=22}" "${SSH_KEY:=}" "${CLUSTER_DIR:=}"
  : "${CONTROL_PERSIST:=8h}" "${SLURM_ACCOUNT:=}" "${SLURM_PARTITION:=cpu}" "${CLUSTER_MODULES:=python}"
  : "${SLURM_EXTRA_ARGS:=}"
  [[ -n "$CLUSTER_HOST" ]] || die "CLUSTER_HOST is empty in $env_file"
  [[ -n "$CLUSTER_DIR" ]] || die "CLUSTER_DIR is empty in $env_file"
  [[ "$CLUSTER_DIR" == /* ]] || die "CLUSTER_DIR must be an absolute path"
  [[ "$CLUSTER_PORT" =~ ^[0-9]+$ ]] || die "CLUSTER_PORT must be a number"
  CLUSTER_DIR="${CLUSTER_DIR%/}"
  REMOTE_CKPT="$CLUSTER_DIR/ml/checkpoints"

  TARGET="$CLUSTER_HOST"; [[ -n "$CLUSTER_USER" ]] && TARGET="$CLUSTER_USER@$CLUSTER_HOST"
  # One shared, already-authenticated connection (opened by `cluster.sh connect`).
  CONTROL_PATH="$HOME/.ssh/spark-cm-%C"
  # Keepalives: an idle connection is not dropped by a router, and short network outages (up to ~30 min) are tolerated.
  SSH_BASE=(-p "$CLUSTER_PORT" -o "ControlPath=$CONTROL_PATH" -o ServerAliveInterval=60 -o ServerAliveCountMax=30)
  [[ -n "$SSH_KEY" ]] && SSH_BASE+=(-i "$SSH_KEY")
  # Everything except `connect` only reuses the shared connection and never prompts.
  SSH_OPTS=("${SSH_BASE[@]}" -o ControlMaster=no -o BatchMode=yes -o ConnectTimeout=20)
  RSYNC_SSH="ssh $(printf '%q ' "${SSH_OPTS[@]}")"
}

is_local() { [[ "$CLUSTER_HOST" == local ]]; }

master_alive() {
  is_local && return 0
  ssh "${SSH_BASE[@]}" -O check "$TARGET" >/dev/null 2>&1
}

need_master() {
  master_alive || die "not connected to the cluster. Run this in your own terminal first (it asks for password + Duo):
    $FT_DIR/tools/cluster.sh connect"
}

# remote_bash [--login] ARG... <<'EOF' script EOF
# Runs a bash script from stdin on the cluster; ARGs become $1, $2, ...
# --login loads the login environment (needed for `module`), but may print banners.
remote_bash() {
  local login=()
  if [[ "${1:-}" == --login ]]; then login=(-l); shift; fi
  if is_local; then
    bash "${login[@]}" -s -- "$@"
  else
    local q=() a
    for a in "$@"; do q+=("$(printf '%q' "$a")"); done
    ssh "${SSH_OPTS[@]}" "$TARGET" bash "${login[@]}" -s -- "${q[@]}"
  fi
}

# rsync destination/source string for a path on the cluster.
remote_rsync_target() {
  if is_local; then echo "$1"; else echo "$TARGET:$(printf '%q' "$1")"; fi
}

rsync_remote() {  # rsync with the right transport; args as for rsync
  if is_local; then rsync "$@"; else rsync -z -e "$RSYNC_SSH" "$@"; fi
}
