#!/usr/bin/env bash
# Run training jobs on a Slurm cluster (built for NCSA Delta) from the laptop.
#
#   cluster.sh connect            log in once (password + Duo); later commands reuse this login
#   cluster.sh status             is the shared login open?
#   cluster.sh disconnect         close it
#
#   cluster.sh push               copy the project (code + data) to $CLUSTER_DIR; never deletes there
#   cluster.sh setup              create/update the Python venv on the cluster (light; login node)
#   cluster.sh submit JOB [--no-push] [-- SBATCH_ARGS...]
#                                 push, then sbatch JOB (path relative to the project root),
#                                 e.g. cluster.sh submit ml/cluster/jobs/smoke.slurm
#   cluster.sh queue              your jobs in the Slurm queue
#   cluster.sh logs JOBID [-f] [-n LINES]
#                                 show (or follow) a job's output
#   cluster.sh wait JOBID [--pull] [--every SECONDS]
#                                 wait until the job ends, show its result, optionally pull checkpoints
#   cluster.sh cancel JOBID       scancel
#   cluster.sh accounts           list Slurm accounts / balances (Delta `accounts` command)
#   cluster.sh run CMD...         run a short command in $CLUSTER_DIR on the LOGIN node
#                                 (quick checks only: Delta kills real work on login nodes)
#   cluster.sh pull [ARGS...]     same as tools/pull_checkpoints.sh ARGS...
#
# Global option (before the command): --env FILE   settings file (default ml/cluster.env)
#
# Only `connect` is interactive. Everything else runs unattended over the shared login, so it is
# safe to call from scripts and agents once you have connected.

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cluster_common.sh"

usage() { sed -n '2,29p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

ENV_FILE="$DEFAULT_ENV_FILE"
if [[ "${1:-}" == --env ]]; then [[ $# -ge 2 ]] || die "--env needs a file"; ENV_FILE="$2"; shift 2; fi
CMD="${1:-}"; [[ $# -gt 0 ]] && shift
case "$CMD" in ""|-h|--help|help) usage; exit 0 ;; esac

load_cluster_env "$ENV_FILE"
JOBS_LEDGER="$FT_DIR/cluster/jobs.log"
REMOTE_LOGS_REL="ml/cluster/logs"

need_slurm_account() {
  [[ -n "$SLURM_ACCOUNT" ]] || die "SLURM_ACCOUNT is empty in $ENV_FILE (run: cluster.sh accounts)"
}

# Delta asks jobs to declare which shared file system they use.
fs_constraint() {
  case "$CLUSTER_DIR" in
    /work/hdd/*) echo work ;;
    /projects/*) echo projects ;;
    *) echo "" ;;
  esac
}

valid_jobid() { [[ "$1" =~ ^[0-9]+(_[0-9]+)?$ ]] || die "not a job id: $1"; }

cmd_connect() {
  is_local && { echo "local mode: nothing to connect"; return; }
  if master_alive; then echo "Already connected to $TARGET."; return; fi
  mkdir -p "$HOME/.ssh"; chmod 700 "$HOME/.ssh"
  echo "Logging in to $TARGET (password, then Duo). The login stays open for $CONTROL_PERSIST."
  [[ "$CLUSTER_HOST" == *delta.ncsa.illinois.edu ]] && echo "Delta host key (ED25519) should be SHA256:mIv7OqNSuuWnu1tlY//wG4gWAn4z0mbE11KkBXDAY/g"
  ssh "${SSH_BASE[@]}" -o ControlMaster=yes -o "ControlPersist=$CONTROL_PERSIST" -fN "$TARGET"
  master_alive && echo "Connected. Other commands will reuse this login." || die "login did not stay open"
}

cmd_status() {
  if master_alive; then echo "connected to $TARGET (project dir: $CLUSTER_DIR)"
  else echo "not connected (run: cluster.sh connect)"; return 1; fi
}

cmd_disconnect() {
  is_local && return 0
  ssh "${SSH_BASE[@]}" -O exit "$TARGET" 2>/dev/null && echo "Disconnected." || echo "Was not connected."
}

cmd_push() {
  need_master
  echo "Pushing $PROJECT_ROOT -> $TARGET:$CLUSTER_DIR"
  remote_bash "$CLUSTER_DIR" "$CLUSTER_MODULES" <<'EOF'
set -e
mkdir -p "$1/ml/cluster/logs"
printf 'CLUSTER_MODULES=%q\n' "$2" > "$1/ml/cluster/site.env"
EOF
  # No --delete: results written on the cluster are never removed by a push.
  rsync_remote -a --human-readable --info=stats1 "${SYNC_EXCLUDES[@]}" \
    --exclude '/ml/cluster/jobs.log' --exclude '/ml/cluster/site.env' \
    "$PROJECT_ROOT/" "$(remote_rsync_target "$CLUSTER_DIR")/"
}

cmd_setup() {
  need_master
  local req="ml/requirements-cluster.txt"
  [[ -f "$PROJECT_ROOT/$req" ]] || die "missing $req"
  cmd_push
  echo "Setting up the Python venv on the cluster (modules: $CLUSTER_MODULES) ..."
  remote_bash --login "$CLUSTER_DIR" "$CLUSTER_MODULES" "$req" <<'EOF'
set -e
cd "$1"
module reset >/dev/null 2>&1 || true
# shellcheck disable=SC2086
module load $2
python3 -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r "$3"
# Optional extras (metrics that may need a compiler or are heavy). Failure here is not fatal.
if [ -f ml/requirements-optional.txt ]; then
  .venv/bin/python -m pip install -q -r ml/requirements-optional.txt || echo "WARNING: some optional packages failed to install (metrics will be skipped)"
fi
echo "venv ready: $(.venv/bin/python --version)"
.venv/bin/python -m pip list --format=freeze | grep -i -E '^(numpy|scipy|torch|soundfile|onnxruntime|pesq|pystoi|speechbrain|transformers)=' || true
EOF
}

cmd_submit() {
  need_master; need_slurm_account
  local job="${1:-}"; [[ -n "$job" ]] || die "usage: cluster.sh submit JOB [--no-push] [-- SBATCH_ARGS...]"
  shift
  local push=1 extra=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --no-push) push=0 ;;
      --) shift; extra=("$@"); break ;;
      *) die "unknown option: $1" ;;
    esac
    shift
  done
  job="${job#./}"
  [[ "$job" != /* && "$job" != *..* ]] || die "JOB must be a path inside the project, relative to its root"
  [[ -f "$PROJECT_ROOT/$job" ]] || die "no such job script: $PROJECT_ROOT/$job"
  [[ $push -eq 1 ]] && cmd_push

  local args=(--parsable "--account=$SLURM_ACCOUNT" "--partition=$SLURM_PARTITION"
              "--output=$REMOTE_LOGS_REL/%x-%j.out")
  local c; c="$(fs_constraint)"; [[ -n "$c" ]] && args+=("--constraint=$c")
  # Site-wide extras from cluster.env (e.g. --gpus-per-node=1), split on spaces.
  local site_extra=(); read -r -a site_extra <<< "$SLURM_EXTRA_ARGS"
  args+=("${site_extra[@]}" "${extra[@]}" "$job")

  local out jobid
  out="$(remote_bash --login "$CLUSTER_DIR" "${args[@]}" <<'EOF'
set -e
cd "$1"; shift
mkdir -p ml/cluster/logs
sbatch "$@"
EOF
)" || die "sbatch failed: $out"
  jobid="$(printf '%s\n' "$out" | grep -E '^[0-9]+(;.*)?$' | tail -1 | cut -d';' -f1)"
  [[ -n "$jobid" ]] || die "could not read a job id from sbatch output: $out"
  mkdir -p "$(dirname "$JOBS_LEDGER")"
  printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$jobid" "$job" "${extra[*]:-}" >> "$JOBS_LEDGER"
  echo "Submitted job $jobid ($job). Follow it with: cluster.sh logs $jobid -f   or   cluster.sh wait $jobid --pull"
}

cmd_queue() {
  need_master
  remote_bash --login <<'EOF'
squeue -u "$USER" -o '%.10i %.14P %.24j %.8T %.10M %.10l %R'
EOF
}

cmd_logs() {
  need_master
  local jobid="${1:-}"; [[ -n "$jobid" ]] || die "usage: cluster.sh logs JOBID [-f] [-n LINES]"; valid_jobid "$jobid"; shift
  local follow=0 lines=60
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -f) follow=1 ;;
      -n) [[ "${2:-}" =~ ^[0-9]+$ ]] || die "-n needs a number"; lines="$2"; shift ;;
      *) die "unknown option: $1" ;;
    esac
    shift
  done
  remote_bash "$CLUSTER_DIR/$REMOTE_LOGS_REL" "$jobid" "$lines" "$follow" <<'EOF'
cd "$1" 2>/dev/null || { echo "no logs folder yet"; exit 1; }
f=$(ls -1 -- *-"$2".out 2>/dev/null | head -1)
[ -n "$f" ] || { echo "no log for job $2 yet (still queued?)"; exit 1; }
echo "== $f"
if [ "$4" = 1 ]; then exec tail -n "$3" -f -- "$f"; else tail -n "$3" -- "$f"; fi
EOF
}

cmd_wait() {
  need_master
  local jobid="${1:-}"; [[ -n "$jobid" ]] || die "usage: cluster.sh wait JOBID [--pull] [--every SECONDS]"; valid_jobid "$jobid"; shift
  local pull=0 every=60
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --pull) pull=1 ;;
      --every) [[ "${2:-}" =~ ^[0-9]+$ ]] || die "--every needs seconds"; every="$2"; shift ;;
      *) die "unknown option: $1" ;;
    esac
    shift
  done
  (( every >= 15 )) || every=15   # don't hammer the scheduler
  local state last=""
  while :; do
    master_alive || die "the shared login closed while waiting (run cluster.sh connect, then wait again)"
    state="$(remote_bash --login "$jobid" <<'EOF'
squeue -h -j "$1" -o '%T' 2>/dev/null | head -1
EOF
)" || state="?"
    state="$(printf '%s\n' "$state" | tail -1)"
    [[ -z "$state" ]] && break
    [[ "$state" != "$last" ]] && echo "$(date +%T) job $jobid: $state"
    last="$state"
    sleep "$every"
  done
  echo "Job $jobid finished:"
  remote_bash --login "$jobid" <<'EOF'
sacct -j "$1" -X -n -o JobID,JobName%24,State,ExitCode,Elapsed,AllocCPUS,MaxRSS 2>/dev/null || true
EOF
  cmd_logs "$jobid" -n 25 || true
  if [[ $pull -eq 1 ]]; then
    "$COMMON_DIR/pull_checkpoints.sh" --env "$ENV_FILE"
  fi
}

cmd_cancel() {
  need_master
  local jobid="${1:-}"; [[ -n "$jobid" ]] || die "usage: cluster.sh cancel JOBID"; valid_jobid "$jobid"
  remote_bash --login "$jobid" <<'EOF'
scancel "$1" && echo "cancelled $1"
EOF
}

cmd_accounts() {
  need_master
  remote_bash --login <<'EOF'
if command -v accounts >/dev/null 2>&1; then accounts; else sacctmgr -n show assoc user="$USER" format=Account%30,Partition%20; fi
EOF
}

cmd_run() {
  need_master
  [[ $# -gt 0 ]] || die "usage: cluster.sh run CMD..."
  remote_bash --login "$CLUSTER_DIR" "$@" <<'EOF'
cd "$1" 2>/dev/null || { echo "project dir $1 does not exist yet (run: cluster.sh push)"; exit 1; }
shift
"$@"
EOF
}

case "$CMD" in
  connect) cmd_connect ;;
  status) cmd_status ;;
  disconnect) cmd_disconnect ;;
  push) cmd_push ;;
  setup) cmd_setup ;;
  submit) cmd_submit "$@" ;;
  queue) cmd_queue ;;
  logs) cmd_logs "$@" ;;
  wait) cmd_wait "$@" ;;
  cancel) cmd_cancel "$@" ;;
  accounts) cmd_accounts ;;
  run) cmd_run "$@" ;;
  pull) exec "$COMMON_DIR/pull_checkpoints.sh" --env "$ENV_FILE" "$@" ;;
  *) die "unknown command: $CMD (see cluster.sh --help)" ;;
esac
