#!/usr/bin/env bash
# Pull finished model checkpoints from the cluster into ml/checkpoints/.
#
# Usage:
#   tools/pull_checkpoints.sh                 pull every finished run you don't have yet
#   tools/pull_checkpoints.sh --list          list finished runs on the cluster (pulls nothing)
#   tools/pull_checkpoints.sh --latest        pull only the newest finished run
#   tools/pull_checkpoints.sh --run ID ...    pull specific run(s) (repeatable)
#
# Options:
#   --skip-native   don't copy native/ (not used by this project's runs)
#   --force         re-pull runs that already exist locally (replaces them)
#   --dry-run       show what would be pulled, copy nothing
#   --env FILE      settings file (default: ml/cluster.env)
#
# Settings come from cluster.env (copy cluster.env.example). Login uses your normal SSH keys/config.
# Only runs with a DONE marker are pulled. Each run is copied to checkpoints/.incoming/ first,
# checked with validate_checkpoint.py, and only then moved into checkpoints/, so nothing ever
# sees a half-copied or broken run. Local runs are never deleted.
#
# Needs the shared login from `tools/cluster.sh connect` (password + Duo, once per session).
# Testing without a cluster: set CLUSTER_HOST=local and CLUSTER_DIR to a local folder.

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cluster_common.sh"
INCOMING="$LOCAL_CKPT/.incoming"
VALIDATOR="$COMMON_DIR/validate_checkpoint.py"
ENV_FILE="$DEFAULT_ENV_FILE"

MODE=pull; LATEST=0; SKIP_NATIVE=0; FORCE=0; DRY=0; RUNS=()

usage() { sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --list) MODE=list ;;
    --latest) LATEST=1 ;;
    --run) [[ $# -ge 2 ]] || die "--run needs an ID"; RUNS+=("$2"); shift ;;
    --skip-native) SKIP_NATIVE=1 ;;
    --force) FORCE=1 ;;
    --dry-run) DRY=1 ;;
    --env) [[ $# -ge 2 ]] || die "--env needs a file"; ENV_FILE="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (see --help)" ;;
  esac
  shift
done

load_cluster_env "$ENV_FILE"
need_master

# --- list finished runs on the cluster: "<run_id>\t<size_kb>", oldest first ---
list_remote() {
  remote_bash "$REMOTE_CKPT" <<'EOF'
set -e
cd "$1" 2>/dev/null || { echo "__NO_DIR__"; exit 0; }
for d in */; do
  d="${d%/}"
  [[ "$d" == .* || ! -f "$d/DONE" ]] && continue
  printf '%s\t%s\n' "$d" "$(du -sk "$d" | cut -f1)"
done | sort
EOF
}

echo "Checking $TARGET:$REMOTE_CKPT ..."
LISTING="$(list_remote)" || die "could not reach the cluster (ssh failed). Try: tools/cluster.sh status"
[[ "$LISTING" == "__NO_DIR__" ]] && die "$REMOTE_CKPT does not exist on the cluster. Is CLUSTER_DIR the folder you unzipped into?"

declare -A SIZE_KB=()
ALL=()
while IFS=$'\t' read -r id kb; do
  [[ -z "$id" ]] && continue
  [[ "$id" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "skipping run with unsafe name: $id" >&2; continue; }
  ALL+=("$id"); SIZE_KB["$id"]="$kb"
done <<<"$LISTING"

if [[ "$MODE" == list ]]; then
  if [[ ${#ALL[@]} -eq 0 ]]; then echo "No finished runs on the cluster yet."; exit 0; fi
  printf '%-60s %10s  %s\n' RUN SIZE LOCAL
  for id in "${ALL[@]}"; do
    have=no; [[ -d "$LOCAL_CKPT/$id" ]] && have=yes
    printf '%-60s %8s KB  %s\n' "$id" "${SIZE_KB[$id]}" "$have"
  done
  exit 0
fi

# --- choose what to pull ----------------------------------------------------
WANT=()
if [[ ${#RUNS[@]} -gt 0 ]]; then
  for id in "${RUNS[@]}"; do
    [[ -n "${SIZE_KB[$id]+x}" ]] || die "run '$id' is not a finished run on the cluster (try --list)"
    WANT+=("$id")
  done
elif [[ $LATEST -eq 1 ]]; then
  [[ ${#ALL[@]} -gt 0 ]] && WANT=("${ALL[-1]}")   # run IDs start with a timestamp, so last = newest
else
  WANT=("${ALL[@]}")
fi

TODO=()
for id in "${WANT[@]}"; do
  if [[ -d "$LOCAL_CKPT/$id" && $FORCE -eq 0 ]]; then
    echo "have   $id"
  else
    TODO+=("$id")
  fi
done
if [[ ${#TODO[@]} -eq 0 ]]; then echo "Nothing new to pull."; exit 0; fi

total_kb=0; for id in "${TODO[@]}"; do total_kb=$(( total_kb + SIZE_KB[$id] )); done
free_kb=$(df -Pk "$LOCAL_CKPT" | awk 'NR==2 {print $4}')
echo "To pull: ${#TODO[@]} run(s), up to $(awk -v k="$total_kb" 'BEGIN{printf "%.1f", k/1024}') MB$([[ $SKIP_NATIVE -eq 1 ]] && echo ' (less without native/)'). Free here: $(( free_kb / 1024 )) MB."
# Keep at least 2 GB free on the laptop.
(( total_kb + 2*1024*1024 < free_kb )) || die "not enough free disk space (keeping 2 GB spare). Try --skip-native or --run ID."

if [[ $DRY -eq 1 ]]; then
  for id in "${TODO[@]}"; do echo "would pull  $id  (${SIZE_KB[$id]} KB)"; done
  exit 0
fi

# --- pull, validate, move into place ---------------------------------------
RSYNC_OPTS=(-a --partial --human-readable)
[[ $SKIP_NATIVE -eq 1 ]] && RSYNC_OPTS+=(--exclude 'native/')

mkdir -p "$INCOMING"
ok=(); failed=()
for id in "${TODO[@]}"; do
  echo "pull   $id"
  stage="$INCOMING/$id"
  rm -rf "$stage"
  if ! rsync_remote "${RSYNC_OPTS[@]}" "$(remote_rsync_target "$REMOTE_CKPT/$id")/" "$stage/"; then
    echo "  rsync failed; left nothing in checkpoints/" >&2; rm -rf "$stage"; failed+=("$id"); continue
  fi
  if ! python3 "$VALIDATOR" "$stage" >/dev/null; then
    echo "  run does not follow the model contract:" >&2
    python3 "$VALIDATOR" "$stage" >&2 || true
    echo "  kept for inspection in $stage (not installed)" >&2
    failed+=("$id"); continue
  fi
  rm -rf "$LOCAL_CKPT/$id"
  mv "$stage" "$LOCAL_CKPT/$id"
  ok+=("$id")
done
rmdir "$INCOMING" 2>/dev/null || true

echo
if [[ ${#ok[@]} -gt 0 ]]; then
  echo "Installed ${#ok[@]} run(s):"
  python3 "$VALIDATOR" "${ok[@]/#/$LOCAL_CKPT/}"
fi
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Failed: ${failed[*]}" >&2
  exit 1
fi
