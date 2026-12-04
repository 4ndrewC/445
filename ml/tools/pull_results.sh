#!/usr/bin/env bash
# Copy ml/results/ (RESULTS.md, run records, controller/importance reports, test
# predictions) from the cluster to the laptop. Checkpoints come with tools/pull_checkpoints.sh.
#   ml/train/pull_results.sh [--no-preds] [--env FILE]
# Needs the shared login (tools/cluster.sh connect). Never deletes local files.
set -euo pipefail
FT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$FT/tools/cluster_common.sh"
ENV_FILE="$DEFAULT_ENV_FILE"; PREDS=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) ENV_FILE="$2"; shift ;;
    --no-preds) PREDS=0 ;;
    *) die "unknown option $1" ;;
  esac
  shift
done
load_cluster_env "$ENV_FILE"
need_master
ex=(); [[ $PREDS == 0 ]] && ex=(--exclude '/preds/')
mkdir -p "$FT/results"
rsync_remote -a --info=stats1 "${ex[@]}" "$(remote_rsync_target "$CLUSTER_DIR/ml/results")/" "$FT/results/"
echo "results in $FT/results (start with RESULTS.md)"
