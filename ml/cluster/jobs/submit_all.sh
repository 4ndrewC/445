#!/usr/bin/env bash
# The whole study: dry run -> prep -> study, each gated on the previous one (afterok).
#   ml/cluster/jobs/submit_all.sh              (or: make train)
#   ml/cluster/jobs/submit_all.sh --skip-prep  (data already prepared)
set -euo pipefail
cd "$(dirname "$0")/../../.."
SKIP_PREP=0; [[ "${1:-}" == --skip-prep ]] && SKIP_PREP=1
ml/tools/cluster.sh push
sub() { ml/tools/cluster.sh submit "$1" --no-push -- "${@:2}" | grep -oE 'job [0-9]+' | cut -d' ' -f2; }
DRY=$(sub ml/cluster/jobs/dryrun.slurm);                                echo "dryrun $DRY"
if [[ $SKIP_PREP == 1 ]]; then GATE=$DRY; else
PREP=$(sub ml/cluster/jobs/prep.slurm --dependency=afterok:$DRY);        echo "prep   $PREP"; GATE=$PREP; fi
STUDY=$(sub ml/cluster/jobs/study.slurm --dependency=afterok:$GATE);     echo "study  $STUDY"
echo "Watch: make queue ; make wait JOB=$STUDY ; then make pull-results && make results ; make pull"
