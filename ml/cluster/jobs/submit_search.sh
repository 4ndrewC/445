#!/usr/bin/env bash
# smoke -> teacher -> search (8 GPUs) -> final.  make search
# The search waits for the teacher but also runs if it fails (afterany): only the distillation configs would be missing.
set -euo pipefail
cd "$(dirname "$0")/../../.."
ml/tools/cluster.sh push
sub() { ml/tools/cluster.sh submit "$1" --no-push -- "${@:2}" | grep -oE 'job [0-9]+' | cut -d' ' -f2; }
S=$(sub ml/cluster/jobs/search_smoke.slurm);                                     echo "smoke   $S"
T=$(sub ml/cluster/jobs/teacher.slurm --dependency=afterok:$S);                  echo "teacher $T"
R=$(sub ml/cluster/jobs/search.slurm --dependency=afterok:$S,afterany:$T --kill-on-invalid-dep=yes); echo "search  $R"
F=$(sub ml/cluster/jobs/search_final.slurm --dependency=afterany:$R --kill-on-invalid-dep=yes);      echo "final   $F"
