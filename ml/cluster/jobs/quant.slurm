#!/bin/bash
# Quantize search winners for the chip (ml/quant_search.py). Arguments are passed on, e.g.
#   sbatch ... quant.slurm --ckpts work/runs/search/fin_<key>.pt ... --out results/deploy/<name> --test
#SBATCH --job-name=aieq-quant
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=02:00:00
source ml/cluster/jobs/_env.sh
LOCAL="${TMPDIR:-/tmp}/aieq-$SLURM_JOB_ID"; mkdir -p "$LOCAL"; trap 'rm -rf "$LOCAL"' EXIT
rsync -a --exclude teacher "$AIEQ_WORK/cache/" "$LOCAL/"; export AIEQ_CACHE="$LOCAL"
# Default: group ae40c69fb1 (ds16-32-64-64, window averaging; 2nd-3rd by validation, within 0.002 of the winner, and the only
# one of the top three that needs no new firmware code), all 5 fresh seeds. Seed and bit layout are chosen by validation.
if [ $# -eq 0 ]; then
  set -- --ckpts $(for k in 86aabdf18f 6edb2cd27c 0746acdd6b 8e9165a2d9 773f13c8ce; do echo work/runs/search/fin_$k.pt; done) --out results/deploy/ae40c69fb1 --test
fi
python ml/quant_search.py "$@"
