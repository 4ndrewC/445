#!/bin/bash
# Gate job: unit tests + dry run of the study (no fitting: NO_FIT=1). Fails loudly if torch/librosa are missing.
# The real jobs are submitted with --dependency=afterok on this one (ml/cluster/jobs/submit_all.sh).
#SBATCH --job-name=aieq-dryrun
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH --time=00:30:00
source ml/cluster/jobs/_env.sh
export NO_FIT=1
python -c "import torch, librosa, soundfile, numpy, scipy; print('imports ok, cuda', torch.cuda.is_available())"
python -m pytest -q ml/tests
python ml/study.py dry-run
python ml/prep.py --check-net
echo "dry run job OK"
