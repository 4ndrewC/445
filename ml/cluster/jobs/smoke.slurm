#!/bin/bash
# Smoke test (10 min): modules + venv + GPU + torch + mp3 decoding work, compute nodes reach the download
# hosts, and how much disk quota is left.   make smoke   (then: make logs JOB=<id>)
#SBATCH --job-name=aieq-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8g
#SBATCH --time=00:10:00
source ml/cluster/jobs/_env.sh
python -c "import torch, librosa, soundfile; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', '| librosa', librosa.__version__, '| libsndfile', soundfile.__libsndfile_version__)"
python ml/prep.py --check-net || echo "NOTE: no internet on compute nodes -> run prep on a login node (see ml/RUNBOOK.md)"
quota 2>/dev/null | head -20 || true
