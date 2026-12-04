"""Shared settings for the AI EQ genre classifier (ported from ai_eq_genre.ipynb)."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = Path(os.environ.get("AIEQ_WORK", PROJECT_ROOT / "work"))  # data, caches, runs
DATA_DIR = WORK_DIR / "data"
GTZAN_DIR = DATA_DIR / "gtzan" / "genres"
SPLIT_DIR = DATA_DIR / "splits"          # Sturm/Kereliuk fault-filtered split lists
CACHE_DIR = Path(os.environ.get("AIEQ_CACHE", WORK_DIR / "cache"))  # cached log-mel features (jobs copy it to node-local disk)
RUNS_DIR = WORK_DIR / "runs"             # checkpoints + logs per run

GTZAN_URL = "https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz"
FILTERED_SPLIT_URL = "https://raw.githubusercontent.com/coreyker/dnn-mgr/master/gtzan/{name}.txt"

GENRES = ["blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock"]

# Feature settings (same as the notebook)
FEATURES = {
    "sample_rate": 22050,
    "window_seconds": 3.0,
    "n_fft": 2048,
    "hop_length": 512,
    "n_mels": 128,
    "fmin": 20,
    "fmax": 11025,
    "top_db": 80.0,
}
