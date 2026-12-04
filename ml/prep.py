"""Prepare all training data ON THE CLUSTER (ml/cluster/jobs/prep.slurm). Idempotent: rerun to resume.

  1. GTZAN (1.2 GB download) + the fault-filtered split lists; 3 s window features and whole-clip cache
  2. FMA metadata + the 4,588 FMA 30 s clips used so far (4.2 GB, range requests out of fma_large.zip)
  3. FMA full-length songs (aieq/fullsong.py): ~9,100 songs, ~68 GB streamed through node-local disk, only
     ~12 GB of uint8 log-mel shards kept
  4. ml/results/data_summary.json (dataset sizes for the reports)

    python ml/prep.py --workers 16 [--tmp /tmp] [--full-limit 300]   # --full-limit: only the first N songs (testing)
    python ml/prep.py --check-net                                     # can this node reach the download hosts?
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ML = Path(__file__).resolve().parent
sys.path.insert(0, str(ML))

HOSTS = ["https://huggingface.co", "https://os.unil.cloud.switch.ch/fma/fma_full.zip",
         "https://raw.githubusercontent.com/coreyker/dnn-mgr/master/gtzan/test_filtered.txt"]


def check_net():
    ok = True
    for url in HOSTS:
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "aieq"})
            with urllib.request.urlopen(req, timeout=20) as r:
                print(f"  net ok   {r.status} {url}")
        except Exception as e:
            print(f"  net FAIL {url}: {type(e).__name__}: {e}"); ok = False
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--full-limit", type=int, default=None)
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--check-net", action="store_true")
    a = ap.parse_args()
    if a.check_net:
        sys.exit(0 if check_net() else 1)

    import numpy as np
    from aieq import fullsong
    from aieq.batches import fma_clips, gtzan_train_clips
    from aieq.config import WORK_DIR
    from aieq.data import build_all_features, ensure_gtzan

    t0 = time.time()
    log = lambda m: print(f"[{(time.time() - t0) / 60:6.1f} min] {m}", flush=True)
    log(f"work dir {WORK_DIR}")
    log("1. GTZAN"); ensure_gtzan(); build_all_features(workers=a.workers); gtzan_train_clips()
    log("2. FMA 30 s clips")
    subprocess.run([sys.executable, str(ML / "fetch_fma.py"), "--per-genre", "500", "--per-artist", "10",
                    "--max-gb", "4.6", "--threads", "16"], check=True, cwd=ML)
    _, _, _, y = fma_clips()
    log(f"   FMA 30 s clips per genre {np.bincount(y).tolist()}")
    if not a.skip_full:
        log("3. FMA full-length songs")
        fullsong.build_shards(workers=a.workers, tmp=a.tmp, limit=a.full_limit)
        s = fullsong.summary()
        out = ML / "results" / "data_summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(s, indent=1))
        log(f"   {s['songs']} songs, {s['hours']} h, {s['bytes_features'] / 1e9:.1f} GB of features -> {out}")
    log("prep done")


if __name__ == "__main__":
    main()
