"""GTZAN download, train/val/test splits and cached features."""
import os
import random
import tarfile
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .config import (CACHE_DIR, DATA_DIR, FEATURES, FILTERED_SPLIT_URL, GENRES, GTZAN_DIR,
                     GTZAN_URL, SPLIT_DIR)
from .features import cut_segments, load_audio, logmel


def _fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "aieq"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def ensure_gtzan():
    """Download + extract GTZAN and the fault-filtered split lists if missing."""
    if not (GTZAN_DIR / "blues").is_dir():
        archive = DATA_DIR / "genres.tar.gz"
        if not archive.exists():
            print("Downloading GTZAN (1.2 GB)...", flush=True)
            _fetch(GTZAN_URL, archive)
        with tarfile.open(archive) as tf:
            tf.extractall(GTZAN_DIR.parent, filter="data")
        archive.unlink()
    for name in ("train_filtered", "valid_filtered", "test_filtered"):
        p = SPLIT_DIR / f"{name}.txt"
        if not p.exists():
            _fetch(FILTERED_SPLIT_URL.format(name=name), p)


def list_audio(genre_dir):
    # Skip macOS "._*" AppleDouble files shipped in the archive (the notebook counted
    # them as clips, which is why it reported 200 clips per genre).
    return sorted(p for p in genre_dir.iterdir()
                  if p.suffix.lower() in (".wav", ".au") and not p.name.startswith("._"))


def make_splits(kind="filtered", seed=42):
    """Return {"train"|"val"|"test": [(path, label), ...]}.

    filtered: Sturm/Kereliuk fault-filtered split (no artist overlap, repeats/distortions
              removed; 443/197/290 clips). Honest estimate for unseen music.
    random:   the notebook's per-genre 80/10/10 shuffle (leaks artists, inflates accuracy).
    """
    if kind == "filtered":
        names = {"train": "train_filtered", "val": "valid_filtered", "test": "test_filtered"}
        out = {}
        for split, name in names.items():
            rows = [ln.strip() for ln in (SPLIT_DIR / f"{name}.txt").read_text().splitlines() if ln.strip()]
            out[split] = [(GTZAN_DIR / r, GENRES.index(r.split("/")[0])) for r in rows]
        return out
    if kind == "random":
        rng = random.Random(seed)
        out = {"train": [], "val": [], "test": []}
        for gi, g in enumerate(GENRES):
            files = list_audio(GTZAN_DIR / g)
            rng.shuffle(files)
            n_test = n_val = max(1, round(len(files) * 0.1))
            out["test"] += [(f, gi) for f in files[:n_test]]
            out["val"] += [(f, gi) for f in files[n_test:n_test + n_val]]
            out["train"] += [(f, gi) for f in files[n_test + n_val:]]
        return out
    raise ValueError(f"unknown split kind {kind!r}")


def _clip_features(path):
    try:
        y = load_audio(path)
    except Exception as e:  # jazz.00054.wav is corrupted in GTZAN
        return path, None, f"{type(e).__name__}: {e}"
    return path, np.stack([logmel(s) for s in cut_segments(y)]).astype(np.float16), None


def build_all_features(workers=8):
    """Compute log-mel windows for every GTZAN clip once; cache keyed by relative path."""
    cache = CACHE_DIR / f"gtzan_logmel_{FEATURES['n_mels']}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return {str(k): v for k, v in zip(d["names"], np.split(d["X"], d["offsets"][1:-1]))}
    files = [f for g in GENRES for f in list_audio(GTZAN_DIR / g)]
    feats = {}
    with Pool(workers) as pool:
        for i, (path, X, err) in enumerate(pool.imap_unordered(_clip_features, files, chunksize=4)):
            if err:
                print(f"  skipping unreadable {path.name}: {err}", flush=True)
            else:
                feats[f"{path.parent.name}/{path.name}"] = X
            if (i + 1) % 200 == 0:
                print(f"  features: {i + 1}/{len(files)}", flush=True)
    names = sorted(feats)
    lengths = [len(feats[n]) for n in names]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")  # atomic: concurrent jobs can't clobber
    np.savez(tmp, names=np.array(names), X=np.concatenate([feats[n] for n in names]),
             offsets=np.concatenate([[0], np.cumsum(lengths)]))
    tmp.rename(cache)
    return feats


def split_arrays(feats, items):
    """[(path, label)] -> X (N, n_mels, T) float16, y (N,), clip id (N,)."""
    X, y, clip = [], [], []
    for ci, (path, label) in enumerate(items):
        key = f"{Path(path).parent.name}/{Path(path).name}"
        if key not in feats:
            continue
        X.append(feats[key])
        y += [label] * len(feats[key])
        clip += [ci] * len(feats[key])
    return np.concatenate(X), np.array(y), np.array(clip)
