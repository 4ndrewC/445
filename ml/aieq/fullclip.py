"""Whole-clip log-mel cache, so training can cut random 3 s windows instead of fixed ones.

Stored in absolute dB (not peak-normalized); a crop is normalized to its own peak and floored at -top_db
at batch time, which matches the per-window normalization in features.logmel (and on the device).
Saved as .npy so several training processes can memory-map the same file.
"""
import json
from multiprocessing import Pool

import librosa
import numpy as np

from .config import CACHE_DIR, FEATURES
from .features import load_audio

FLOOR_DB = -120.0


def clip_logmel(path, cfg=FEATURES):
    try:
        y = load_audio(path, cfg)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    if len(y) < cfg["sample_rate"] * cfg["window_seconds"]:
        return None, "too short"
    m = librosa.feature.melspectrogram(
        y=y, sr=cfg["sample_rate"], n_fft=cfg["n_fft"], hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"], fmin=cfg["fmin"], fmax=cfg["fmax"])
    db = librosa.power_to_db(m, ref=1.0, amin=1e-12, top_db=None)
    return np.maximum(db, FLOOR_DB).astype(np.float16), None


def _job(item):
    key, path = item
    X, err = clip_logmel(path)
    return key, X, err


def build(name, items, max_frames=1300, workers=8):
    """items: [(key, path)]. Returns dict(X=(N, n_mels, max_frames) memmap, lengths, keys)."""
    base = CACHE_DIR / f"full_{name}_{FEATURES['n_mels']}"
    xp, mp = base.with_suffix(".npy"), base.with_suffix(".json")
    if not (xp.exists() and mp.exists()):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = base.with_name(base.name + ".tmp.npy")
        X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                      shape=(len(items), FEATURES["n_mels"], max_frames))
        keys, lengths, n = [], [], 0
        with Pool(workers) as pool:
            for i, (key, M, err) in enumerate(pool.imap(_job, items, chunksize=4)):
                if err:
                    print(f"  skip {key}: {err}", flush=True)
                else:
                    T = min(M.shape[1], max_frames)
                    X[n, :, :T] = M[:, :T]
                    X[n, :, T:] = FLOOR_DB
                    keys.append(key); lengths.append(T); n += 1
                if (i + 1) % 500 == 0:
                    print(f"  {name}: {i + 1}/{len(items)}", flush=True)
        X.flush(); del X
        # shrink to the n clips that loaded
        full = np.load(tmp, mmap_mode="r")
        np.save(xp, full[:n]); del full
        tmp.unlink()
        mp.write_text(json.dumps({"keys": keys, "lengths": lengths}))
    meta = json.loads(mp.read_text())
    return {"X": np.load(xp, mmap_mode="r"), "keys": meta["keys"], "lengths": np.array(meta["lengths"])}
