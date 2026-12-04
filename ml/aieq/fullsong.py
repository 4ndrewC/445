"""Full-length songs from FMA (fma_full: 106,574 untrimmed tracks, CC licensed) for whole-song training.

Cluster only: the audio is ~70 GB and is never stored. Each track is fetched with one HTTP range request out of
the remote fma_full.zip, decoded, turned into a log-mel (same settings as everything else), and only the
features are kept, as uint8 in shards of SHARD_SIZE songs:

    <CACHE_DIR>/fullsong/shard_000.npy   (n_mels, total_frames) uint8, songs back to back
    <CACHE_DIR>/fullsong/shard_000.json  [{track_id, genre, label, artist, split, offset, length}, ...]

uint8 code u means u * DB_STEP dB below the song's loudest mel bin (0 .. -127.5 dB). A training window is then
normalized to its own peak and floored at -80 dB, exactly like the 3 s features on the device, so the coarse
0.5 dB step and the song-level reference don't matter.

Splits are by ARTIST (crc32 of the FMA artist id): 10 % test, 10 % val, 80 % train. FMA 30 s clips by val/test
artists are also dropped from training (see heldout_artist), so no artist is in both training and evaluation.
"""
import csv
import json
import os
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

from .config import CACHE_DIR, DATA_DIR, FEATURES, GENRES

FULL_URL = "https://os.unil.cloud.switch.ch/fma/fma_full.zip"
FULL_DIR = DATA_DIR / "fma_full"
SHARD_DIR = CACHE_DIR / "fullsong"
SHARD_SIZE = 250
DB_STEP = 0.5
WIN = 130


def artist_split(artist):
    b = zlib.crc32(str(artist).encode()) % 10
    return "test" if b == 0 else "val" if b == 1 else "train"


def heldout_artist(artist):
    return artist_split(artist) != "train"


def track_durations():
    from .fma import FMA_DIR, ensure_metadata
    ensure_metadata()
    out = {}
    with open(FMA_DIR / "tracks.csv", newline="") as f:
        r = csv.reader(f)
        for _ in range(3):
            next(r)
        for row in r:
            out[int(row[0])] = float(row[38] or 0)
    return out


def select_full(per_genre=1500, per_artist=10, min_dur=60, max_dur=600, seed=0):
    """Songs whose FMA genre tags map to exactly one GTZAN genre (aieq/fma.py), 1-10 min long, at most
    per_artist per artist and per_genre per genre (clean "strict" tracks first). Deterministic."""
    from .fma import candidates
    rng = np.random.default_rng(seed)
    dur = track_durations()
    by_genre = defaultdict(list)
    for tid, g, a, strict in candidates():
        if min_dur <= dur.get(tid, 0) <= max_dur:
            by_genre[g].append((tid, a, strict))
    picked = []
    for g in GENRES:
        items = by_genre[g]
        items = [items[i] for i in rng.permutation(len(items))]
        items.sort(key=lambda t: not t[2])
        n_artist, n = Counter(), 0
        for tid, a, _ in items:
            if n_artist[a] >= per_artist:
                continue
            n_artist[a] += 1; n += 1
            picked.append({"track_id": tid, "genre": g, "artist": a, "duration": dur[tid], "split": artist_split(a)})
            if n >= per_genre:
                break
    return picked


def selection(**kw):
    """The saved selection (written once, so later runs and jobs agree on it)."""
    p = FULL_DIR / "selection.json"
    if not p.exists():
        FULL_DIR.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(select_full(**kw)))
    return json.loads(p.read_text())


# ------------------------------------------------------------------ download + features (prep job only)
def song_codes(path, cfg=FEATURES):
    """Audio file -> (n_mels, frames) uint8 codes (see module docstring)."""
    import librosa
    y, _ = librosa.load(path, sr=cfg["sample_rate"], mono=True)
    if len(y) < cfg["sample_rate"] * cfg["window_seconds"]:
        raise ValueError("too short")
    m = librosa.feature.melspectrogram(y=y, sr=cfg["sample_rate"], n_fft=cfg["n_fft"], hop_length=cfg["hop_length"],
                                       n_mels=cfg["n_mels"], fmin=cfg["fmin"], fmax=cfg["fmax"])
    db = librosa.power_to_db(m, ref=1.0, amin=1e-12, top_db=None)
    return np.clip(np.round((db.max() - db) / DB_STEP), 0, 255).astype(np.uint8)


_INFOS = None


def _init_worker(infos, tmp):
    global _INFOS, _TMP
    _INFOS, _TMP = infos, tmp


def _song_job(s):
    from .remotezip import fetch_member
    tid = s["track_id"]
    name = f"fma_full/{tid // 1000:03d}/{tid:06d}.mp3"
    info = _INFOS.get(name)
    if info is None:
        return tid, None, 0, "not in fma_full.zip"
    path = None
    try:
        data, nbytes = fetch_member(FULL_URL, info)
        fd, path = tempfile.mkstemp(suffix=".mp3", dir=_TMP)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return tid, song_codes(path), nbytes, None
    except Exception as e:
        return tid, None, 0, f"{type(e).__name__}: {e}"
    finally:
        if path:
            os.unlink(path)


def build_shards(workers=16, tmp=None, limit=None):
    """Download + featurize every selected song into shards (resumable: finished shards are skipped)."""
    from .remotezip import open_remote_zip
    sel = selection()[:limit] if limit else selection()
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    shards = [sel[i:i + SHARD_SIZE] for i in range(0, len(sel), SHARD_SIZE)]
    todo = [i for i in range(len(shards)) if not (SHARD_DIR / f"shard_{i:03d}.json").exists()]
    print(f"fma_full: {len(sel)} songs in {len(shards)} shards, {len(todo)} to build", flush=True)
    if not todo:
        return
    z, _ = open_remote_zip(FULL_URL, block=1 << 22)
    infos = {i.filename: i for i in z.infolist() if i.filename.endswith(".mp3")}
    print(f"  central directory: {len(infos)} mp3 files", flush=True)
    tmp = tmp or tempfile.gettempdir()
    t0, total_bytes, done = time.time(), 0, 0
    with Pool(workers, initializer=_init_worker, initargs=(infos, tmp)) as pool:
        for si in todo:
            meta, parts, off = [], [], 0
            by_id = {s["track_id"]: s for s in shards[si]}
            for tid, codes, nbytes, err in pool.imap(_song_job, shards[si], chunksize=1):
                if err:
                    print(f"  skip {tid}: {err}", flush=True)
                    continue
                s = by_id[tid]
                parts.append(codes)
                meta.append({**s, "label": GENRES.index(s["genre"]), "offset": off, "length": int(codes.shape[1])})
                off += codes.shape[1]; total_bytes += nbytes; done += 1
            X = np.concatenate(parts, axis=1) if parts else np.zeros((FEATURES["n_mels"], 0), np.uint8)
            tmpf = SHARD_DIR / f"shard_{si:03d}.tmp.npy"
            np.save(tmpf, X); tmpf.rename(SHARD_DIR / f"shard_{si:03d}.npy")
            (SHARD_DIR / f"shard_{si:03d}.json").write_text(json.dumps(meta))   # written last = shard complete
            el = time.time() - t0
            print(f"  shard {si + 1}/{len(shards)}: {len(meta)} songs | total {done} songs, {total_bytes / 1e9:.1f} GB "
                  f"downloaded, {el / 60:.1f} min ({total_bytes / 1e6 / max(el, 1):.0f} MB/s)", flush=True)


def summary():
    """Counts and sizes of the built shards (for the manifest and REPORT)."""
    songs = load_index()
    out = {"name": "FMA full (fma_full, untrimmed tracks), mapped to the 10 GTZAN genres", "songs": len(songs),
           "bytes_features": int(sum(p.stat().st_size for p in SHARD_DIR.glob("shard_*.npy"))),
           "hours": round(sum(s["length"] for s in songs) * FEATURES["hop_length"] / FEATURES["sample_rate"] / 3600, 1)}
    for split in ("train", "val", "test"):
        ss = [s for s in songs if s["split"] == split]
        out[split] = {"songs": len(ss), "artists": len({s["artist"] for s in ss}),
                      "per_genre": {g: sum(s["genre"] == g for s in ss) for g in GENRES}}
    return out


# ------------------------------------------------------------------ loading + sampling
def load_index():
    songs = []
    for j in sorted(SHARD_DIR.glob("shard_*.json")):
        si = int(j.stem.split("_")[1])
        songs += [{**s, "shard": si} for s in json.loads(j.read_text())]
    return songs


class FullSongs:
    """Memory-mapped shards; windows come out as float32 dB (relative), ready for per-window normalization."""

    def __init__(self, split=None, songs=None):
        songs = songs if songs is not None else load_index()
        self.songs = [s for s in songs if split is None or s["split"] == split]
        self._mm = {}
        self.labels = np.array([s["label"] for s in self.songs], np.int64)
        self.lengths = np.array([s["length"] for s in self.songs], np.int64)

    def shard(self, si):
        if si not in self._mm:
            self._mm[si] = np.load(SHARD_DIR / f"shard_{si:03d}.npy", mmap_mode="r")
        return self._mm[si]

    def window(self, i, start):
        s = self.songs[i]
        return self.shard(s["shard"])[:, s["offset"] + start:s["offset"] + start + WIN].astype(np.float32) * -DB_STEP

    def eval_starts(self, i, max_windows=40):
        """Evenly spaced window starts covering the whole song (non-overlapping when the song is short)."""
        n = int(self.lengths[i]) // WIN
        if n <= max_windows:
            return np.arange(n) * WIN
        return np.linspace(0, int(self.lengths[i]) - WIN, max_windows).round().astype(int)


def normalize_windows(x, top_db=FEATURES["top_db"]):
    """(n, F, WIN) dB -> peak-normalized per window and floored, in place (same as features.logmel)."""
    x -= x.max(axis=(1, 2), keepdims=True)
    np.maximum(x, -top_db, out=x)
    return x
