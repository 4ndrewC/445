"""Extra training data from FMA: pick clean, single-genre tracks that map onto the GTZAN genres and pull
only those mp3s out of the remote fma_large.zip with HTTP range requests (no 100 GB download)."""
import ast
import csv
import json
import os
import random
from collections import Counter, defaultdict

from .config import DATA_DIR, GENRES

FMA_DIR = DATA_DIR / "fma"
FMA_LARGE_URL = "https://os.unil.cloud.switch.ch/fma/fma_large.zip"
FMA_META_URL = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"

# FMA genre id -> GTZAN genre. A track is used only if every genre it is tagged with is in this table and
# they all map to the same GTZAN genre (keeps labels clean; FMA tags are artist-chosen and noisy).
GENRE_MAP = {
    "blues": [3],
    "classical": [5, 187, 441, 442, 443, 444],
    "country": [9, 63, 493, 651],
    "disco": [11],
    "hiphop": [21, 83, 100, 539, 580],
    "jazz": [4, 37, 179, 906],
    "metal": [31, 101, 167, 361],
    "pop": [10, 362],
    "reggae": [79, 602],
    "rock": [12, 45, 66, 85, 98, 111],
}
ID2GENRE = {gid: g for g, ids in GENRE_MAP.items() for gid in ids}


def ensure_metadata():
    if (FMA_DIR / "tracks.csv").exists():
        return
    from .remotezip import open_remote_zip
    FMA_DIR.mkdir(parents=True, exist_ok=True)
    z, _ = open_remote_zip(FMA_META_URL, block=1 << 22)
    for n in ("tracks.csv", "genres.csv"):
        (FMA_DIR / n).write_bytes(z.read("fma_metadata/" + n))


def candidates():
    """[(track_id, gtzan_genre, artist_id, strict)] for every FMA track whose target genre is unambiguous.
    strict: all its tags are in GENRE_MAP (otherwise it also carries unmapped tags such as Folk)."""
    ensure_metadata()
    out = []
    with open(FMA_DIR / "tracks.csv", newline="") as f:
        r = csv.reader(f)
        for _ in range(3):
            next(r)
        for row in r:
            try:
                ids = ast.literal_eval(row[41]) if row[41] else []
            except (ValueError, SyntaxError):
                continue
            targets = {ID2GENRE[i] for i in ids if i in ID2GENRE}
            if len(targets) != 1:  # no target genre, or conflicting ones
                continue
            strict = all(i in ID2GENRE for i in ids)
            dur = float(row[38] or 0)
            if dur < 30:  # need a full 30 s clip
                continue
            out.append((int(row[0]), targets.pop(), row[21], strict))
    return out


def select(per_genre=450, per_artist=6, seed=0):
    rng = random.Random(seed)
    by_genre = defaultdict(list)
    for tid, g, a, strict in candidates():
        by_genre[g].append((tid, a, strict))
    picked = []
    for g in GENRES:
        items = by_genre[g][:]
        rng.shuffle(items)
        items.sort(key=lambda t: not t[2])  # strict (cleanest) tracks first, stable keeps the shuffle
        n_artist, chosen = Counter(), []
        for tid, a, _ in items:
            if n_artist[a] < per_artist:
                n_artist[a] += 1
                chosen.append((tid, g, a))
            if len(chosen) >= per_genre:
                break
        picked += chosen
    return picked, {g: len(v) for g, v in by_genre.items()}


def member_name(tid):
    s = f"{tid:06d}"
    return f"fma_large/{s[:3]}/{s}.mp3"
