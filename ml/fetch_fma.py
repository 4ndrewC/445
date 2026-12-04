"""Download the selected FMA tracks (see aieq/fma.py) out of the remote fma_large.zip.

Each mp3 is fetched with one HTTP range request for exactly its bytes. Stops if the total would pass --max-gb.
    python fetch_fma.py --per-genre 500 --per-artist 10
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from aieq.fma import FMA_DIR, FMA_LARGE_URL, member_name, select
from aieq.remotezip import fetch_member, open_remote_zip

AUDIO_DIR = FMA_DIR / "audio"


def extract(info):
    return fetch_member(FMA_LARGE_URL, info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-genre", type=int, default=500)
    ap.add_argument("--per-artist", type=int, default=10)
    ap.add_argument("--max-gb", type=float, default=4.6)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()

    picked, _ = select(a.per_genre, a.per_artist)
    z, _ = open_remote_zip(FMA_LARGE_URL, block=1 << 22)
    infos = {i.filename: i for i in z.infolist()}
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    (FMA_DIR / "selection.json").write_text(json.dumps([{"track_id": t, "genre": g, "artist": ar} for t, g, ar in picked]))

    todo = [(t, infos[member_name(t)]) for t, g, ar in picked
            if member_name(t) in infos and not (AUDIO_DIR / f"{t:06d}.mp3").exists()]
    budget = a.max_gb * 1e9
    lock, state = threading.Lock(), {"bytes": 0, "done": 0, "fail": 0}
    t0 = time.time()

    def job(item):
        tid, info = item
        with lock:
            if state["bytes"] + info.compress_size > budget:
                return
            state["bytes"] += info.compress_size + 1100  # reserve
        try:
            data, n = extract(info)
            (AUDIO_DIR / f"{tid:06d}.mp3").write_bytes(data)
            with lock:
                state["done"] += 1
        except Exception as ex:
            with lock:
                state["fail"] += 1
            print(f"fail {tid}: {ex}", flush=True)
        with lock:
            if state["done"] % 200 == 0:
                print(f"{state['done']}/{len(todo)} | {state['bytes'] / 1e9:.2f} GB | {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(job, todo))
    print(f"done {state['done']} fail {state['fail']} | downloaded ~{state['bytes'] / 1e9:.2f} GB | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
