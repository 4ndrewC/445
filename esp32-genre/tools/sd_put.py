#!/usr/bin/env python3
"""Copy songs onto the microSD card in the Feather's breakout, through the ESP32-S3 (needs the sdload firmware:
make flash-sdload PORT=/dev/ttyACM0). Songs are converted to what the player reads: WAV, 44.1 kHz, stereo, 16-bit.

  ../ml/.venv/bin/python tools/sd_put.py ls                                   list the card's files and free space
  ../ml/.venv/bin/python tools/sd_put.py put song.mp3 [more ...] [--start 30] [--seconds 30] [--name x.wav] [--force]
  ../ml/.venv/bin/python tools/sd_put.py demo [--force]     10 GTZAN test clips (the first test clip of each genre) + 2 DEAM songs
  ../ml/.venv/bin/python tools/sd_put.py test [--seed 445]  10 GTZAN test clips: one per genre, picked at random (not the first)
  ../ml/.venv/bin/python tools/sd_put.py rm name.wav                          delete one file
  ../ml/.venv/bin/python tools/sd_put.py mv old.wav new.wav                   rename one file
  ../ml/.venv/bin/python tools/sd_put.py number                               rename every song to track1.wav, track2.wav, ...
                                                       in the player's queue order; the old names go to sd_tracks.txt
Existing files are only replaced with --force. Each file is checked twice on the board (CRC of the data received, then of the
file read back from the card) before it gets its final name."""
import argparse, io, os, re, select, struct, sys, termios, time, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
BLOCK, WINDOW = 4096, 3


class Board:
    def __init__(self, port):
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY)
        t = termios.tcgetattr(self.fd)
        t[0] = t[1] = t[3] = 0; t[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; t[4] = t[5] = termios.B115200
        termios.tcsetattr(self.fd, termios.TCSANOW, t)
        self.buf = b""
        while select.select([self.fd], [], [], 0.3)[0]:
            os.read(self.fd, 65536)                              # old output
        hello = None
        for _ in range(5):                                       # the board may still be starting (mounting the card)
            self.send(b"\nHELLO\n")
            if (hello := self.line(("SDLOAD",), 2)):
                break
        if not hello:
            sys.exit("no answer: is the sdload firmware on the board? (make flash-sdload PORT=...)")
        self.hello = hello

    def send(self, b):
        os.write(self.fd, b)

    def line(self, prefixes, timeout):
        """Next line starting with one of prefixes (or ERROR); None on timeout."""
        end = time.time() + timeout
        while True:
            while b"\n" in self.buf:
                l, self.buf = self.buf.split(b"\n", 1)
                s = l.decode(errors="replace").strip()
                if s.startswith(tuple(prefixes) + ("ERROR",)):
                    return s
            left = end - time.time()
            if left <= 0 or not select.select([self.fd], [], [], left)[0]:
                return None
            self.buf += os.read(self.fd, 65536)

    def ls(self):
        self.send(b"LS\n")
        files = []
        while (s := self.line(("FILE", "END"), 10)) and s.startswith("FILE"):
            size, name = s.split(" ", 2)[1:]
            files.append((name, int(size)))
        return files

    def put(self, name, data, force):
        crc = zlib.crc32(data)
        self.send(f"PUT {len(data)} {crc:08x} {int(force)} {name}\n".encode())
        s = self.line(("READY",), 10)
        if s != "READY":
            return s or "ERROR no answer"
        sent = acked = 0
        t0, shown = time.time(), 0
        while acked < len(data):
            while sent < len(data) and sent - acked < WINDOW * BLOCK:
                self.send(data[sent:sent + BLOCK]); sent += min(BLOCK, len(data) - sent)
            s = self.line(("K",), 10)
            if not s or s.startswith("ERROR"):
                return s or "ERROR the board stopped answering"
            acked = int(s.split()[1])
            if acked * 10 // len(data) > shown:
                shown = acked * 10 // len(data)
                rate = acked / 1000 / (time.time() - t0)
                print(f"\r  {name}: {100 * acked // len(data)} %  {rate:.0f} KB/s", end="", flush=True)
        print()
        done = self.line(("DONE",), 60) or "ERROR no answer after the data"
        return done + f" | {len(data) / 1000 / (time.time() - t0):.0f} KB/s overall"


def to_wav(src, start=0.0, seconds=None):
    """Any audio file -> WAV bytes, 44.1 kHz stereo 16-bit (librosa, soxr resampling; mono is copied to both channels)."""
    import librosa, numpy as np
    y, _ = librosa.load(str(src), sr=44100, mono=False, offset=start, duration=seconds, res_type="soxr_hq")
    if y.ndim == 1:
        y = np.stack([y, y])
    pcm = np.clip(np.round(y.T * 32767), -32768, 32767).astype("<i2").tobytes()
    head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16, 1, 2, 44100, 44100 * 4, 4, 16,
                       b"data", len(pcm))
    return head + pcm


def natural(name):
    """Sort key with numbers compared by value (track2 before track10), as the player sorts."""
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]


def card_name(src):
    return re.sub(r"[^A-Za-z0-9._-]", "_", Path(src).stem)[:60] + ".wav"


def demo_list():
    """(source, card name, start, seconds): the first test-split clip of each GTZAN genre, and the first two DEAM songs."""
    split = (ROOT / "ml/work/data/splits/test_filtered.txt").read_text().split()
    first = {}
    for rel in split:
        first.setdefault(rel.split("/")[0], rel)
    items = [(ROOT / "ml/work/data/gtzan/genres" / rel, "gtzan_" + Path(rel).stem.replace(".", "_") + ".wav", 0.0, 30.0)
             for g, rel in sorted(first.items())]
    deam = sorted((ROOT / "data/audio_subset").glob("*.mp3"), key=lambda p: int(p.stem))[:2]
    items += [(p, f"deam_{int(p.stem):03d}_blues.wav", 0.0, 30.0) for p in deam]
    return items


def test_list(seed):
    """One GTZAN test-split clip per genre, chosen at random with this seed, never the genre's first one (used by demo)."""
    import random
    rng = random.Random(seed)
    split = (ROOT / "ml/work/data/splits/test_filtered.txt").read_text().split()
    by = {}
    for rel in split:
        by.setdefault(rel.split("/")[0], []).append(rel)
    return [(ROOT / "ml/work/data/gtzan/genres" / rel, "gtzan_" + Path(rel).stem.replace(".", "_") + ".wav", 0.0, 30.0)
            for g in sorted(by) for rel in [rng.choice(by[g][1:])]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["ls", "put", "demo", "test", "rm", "mv", "number"])
    ap.add_argument("--seed", type=int, default=445, help="test: random seed for the choice")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--name", help="name on the card (one file only)")
    ap.add_argument("--start", type=float, default=0.0, help="start in the song, s")
    ap.add_argument("--seconds", type=float, help="length, s (default: whole song)")
    ap.add_argument("--force", action="store_true", help="replace files that already exist")
    a = ap.parse_args()
    b = Board(a.port)
    if a.cmd == "ls":
        for name, size in b.ls():
            print(f"{size:12d}  {name}")
        print(b.hello.replace("SDLOAD ", "card: "))
        return
    if a.cmd == "rm":
        for name in a.files:
            b.send(f"RM {name}\n".encode()); print(b.line(("DELETED",), 10))
        return
    if a.cmd == "mv":
        if len(a.files) != 2:
            sys.exit("mv needs: old new")
        b.send(f"MV {a.files[0]}\t{a.files[1]}\n".encode()); print(b.line(("MOVED",), 10))
        return
    if a.cmd == "number":
        songs = sorted((n for n, _ in b.ls() if n.lower().endswith(".wav") and not n.startswith("._")), key=natural)
        plan = [(old, f"track{i}.wav") for i, old in enumerate(songs, 1)]
        log = Path(__file__).resolve().parent.parent / "sd_tracks.txt"
        stamp = time.strftime("%Y-%m-%d %H:%M")
        with open(log, "a") as f:
            f.write(f"# {stamp}: tools/sd_put.py number (new name <- old name)\n")
            f.writelines(f"{new}\t{old}\n" for old, new in plan)
        for i, (old, new) in enumerate(plan):              # two steps, so no new name collides with an old one
            if old != new:
                b.send(f"MV {old}\t__renaming_{i}.wav\n".encode()); print("  " + b.line(("MOVED",), 10))
        for i, (old, new) in enumerate(plan):
            if old != new:
                b.send(f"MV __renaming_{i}.wav\t{new}\n".encode()); print("  " + b.line(("MOVED",), 10))
        for old, new in plan:
            print(f"{new:14s} <- {old}")
        print(f"mapping saved in {log}")
        return
    if a.cmd == "put":
        if a.name and len(a.files) != 1:
            sys.exit("--name needs exactly one file")
        jobs = [(f, a.name or card_name(f), a.start, a.seconds) for f in a.files]
    elif a.cmd == "test":
        jobs = test_list(a.seed)
    else:
        jobs = demo_list()
    existing = dict(b.ls())
    ok = 0
    for src, name, start, seconds in jobs:
        if name in existing and not a.force:
            print(f"skip {name}: already on the card (--force replaces it)"); continue
        data = to_wav(src, start, seconds)
        print(f"{Path(src).name} -> {name} ({len(data) / 1e6:.2f} MB, {(len(data) - 44) / 176400:.1f} s)", flush=True)
        r = b.put(name, data, a.force)
        print("  " + r, flush=True)
        ok += r.startswith("DONE")
    print(f"{ok} of {len(jobs)} files written")


if __name__ == "__main__":
    main()
