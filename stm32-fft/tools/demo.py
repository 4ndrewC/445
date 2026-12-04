#!/usr/bin/env python3
"""Demo: music -> FFT -> model -> genre, running on the STM32 (NUCLEO-F103RB).

For each 3 s window of the song:
  1. music   load the song (any format librosa reads), 22050 Hz mono, cut the window
  2. encode  compress it into the firmware (lossless codec, highest bit depth that fits flash)
  3. board   build + flash the firmware; the board runs the FFT front end (2 x 130 frames of 2048-point FFT,
             mel bands, dB) and the integer CNN, and prints the genre probabilities over USB serial
  4. check   the same C code on the PC (bit-exact) and the original PyTorch model
The song's genre is the average of its windows' probabilities. A summary figure is saved (and shown).
Without a board (or with --no-board) step 3 is skipped and the PC run of the board's C code is used.

  ../ml/.venv/bin/python tools/demo.py [song] [--windows 3 | --start SEC] [--no-board] [--play]
  make demo SONG=path/to/song.mp3 [WINDOWS=3] [START=sec] [NOBOARD=1] [PLAY=1]
"""
import argparse
import os
import random
import re
import select
import subprocess
import sys
import termios
import time
from pathlib import Path

import numpy as np

from clip_genre import GENRES, make_clip
from genre_ref import AIEQ, ROOT, WIN, build_lib, load_reference, ref_features, ref_run

SR = 22050
EQ_BANDS = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
EQ_PRESETS = np.array([  # aieq/eq.py (same table as on the board)
    [2, 2, 1, 0, -1, 0, 1, 2, 1, 0], [0, 0, 0, 0, 0, 0, -1, -1, 0, 1], [1, 1, 0, -1, -1, 0, 1, 2, 2, 1],
    [3, 3, 1, 0, -1, 0, 1, 2, 2, 2], [5, 4, 2, 0, -1, -1, 1, 0, 1, 2], [2, 1, 1, 1, -1, -1, 0, 1, 2, 2],
    [3, 2, 0, -2, -3, -1, 1, 3, 2, 1], [1, 2, 1, 0, -1, 0, 2, 2, 1, 1], [3, 4, 2, 0, -1, -1, 0, 1, 0, 0],
    [3, 2, 1, -1, -2, -1, 1, 2, 3, 2]], dtype=float)
SONG_DIR = ROOT / "songs"   # full songs, artists never trained on (see songs/CREDITS.txt)
AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
GTZAN_DIR = AIEQ / "work/data/gtzan/genres"
SPLITS = {"val": "valid_filtered.txt", "test": "test_filtered.txt"}   # GTZAN songs never trained on


def song_pool(pool):
    """Candidate songs for a random pick: the GTZAN validation or test split, or the files in songs/."""
    if pool == "songs":
        return sorted(f for f in SONG_DIR.iterdir() if f.suffix.lower() in AUDIO_EXT)
    lst = AIEQ / "work/data/splits" / SPLITS[pool]
    return [GTZAN_DIR / l.strip() for l in lst.read_text().splitlines() if l.strip()] if lst.exists() else []


# ---------------------------------------------------------------- board
def board_present(port):
    if not Path(port).exists():
        return False
    r = subprocess.run(["st-info", "--probe"], capture_output=True, text=True)
    return "Found 1" in r.stdout


def open_serial(port):
    fd = os.open(port, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    attr = termios.tcgetattr(fd)
    attr[0] = 0; attr[1] = 0; attr[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; attr[3] = 0
    attr[4] = attr[5] = termios.B115200
    termios.tcsetattr(fd, termios.TCSANOW, attr)
    return fd


def flash_board():
    t = time.time()
    r = subprocess.run(["make", "-s", "-C", str(ROOT), "genre"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("firmware build failed:\n" + r.stdout + r.stderr)
    t_build = time.time() - t
    r = subprocess.run(["st-flash", "--reset", "write", str(ROOT / "genre.bin"), "0x08000000"],
                       capture_output=True, text=True)
    if "jolly good" not in r.stdout + r.stderr:
        raise SystemExit("flashing failed:\n" + r.stdout + r.stderr)
    return t_build, time.time() - t - t_build


def read_board_result(fd, name, input_sum, timeout=45):
    """Wait for a result block from the board for this clip. Blocks left in the ST-LINK buffer by earlier
    firmware are skipped: the clip name and the model-input checksum must both match."""
    buf, block, t0 = b"", None, time.time()
    while time.time() - t0 < timeout:
        r, _, _ = select.select([fd], [], [], 0.5)
        if r:
            buf += os.read(fd, 4096)
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            line = raw.decode(errors="replace").strip()
            if line.startswith("GENRE run="):
                m = re.search(r'clip="([^"]*)"', line)
                block = {"clip": m.group(1) if m else ""}
            elif block is None:
                continue
            elif line.startswith("TIME"):
                block["time"] = {k: float(v) for k, v in re.findall(r"(\w+)_ms=([\d.]+)", line)}
            elif line.startswith("MEM"):
                block["mem"] = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
            elif line.startswith("INPUT"):
                block["input_sum"] = int(line.split("=")[1])
            elif line.startswith("PROB"):
                tok = line.split()[1:]
                block["probs"] = np.array([float(tok[2 * GENRES.index(g) + 1]) for g in GENRES])
            elif line.startswith("EQ"):
                block["eq"] = [float(t.split(":")[1]) for t in line.split()[1:]]
                if block.get("clip") == name and block.get("input_sum") == input_sum:
                    return block
                block = None
    raise SystemExit(f"no result from the board for '{name}' within {timeout} s (is it running the genre firmware?)")


# ---------------------------------------------------------------- figure
def make_figure(song, dur, env_t, env, wins, song_probs, sources, eq, board_info, out_png, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = int(np.argmax(song_probs))
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.25, 1.35], hspace=0.55, wspace=0.18)
    where = "on the STM32F103 (Cortex-M3, 64 MHz)" if board_info else "(board's C code, run on the PC)"
    fig.suptitle(f"{song}:  {GENRES[top].upper()}  ({100 * song_probs[top]:.0f} %)      music -> FFT -> model {where}",
                 fontsize=14, fontweight="bold")

    ax = fig.add_subplot(gs[0, :])
    ax.fill_between(env_t, -env, env, color="0.6", lw=0)
    for w in wins:
        ax.axvspan(w["start"], w["start"] + 3, color="tab:orange", alpha=0.35)
        g = int(np.argmax(w["probs"]))
        ax.text(w["start"] + 1.5, 0.9, f"{GENRES[g]} {100 * w['probs'][g]:.0f}%", ha="center", va="top",
                fontsize=9, fontweight="bold", transform=ax.get_xaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(0, dur); ax.set_yticks([]); ax.set_xlabel("time (s)")
    ax.set_title("1. music: analyzed 3 s windows", loc="left", fontsize=11)

    ax = fig.add_subplot(gs[1, :])
    img = np.concatenate([np.pad(w["input"].T.astype(float), ((0, 0), (0, 3)), constant_values=np.nan) for w in wins], 1)
    ax.imshow(img, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
    ax.set_yticks([0, 16, 32, 48, 63]); ax.set_yticklabels(["20 Hz", "870 Hz", "2 kHz", "4.9 kHz", "11 kHz"])
    ax.set_xticks([(65 + 3) * i + 32 for i in range(len(wins))])
    ax.set_xticklabels([f"{w['start']:.1f}-{w['start'] + 3:.1f} s" for w in wins])
    ax.set_title("2. FFT front end (on the board): 130 x 2048-point FFTs -> 128 mel bands -> dB -> 64 x 65 int8 model "
                 "input per window", loc="left", fontsize=11)

    ax = fig.add_subplot(gs[2, 0])
    x = np.arange(len(GENRES))
    wbar = 0.8 / len(sources)
    for i, (label, p) in enumerate(sources.items()):
        ax.bar(x + (i - (len(sources) - 1) / 2) * wbar, 100 * p, wbar, label=label)
    ax.set_xticks(x); ax.set_xticklabels(GENRES, rotation=35, ha="right"); ax.set_ylabel("%")
    ax.set_ylim(0, 100); ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"3. model: genre probabilities (song = mean of {len(wins)} windows)", loc="left", fontsize=11)

    ax = fig.add_subplot(gs[2, 1])
    ax.semilogx(EQ_BANDS, eq, "o-", color="tab:green"); ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xticks(EQ_BANDS); ax.set_xticklabels(["31", "62", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"])
    ax.set_ylim(-6.5, 6.5); ax.set_ylabel("gain (dB)"); ax.set_xlabel("Hz")
    title = "4. AI EQ: genre-weighted preset blend"
    if board_info:
        t = board_info["time"]
        title += (f"\n    board per window: FFT front end {(t['pass1'] + t['front']) / 1000:.2f} s, CNN "
                  f"{t['cnn'] / 1000:.2f} s, RAM {(board_info['mem']['ram_static'] + board_info['mem']['stack_peak']) / 1024:.1f}"
                  f"/20 KB")
    ax.set_title(title, loc="left", fontsize=10)
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    if show:
        plt.show()


def credits_genre(path):
    """True genre of a song in songs/ (last column of songs/CREDITS.txt), else None."""
    f = SONG_DIR / "CREDITS.txt"
    if f.exists():
        for line in f.read_text().splitlines():
            tok = line.split()
            if tok and tok[0] == path.name and tok[-1] in GENRES:
                return tok[-1]
    return None


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="music -> FFT -> model -> genre on the STM32")
    ap.add_argument("song", nargs="?", help="audio file (default: a random song from --pool)")
    ap.add_argument("--pool", choices=["val", "test", "songs"], default="val",
                    help="where the random song comes from: GTZAN validation split (default), test split, or songs/")
    ap.add_argument("--windows", type=int, default=3, help="3 s windows spread over the song (default 3)")
    ap.add_argument("--start", type=float, nargs="+", help="explicit window start times in s (overrides --windows)")
    ap.add_argument("--no-board", action="store_true", help="don't use the STM32; run its C code on the PC")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--play", action="store_true", help="play each window while it is analyzed")
    ap.add_argument("--no-show", action="store_true", help="only save the figure")
    a = ap.parse_args()
    import librosa

    if a.song:
        path = Path(a.song)
    else:
        songs = song_pool(a.pool)
        if not songs:
            raise SystemExit(f"no songs in pool '{a.pool}'; pass one: make demo SONG=path/to/song.mp3")
        path = random.choice(songs)
        where = {"val": "GTZAN validation split", "test": "GTZAN test split", "songs": "songs/"}[a.pool]
        print(f"== randomly picked {path.name} from the {where} ({len(songs)} songs)")
    if not path.is_file():
        raise SystemExit(f"song not found: {path}")
    t0 = time.time()
    y_all, _ = librosa.load(str(path), sr=SR, mono=True)
    dur = len(y_all) / SR
    if dur < 3:
        raise SystemExit(f"{path.name} is only {dur:.1f} s; need at least 3 s")
    if a.start:
        starts = [s for s in a.start if s + 3 <= dur]
    elif a.windows == 1:
        starts = [(dur - 3) / 2]
    else:
        lo, hi = min(0.1 * dur, dur - 3), max(0.0, 0.9 * dur - 3)
        starts = list(np.linspace(min(lo, hi), max(lo, hi), a.windows))
    label = next((g for g in GENRES if path.name.startswith(g + ".")), None) or credits_genre(path)
    use_board = not a.no_board and board_present(a.port)
    print(f"== {path.name}: {dur:.1f} s{f' (true genre: {label})' if label else ''} | {len(starts)} window(s) | "
          f"{'STM32 connected' if use_board else 'no board: running the board C code on the PC'}")

    lib = build_lib()
    qm, mean, std = load_reference()
    fd = open_serial(a.port) if use_board else None
    wins, board_info = [], None
    for i, s in enumerate(starts):
        i0 = int(round(s * SR))
        y = y_all[i0:i0 + WIN]
        name = f"{path.name} {s:.2f}-{s + 3:.2f} s"
        print(f"\n[{i + 1}/{len(starts)}] window {s:.1f}-{s + 3:.1f} s")
        print("  1. music   3 s, 22050 Hz mono")
        clip = make_clip(y, name, label, lib=lib)
        print(f"  2. encode  {clip['bits']}-bit lossless codec, {clip['size'] / 1024:.1f} KB in flash")
        player = subprocess.Popen(["aplay", "-q", str(ROOT / "genre_clip.wav")]) if a.play else None
        w = {"start": s, "input": clip["input"], "host": clip["probs"]}
        if use_board:
            termios.tcflush(fd, termios.TCIFLUSH)
            tb, tf = flash_board()
            print(f"  3. board   built in {tb:.1f} s, flashed in {tf:.1f} s, waiting for the result ...")
            r = read_board_result(fd, name, clip["input_sum"])
            board_info = r
            t = r["time"]
            print(f"             FFT front end {(t['pass1'] + t['front']) / 1000:.2f} s + CNN {t['cnn'] / 1000:.2f} s = "
                  f"{t['total'] / 1000:.2f} s on the board | RAM {r['mem']['ram_static'] + r['mem']['stack_peak']} B")
            w["board"] = r["probs"]
        logits, _ = ref_run(qm, mean, std, ref_features(y)[None])
        p = np.exp(logits[0] - logits[0].max()); w["torch"] = p / p.sum()
        w["probs"] = w.get("board", w["host"])
        if player:
            player.wait()
        top = np.argsort(w["probs"])[::-1][:3]
        print(f"  {'4' if use_board else '3'}. genre   " + ", ".join(f"{GENRES[g]} {100 * w['probs'][g]:.0f}%" for g in top)
              + (f"  (board = PC C code: {'yes' if np.abs(w['board'] - w['host']).max() < 0.002 else 'NO'})" if use_board else "")
              + f"  | PyTorch top: {GENRES[int(np.argmax(w['torch']))]}")
        wins.append(w)
    if fd is not None:
        os.close(fd)

    song_probs = np.mean([w["probs"] for w in wins], 0)
    eq = np.clip(song_probs @ EQ_PRESETS, -6, 6)
    top = np.argsort(song_probs)[::-1][:3]
    print(f"\n== SONG: {GENRES[top[0]].upper()} ({100 * song_probs[top[0]]:.0f} %), then "
          + ", ".join(f"{GENRES[g]} {100 * song_probs[g]:.0f}%" for g in top[1:])
          + (f" | true genre {label}" if label else "") + f" | {time.time() - t0:.0f} s total")
    print("   EQ (dB): " + "  ".join(f"{b if b < 1000 else str(b // 1000) + 'k'}:{g:+.1f}" for b, g in zip(EQ_BANDS, eq)))

    sources = {}
    if use_board:
        sources["STM32"] = song_probs
    sources["board C code on PC"] = np.mean([w["host"] for w in wins], 0)
    sources["PyTorch (training code)"] = np.mean([w["torch"] for w in wins], 0)
    env_t = np.arange(0, len(y_all), SR // 20) / SR
    env = np.array([np.abs(y_all[i:i + SR // 20]).max() for i in range(0, len(y_all), SR // 20)])
    out_png = ROOT / "build-host" / f"demo_{path.stem}.png"
    out_png.parent.mkdir(exist_ok=True)
    show = not a.no_show and bool(os.environ.get("DISPLAY"))
    make_figure(path.name, dur, env_t, env / max(env.max(), 1e-9), wins, song_probs, sources, eq, board_info,
                out_png, show)
    print(f"   figure: {out_png}")


if __name__ == "__main__":
    sys.exit(main())
