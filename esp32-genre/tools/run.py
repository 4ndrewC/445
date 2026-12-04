#!/usr/bin/env python3
"""Run the genre firmware on an ESP32 (--port) or in Espressif's QEMU emulator (default, no board needed).

For each 3 s clip: encode it into the firmware, build, run, and require the result (model-input checksum, all 10
logits, all 10 probabilities) to equal the same C code run on the PC.

  tools/run.py [song] [--start SEC ...] [--windows N]   a song (default: one GTZAN test song)
  tools/run.py --check N                                N windows spread over the GTZAN test split
  options: --target esp32|esp32s3   --port /dev/ttyUSB0   (run with ../ml/.venv/bin/python; see the Makefile)

QEMU checks correctness only. Its time is an instruction count (-icount, 1 instruction = 1 ns), not a speed.
"""
import argparse
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parent / "stm32-fft" / "tools"))
import clip_genre                                                                     # noqa: E402
from clip_genre import GENRES                                                         # noqa: E402
from demo import GTZAN_DIR, SPLITS, open_serial                                       # noqa: E402
from genre_ref import AIEQ, WIN, build_lib                                            # noqa: E402

ENV = os.environ.get("ESP_ENV", str(Path.home() / "esp/env.sh"))


def sh(cmd):
    r = subprocess.run(["bash", "-c", f'. "{ENV}" && {cmd}'], cwd=HERE, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"failed: {cmd}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")


def build(target, bdir, clip_dir):
    sh(f"idf.py -B {bdir} -D SDKCONFIG={bdir}/sdkconfig -D IDF_TARGET={target} -D CLIP_DIR={clip_dir} build")


def parse(read, name, timeout):
    """Read serial text until a complete result block for this clip. Other blocks (older firmware) are skipped."""
    buf, block, t0 = b"", None, time.time()
    log = []
    while time.time() - t0 < timeout:
        chunk = read()
        if chunk is None:
            break
        buf += chunk
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            line = raw.decode(errors="replace").strip()
            log.append(line)
            key, _, rest = line.partition(" ")
            if key == "GENRE":
                block = {"clip": rest.split('clip="')[1].split('"')[0]}
            elif block is None:
                continue
            elif key in ("TIME", "WALL", "MEM", "INPUT"):
                block[key] = {k: float(v) for k, v in (t.split("=") for t in rest.split())}
            elif key in ("LOGITS", "PROBQ15"):
                block[key] = [int(v) for v in rest.split()]
            elif key == "CHIP":
                block[key] = rest
            elif key == "EQ":
                if block["clip"] == name and all(k in block for k in ("TIME", "WALL", "INPUT", "LOGITS", "PROBQ15")):
                    return block
                block = None
    raise SystemExit("no result from the firmware; last output:\n" + "\n".join(log[-25:]))


def run_qemu(target, bdir, name):
    sh(f"cd {bdir} && esptool.py --chip {target} merge_bin --fill-flash-size 4MB -o qemu.bin @flash_args")
    p = subprocess.Popen(["bash", "-c", f'. "{ENV}" && exec qemu-system-xtensa -M {target} -m 4M -nographic -no-reboot '
                          f'-icount shift=0,sleep=off -drive file={bdir}/qemu.bin,if=mtd,format=raw '
                          f'-global driver=timer.{target}.timg,property=wdt_disable,value=true'], cwd=HERE,
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    fd = p.stdout.fileno()

    def read():
        if not select.select([fd], [], [], 0.5)[0]:
            return b""
        return os.read(fd, 4096) or None
    try:
        return parse(read, name, 180)
    finally:
        p.kill(); p.wait()


def run_board(target, bdir, name, port):
    # Boards with native USB drop off the bus when they enter or leave flashing mode, so the first attempt can fail.
    for attempt in range(3):
        try:
            sh(f"idf.py -B {bdir} -D SDKCONFIG={bdir}/sdkconfig -D IDF_TARGET={target} -p {port} flash")
            break
        except SystemExit:
            if attempt == 2:
                raise
            print("   could not connect (board switching USB mode?), retrying ...", flush=True)
            time.sleep(4)
    fd, t0 = None, time.time()
    while fd is None:
        time.sleep(1)
        try:
            fd = open_serial(port)
        except OSError:
            if time.time() - t0 > 15:
                raise
    try:
        return parse(lambda: os.read(fd, 4096) if select.select([fd], [], [], 0.5)[0] else b"", name, 45)
    finally:
        os.close(fd)


def windows(a):
    """(audio path, start, label) per 3 s window."""
    import librosa
    if a.check:
        lst = (AIEQ / "work/data/splits" / SPLITS["test"]).read_text().split()
        files = [GTZAN_DIR / f for f in lst[:: max(1, len(lst) // a.check)][: a.check]]
        rng = np.random.default_rng(0)
        return [(f, float(rng.integers(0, 10) * 2.7), f.name.split(".")[0]) for f in files]
    path = Path(a.song) if a.song else GTZAN_DIR / "metal/metal.00012.wav"
    dur = librosa.get_duration(path=str(path))
    starts = a.start or ([max(0.0, (dur - 3) / 2)] if a.windows == 1 else list(np.linspace(0.1 * dur, 0.9 * dur - 3, a.windows)))
    return [(path, s, next((g for g in GENRES if path.name.startswith(g + ".")), None)) for s in starts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("song", nargs="?")
    ap.add_argument("--start", type=float, nargs="+")
    ap.add_argument("--windows", type=int, default=1)
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--target", default="esp32s3", choices=["esp32", "esp32s3"])
    ap.add_argument("--port", help="serial port of a real board; without it, QEMU is used")
    a = ap.parse_args()
    import librosa

    bdir = HERE / f"build-{a.target}"
    clip_dir = bdir / "clip"
    clip_dir.mkdir(parents=True, exist_ok=True)
    clip_genre.ROOT = clip_dir           # make_clip writes here, not over the STM32's clip
    lib, bad, probs = build_lib(), 0, []
    where = f"board on {a.port}" if a.port else "QEMU"
    wins = windows(a)
    for i, (path, start, label) in enumerate(wins):
        y, _ = librosa.load(str(path), sr=22050, mono=True, offset=start, duration=3.2)
        if len(y) < WIN:
            raise SystemExit(f"need 3 s of audio after {start:.2f} s in {path.name}")
        name = f"{path.name} {start:.2f}-{start + 3:.2f} s"
        clip = clip_genre.make_clip(y[:WIN], name, label, max_kb=1000, lib=lib)
        build(a.target, bdir, clip_dir)
        r = run_board(a.target, bdir, name, a.port) if a.port else run_qemu(a.target, bdir, name)
        h = clip["res"]
        same = (r["INPUT"]["sum"] == h.input_sum and r["LOGITS"] == list(h.logits_q16)
                and r["PROBQ15"] == list(h.prob_q15))
        bad += not same
        p = np.array(r["PROBQ15"]) / 32768
        probs.append(p)
        t = r["TIME"]
        speed = (f"front end {t['pass1_ms'] + t['front_ms']:.1f} ms + CNN {t['cnn_ms']:.1f} ms = {t['total_ms']:.1f} ms"
                 if a.port else f"{r['WALL']['us'] / 1000:.1f} M instructions")
        print(f"[{i + 1}/{len(wins)}] {a.target} ({where}) {name} (label {label or '?'}): {GENRES[int(p.argmax())]} "
              f"{100 * p.max():.1f} % | equals PC build: {'yes' if same else 'NO'} | {clip['bits']}-bit clip | {speed} | "
              f"RAM {int(r['MEM']['ram_static'])} static + {int(r['MEM']['stack_peak'])} stack", flush=True)
        if not same:
            print("   device", r["INPUT"], r["LOGITS"], "\n   PC    ", h.input_sum, list(h.logits_q16))
    if len(wins) > 1 and not a.check:
        m = np.mean(probs, 0)
        print(f"SONG: {GENRES[int(m.argmax())]} {100 * m.max():.0f} %")
    print("ALL EQUAL TO THE PC BUILD" if not bad else f"{bad} of {len(wins)} DIFFER")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
