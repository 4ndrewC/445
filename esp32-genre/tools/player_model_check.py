#!/usr/bin/env python3
"""Check the player's genre classifier (player firmware built with --model) on the song it plays, muted:
the board sends (key W) the exact 22050 Hz samples of a 3 s window it classified plus its logits; the PC runs the same C pipeline
(stm32-fft, built for the PC by genre_ref.build_lib) on those samples, and the logits must be identical.
Plays from the start at volume 0, then leaves the player paused at the start with the volume it had.
  ../ml/.venv/bin/python tools/player_model_check.py [--port /dev/ttyACM0] [--windows 3]"""
import argparse, os, re, select, sys, termios, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "stm32-fft" / "tools"))
from genre_ref import WIN, build_lib, c_run  # noqa: E402

GENRES = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]
ap = argparse.ArgumentParser()
ap.add_argument("--port", default="/dev/ttyACM0")
ap.add_argument("--windows", type=int, default=3)
a = ap.parse_args()
fd = os.open(a.port, os.O_RDWR | os.O_NOCTTY)
t = termios.tcgetattr(fd)
t[0] = t[1] = t[3] = 0; t[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; t[4] = t[5] = termios.B115200
termios.tcsetattr(fd, termios.TCSANOW, t)
buf = b""

def pump(s):
    global buf
    end = time.time() + s
    while time.time() < end:
        if select.select([fd], [], [], 0.05)[0]:
            buf += os.read(fd, 65536)

def text(cmd, wait=0.6):
    global buf
    buf = b""; os.write(fd, cmd); pump(wait)
    return [l.strip() for l in buf.decode(errors="replace").splitlines()]

st = {l.split()[0]: l for l in text(b"xs") if l[:5] in ("STATE", "BUILD", "MODEL")}
if "MODEL" not in st:
    raise SystemExit("no MODEL line: flash the player with --model first (python3 tools/flash_player.py --fft --model)")
print(st["BUILD"])
vol = int(st["STATE"].split("volume=")[1].split("%")[0])
text(b"-" * 100)
if " PLAYING " in st["STATE"]:
    text(b"p")
text(b"0")
lib = build_lib()
os.write(fd, b"Wp"); buf = b""; t0 = time.time()
ok, done = 0, 0
while done < a.windows and time.time() - t0 < 6 + 4 * a.windows:
    pump(0.2)
    m = re.search(rb"GENREDUMP start=(\d+) silent=(\d) input_sum=(-?\d+) logits((?: -?\d+){10})\r?\n", buf)
    if not m:
        continue
    head = buf[:m.start()]
    x, i = [], 0
    while (i := head.find(b"MON1", i)) >= 0:                 # sample chunks, in order
        n = head[i + 4] | head[i + 5] << 8
        x.append(np.frombuffer(head, "<i2", n, i + 6)); i += 6 + 2 * n
    x = np.concatenate(x) if x else np.zeros(0, np.int16)
    board = np.array(m.group(4).split(), int)
    start = int(m.group(1))
    found = re.findall(rb"GENRE window [^\r\n]*", head)     # the last one is this window's (it follows binary data directly)
    line = found[-1].decode(errors="replace") if found else ""
    if len(x) != WIN:
        print(f"window at {start / 22050:.2f} s: got {len(x)} samples, expected {WIN}")
    else:
        res, _ = c_run(lib, np.ascontiguousarray(x))
        pc = np.array(res.logits_q16[:])
        same = np.array_equal(pc, board) and res.input_sum == int(m.group(3))
        ok += same
        print(f"window at {start / 22050:.2f}-{(start + WIN) / 22050:.2f} s, RMS {np.sqrt((x.astype(float) ** 2).mean()) / 32768:.3f}: "
              f"board {GENRES[int(board.argmax())]}, PC {GENRES[res.top]}; logits identical: {'yes' if same else 'NO'}"
              + ("" if same else f"\n  board {board.tolist()}\n  PC    {pc.tolist()}"))
        if line:
            print("  board said:", line)
    done += 1
    buf = buf[m.end():]
    os.write(fd, b"W")
text(b"s")
for l in buf.decode(errors="replace").splitlines():
    if l.startswith(("MODEL", "ANALYSIS", "STATE", "MEM", "AI=")):
        print(l.strip())
text(b"p"); text(b"0"); text(b"+" * vol)
os.close(fd)
print(f"{ok} of {done} windows identical to the PC")
sys.exit(0 if done and ok == done else 1)
