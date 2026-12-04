#!/usr/bin/env python3
"""Whole-song FFT picture from the music player (player firmware), muted: rewinds, plays the song at volume 0, records
every FFT packet the board computes, grabs the OLED picture at a few points, and saves one image (no window opened).
Leaves the player paused at the start with the volume it had.
  python3 tools/player_song.py [--port /dev/ttyACM0] [--png track001_player_fft.png] [--seconds N]"""
import argparse, os, select, struct, termios, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="/dev/ttyACM0")
ap.add_argument("--png", default=str(Path(__file__).resolve().parent.parent / "track001_player_fft.png"))
ap.add_argument("--seconds", type=float, default=0, help="stop after this much of the song (0 = all)")
a = ap.parse_args()
fd = os.open(a.port, os.O_RDWR | os.O_NOCTTY)
t = termios.tcgetattr(fd)
t[0] = t[1] = t[3] = 0; t[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; t[4] = t[5] = termios.B115200
termios.tcsetattr(fd, termios.TCSANOW, t)
HEAD = struct.Struct("<4sIIIIiHH"); SIZE = HEAD.size + 1025 + 1
buf, frames, bad, oleds = b"", {}, 0, []

def pump(s):
    """Read for s seconds; keep FFT packets (by frame number), leave text in buf."""
    global buf, bad
    end = time.time() + s
    while time.time() < end:
        if select.select([fd], [], [], 0.05)[0]:
            buf += os.read(fd, 65536)
        while (i := buf.find(b"FFT1")) >= 0 and len(buf) - i >= SIZE:
            p = buf[i:i + SIZE]
            if sum(p[:-1]) & 255 != p[-1]:
                bad += 1; buf = buf[:i] + buf[i + 4:]; continue
            h = HEAD.unpack_from(p)
            frames[h[1]] = (h, np.frombuffer(p, np.uint8, 1025, HEAD.size).copy())
            buf = buf[:i] + buf[i + SIZE:]

def text(cmd, wait=0.5):
    global buf
    buf = b""; os.write(fd, cmd); pump(wait)
    return [l.strip() for l in buf.decode(errors="replace").splitlines()]

def status():
    st = [l for l in text(b"s") if l.startswith(("STATE", "FFT", "MEM"))]
    return {l.split()[0]: l for l in st}

text(b"x")
st = status()
if "STATE" not in st:
    raise SystemExit("no answer: is the player firmware on the board? (make flash-player)")
vol = int(st["STATE"].split("volume=")[1].split("%")[0])
total = float(st["STATE"].split(" of ")[1].split()[0])
length = min(total, a.seconds) if a.seconds else total
text(b"-" * 100)                                         # muted for the whole run
if " PLAYING " in st["STATE"]:
    text(b"p")
text(b"0"); text(b"f", 0); os.write(fd, b"p"); t0 = time.time()
print(f"recording {length:.1f} s of the song at volume 0 ...", flush=True)
grabs = [length * f for f in (0.25, 0.5, 0.75)]
while time.time() - t0 < length + 1.5:
    pump(0.2)
    if grabs and time.time() - t0 > grabs[0]:
        grabs.pop(0)
        text(b"x", 0.15); buf = b""; os.write(fd, b"o"); pump(0.4)   # packets off while the picture comes
        j = buf.find(b"OLD1")
        if j >= 0 and len(buf) >= j + 1028:
            oleds.append((time.time() - t0, np.frombuffer(buf, np.uint8, 1024, j + 4).copy()))
        buf = b""; os.write(fd, b"f")
text(b"x")
st = status()
if " PLAYING " in st["STATE"]:
    text(b"p")
text(b"0"); text(b"+" * vol)                             # paused at the start, volume as it was
end = status()
os.close(fd)
for k in ("STATE", "FFT", "MEM"):
    print(st.get(k, ""))

ks = sorted(frames)
print(f"{len(ks)} FFT frames received of {ks[-1] + 1 if ks else 0} computed, {bad} damaged; {len(oleds)} OLED pictures")
L = np.full((1025, ks[-1] + 1), np.nan)
for k in ks:
    L[:, k] = frames[k][1] / 2 - 120
miss = np.isnan(L[0])                                    # frames not received (packets off while the OLED picture comes): blank
f = np.arange(1025) * 22050 / 2048
tt = np.arange(L.shape[1]) * 512 / 22050

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig = plt.figure(figsize=(13, 8.5))
gs = fig.add_gridspec(2, 3, height_ratios=[2.2, 1])
ax = fig.add_subplot(gs[0, :])
fe = np.geomspace(30, 11025, 241)
lo = np.clip(np.searchsorted(f, fe[:-1]), 1, 1024); hi = np.maximum(np.searchsorted(f, fe[1:]), lo + 1)
img = np.ma.masked_invalid(np.array([L[l:h].max(0) for l, h in zip(lo, hi)]))
cm = plt.get_cmap("magma").copy(); cm.set_bad("#bbbbbb")
im = ax.imshow(img, origin="lower", aspect="auto", extent=(0, tt[-1], 0, 240), vmin=-90, vmax=-10, cmap=cm)
tk = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
ax.set_yticks([240 * np.log(v / 30) / np.log(11025 / 30) for v in tk]); ax.set_yticklabels(map(str, tk))
ax.set(xlabel="Song time (s)", ylabel="Frequency (Hz)",
       title=f"TRACK001.WAV: the ESP32-S3's FFTs while playing it ({len(ks)} of {L.shape[1]} shown; grey = not sent while the "
             "OLED picture was read)")
fig.colorbar(im, ax=ax, label="dBFS", pad=0.01)
ax2 = fig.add_subplot(gs[1, 0])
ax2.semilogx(f[1:], 10 * np.log10(np.nanmean(10 ** (L[1:] / 10), 1)), lw=1)
ax2.set(xlim=(30, 11025), ylim=(-100, 0), xlabel="Frequency (Hz)", ylabel="dBFS", title="Average over the song")
ax2.grid(True, which="both", alpha=0.3)
for n, (ts, fb) in enumerate(oleds[:2]):
    px = np.zeros((64, 128))
    for p in range(8):
        for b in range(8):
            px[p * 8 + b] = (fb[p * 128:(p + 1) * 128] >> b) & 1
    axo = fig.add_subplot(gs[1, 1 + n])
    axo.imshow(px, cmap="gray", interpolation="nearest")
    axo.set(xticks=[], yticks=[], title="OLED picture, read back from the board")
fig.tight_layout(); fig.savefig(a.png, dpi=100)
print("saved", a.png)
