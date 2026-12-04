#!/usr/bin/env python3
"""Check the music player's FFT (player firmware) without sound: volume 0, play for a while, then
  - FFT packets: count, damaged, gaps, timing against the song position;
  - 3 captured frames: the board's power spectrum against numpy (float64) on the same 2048 input samples.
Volume, play state and streaming are put back as they were found (paused, 10 %) at the end.
  python3 tools/player_check.py [--port /dev/ttyACM0] [--seconds 10]"""
import argparse, os, select, struct, termios, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="/dev/ttyACM0")
ap.add_argument("--seconds", type=float, default=10)
a = ap.parse_args()
fd = os.open(a.port, os.O_RDWR | os.O_NOCTTY)
t = termios.tcgetattr(fd)
t[0] = t[1] = t[3] = 0; t[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; t[4] = t[5] = termios.B115200
termios.tcsetattr(fd, termios.TCSANOW, t)
buf = b""

def read_for(s):
    global buf
    end = time.time() + s
    while time.time() < end:
        if select.select([fd], [], [], 0.05)[0]:
            buf += os.read(fd, 65536)

def send(b, wait=0.3):
    os.write(fd, b); read_for(wait)

def lines():
    return [l.strip() for l in buf.decode(errors="replace").splitlines()]

HEAD = struct.Struct("<4sIIIIiHH"); SIZE = HEAD.size + 1025 + 1
send(b"x", 0.5); buf = b""
send(b"s", 0.5)
state = next((l for l in lines() if l.startswith("STATE")), None)
if not state:
    raise SystemExit("no answer: is the player firmware on the board? (make flash-player)")
was_playing, vol = " PLAYING " in state, int(state.split("volume=")[1].split("%")[0])
send(b"-" * 100)                                   # volume 0 for the whole test
if not was_playing:
    send(b"p", 3)                                  # play; let the first seconds pass
buf = b""
send(b"f", 0); t0 = time.time(); read_for(a.seconds); send(b"x", 0.5); dt = time.time() - t0
pk, bad, i = [], 0, 0
while (i := buf.find(b"FFT1", i)) >= 0 and i + SIZE <= len(buf):
    p = buf[i:i + SIZE]
    if sum(p[:-1]) & 255 != p[-1]:
        bad += 1; i += 4; continue
    pk.append(HEAD.unpack_from(p)); i += SIZE
fr = np.array([h[1] for h in pk]); pos = np.array([h[2] for h in pk])
print(f"packets: {len(pk)} in {dt:.1f} s ({len(pk) / dt:.1f}/s, expected 43.1), damaged {bad}, "
      f"frame gaps {int((np.diff(fr) != 1).sum()) if len(fr) > 1 else 'n/a'}")
if len(pk) > 1:
    print(f"song position {pos[0] / 1000:.2f} -> {pos[-1] / 1000:.2f} s; {(pos[-1] - pos[0]) / 1000 / ((fr[-1] - fr[0]) * 512 / 22050):.4f} "
          f"of the frame spacing; last packet: FFT {pk[-1][6]} us, FFT task load {pk[-1][7] / 10:.1f} %, "
          f"skipped blocks {pk[-1][4]}, packets not sent {pk[-1][3]}")
w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(2048) / 2048)
for n in range(3):
    buf = b""; send(b"c", 0.6)
    j = buf.find(b"CAP1")
    if j < 0 or len(buf) < j + 4 + 4096 + 4100:
        print("capture: no data"); continue
    x = np.frombuffer(buf, "<i2", 2048, j + 4).astype(float)
    pw = np.frombuffer(buf, "<f4", 1025, j + 4 + 4096).astype(float)
    ref = np.abs(np.fft.rfft(x * w)) ** 2
    top = ref > ref.max() * 1e-8
    db = 10 * np.log10(np.maximum(pw[top], 1e-30) / ref[top])
    k = 1 + int(np.argmax(ref[1:]))
    print(f"capture {n + 1}: input RMS {np.sqrt((x ** 2).mean()) / 32768:.4f} of full scale; board vs numpy over the {top.sum()} bins "
          f"within 80 dB of the peak: max |difference| {np.abs(db).max():.4f} dB; loudest {k * 22050 / 2048:.0f} Hz")
    time.sleep(0.4)
buf = b""
send(b"s", 0.5)
for l in lines():
    if l.startswith(("STATE", "FFT", "AI=", "I2C")):
        print(l)
if not was_playing:
    send(b"p", 0.3)
send(b"+" * vol, 0.5)                              # volume back to where it was
os.close(fd)
