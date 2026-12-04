#!/usr/bin/env python3
"""Time the FFT of 10 s of TRACK001.wav on the ESP32-S3 (ffttrack firmware) and check it against numpy.
   python3 tools/fft_track.py --port /dev/ttyACM0 [--runs 5] [--png out.png]   (headless: the plot is only saved)"""
import argparse, os, select, sys, termios, time, zlib
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="/dev/ttyACM0")
ap.add_argument("--runs", type=int, default=5)
ap.add_argument("--png", default=str(Path(__file__).resolve().parent.parent / "track001_fft.png"))
a = ap.parse_args()
fd = os.open(a.port, os.O_RDWR | os.O_NOCTTY)
t = termios.tcgetattr(fd)
t[0] = t[1] = t[3] = 0; t[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; t[4] = t[5] = termios.B115200
termios.tcsetattr(fd, termios.TCSANOW, t); termios.tcflush(fd, termios.TCIOFLUSH)
buf = b""

def more(timeout):
    global buf
    if not select.select([fd], [], [], timeout)[0]:
        sys.exit(f"timeout; last data: {buf[-300:]!r}")
    buf += os.read(fd, 65536)

def line(prefix, timeout=40):
    global buf
    while True:
        while b"\n" not in buf:
            more(timeout)
        l, buf = buf.split(b"\n", 1)
        s = l.decode(errors="replace").strip()
        if s.startswith(("WAV", "CLIP", "ERROR", "SD FAIL")):
            print(s)
        if s.startswith("ERROR"):
            sys.exit(1)
        if s.startswith(prefix):
            return s

kv = lambda s: {k: float(v) for k, v in (x.split("=") for x in s.split()[1:])}
runs = []
for i in range(a.runs):
    os.write(fd, b"g"); r = kv(line("RUN")); runs.append(r)
    assert r["rc"] == 0 and r["frames"] == 431, r
    print(f"run {i + 1}: " + "  ".join(f"{k[:-3]} {v / 1000:.2f} ms" for k, v in r.items() if k.endswith("_us")), flush=True)
os.write(fd, b"v"); assert kv(line("RUN"))["rc"] == 0
pcm = dict(x.split("=") for x in line("PCM").split()[1:])
os.write(fd, b"s"); spec = np.array(line("SPEC").split()[1:], float)
os.write(fd, b"d"); n = int(line("DUMP").split()[1])
t0 = time.time()
while len(buf) < n:
    more(10)
raw, buf = buf[:n], buf[n:]
print(f"received the {n}-byte clip in {time.time() - t0:.1f} s")
os.close(fd)

# --- the same conversion on the PC, from the raw card bytes
LEAD, OUT = 31, 220500
x = np.frombuffer(raw, "<i2").reshape(-1, 2).astype(np.int64)
m = x.sum(1)
src = (Path(__file__).resolve().parent.parent / "ffttrack/main/halfband.h").read_text()
hb = [int(v) for v in src.split("{")[1].split("}")[0].split(",")]
h = np.zeros(63, np.int64); h[31] = 8192
for i, v in enumerate(hb):
    h[31 - (2 * i + 1)] = h[31 + (2 * i + 1)] = v
y = np.clip((np.convolve(m, h, "valid")[::2][:OUT] + (1 << 14)) >> 15, -32768, 32767).astype("<i2")
crc = f"{zlib.crc32(y.tobytes()):08x}"
print(f"converted audio (22050 Hz mono) equals the PC's: {'yes' if crc == pcm['crc'] and len(y) == OUT else 'NO'} "
      f"(crc board {pcm['crc']}, PC {crc}); RMS {pcm['rms']} of full scale")
# --- float64 FFT of the same frames
w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(2048) / 2048)
z = np.concatenate([np.zeros(1024), y, np.zeros(1024)])
ref = sum(np.abs(np.fft.rfft(z[k * 512:k * 512 + 2048] * w)) ** 2 for k in range(431))
db = 10 * np.log10(np.maximum(spec, 1e-9) / ref)
top = ref > ref.max() * 1e-8
print(f"spectrum vs numpy (1025 bins): max |difference| {np.abs(db[top]).max():.4f} dB over the {top.sum()} bins within 80 dB of "
      f"the peak, {np.abs(db).max():.4f} dB over all bins; relative power error {np.abs(spec - ref).sum() / ref.sum():.2e}")
f = np.arange(1025) * 22050 / 2048
amp = lambda p: 4 * np.sqrt(p / 431) / 2048 / 32768
pk = [k for k in range(1, 1024) if spec[k] > spec[k - 1] and spec[k] >= spec[k + 1]]
print("strongest peaks (board): " + ", ".join(f"{f[k]:.0f} Hz" for k in sorted(pk, key=lambda k: -spec[k])[:6]))
med = {k: np.median([r[k] for r in runs]) for k in runs[0] if k.endswith("_us")}
print(f"MEDIAN of {len(runs)}: FFT only {med['fft_us'] / 1000:.2f} ms ({med['fft_us'] / 431:.1f} us each), window+FFT+power "
      f"{(med['window_us'] + med['fft_us'] + med['power_us']) / 1000:.2f} ms, total from the card {med['total_us'] / 1000:.1f} ms")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 5))
ax.loglog(f[1:], amp(spec[1:]), lw=1.2, label="ESP32-S3"); ax.loglog(f[1:], amp(ref[1:]), "k:", lw=1, label="numpy (same audio)")
ax.set(xlabel="Frequency (Hz)", ylabel="RMS-averaged amplitude (full scale = 1)", xlim=(f[1], 11025),
       title=f"TRACK001.wav, 10 s, 431 x 2048-point FFT on the ESP32-S3: {med['fft_us'] / 1000:.0f} ms")
ax.grid(True, which="both", alpha=0.3); ax.legend(); fig.tight_layout(); fig.savefig(a.png, dpi=110)
print("plot:", a.png)
