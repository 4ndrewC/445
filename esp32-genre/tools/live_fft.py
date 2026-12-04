#!/usr/bin/env python3
"""Live view of the FFTs the ESP32-S3 computes while it streams a WAV file from its SD card at real speed.

  python3 tools/live_fft.py [--file TRACK001.wav] [--start 60]        live window (close it to stop)
  python3 tools/live_fft.py --text                                    one status line per second, no window
  python3 tools/live_fft.py --seconds 12 --save out.png               no window: run 12 s, save the last picture
  python3 tools/live_fft.py --player [--text]                         watch the music player's FFTs of the song it plays
Needs the ffttrack firmware (make flash-live), or with --player the player firmware (make flash-player)."""
import argparse, os, select, struct, termios, threading, time
from collections import deque
import numpy as np

BINS, HEAD = 1025, struct.Struct("<4sIIIIiHH")
SIZE, RATE = HEAD.size + BINS + 1, 22050 / 512
F = np.arange(BINS) * 22050 / 2048


class Board:
    """Reads packets on a thread, so a slow window never blocks the serial port."""

    def __init__(self, port):
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY)
        t = termios.tcgetattr(self.fd)
        t[0] = t[1] = t[3] = 0; t[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        t[4] = t[5] = termios.B115200
        termios.tcsetattr(self.fd, termios.TCSANOW, t)
        self.q, self.bad, self.msgs, self.end, self.error = deque(maxlen=100000), 0, [], None, None
        self.genre = None                                          # last "GENRE window ..." line (player --model)
        self.quit = False

    def start(self, at, name):
        os.write(self.fd, b"x"); time.sleep(0.5)                  # stop an earlier live run
        while select.select([self.fd], [], [], 0.2)[0]:
            os.read(self.fd, 65536)
        os.write(self.fd, f"m {at:.6f} {name}\n".encode() if name else b"f")   # player: just switch the packets on
        self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    def _text(self, b):
        for s in b.decode(errors="replace").split("\n"):
            s = s.strip()
            if s.startswith(("ERROR", "SD FAIL")):
                self.error = s
            elif s.startswith("LIVEEND"):
                self.end = s
            elif "GENRE window" in s:
                self.genre = s[s.index("GENRE window"):]
            elif s.startswith(("WAV", "LIVE ", "STREAM")):
                self.msgs.append(s)

    def _loop(self):
        buf = b""
        try:
            while not self.quit:
                if not select.select([self.fd], [], [], 0.2)[0]:
                    if buf and b"FFT1" not in buf:
                        self._text(buf); buf = b""
                    continue
                d = os.read(self.fd, 65536)
                if not d:
                    raise OSError("serial port closed")
                buf += d
                while (i := buf.find(b"FFT1")) >= 0 and len(buf) - i >= SIZE:
                    if i:
                        self._text(buf[:i])
                    p = buf[i:i + SIZE]
                    if sum(p[:-1]) & 255 != p[-1]:
                        self.bad += 1; buf = buf[i + 4:]; continue
                    self.q.append((HEAD.unpack_from(p), np.frombuffer(p, np.uint8, BINS, HEAD.size)))
                    buf = buf[i + SIZE:]
        except OSError as e:
            self.error = f"lost the board: {e}"

    def stop(self):
        try:
            os.write(self.fd, b"x"); time.sleep(0.6)
        except OSError:
            pass
        self.quit = True; self.th.join(1); os.close(self.fd)


def status(h):
    _, frame, pos, drop, late, slack, fft, load = h
    return (f"{pos // 60000}:{pos // 1000 % 60:02d}.{pos // 100 % 10}   FFT {fft / 1000:.2f} ms   load {load / 10:.0f} %   "
            f"late {late}   dropped {drop}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--file", default="TRACK001.wav")
    ap.add_argument("--start", type=float, default=0.0, help="start position in the song, s")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until the end)")
    ap.add_argument("--save", help="no window; save the last picture here")
    ap.add_argument("--text", action="store_true", help="no window; print a status line per second")
    ap.add_argument("--player", action="store_true", help="music player firmware: show what it is playing")
    a = ap.parse_args()
    b = Board(a.port)
    b.start(a.start, None if a.player else a.file)
    if a.player:
        a.file = "TRACK001.WAV (player)"
        print("FFT packets on. Start playback with the encoder (tap) or by sending p; close the window or Ctrl-C to stop.")
    t0 = time.time()
    done = lambda: b.error or (b.end and not b.q) or (a.seconds and time.time() - t0 > a.seconds)
    try:
        if a.text:
            shown = None
            while not done():
                time.sleep(1)
                last = None
                while b.q:
                    last = b.q.popleft()
                if b.genre != shown:
                    shown = b.genre; print(shown, flush=True)
                if last:
                    k = 1 + int(np.argmax(last[1][1:]))
                    print(f"{status(last[0])}   loudest {F[k]:.0f} Hz ({last[1][k] / 2 - 120:.0f} dBFS)", flush=True)
                elif time.time() - t0 > 8 and not b.msgs:
                    b.error = ("no answer from the board (is the " + ("player firmware on it? make flash-player)" if a.player else
                                                         "ffttrack firmware on it? make flash-live)"))
        else:
            import matplotlib
            if a.save:
                matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            hist = int(10 * RATE)
            fe = np.geomspace(30, 11025, 161)                      # log-spaced rows for the spectrogram
            lo = np.clip(np.searchsorted(F, fe[:-1]), 1, BINS - 1)
            hi = np.maximum(np.searchsorted(F, fe[1:]), lo + 1)
            img = np.full((160, hist), -110.0)
            cur = np.full(BINS, -120.0)
            fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 7))
            ln, = ax.semilogx(F[1:], cur[1:], lw=1)
            ax.set(xlim=(30, 11025), ylim=(-100, 0), xlabel="Frequency (Hz)", ylabel="Amplitude (dBFS)")
            ax.grid(True, which="both", alpha=0.3)
            im = ax2.imshow(img, origin="lower", aspect="auto", extent=(-10, 0, 0, 160), vmin=-90, vmax=-10, cmap="magma")
            tk = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
            ax2.set_yticks([160 * np.log(f / 30) / np.log(11025 / 30) for f in tk]); ax2.set_yticklabels(map(str, tk))
            ax2.set(xlabel="Seconds ago", ylabel="Frequency (Hz)")
            title = ax.set_title("waiting for the board ...\n "); fig.tight_layout()           # room for a genre line
            if not a.save:
                plt.show(block=False)
            while not done():
                new = []
                while b.q:
                    new.append(b.q.popleft())
                if new:
                    L = np.array([p[1] for p in new[-hist:]], float) / 2 - 120
                    cols = np.array([[r[l:h].max() for l, h in zip(lo, hi)] for r in L]).T
                    img = np.concatenate([img, cols], 1)[:, -hist:]
                    for r in L:                                     # fast rise, slower fall, so peaks stay readable
                        cur = np.maximum(r, cur - 2)
                    if not a.save:
                        ln.set_ydata(cur[1:]); im.set_data(img)
                        g = b.genre.split("|")[1].strip() if b.genre and "|" in b.genre else ""
                        title.set_text(f"{a.file}   {status(new[-1][0])}" + (f"\n{g}" if g else ""))
                    h = new[-1][0]
                elif time.time() - t0 > 8 and not b.msgs:
                    b.error = ("no answer from the board (is the " + ("player firmware on it? make flash-player)" if a.player else
                                                         "ffttrack firmware on it? make flash-live)"))
                if a.save:
                    time.sleep(0.05)
                else:
                    fig.canvas.draw_idle(); fig.canvas.start_event_loop(0.04)
                    if not plt.fignum_exists(fig.number):
                        break
            if a.save and not b.error:
                g = b.genre.split("|")[1].strip() if b.genre and "|" in b.genre else ""
                ln.set_ydata(cur[1:]); im.set_data(img); title.set_text(f"{a.file}   {status(h)}" + (f"\n{g}" if g else ""))
                fig.savefig(a.save, dpi=100); print("saved", a.save)
    except KeyboardInterrupt:
        pass
    b.stop()
    for m in b.msgs + [m for m in (b.end, b.error) if m]:
        print(m)
    if b.bad:
        print(f"{b.bad} damaged packets skipped")


if __name__ == "__main__":
    main()
