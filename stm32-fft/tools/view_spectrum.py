#!/usr/bin/env python3
"""Live plot of the spectrum the board prints over the ST-LINK serial port.

  python3 tools/view_spectrum.py                 # live window
  python3 tools/view_spectrum.py --save out.png  # grab one frame, save a PNG, exit

Needs only numpy + matplotlib (the serial port is read with the standard library).
"""
import argparse
import os
import termios

import numpy as np

FS_DEFAULT = 1024          # used if the board doesn't send fs= (older firmware)


def open_serial(path, baud=115200):
    fd = os.open(path, os.O_RDONLY | os.O_NOCTTY)
    attrs = termios.tcgetattr(fd)
    speed = getattr(termios, f"B{baud}")
    attrs[0] = 0                                   # iflag: raw
    attrs[1] = 0                                   # oflag
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0                                   # lflag: no echo / canonical
    attrs[4] = attrs[5] = speed
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIFLUSH)
    return os.fdopen(fd, "rb", buffering=0)


def frames(port):
    """Yield (header dict, peaks list, amplitude array) per complete frame."""
    buf, hdr, peaks = b"", None, []
    while True:
        buf += port.read(4096)
        *lines, buf = buf.replace(b"\r", b"\n").split(b"\n")
        for raw in lines:
            line = raw.decode(errors="replace").strip()
            try:
                if line.startswith("FRAME"):
                    parts = line.split()
                    hdr = {"frame": int(parts[1]), **dict(p.split("=") for p in parts[2:])}
                    peaks = []
                elif line.startswith("TIME") and hdr is not None:
                    hdr.update(dict(p.split("=") for p in line.split()[1:]))
                elif line.startswith("PEAK") and hdr is not None:
                    _, f, a = line.split()
                    peaks.append((float(f), float(a)))
                elif line.startswith("SPEC") and hdr is not None:
                    vals = np.array(line[5:].split(","), dtype=float)
                    if len(vals) >= 8:
                        yield hdr, peaks, vals / 32768
                    hdr = None
            except ValueError:
                hdr = None          # garbled line (dropped serial bytes): skip this frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--save", help="save one frame to this PNG and exit")
    args = ap.parse_args()

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    line, = ax.plot([], [], lw=1.2)
    marks, = ax.plot([], [], "rv", ms=7)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude (full scale = 1)")
    ax.grid(True, which="both", alpha=0.3)
    title = ax.set_title("waiting for board...")
    text = ax.text(0.99, 0.97, "", transform=ax.transAxes, ha="right", va="top",
                   family="monospace", fontsize=9)
    if not args.save:
        plt.ion()
        plt.show()

    with open_serial(args.port) as port:
        for i, (hdr, peaks, amp) in enumerate(frames(port)):
            if args.save and i < 2:
                continue        # skip frames the ST-LINK may have buffered from before (e.g. a reflash)
            n_fft = 2 * len(amp)
            fs = int(hdr.get("fs", FS_DEFAULT))
            line.set_data(np.arange(len(amp)) * fs / n_fft, np.maximum(amp, 1e-4))
            ax.set_xlim(0, fs / 2)
            marks.set_data([f for f, _ in peaks], [a * 1.4 for _, a in peaks])
            title.set_text(f"STM32F103 Q15 FFT N={n_fft}  |  frame {hdr['frame']}  |  window={hdr['win']}  |  "
                           f"FFT {hdr.get('fft', '?')} cycles ({hdr.get('fft_us', '?')} us)"
                           + (f" x {hdr['nseg']} segments" if int(hdr.get('nseg', 1)) > 1 else ""))
            text.set_text("\n".join(f"{f:6.1f} Hz  {a:.3f}" for f, a in peaks))
            if args.save:
                fig.tight_layout()
                fig.savefig(args.save, dpi=110)
                print(f"saved {args.save} (frame {hdr['frame']}, peaks {peaks})")
                return
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            if not plt.fignum_exists(fig.number):
                return


if __name__ == "__main__":
    main()
