#!/usr/bin/env python3
"""Print the board's serial output (/dev/ttyACM0, 115200 8N1). Ctrl-C to stop.
   python3 tools/monitor.py [--port /dev/ttyACM0] [--lines N]"""
import argparse
import os
import sys
import termios

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="/dev/ttyACM0")
ap.add_argument("--lines", type=int, default=0, help="stop after N lines (0 = forever)")
a = ap.parse_args()
fd = os.open(a.port, os.O_RDONLY | os.O_NOCTTY)
attr = termios.tcgetattr(fd)
attr[0] = 0; attr[1] = 0; attr[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; attr[3] = 0
attr[4] = attr[5] = termios.B115200
termios.tcsetattr(fd, termios.TCSANOW, attr)
n, buf = 0, b""
with os.fdopen(fd, "rb", buffering=0) as f:
    while True:
        buf += f.read(256)
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            print(line.decode(errors="replace").rstrip("\r"), flush=True)
            n += 1
            if a.lines and n >= a.lines:
                sys.exit(0)
