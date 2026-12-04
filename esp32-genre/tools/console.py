#!/usr/bin/env python3
"""Type commands to the music player (player firmware) and see its replies; each key is sent at once, no Enter needed.
   p play/pause   n / b next / previous song   l list   <number> Enter play that song   r restart song   + / - volume
   a AI Punch   R AI Punch relearn   v reverb   F FFT   m model   e genre EQ   u EQ strength   t EQ blend/top
   g song's genre   i EQ before/after   s status   q quits
   (F, m, e: the model needs the FFT and the EQ needs the model.)
At start it switches off the binary FFT packets (they are for make player-live), so the replies are not mixed with them.
Use either this console or make player-live, not both at once: two programs reading one serial port each get part of it.
   python3 tools/console.py [--port /dev/ttyACM0]"""
import argparse, os, select, sys, termios, tty

PKT = 1054                                                   # FFT packet: "FFT1" + 1050 bytes (player firmware)
KEYS = {"p": "play / pause", "n": "next song", "b": "previous song", "l": "list the songs", "+": "volume up",
        "-": "volume down", "a": "AI Punch on / off", "R": "AI Punch: learn again", "v": "reverb on / off",
        "F": "FFT on / off", "m": "model on / off", "e": "genre EQ on / off", "u": "EQ strength 1x/2x/3x/4x", "t": "EQ: blend of genres / top genre only", "r": "back to the start of the song",
        "g": "predicted genre of the song", "i": "EQ before vs after classification", "s": "status"}


def other_users(port):
    """Other processes that have the port open (Linux /proc)."""
    me, found = os.getpid(), []
    real = os.path.realpath(port)
    for pid in filter(str.isdigit, os.listdir("/proc")):
        if int(pid) == me:
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
            if any(os.path.realpath(f"/proc/{pid}/fd/{f}") == real for f in fds):
                found.append(open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip())
        except OSError:
            pass
    return found


class Splitter:
    """Separates the board's text lines from binary FFT packets in the byte stream, in order."""

    def __init__(self):
        self.buf, self.text = b"", b""

    def feed(self, data):
        self.buf += data
        lines = []
        while self.buf:
            if self.buf.startswith(b"FFT1"):
                if len(self.buf) < PKT:
                    break                                    # rest of the packet still to come
                self.buf = self.buf[PKT:]
                continue
            i, j = self.buf.find(b"FFT1"), self.buf.find(b"\n")
            if j >= 0 and (i < 0 or j < i):                  # a line ends before the next packet
                lines.append(self.text + self.buf[:j]); self.text = b""; self.buf = self.buf[j + 1:]
            elif i > 0:                                      # text, then a packet: keep the text, go on after the packet
                self.text += self.buf[:i]; self.buf = self.buf[i:]
            else:                                            # incomplete line (it may end in the start of "FFT1")
                k = max(len(self.buf) - 3, 0)
                self.text += self.buf[:k]; self.buf = self.buf[k:]
                break
        if len(self.text) > 4096:
            self.text = b""
        return [l.decode(errors="replace").rstrip("\r") for l in lines]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    a = ap.parse_args()
    others = other_users(a.port)
    if others:
        print(f"warning: {a.port} is also open in: " + "; ".join(others))
        print("         replies may go missing; close that program first (e.g. the make player-live window)\n")
    print("\n".join(l.strip() for l in __doc__.split("\n")[1:5]) + "\n")
    number = ""                                              # digits typed so far (song to pick)
    old = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    sp, fd = Splitter(), None
    try:
        while True:
            if fd is None:                                   # (re)connect, e.g. after the board was reset or reflashed
                try:
                    fd = os.open(a.port, os.O_RDWR | os.O_NOCTTY)
                    t = termios.tcgetattr(fd)
                    t[0] = t[1] = t[3] = 0; t[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; t[4] = t[5] = termios.B115200
                    termios.tcsetattr(fd, termios.TCSANOW, t)
                    os.write(fd, b"xs")                      # FFT packets off, then the status
                    sp = Splitter()
                except OSError:
                    fd = None
                    if select.select([sys.stdin], [], [], 1)[0] and os.read(sys.stdin.fileno(), 1) in (b"q", b"\x03"):
                        break
                    continue
            try:
                r = select.select([sys.stdin, fd], [], [])[0]
                if sys.stdin in r:
                    c = os.read(sys.stdin.fileno(), 1)
                    if c in (b"q", b"\x03"):
                        break
                    k = c.decode(errors="replace")
                    if k.isdigit() or (number and k in ("\n", "\r", "\x7f", "\x08", "\x1b")):
                        if k.isdigit():
                            number += k
                        elif k in ("\x7f", "\x08"):
                            number = number[:-1]
                        elif k == "\x1b":
                            number = ""
                        if k in ("\n", "\r"):
                            print(f"\r> play song {number}      ", flush=True)
                            os.write(fd, f"#{number}\n".encode()); number = ""
                        else:
                            sys.stdout.write(f"\r> song number: {number}  (Enter plays it, Esc cancels)   "); sys.stdout.flush()
                        continue
                    if number:                                   # another key: drop the unfinished number
                        print(f"\r> (song number {number} cancelled)                         ", flush=True); number = ""
                    if k in KEYS:
                        print(f"> {k}  {KEYS[k]}", flush=True)
                        os.write(fd, c)
                    elif k.strip():
                        print(f"> {k!r} is not a command. Keys: " + "  ".join(f"{x} {d}" for x, d in KEYS.items()) + "  q quit",
                              flush=True)
                if fd in r:
                    data = os.read(fd, 65536)
                    if not data:
                        raise OSError("port closed")
                    for s in sp.feed(data):
                        if s.strip() and s.isprintable():
                            print("  " + s, flush=True)
            except OSError:
                print("(board disconnected; waiting for it to come back, q quits)", flush=True)
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = None
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        if fd is not None:
            os.close(fd)

if __name__ == "__main__":
    main()
