"""Read single members out of a huge remote .zip via HTTP range requests (only the bytes needed)."""
import bz2
import io
import struct
import time
import urllib.request
import zipfile
import zlib


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP. Counts downloaded bytes in .downloaded."""

    def __init__(self, url, block=1 << 16):
        self.url, self.block, self.pos, self.downloaded = url, block, 0, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "aieq"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self._buf_start, self._buf = 0, b""

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _get(self, start, end):  # inclusive range
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"User-Agent": "aieq", "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                self.downloaded += len(data)
                return data
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        bs, be = self._buf_start, self._buf_start + len(self._buf)
        if not (bs <= self.pos and self.pos + n <= be):
            want = max(n, self.block)
            self._buf_start, self._buf = self.pos, self._get(self.pos, min(self.size, self.pos + want) - 1)
            bs = self._buf_start
        out = self._buf[self.pos - bs:self.pos - bs + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d
        return len(d)


def open_remote_zip(url, block=1 << 16):
    f = HTTPRangeFile(url, block)
    return zipfile.ZipFile(io.BufferedReader(f, buffer_size=block)), f


def fetch_range(url, start, end, tries=6):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "aieq", "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def fetch_member(url, info):
    """Bytes of one zip member (a ZipInfo from the remote central directory) with a single range request.
    Returns (data, bytes downloaded). Checks the CRC."""
    # local header: 30 bytes + name + extra; its extra length can differ from the central directory's
    raw = fetch_range(url, info.header_offset, info.header_offset + 30 + len(info.filename) + 1024 + info.compress_size)
    assert raw[:4] == b"PK\x03\x04", "bad local header"
    n, e = struct.unpack("<HH", raw[26:30])
    data = raw[30 + n + e:30 + n + e + info.compress_size]
    if info.compress_type == 12:
        out = bz2.decompress(data)
    elif info.compress_type == 8:
        out = zlib.decompress(data, -15)
    elif info.compress_type == 0:
        out = data
    else:
        raise ValueError(f"compression {info.compress_type}")
    if zlib.crc32(out) != info.CRC:
        raise ValueError("crc mismatch")
    return out, len(raw)
