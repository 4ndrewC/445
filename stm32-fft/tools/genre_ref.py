"""Reference (Python) side of the on-board genre classifier: the trained quantized model, run through the
training code in ../ml, plus helpers shared by the host test and the clip tool."""
import ctypes as C
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AIEQ = ROOT.parent / "ml"
sys.path.insert(0, str(AIEQ))
WIN = 66150  # 3 s at 22050 Hz
# The deployed model: gen_genre.py generates the C tables from it, the host test / demo / clip tool compare against it.
MODEL_DIR = AIEQ / "results" / "deploy" / "ae40c69fb1"

GENRE_SRCS = ["melspec.c", "lac.c", "cnn.c", "genre.c", "genre_model.c", "genre_tables.c"]


# ---------------------------------------------------------------- mu-law (G.711), same table as the C code
def _ulaw_decode(u):
    u = ~u & 0xFF
    x = ((((u & 0x0F) << 3) + 0x84) << ((u >> 4) & 7)) - 0x84
    return -x if u & 0x80 else x


ULAW_DEC = np.array([_ulaw_decode(u) for u in range(256)], dtype=np.int16)
_order = np.argsort(ULAW_DEC)
_sorted = ULAW_DEC[_order].astype(np.int32)


def ulaw_encode(pcm):
    """int16 -> uint8 code whose decoded value is nearest."""
    x = pcm.astype(np.int32)
    i = np.clip(np.searchsorted(_sorted, x), 1, 255)
    left, right = _sorted[i - 1], _sorted[i]
    i = np.where(np.abs(x - left) <= np.abs(right - x), i - 1, i)
    return _order[i].astype(np.uint8)


def to_pcm16(y):
    return np.clip(np.round(y * 32768), -32768, 32767).astype(np.int16)


# ---------------------------------------------------------------- C library on the host
class AudioSrc(C.Structure):
    _fields_ = [("pcm", C.c_void_p), ("ulaw", C.c_void_p), ("len", C.c_uint32), ("lac", C.c_void_p)]


class Lac(C.Structure):
    _fields_ = [("bits", C.c_void_p), ("block_pos", C.c_void_p), ("nblocks", C.c_uint32), ("len", C.c_uint32),
                ("shift", C.c_uint8)]


# ---------------------------------------------------------------- lossless codec (matches lac.c)
LAC_BLOCK = 512


def _zigzag(r):
    return np.where(r >= 0, 2 * r, -2 * r - 1).astype(np.int64)


def _residuals(x, order):
    r = x.astype(np.int64)
    for _ in range(order):
        r = np.diff(r)
    return r  # residual of sample i (i >= order) is r[i - order]


def lac_size(pcm, shift=0):
    """Bytes lac_encode would produce (stream + 4-byte block offsets), computed without packing bits."""
    x_all = pcm.astype(np.int64) >> shift
    total = 0
    for start in range(0, len(x_all), LAC_BLOCK):
        x = x_all[start:start + LAC_BLOCK]
        n, best = len(x), None
        for order in range(min(4, n)):
            u = _zigzag(_residuals(x, order))
            cost = 2 + 16 * order
            for part in range(4):
                lo, hi = max(part * 128, order), min((part + 1) * 128, n)
                if lo < hi:
                    uu = u[lo - order:hi - order]
                    cost += 5 + min(int(((uu >> k) + 1 + k).sum()) for k in range(21))
            best = cost if best is None else min(best, cost)
        total += best
    return (total + 7) // 8 + 4 + 4 * ((len(x_all) + LAC_BLOCK - 1) // LAC_BLOCK)


def pick_shift(pcm, max_bytes):
    """Fewest dropped low bits that fit the flash budget (what tools/clip_genre.py stores)."""
    for shift in range(0, 6):
        if lac_size(pcm, shift) <= max_bytes:
            return shift
    return 5


def lac_encode(pcm, shift=0):
    """int16 samples -> (stream bytes padded with 4 zeros, block bit offsets). Lossless for pcm >> shift."""
    x_all = pcm.astype(np.int64) >> shift
    bits, pos = [], []
    nbits = 0

    def put(v, n):
        nonlocal nbits
        bits.append((int(v) & ((1 << n) - 1), n)); nbits += n

    for start in range(0, len(x_all), LAC_BLOCK):
        x = x_all[start:start + LAC_BLOCK]
        n = len(x)
        best = None
        for order in range(min(4, n)):
            r = _residuals(x, order)
            u = _zigzag(r)
            cost, ks = 2 + 16 * order, []
            for part in range(4):
                lo, hi = max(part * 128, order), min((part + 1) * 128, n)
                if lo >= hi:
                    ks.append(None); continue
                uu = u[lo - order:hi - order]
                c = [int(((uu >> k) + 1 + k).sum()) for k in range(21)]
                k = int(np.argmin(c)); ks.append(k); cost += 5 + c[k]
            if best is None or cost < best[0]:
                best = (cost, order, u, ks)
        _, order, u, ks = best
        pos.append(nbits)
        put(order, 2)
        for i in range(order):
            put(x[i], 16)
        for part in range(4):
            if ks[part] is None:
                continue
            k = ks[part]
            put(k, 5)
            lo, hi = max(part * 128, order), min((part + 1) * 128, n)
            for v in u[lo - order:hi - order]:
                q = int(v) >> k
                while q >= 24:           # long unary runs: 24 zeros at a time
                    put(0, 24); q -= 24
                put(1, q + 1)            # q zeros then a 1
                if k:
                    put(int(v) & ((1 << k) - 1), k)
    # pack MSB-first
    out = bytearray((nbits + 7) // 8 + 4)
    bp = 0
    for v, n in bits:
        for i in range(n - 1, -1, -1):
            if (v >> i) & 1:
                out[bp >> 3] |= 0x80 >> (bp & 7)
            bp += 1
    return bytes(out), np.array(pos, np.uint32)


def lac_src(stream, block_pos, n, shift):
    """Keep the ctypes objects alive together: returns (AudioSrc, keepalive)."""
    sb = np.frombuffer(stream, np.uint8).copy()
    bp = np.ascontiguousarray(block_pos, np.uint32)
    lac = Lac(sb.ctypes.data, bp.ctypes.data, len(bp), n, shift)
    return AudioSrc(None, None, 0, C.addressof(lac)), (sb, bp, lac)


class Result(C.Structure):
    _fields_ = [("logits_q16", C.c_int32 * 10), ("prob_q15", C.c_uint16 * 10), ("top", C.c_int),
                ("eq_db_q8", C.c_int16 * 10), ("input_sum", C.c_int32),
                ("cyc_pass1", C.c_uint32), ("cyc_pass2_front", C.c_uint32), ("cyc_cnn", C.c_uint32)]


def build_lib():
    out = ROOT / "build-host" / "libgenre.so"
    out.parent.mkdir(exist_ok=True)
    subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-shared", "-fPIC", "-o", str(out),
                    *(str(ROOT / f) for f in GENRE_SRCS)], check=True)
    lib = C.CDLL(str(out))
    lib.genre_run.argtypes = [C.POINTER(AudioSrc), C.c_void_p, C.POINTER(Result), C.c_void_p]
    lib.lac_decode_block.argtypes = [C.c_void_p, C.c_uint32, C.c_void_p]
    return lib


def c_run_src(lib, src):
    res, dump = Result(), np.zeros(65 * 64, np.int8)
    lib.genre_run(C.byref(src), None, C.byref(res), dump.ctypes.data)
    return res, dump.reshape(65, 64)


def c_run(lib, samples, ulaw=False):
    """Run the C pipeline on one 3 s window. Returns (Result, int8 input [65, 64] as [t][f])."""
    buf = np.ascontiguousarray(samples)
    src = AudioSrc(None, buf.ctypes.data, len(buf), None) if ulaw else AudioSrc(buf.ctypes.data, None, len(buf), None)
    res, dump = Result(), np.zeros(65 * 64, np.int8)
    lib.genre_run(C.byref(src), None, C.byref(res), dump.ctypes.data)
    return res, dump.reshape(65, 64)


# ---------------------------------------------------------------- Python reference model
def load_reference(model_dir=MODEL_DIR):
    """The quantized model in model_dir: a deploy folder from ml/quant_search.py (metrics.json has "chosen"; its float
    checkpoint is float.pt in the same folder, or in ml/work/runs/search/) or the older ml/work/runs/final layout (summary.json)."""
    import torch
    from aieq.quant import QuantGenreCNN, load_blob_into
    metrics = json.loads((model_dir / "metrics.json").read_text())
    if "chosen" in metrics:
        import quant_search
        ckpt = model_dir / "float.pt"                     # copy of the float checkpoint kept with the model
        if not ckpt.exists():
            ckpt = AIEQ / "work" / "runs" / "search" / Path(metrics["chosen"]["ckpt"]).name
        if not ckpt.exists():
            sys.exit(f"missing {model_dir / 'float.pt'}: copy the float checkpoint ({ckpt.name}) there")
        model, _cfg, ck = quant_search.float_model(ckpt)
        bits = metrics["chosen"]["bits"]
    else:
        from aieq.model import load_checkpoint
        summary = json.loads((model_dir / "summary.json").read_text())
        model, ck = load_checkpoint(AIEQ / "work" / "runs" / summary["picked"] / "best.pt")
        bits = metrics["bits"]
    qm = QuantGenreCNN(model, **bits)
    load_blob_into(qm, (model_dir / "model.bin").read_bytes(), json.loads((model_dir / "manifest.json").read_text()))
    qm.eval()
    return qm, ck["mean"], ck["std"]


def ref_features(y):
    """librosa log-mel exactly as in training: (128, 130) float32."""
    from aieq.features import logmel
    return logmel(y.astype(np.float32))


def ref_run(qm, mean, std, feats):
    """feats: (N, 128, 130). Returns (logits (N, 10), int8 model input (N, 65, 64) as [t][f])."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        x = ((torch.from_numpy(np.asarray(feats, np.float32)) - mean) / std).unsqueeze(1)
        logits = qm(x).numpy()
        p = F.avg_pool2d(x, 2)
        s = qm.in_q.scale.item()
        q = torch.clamp(torch.round(p / s), -127, 127)[:, 0].numpy().astype(np.int8)
    return logits, q.transpose(0, 2, 1)
