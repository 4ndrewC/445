#!/usr/bin/env python3
"""Check the board's Q15 FFT and signal generator against numpy.

Compiles fft.c / siggen.c / tables.c for the host (the exact code that runs on
the STM32), calls it through ctypes and compares with a float64 reference.
Run from the project folder: python3 tools/host_test.py   (or: make host-test)
"""
import ctypes as C
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.path.join(ROOT, "build-host")
LIB = os.path.join(BUILD, "libdsp.so")

os.makedirs(BUILD, exist_ok=True)
subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-shared", "-fPIC", "-o", LIB,
                *(os.path.join(ROOT, f) for f in ("fft.c", "siggen.c", "tables.c"))],
               check=True)
lib = C.CDLL(LIB)

FS = 1024                                   # siggen sample rate
Q = 32768.0
SIZES = (256, 1024, 2048)
i16p = np.ctypeslib.ndpointer(np.int16, flags="C_CONTIGUOUS")
u16p = np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS")


class Tone(C.Structure):
    _fields_ = [("phase", C.c_uint32), ("step", C.c_uint32), ("amp", C.c_int16)]


class Siggen(C.Structure):
    _fields_ = [("tones", C.POINTER(Tone)), ("ntones", C.c_int),
                ("noise_amp", C.c_int16), ("rng", C.c_uint32)]


lib.fft_q15.argtypes = [i16p, i16p, C.c_uint32]
lib.fft_hann_q15.argtypes = [i16p, C.c_uint32]
lib.fft_mag_q15.argtypes = [i16p, i16p, u16p, C.c_uint32]
lib.sig_generate.argtypes = [C.POINTER(Siggen), i16p, C.c_int]
lib.sig_tone_set_freq.argtypes = [C.POINTER(Tone), C.c_uint32]

failures = 0


def check(name, ok, detail):
    global failures
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def board_fft(x):
    re = np.ascontiguousarray(x, dtype=np.int16).copy()
    im = np.zeros(len(re), dtype=np.int16)
    lib.fft_q15(re, im, len(re))
    return re, im


def board_mag(re, im):
    mag = np.zeros(len(re) // 2, dtype=np.uint16)
    lib.fft_mag_q15(re, im, mag, len(mag))
    return mag


def hann(n):
    """The board's Hann window (Q15 values) as a float array."""
    x = np.full(n, 32767, dtype=np.int16)
    lib.fft_hann_q15(x, n)
    return x / 32767


def snr_db(ref, err):
    return 10 * np.log10(np.sum(np.abs(ref) ** 2) / max(np.sum(np.abs(err) ** 2), 1e-30))


def make_tones(spec):
    tones = (Tone * len(spec))()
    for t, (f, a) in zip(tones, spec):
        lib.sig_tone_set_freq(C.byref(t), int(round(f * 16)))
        t.amp = int(round(a * Q))
    return tones


rng = np.random.default_rng(1)
for N in SIZES:
    print(f"--- N = {N}")
    # 1. FFT against numpy on random real input (worst case: broadband)
    worst_err, snrs = 0.0, []
    for _ in range(100):
        x = np.round(rng.uniform(-0.75, 0.75, N) * Q).astype(np.int16)
        re, im = board_fft(x)
        ref = np.fft.fft(x.astype(np.float64)) / N          # board output is X/N
        err = (re + 1j * im) - ref
        worst_err = max(worst_err, np.max(np.abs(err)))
        snrs.append(snr_db(ref, err))
    check("FFT vs numpy, random input", worst_err < 8,
          f"max error {worst_err:.2f} LSB, SNR min {min(snrs):.1f} dB / mean {np.mean(snrs):.1f} dB")

    # 2. Pure on-bin tone: amplitude and bin location
    k0, amp = N // 10, 0.4
    x = np.round(amp * np.sin(2 * np.pi * k0 * np.arange(N) / N) * Q).astype(np.int16)
    mag = board_mag(*board_fft(x))
    peak = int(np.argmax(mag))
    est = 2 * mag[peak] / Q
    check("pure tone, rectangular window", peak == k0 and abs(est - amp) < 0.003,
          f"peak bin {peak} (want {k0}), amplitude {est:.4f} (want {amp})")

    # 3. Hann window matches the formula
    w = hann(N)
    werr = np.max(np.abs(w - 0.5 * (1 - np.cos(2 * np.pi * np.arange(N) / N))))
    check("Hann window", werr < 1e-4, f"max error {werr:.1e}")

    # 4. Full pipeline as on the board: noisy signal -> Hann -> FFT -> magnitude
    spec = [(100.0, 0.40), (260.0, 0.20), (123.4375, 0.10)]
    tones = make_tones(spec)
    sg = Siggen(tones, len(spec), int(0.05 * Q), 0x12345678)
    x = np.zeros(N, dtype=np.int16)
    lib.sig_generate(C.byref(sg), x, N)
    xw = x.copy()
    lib.fft_hann_q15(xw, N)
    mag = board_mag(*board_fft(xw))
    amp_board = 4 * mag / Q                                   # Hann coherent gain 0.5
    amp_ref = 4 * np.abs(np.fft.fft(x * w))[: N // 2] / N / Q
    local_max = [k for k in range(1, N // 2 - 1)
                 if amp_board[k] > amp_board[k - 1] and amp_board[k] >= amp_board[k + 1]]
    peaks = sorted(sorted(local_max, key=lambda k: amp_board[k])[-3:])
    want = sorted(int(round(f / (FS / N))) for f, _ in spec)
    check("pipeline peaks (Hann)", peaks == want, f"bins {peaks} (want {want})")
    perr = np.max(np.abs(amp_board - amp_ref))
    check("pipeline spectrum vs numpy", perr < 0.002, f"max amplitude error {perr:.5f}")

# 5. Signal generator against a float model
print("--- signal generator")
spec = [(100.0, 0.40), (260.0, 0.20), (123.4375, 0.10)]
sg = Siggen(make_tones(spec), 3, 0, 1)
out = np.zeros(4096, dtype=np.int16)
lib.sig_generate(C.byref(sg), out, len(out))
n = np.arange(len(out))
model = sum(round(a * Q) * np.sin(2 * np.pi * f * n / FS) for f, a in spec)
gerr = np.max(np.abs(out - model))
check("signal generator vs float model", gerr < 8, f"max error {gerr:.1f} LSB ({gerr / Q:.1e})")

print("\nALL PASS" if not failures else f"\n{failures} FAILED")
sys.exit(1 if failures else 0)
