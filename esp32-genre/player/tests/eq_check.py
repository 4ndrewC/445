#!/usr/bin/env python3
"""Compare the board's EQ (main/eq.h, built for the PC) with the project's reference (ml/aieq/eq.py) for every genre preset and
for a blend: response at the 10 band centres, including the pre-gain.   ../../ml/.venv/bin/python eq_check.py"""
import subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent.parent / "ml"))
from aieq.eq import BANDS_HZ, EQ_PRESETS_DB, eq_response_db  # noqa: E402

exe = Path("/tmp") / f"eq_test_{Path.home().name}"
subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", f"-I{HERE.parent / 'main'}", str(HERE / "eq_test.cpp"), "-o", str(exe)], check=True)
cases = dict(EQ_PRESETS_DB)
cases["blend disco .4 pop .3 rock .3"] = list(0.4 * np.array(EQ_PRESETS_DB["disco"]) + 0.3 * np.array(EQ_PRESETS_DB["pop"])
                                              + 0.3 * np.array(EQ_PRESETS_DB["rock"]))
worst = 0
for name, g in cases.items():
    r = subprocess.run([str(exe), *map(str, g)], capture_output=True, check=True)
    h = np.frombuffer(r.stdout, np.float32)
    H = np.fft.rfft(h)
    f = np.fft.rfftfreq(len(h), 1 / 44100)
    board = np.array([20 * np.log10(abs(np.interp(fc, f, np.abs(H)))) for fc in BANDS_HZ])
    freqs, ref = eq_response_db(g, 44100)
    ref_c = np.interp(BANDS_HZ, freqs, ref) - max(0.0, ref.max())             # eq.py applies the pre-gain to the audio
    d = np.abs(board - ref_c).max()
    worst = max(worst, d)
    print(f"{name:30s} board {np.round(board, 1)}  max diff vs eq.py {d:.3f} dB  ({r.stderr.decode().strip()})")
print(f"worst difference {worst:.3f} dB")
