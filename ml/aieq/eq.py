"""Genre probabilities -> 10-band EQ curve -> peaking biquads (from the notebook)."""
import numpy as np
from scipy import signal

from .config import GENRES

BANDS_HZ = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
BAND_Q = 1.41  # about one octave wide

EQ_PRESETS_DB = {
    #             31   62  125  250  500   1k   2k   4k   8k  16k
    "blues":     [2, 2, 1, 0, -1, 0, 1, 2, 1, 0],
    "classical": [0, 0, 0, 0, 0, 0, -1, -1, 0, 1],
    "country":   [1, 1, 0, -1, -1, 0, 1, 2, 2, 1],
    "disco":     [3, 3, 1, 0, -1, 0, 1, 2, 2, 2],
    "hiphop":    [5, 4, 2, 0, -1, -1, 1, 0, 1, 2],
    "jazz":      [2, 1, 1, 1, -1, -1, 0, 1, 2, 2],
    "metal":     [3, 2, 0, -2, -3, -1, 1, 3, 2, 1],
    "pop":       [1, 2, 1, 0, -1, 0, 2, 2, 1, 1],
    "reggae":    [3, 4, 2, 0, -1, -1, 0, 1, 0, 0],
    "rock":      [3, 2, 1, -1, -2, -1, 1, 2, 3, 2],
}
PRESET_TABLE = np.array([EQ_PRESETS_DB[g] for g in GENRES], dtype=np.float32)


def eq_from_probs(probs, strength=1.0, max_db=6.0):
    """Probability-weighted blend of the presets, scaled by `strength` (0..1)."""
    return np.clip(strength * (np.asarray(probs) @ PRESET_TABLE), -max_db, max_db)


def peaking_sos(f0, gain_db, q, sr):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * q)
    cos = np.cos(w0)
    b = np.array([1 + alpha * A, -2 * cos, 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * cos, 1 - alpha / A])
    return np.concatenate([b / a[0], a / a[0]])


def eq_sos(gains_db, sr):
    rows = [peaking_sos(f, g, BAND_Q, sr) for f, g in zip(BANDS_HZ, gains_db)
            if f < 0.45 * sr and abs(g) > 1e-3]
    return np.array(rows) if rows else np.zeros((0, 6))


def eq_response_db(gains_db, sr, n=4096):
    sos = eq_sos(gains_db, sr)
    freqs = np.geomspace(20, sr / 2 * 0.99, n)
    if len(sos) == 0:
        return freqs, np.zeros(n)
    _, h = signal.sosfreqz(sos, worN=freqs, fs=sr)
    return freqs, 20 * np.log10(np.abs(h) + 1e-12)


def apply_eq(audio, sr, gains_db):
    """audio: (samples,) or (channels, samples) float. Pre-gain avoids clipping."""
    sos = eq_sos(gains_db, sr)
    if len(sos) == 0:
        return audio.astype(np.float32)
    _, resp = eq_response_db(gains_db, sr)
    pre_gain = 10 ** (-max(0.0, resp.max()) / 20)
    return signal.sosfilt(sos, audio * pre_gain, axis=-1).astype(np.float32)
