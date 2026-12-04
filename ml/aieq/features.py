"""Audio -> log-mel spectrogram windows."""
import librosa
import numpy as np

from .config import FEATURES


def seg_len(cfg=FEATURES):
    return int(cfg["sample_rate"] * cfg["window_seconds"])


def logmel(segment, cfg=FEATURES):
    """One window of audio -> (n_mels, frames) log-mel, normalized to its own peak."""
    m = librosa.feature.melspectrogram(
        y=segment, sr=cfg["sample_rate"], n_fft=cfg["n_fft"], hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"], fmin=cfg["fmin"], fmax=cfg["fmax"])
    return librosa.power_to_db(m, ref=np.max, top_db=cfg["top_db"]).astype(np.float32)


def cut_segments(y, cfg=FEATURES):
    n_samp = seg_len(cfg)
    if len(y) < n_samp:
        y = np.pad(y, (0, n_samp - len(y)))
    n = len(y) // n_samp
    return [y[i * n_samp:(i + 1) * n_samp] for i in range(n)]


def load_audio(path, cfg=FEATURES):
    y, _ = librosa.load(path, sr=cfg["sample_rate"], mono=True)
    return y


def track_windows(path, cfg=FEATURES, n_windows=None):
    """All (or n_windows evenly spaced) log-mel windows of a file: (N, n_mels, frames)."""
    segs = cut_segments(load_audio(path, cfg), cfg)
    if n_windows:
        idx = np.unique(np.linspace(0, len(segs) - 1, num=min(n_windows, len(segs))).round().astype(int))
        segs = [segs[i] for i in idx]
    return np.stack([logmel(s, cfg) for s in segs])
