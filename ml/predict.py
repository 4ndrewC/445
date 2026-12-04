"""Predict a song's genre and its AI EQ curve with a trained checkpoint.

Example:
    python predict.py work/runs/<run>/best.pt song.mp3 [--strength 0.8] [--out song_eq.wav]
"""
import argparse

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from aieq.eq import BANDS_HZ, apply_eq, eq_from_probs
from aieq.features import track_windows
from aieq.model import load_checkpoint, pool_clip


@torch.no_grad()
def analyze_track(model, ckpt, path, n_windows=10):
    """Genre probabilities of a whole track from n_windows evenly spaced 3 s windows. Clip-trained 'feat' models
    pool the windows' features (as in training); others average the windows' probabilities."""
    X = torch.from_numpy(track_windows(path, ckpt["features"], n_windows))
    x = ((X - ckpt["mean"]) / ckpt["std"]).unsqueeze(1)
    h = model.embed(x)
    if ckpt["args"].get("clip_train", "none") == "feat":
        return F.softmax(model.head_logits(pool_clip(h, len(h))), dim=1)[0].numpy()
    return F.softmax(model.head_logits(h), dim=1).mean(0).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("audio")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--out", help="write the EQ'd audio here")
    args = p.parse_args()

    model, ckpt = load_checkpoint(args.checkpoint)
    probs = analyze_track(model, ckpt, args.audio)
    genres = ckpt["genres"]
    for i in np.argsort(probs)[::-1][:3]:
        print(f"{genres[i]:10s} {probs[i]:.0%}")
    gains = eq_from_probs(probs, args.strength)
    print("EQ gains (dB):", {f: round(float(g), 1) for f, g in zip(BANDS_HZ, gains)})
    if args.out:
        audio, sr = librosa.load(args.audio, sr=None, mono=False)
        out = apply_eq(audio, sr, gains)
        sf.write(args.out, out.T if out.ndim > 1 else out, sr)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
