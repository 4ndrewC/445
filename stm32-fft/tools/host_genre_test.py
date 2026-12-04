#!/usr/bin/env python3
"""Check the board's genre pipeline (fixed-point front end + integer CNN, the exact C code) against the
trained model run in Python (librosa features + the quantized PyTorch model).

  ../ml/.venv/bin/python tools/host_genre_test.py [--songs N]

1. Model input: the C int8 input vs Python's, on a few GTZAN windows.
2. Whole GTZAN test split (290 songs x 10 windows, artist-disjoint from training): C on 16-bit PCM,
   C on the board's clip format (lossless codec at the bit depth that fits --max-kb, see clip_genre.py; the
   C decoder itself is checked bit-exact by clip_genre.py), C on 8-bit mu-law for comparison, and Python. Song accuracy = argmax of mean window probabilities.
"""
import argparse
import time

import numpy as np

from genre_ref import WIN, build_lib, c_run, load_reference, pick_shift, ref_features, ref_run, to_pcm16, ulaw_encode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", type=int, default=0, help="limit test songs (0 = all 290)")
    ap.add_argument("--max-kb", type=float, default=90.0, help="flash budget used to pick the clip bit depth")
    a = ap.parse_args()
    import librosa
    from aieq.data import make_splits

    lib = build_lib()
    qm, mean, std = load_reference()
    items = make_splits("filtered")["test"]
    if a.songs:
        items = items[:: max(1, len(items) // a.songs)][: a.songs]

    stats = {"in_equal": [], "in_maxdiff": [], "logit_err": []}
    song = {"py": [], "c_pcm": [], "c_board": [], "c_ulaw": []}
    agree = {"c_pcm": [], "c_board": [], "c_ulaw": []}
    bits = []
    labels, t_c, n_win = [], 0.0, 0
    t0 = time.time()
    for si, (path, label) in enumerate(items):
        try:
            y, _ = librosa.load(path, sr=22050, mono=True)
        except Exception:
            continue  # jazz.00054 is corrupt
        wins = [y[i * WIN:(i + 1) * WIN] for i in range(len(y) // WIN)]
        feats = np.stack([ref_features(w) for w in wins])
        py_logits, py_in = ref_run(qm, mean, std, feats)
        probs = {"py": [], "c_pcm": [], "c_board": [], "c_ulaw": []}
        for wi, w in enumerate(wins):
            pcm = to_pcm16(w)
            tc = time.time()
            r_pcm, in_pcm = c_run(lib, pcm)
            r_ul, _ = c_run(lib, ulaw_encode(pcm), ulaw=True)
            sh = pick_shift(pcm, a.max_kb * 1024)
            bits.append(16 - sh)
            r_bd, _ = c_run(lib, ((pcm.astype(np.int32) >> sh) << sh).astype(np.int16))
            t_c += time.time() - tc
            n_win += 1
            d = np.abs(in_pcm.astype(int) - py_in[wi].astype(int))
            stats["in_equal"].append(float((d == 0).mean()))
            stats["in_maxdiff"].append(int(d.max()))
            lc = np.array(r_pcm.logits_q16) / 65536
            stats["logit_err"].append(float(np.abs(lc - py_logits[wi]).max()))
            for k, r in (("c_pcm", r_pcm), ("c_board", r_bd), ("c_ulaw", r_ul)):
                l = np.array(r.logits_q16) / 65536
                probs[k].append(np.exp(l - l.max()) / np.exp(l - l.max()).sum())
                agree[k].append(int(np.argmax(l) == np.argmax(py_logits[wi])))
            pl = py_logits[wi]
            probs["py"].append(np.exp(pl - pl.max()) / np.exp(pl - pl.max()).sum())
        for k in song:
            song[k].append(int(np.argmax(np.mean(probs[k], 0)) == label))
        labels.append(label)
        if (si + 1) % 50 == 0:
            print(f"  {si + 1}/{len(items)} songs ({time.time() - t0:.0f}s)", flush=True)

    m = lambda v: float(np.mean(v))
    print(f"\n{len(labels)} songs, {n_win} windows. C pipeline on the PC: {1000 * t_c / (2 * n_win):.1f} ms per window")
    print(f"model input (int8, 65x64): identical {100 * m(stats['in_equal']):.2f} % of values, "
          f"max |diff| {max(stats['in_maxdiff'])} (mean per-window max {m(stats['in_maxdiff']):.2f})")
    print(f"logits C (16-bit PCM) vs Python: mean max |diff| {m(stats['logit_err']):.3f}")
    print(f"board clip format: {np.bincount(bits, minlength=17)[10:].tolist()} windows stored at 10..16 bits")
    print(f"window top-1 agreement with Python: 16-bit PCM {100 * m(agree['c_pcm']):.1f} %, "
          f"board format {100 * m(agree['c_board']):.1f} %, mu-law {100 * m(agree['c_ulaw']):.1f} %")
    print("song accuracy (test split):")
    for k, name in (("py", "Python (librosa + PyTorch quantized model)"), ("c_pcm", "C, 16-bit PCM"),
                    ("c_board", "C, board clip format"), ("c_ulaw", "C, 8-bit mu-law")):
        print(f"  {name:44s} {m(song[k]):.3f}")


if __name__ == "__main__":
    main()
