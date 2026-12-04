"""Unit tests for the whole-song study. No fitting anywhere (run with NO_FIT=1 on the laptop and in dryrun.slurm).

    NO_FIT=1 python -m pytest -q ml/tests
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML))

from aieq import fullsong, guard, songnets  # noqa: E402
import study  # noqa: E402


def test_guard_refuses_outside_slurm(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("AIEQ_ALLOW_FIT", raising=False)
    monkeypatch.delenv("NO_FIT", raising=False)
    with pytest.raises(SystemExit):
        guard.require_fit()
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    assert guard.fit_allowed()
    monkeypatch.setenv("NO_FIT", "1")            # dry runs never fit, even inside a job
    with pytest.raises(SystemExit):
        guard.require_fit()


@pytest.mark.parametrize("agg", songnets.AGGS)
def test_models_budget_streaming_and_gradients(agg):
    torch.manual_seed(0)
    m = songnets.build(agg, study.MODEL_CFG)
    d = songnets.describe(m)
    assert d["params_total"] <= study.PARAM_BUDGET and d["params_song"] <= 3000
    m.eval()
    x = torch.randn(3 * 7, 1, 128, 130)
    hs = m.embed(x).detach().view(3, 7, -1)
    for i in range(3):   # device-style streaming == batched forward, for every song
        assert torch.allclose(m.song_logits(hs[i:i + 1])[0], m.stream_song_logits(hs[i]), atol=1e-4)
    m.train()
    song, win = m(x, 7)
    (song.sum() + win.sum()).backward()           # gradients reach the CNN through the song part (no step taken)
    assert m.cnn.features[1].weight.grad is not None


def test_attention_starts_as_mean():
    m = songnets.build("attn", study.MODEL_CFG).eval()
    h = torch.rand(1, 5, 128)
    assert torch.allclose(m.song_logits(h), m.cnn.head_logits(h.mean(1)), atol=1e-6)


def test_artist_split_is_deterministic_and_about_80_10_10():
    s = [fullsong.artist_split(a) for a in range(20000)]
    assert s == [fullsong.artist_split(a) for a in range(20000)]
    frac = {k: s.count(k) / len(s) for k in ("train", "val", "test")}
    assert abs(frac["train"] - 0.8) < 0.02 and abs(frac["val"] - 0.1) < 0.02 and abs(frac["test"] - 0.1) < 0.02


@pytest.fixture
def toy_shards(tmp_path, monkeypatch):
    """Two fake songs in one shard: song 0 = 1000 frames, song 1 = 300 frames."""
    monkeypatch.setattr(fullsong, "SHARD_DIR", tmp_path)
    rng = np.random.default_rng(0)
    X = rng.integers(0, 256, size=(128, 1300), dtype=np.uint8)
    np.save(tmp_path / "shard_000.npy", X)
    meta = [{"track_id": 1, "genre": "rock", "label": 9, "artist": "a", "split": "train", "offset": 0, "length": 1000},
            {"track_id": 2, "genre": "jazz", "label": 5, "artist": "b", "split": "train", "offset": 1000, "length": 300}]
    (tmp_path / "shard_000.json").write_text(json.dumps(meta))
    return X


def test_fullsongs_windows_and_eval_starts(toy_shards):
    fs = fullsong.FullSongs("train")
    assert len(fs.songs) == 2 and list(fs.labels) == [9, 5]
    w = fs.window(1, 100)
    assert np.array_equal(w, toy_shards[:, 1100:1230].astype(np.float32) * -0.5)
    assert list(fs.eval_starts(0)) == [0, 130, 260, 390, 520, 650, 780]          # non-overlapping, whole song
    assert len(fs.eval_starts(0, max_windows=3)) == 3 and fs.eval_starts(0, 3)[-1] == 1000 - 130
    n = fullsong.normalize_windows(np.stack([w]))
    assert n.max() == 0 and n.min() >= -80
    assert np.array_equal(study.to_codes(n) * -0.5, n)                           # uint8 eval codes are exact


def test_sampler_covers_song_in_time_order(toy_shards):
    fs = fullsong.FullSongs("train")
    smp = study.Sampler(fs, np.random.default_rng(0))
    starts = []
    orig = fs.window
    fs.window = lambda i, s: (starts.append((i, s)), orig(i, s))[1]
    x, y = smp.draw(2, 8)
    assert x.shape == (16, 128, 130) and x.max() == 0 and x.min() >= -80
    for j in range(2):
        song = [s for i, s in starts[8 * j:8 * j + 8]]
        L = int(fs.lengths[starts[8 * j][0]])
        assert song == sorted(song) and song[0] < L / 8 + 1 and song[-1] >= (L - 130) * 7 / 8 - 1 and song[-1] <= L - 130


def test_song_codes_on_a_tone(tmp_path):
    import soundfile as sf
    sr = 22050
    t = np.arange(4 * sr) / sr
    sf.write(tmp_path / "tone.wav", 0.5 * np.sin(2 * np.pi * 440 * t), sr)
    c = fullsong.song_codes(str(tmp_path / "tone.wav"))
    assert c.dtype == np.uint8 and c.shape[0] == 128 and c.min() == 0
    import librosa
    centers = librosa.mel_frequencies(128 + 2, fmin=20, fmax=11025)[1:-1]
    assert abs(int(np.argmin(c.mean(1))) - int(np.argmin(abs(centers - 440)))) <= 1   # loudest band = the 440 Hz band


def test_dry_run_exports_a_valid_run():
    study.dry_run(None)
