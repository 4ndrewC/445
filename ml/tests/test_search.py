"""Search code, no fitting."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML))
import search  # noqa: E402
from aieq import archs, fullsong, gpudata, songnets  # noqa: E402


@pytest.fixture
def songs():
    rng = np.random.default_rng(0)
    L = [400, 300, 500, 200, 131, 130]
    X = torch.as_tensor(rng.integers(0, 200, size=(sum(L), 128), dtype=np.uint8))
    return gpudata.Songs(X, np.r_[0, np.cumsum(L)[:-1]], L, [0, 0, 0, 1, 1, 2], [0, 0, 1, 1, 2, 2], list("abcdef"), "cpu")


def cfg(**kw):
    return {**search.BASE, **kw}


def test_balanced_sampling(songs):
    p = songs.song_weights((0.5, 0.0, 0.5), 1.0)
    assert abs(p.sum() - 1) < 1e-9 and p[2] == 0 and p[3] == 0
    assert torch.allclose(p[4:], torch.tensor([0.25, 0.25]).double())          # one song per class in source 2
    s = songs; s.source[:] = 0
    p = s.song_weights((1.0, 0, 0), 1.0)
    per_class = torch.zeros(3).double().index_add_(0, s.label, p)
    assert torch.allclose(per_class, torch.full((3,), 1 / 3).double())


def test_window_values_and_batches(songs):
    w = songs.windows(torch.tensor([2]), torch.tensor([7]))[0]
    assert torch.equal(w, songs.X[707:837].T.float() * -0.5)                   # song c starts at 700
    b = gpudata.Batcher(songs, cfg(mix=(0.4, 0.3, 0.3), mixup=0.0, max_f=0, max_t=0), -40.0, 15.0)
    x, hard, soft = b(5, 4)
    assert x.shape == (20, 1, 128, 130) and torch.equal(hard, soft) and torch.allclose(hard.sum(1), torch.ones(5))
    ref = fullsong.normalize_windows((x[:, 0] * 15.0 - 40.0).numpy().copy())
    assert np.allclose(ref, (x[:, 0] * 15.0 - 40.0).numpy(), atol=1e-4)         # already peak-normalized like the device
    b = gpudata.Batcher(songs, cfg(mix=(0.4, 0.3, 0.3), kd=0.8, filter_db=4.0, mixstyle=1.0), -40.0, 15.0)
    songs.attach_teacher(["a", "b"], np.eye(10)[:2] * 5)
    x, hard, soft = b(8, 1)
    assert torch.isfinite(x).all() and torch.allclose(soft.sum(1), torch.ones(8), atol=1e-5)


@pytest.mark.parametrize("name", list(archs.CANDIDATES))
@pytest.mark.parametrize("agg", ["win", "pool", "attn"])
def test_candidates_fit_and_stream(name, agg):
    a = archs.CANDIDATES[name]
    assert archs.fits(a)
    m = songnets.SongNet(archs.build_window(a), agg=agg).eval()
    assert archs.n_params(m) <= archs.PARAM_BUDGET
    h = m.embed(torch.randn(5, 1, 128, 130)).detach()
    assert torch.allclose(m.song_logits(h[None])[0], m.stream_song_logits(h), atol=1e-4)


def test_bc_is_causal_in_time():
    net = archs.build_window({"kind": "bc"}).eval()
    x = torch.randn(1, 1, 128, 130); y = x.clone(); y[..., 100:] += 1.0
    f = lambda z: net.dw(net.blocks(net.stem(net.pool(z))))
    assert torch.allclose(f(x)[..., :50], f(y)[..., :50], atol=1e-5)


def test_configs_unique_valid_and_val_only():
    C = search.configs()
    assert len({search.key(c) for c in C}) == len(C) and C[0] == search.REFERENCE
    assert all(abs(sum(c["mix"]) - 1) < 1e-9 for c in C)
