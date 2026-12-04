"""All training songs as uint8 mel codes in (GPU) memory, with vectorized random-window batches and augmentation.
Code u = u * 0.5 dB below the song's loudest bin (aieq/fullsong.py); windows are peak-normalized per window as on the device."""
import json

import numpy as np
import torch

WIN = 130


class Songs:
    """X: (total_frames, 128) uint8; per song offset, length, label, source id and (optional) teacher logits."""

    def __init__(self, X, off, length, label, source, ids, device):
        t = lambda v, d: torch.as_tensor(np.asarray(v), dtype=d, device=device)
        self.X, self.device = X, device
        self.off, self.len = t(off, torch.int64), t(length, torch.int64)
        self.label, self.source, self.ids = t(label, torch.int64), t(source, torch.int64), list(ids)
        self.teacher = None

    def attach_teacher(self, ids, logits):
        pos = {str(k): i for i, k in enumerate(ids)}
        L = torch.zeros(len(self.ids), 10, device=self.device)
        has = torch.zeros(len(self.ids), dtype=torch.bool, device=self.device)
        for j, k in enumerate(self.ids):
            if k in pos:
                L[j] = torch.as_tensor(logits[pos[k]], device=self.device); has[j] = True
        self.teacher, self.has_teacher = L, has

    def song_weights(self, mix, balance):
        """Sampling probability of each song: source share x (1 / songs of its class in that source)^balance."""
        w = torch.zeros(len(self.ids), dtype=torch.float64, device=self.device)
        for s, share in enumerate(mix):
            m = self.source == s
            if share <= 0 or not m.any():
                continue
            cnt = torch.bincount(self.label[m], minlength=10).double().clamp(min=1)
            q = cnt[self.label[m]] ** (-balance)
            w[m] = share * q / q.sum()
        return w / w.sum()

    def windows(self, song, start):
        """(B,) song indices and starts -> (B, 128, WIN) float dB (relative to the song peak)."""
        idx = (self.off[song] + start)[:, None] + torch.arange(WIN, device=self.device)
        return self.X[idx].transpose(1, 2).float() * -0.5


SOURCES = ("gtzan", "fma30", "full")


def load_train(device, use_full=True):
    """GTZAN train + FMA 30 s (train artists) + FMA full (train artists)."""
    import study
    from aieq import fullclip, fullsong
    from aieq.batches import gtzan_train_clips
    from aieq.fma import FMA_DIR
    parts, off, length, label, source, ids, n = [], [], [], [], [], [], 0

    def add(codes, lab, src, sid):
        nonlocal n
        parts.append(codes); off.append(n); length.append(codes.shape[0]); label.append(int(lab)); source.append(src); ids.append(sid)
        n += codes.shape[0]
    src = study.train_sources("base")
    gk = json.loads((fullclip.CACHE_DIR / "full_gtzan_128.json").read_text())["keys"]
    fk = json.loads((fullclip.CACHE_DIR / "full_fma_128.json").read_text())["keys"]
    for s, (name, keys, pre) in enumerate((("gtzan", gk, "gtzan:"), ("fma30", fk, "fma30:"))):
        c = src[name]
        for r, L, y in zip(c.rows, c.lengths, c.labels):
            x = np.asarray(c.X[r, :, :L], np.float32)
            add(np.clip(np.round((x.max() - x) * 2), 0, 255).astype(np.uint8).T, y, s, pre + keys[r])
    if use_full:
        fs = fullsong.FullSongs("train")
        for i, s in enumerate(fs.songs):
            add(np.ascontiguousarray(fs.shard(s["shard"])[:, s["offset"]:s["offset"] + s["length"]].T), s["label"], 2, f"full:{s['track_id']:06d}")
    X = torch.empty((n, 128), dtype=torch.uint8, device=device)
    for p, o in zip(parts, off):
        X[o:o + len(p)] = torch.from_numpy(p).to(device)
    return Songs(X, off, length, label, source, ids, device)


def filter_augment(x, db):
    """Random smooth per-mel gain curve (up to +-db dB, 5 knots): a random EQ / recording chain per window."""
    B = x.shape[0]
    k = (torch.rand(B, 1, 5, device=x.device) * 2 - 1) * db
    return x + torch.nn.functional.interpolate(k, size=128, mode="linear", align_corners=True).transpose(1, 2)


def freq_mixstyle(x, p, alpha=0.4):
    """Freq-MixStyle: with probability p per batch, mix each example's per-frequency mean/std with another's."""
    if p <= 0 or torch.rand(()) > p:
        return x
    mu, sd = x.mean(3, keepdim=True), x.std(3, keepdim=True) + 1e-5
    lam = torch.distributions.Beta(alpha, alpha).sample((x.shape[0], 1, 1, 1)).to(x.device)
    perm = torch.randperm(x.shape[0], device=x.device)
    return (x - mu) / sd * (lam * sd + (1 - lam) * sd[perm]) + lam * mu + (1 - lam) * mu[perm]


def spec_augment(x, max_f, max_t):
    B, _, Fq, T = x.shape
    d = x.device
    def mask(n, mx):
        w = torch.randint(0, mx + 1, (B, 1), device=d); s = (torch.rand(B, 1, device=d) * (n - w)).long()
        r = torch.arange(n, device=d)[None]
        return (r >= s) & (r < s + w)
    m = torch.zeros(B, 1, Fq, T, dtype=torch.bool, device=d)
    if max_f: m |= mask(Fq, max_f)[:, None, :, None]
    if max_t: m |= mask(T, max_t)[:, None, None, :]
    return x.masked_fill(m, 0.0)


class Batcher:
    def __init__(self, songs, cfg, mean, std):
        self.s, self.c, self.mean, self.std = songs, cfg, mean, std
        self.p = songs.song_weights(cfg["mix"], cfg["balance"])

    def __call__(self, n, k):
        """n songs x k windows (k > 1: one random window per k-th of the song, in time order) -> x (n*k,1,128,130),
        hard targets (n,10) and teacher probabilities at temperature T (n,10), both mixed up alike."""
        s, c = self.s, self.c
        song = torch.multinomial(self.p, n, replacement=True)
        span = (s.len[song] - WIN).float()[:, None]
        u = (torch.arange(k, device=s.device) + torch.rand(n, k, device=s.device)) / k
        start = (u * span).long().reshape(-1)
        x = s.windows(song.repeat_interleave(k), start)
        if c["filter_db"] > 0:
            x = filter_augment(x, c["filter_db"])
        x = x - x.amax((1, 2), keepdim=True)
        x = x.clamp(min=-80.0)
        x = ((x - self.mean) / self.std).unsqueeze(1)
        x = freq_mixstyle(x, c["mixstyle"])
        x = spec_augment(x, c["max_f"], c["max_t"])
        hard = torch.nn.functional.one_hot(s.label[song], 10).float()
        soft = hard
        if s.teacher is not None and c["kd"] > 0:
            q = torch.softmax(s.teacher[song] / c["kd_t"], 1)
            soft = torch.where(s.has_teacher[song][:, None], q, hard)
        if c["mixup"] > 0:
            lam = float(np.random.beta(c["mixup"], c["mixup"]))
            perm = torch.randperm(n, device=s.device)
            xs = x.view(n, k, *x.shape[1:])
            x = (lam * xs + (1 - lam) * xs[perm]).reshape(x.shape)
            hard, soft = lam * hard + (1 - lam) * hard[perm], lam * soft + (1 - lam) * soft[perm]
        return x, hard, soft
