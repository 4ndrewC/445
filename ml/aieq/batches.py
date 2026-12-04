"""Training batches: random-crop windows from whole-clip log-mels (GTZAN + optional FMA), augmentation,
mixup and soft targets. Shared by train.py and quantize.py (QAT) so both see the same training data."""
import numpy as np
import torch
import torch.nn.functional as F

from .config import FEATURES, GENRES
from .data import make_splits
from . import fullclip

WIN = 130  # frames per 3 s window (matches features.logmel)


def gtzan_train_clips(split="filtered", seed=42):
    """Whole-clip cache rows for the GTZAN training split: (X memmap, rows, lengths, labels)."""
    from .config import GTZAN_DIR
    from .data import list_audio
    items = [(f"{g}/{p.name}", p) for g in GENRES for p in list_audio(GTZAN_DIR / g)]
    d = fullclip.build("gtzan", items)
    pos = {k: i for i, k in enumerate(d["keys"])}
    rows, labels = [], []
    for path, label in make_splits(split, seed=seed)["train"]:
        key = f"{path.parent.name}/{path.name}"
        if key in pos:
            rows.append(pos[key]); labels.append(label)
    rows = np.array(rows)
    return d["X"], rows, d["lengths"][rows], np.array(labels)


def fma_clips():
    import json
    from .fma import FMA_DIR
    sel = json.loads((FMA_DIR / "selection.json").read_text())
    audio = FMA_DIR / "audio"
    items = [(f"{s['track_id']:06d}", audio / f"{s['track_id']:06d}.mp3") for s in sel
             if (audio / f"{s['track_id']:06d}.mp3").exists()]
    label_of = {f"{s['track_id']:06d}": GENRES.index(s["genre"]) for s in sel}
    d = fullclip.build("fma", items)
    labels = np.array([label_of[k] for k in d["keys"]])
    return d["X"], np.arange(len(labels)), d["lengths"], labels


class Source:
    """Cycles through the clips of one dataset in random order; each draw is a random 3 s crop."""

    def __init__(self, X, rows, lengths, labels, rng):
        self.X, self.rows, self.lengths, self.labels, self.rng = X, rows, lengths, labels, rng
        self.order, self.pos = rng.permutation(len(rows)), 0

    def draw(self, n, random_crop=True):
        idx = []
        while len(idx) < n:
            if self.pos >= len(self.order):
                self.order, self.pos = self.rng.permutation(len(self.rows)), 0
            take = self.order[self.pos:self.pos + n - len(idx)]
            idx += list(take); self.pos += len(take)
        idx = np.array(idx)
        out = np.empty((n, self.X.shape[1], WIN), dtype=np.float32)
        for j, i in enumerate(idx):
            L = self.lengths[i]
            if random_crop:
                s = self.rng.integers(0, L - WIN + 1)
            else:  # one of the fixed non-overlapping windows
                s = self.rng.integers(0, L // WIN) * WIN
            out[j] = self.X[self.rows[i], :, s:s + WIN]
        out -= out.max(axis=(1, 2), keepdims=True)  # per-window peak normalization, as features.logmel
        np.maximum(out, -FEATURES["top_db"], out=out)
        return torch.from_numpy(out), torch.from_numpy(self.labels[idx].astype(np.int64))


    def draw_clips(self, n, k, random_crop=True, ordered=False):
        """k windows from each of n clips: (n*k, F, WIN) with the clip's windows adjacent, labels (n,).
        ordered: the k windows are in time order (for song models that read the sequence)."""
        idx = []
        while len(idx) < n:
            if self.pos >= len(self.order):
                self.order, self.pos = self.rng.permutation(len(self.rows)), 0
            take = self.order[self.pos:self.pos + n - len(idx)]
            idx += list(take); self.pos += len(take)
        idx = np.array(idx)
        out = np.empty((n * k, self.X.shape[1], WIN), dtype=np.float32)
        for j, i in enumerate(idx):
            L = self.lengths[i]
            if random_crop:
                starts = self.rng.integers(0, L - WIN + 1, size=k)
            else:
                starts = self.rng.choice(L // WIN, size=k, replace=k > L // WIN) * WIN
            if ordered:
                starts = np.sort(starts)
            for w, s in enumerate(starts):
                out[j * k + w] = self.X[self.rows[i], :, s:s + WIN]
        out -= out.max(axis=(1, 2), keepdims=True)
        np.maximum(out, -FEATURES["top_db"], out=out)
        return torch.from_numpy(out), torch.from_numpy(self.labels[idx].astype(np.int64))


def spec_augment(x, n_f=1, max_f=16, n_t=1, max_t=20):
    """Blank n_f random frequency stripes and n_t random time stripes per example (x: B,1,F,T)."""
    B, _, Fq, T = x.shape
    fi = torch.arange(Fq).view(1, 1, Fq, 1)
    ti = torch.arange(T).view(1, 1, 1, T)
    mask = torch.zeros(B, 1, Fq, T, dtype=torch.bool)
    for _ in range(n_f):
        w = torch.randint(0, max_f + 1, (B, 1, 1, 1)); f0 = (torch.rand(B, 1, 1, 1) * (Fq - w)).long()
        mask |= (fi >= f0) & (fi < f0 + w)
    for _ in range(n_t):
        w = torch.randint(0, max_t + 1, (B, 1, 1, 1)); t0 = (torch.rand(B, 1, 1, 1) * (T - w)).long()
        mask |= (ti >= t0) & (ti < t0 + w)
    return x.masked_fill(mask, 0.0)


def freq_shift(x, k):
    """Shift each example up/down by up to k mel bins (rough pitch shift), repeating the edge bin."""
    if k <= 0:
        return x
    B, _, Fq, T = x.shape
    s = torch.randint(-k, k + 1, (B, 1, 1, 1))
    idx = (torch.arange(Fq).view(1, 1, Fq, 1) - s).clamp(0, Fq - 1).expand(B, 1, Fq, T)
    return torch.gather(x, 2, idx)


class BatchMaker:
    """Builds standardized, augmented training batches with soft targets."""

    def __init__(self, args, mean, std, seed):
        self.a, self.mean, self.std = args, mean, std
        self.rng = np.random.default_rng(seed)
        self.gtzan = Source(*gtzan_train_clips(args.split, args.seed), self.rng)
        self.fma = Source(*fma_clips(), self.rng) if getattr(args, "fma_frac", 0) > 0 else None
        self.n_gtzan = len(self.gtzan.rows)

    def __call__(self, bs):
        a = self.a
        n_f = int(round(bs * a.fma_frac)) if self.fma is not None else 0
        parts = [self.gtzan.draw(bs - n_f, a.crop == "random")]
        if n_f:
            parts.append(self.fma.draw(n_f, a.crop == "random"))
        x = torch.cat([p[0] for p in parts]); y = torch.cat([p[1] for p in parts])
        x = ((x - self.mean) / self.std).unsqueeze(1)
        x = freq_shift(x, a.freq_shift)
        x = spec_augment(x, a.fmasks, a.max_f, a.tmasks, a.max_t)
        t = F.one_hot(y, len(GENRES)).float()
        if a.mixup > 0:
            lam = float(self.rng.beta(a.mixup, a.mixup))
            perm = torch.randperm(len(x))
            x = lam * x + (1 - lam) * x[perm]
            t = lam * t + (1 - lam) * t[perm]
        return x, y, t


    def clips(self, n_clips, k, ordered=False):
        """Clip-level batch: n_clips clips x k random windows. Returns x (n_clips*k, 1, F, T), y and soft
        targets t (n_clips,). Mixup mixes whole clips (window w of clip i with window w of clip j)."""
        a = self.a
        n_f = int(round(n_clips * a.fma_frac)) if self.fma is not None else 0
        parts = [self.gtzan.draw_clips(n_clips - n_f, k, a.crop == "random", ordered)]
        if n_f:
            parts.append(self.fma.draw_clips(n_f, k, a.crop == "random", ordered))
        x = torch.cat([p[0] for p in parts]); y = torch.cat([p[1] for p in parts])
        x = ((x - self.mean) / self.std).unsqueeze(1)
        x = freq_shift(x, a.freq_shift)
        x = spec_augment(x, a.fmasks, a.max_f, a.tmasks, a.max_t)
        t = F.one_hot(y, len(GENRES)).float()
        if a.mixup > 0:
            lam = float(self.rng.beta(a.mixup, a.mixup))
            perm = torch.randperm(n_clips)
            xc = x.view(n_clips, k, *x.shape[1:])
            x = (lam * xc + (1 - lam) * xc[perm]).view_as(x)
            t = lam * t + (1 - lam) * t[perm]
        return x, y, t


def add_batch_args(p):
    p.add_argument("--crop", choices=["random", "fixed"], default="random")
    p.add_argument("--fma-frac", type=float, default=0.0, help="fraction of each batch drawn from FMA")
    p.add_argument("--mixup", type=float, default=0.0, help="mixup Beta(alpha, alpha); 0 = off")
    p.add_argument("--fmasks", type=int, default=1)
    p.add_argument("--max-f", type=int, default=16)
    p.add_argument("--tmasks", type=int, default=1)
    p.add_argument("--max-t", type=int, default=20)
    p.add_argument("--freq-shift", type=int, default=0, help="random mel-bin shift up to +-k")


def soft_ce(logits, targets, smoothing=0.0, log_probs=False):
    n = logits.shape[1]
    targets = targets * (1 - smoothing) + smoothing / n
    lp = logits if log_probs else F.log_softmax(logits, dim=1)
    return -(targets * lp).sum(1).mean()
