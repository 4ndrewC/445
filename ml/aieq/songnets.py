"""Whole-song genre models that fit the device: the 9.4K-parameter window CNN (unchanged, what the STM32 runs on
each 3 s window) plus a song-level part that reads the song's window embeddings in time order. Every song part
works in streaming form, one window at a time with a few hundred bytes of state, so it fits next to the CNN on
the STM32 (20 KB RAM). Budget: <= 3K extra parameters (whole model <= ~12.5K).

  win   no song part. Song = mean of the window probabilities (today's deployed method; the baseline).
  pool  running mean (of the mean-pooled half) and running max (of the max-pooled half) of the window
        embeddings over the whole song, through the CNN's own head. +0 parameters; state 128 values.
        The CNN's global pooling extended from 3 s to the whole song.
  attn  attention pooling with an online softmax: score_t = v . h_t + b, song embedding = sum_t softmax(score)_t h_t,
        through the CNN's head. +129 parameters; state 128 + 2 values (running max score, sum, weighted sum).
        (Attention/MIL pooling: Kong et al. 2018.)
  gru   LayerNorm -> Linear(128, d) -> GRU(d, d); head on [mean of the GRU states, last state].
        +2.7K parameters at d = 12; state 2d values.

stream_song_logits() runs every model one window at a time, as the device would; tests check it equals the
batched forward.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import GenreCNN

AGGS = ("win", "pool", "attn", "gru")


class SongNet(nn.Module):
    def __init__(self, cnn: GenreCNN, agg="win", gru_hidden=12, dropout=0.3, n_classes=10):
        super().__init__()
        assert agg in AGGS, agg
        self.cnn, self.agg = cnn, agg
        D = cnn.head[-1].in_features
        if agg == "attn":
            self.score = nn.Linear(D, 1)
            nn.init.zeros_(self.score.weight); nn.init.zeros_(self.score.bias)   # starts as a plain mean
        elif agg == "gru":
            self.norm = nn.LayerNorm(D, elementwise_affine=False)   # the Linear after it absorbs scale/shift
            self.proj = nn.Linear(D, gru_hidden)
            self.rnn = nn.GRU(gru_hidden, gru_hidden, batch_first=True)
            self.song_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * gru_hidden, n_classes))

    # -------------------------------------------------------------- parts
    def embed(self, x):
        return self.cnn.embed(x)

    def window_logits(self, h):
        return self.cnn.head_logits(h)

    def song_logits(self, h):
        """h: (n, k, D) window embeddings of n songs, k windows each in time order -> (n, C) logits
        (for win: log of the mean window probability)."""
        if self.agg == "win":
            return torch.log(F.softmax(self.window_logits(h), dim=-1).mean(1) + 1e-9)
        if self.agg == "pool":
            c = h.shape[2] // 2
            return self.cnn.head_logits(torch.cat([h[:, :, :c].mean(1), h[:, :, c:].amax(1)], dim=1))
        if self.agg == "attn":
            w = torch.softmax(self.score(h), dim=1)                    # (n, k, 1)
            return self.cnn.head_logits((w * h).sum(1))
        o, last = self.rnn(self.proj(self.norm(h)))
        return self.song_head(torch.cat([o.mean(1), last[0]], dim=1))

    def forward(self, x, k):
        """x: (n*k, 1, F, T) windows, song by song in time order -> (song logits (n, C), window logits (n*k, C))."""
        h = self.embed(x)
        return self.song_logits(h.view(-1, k, h.shape[1])), self.window_logits(h)

    def song_params(self):
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("cnn."))

    # -------------------------------------------------------------- streaming (device-style) reference
    @torch.no_grad()
    def stream_song_logits(self, hs):
        """hs: (k, D) one song's window embeddings, consumed one at a time with O(D) state -> (C,) logits."""
        D = hs.shape[1]
        if self.agg == "win":
            acc = torch.zeros(self.cnn.head[-1].out_features)
            for h in hs:
                acc += F.softmax(self.window_logits(h[None])[0], dim=0)
            return torch.log(acc / len(hs) + 1e-9)
        if self.agg == "pool":
            c, s, m = D // 2, torch.zeros(D // 2), torch.full((D - D // 2,), -float("inf"))
            for h in hs:
                s += h[:c]; m = torch.maximum(m, h[c:])
            return self.cnn.head_logits(torch.cat([s / len(hs), m])[None])[0]
        if self.agg == "attn":
            mx, den, num = -float("inf"), 0.0, torch.zeros(D)
            for h in hs:
                sc = float(self.score(h[None])[0, 0])
                if sc > mx:                                            # rescale the running sums to the new max
                    r = torch.exp(torch.tensor(mx - sc)); den, num, mx = den * r, num * r, sc
                e = torch.exp(torch.tensor(sc - mx)); den = den + e; num = num + e * h
            return self.cnn.head_logits((num / den)[None])[0]
        st, tot = torch.zeros(1, 1, self.rnn.hidden_size), torch.zeros(self.rnn.hidden_size)
        for h in hs:
            _, st = self.rnn(self.proj(self.norm(h[None, None])), st)
            tot += st[0, 0]
        return self.song_head(torch.cat([tot / len(hs), st[0, 0]])[None])[0]


def build(agg, model_cfg, n_classes=10, gru_hidden=12):
    return SongNet(GenreCNN(n_classes=n_classes, **model_cfg), agg=agg, gru_hidden=gru_hidden,
                   dropout=model_cfg.get("dropout", 0.3), n_classes=n_classes)


def describe(model):
    n_cnn = sum(p.numel() for p in model.cnn.parameters())
    n_song = model.song_params()
    return {"agg": model.agg, "params_cnn": n_cnn, "params_song": n_song, "params_total": n_cnn + n_song}
