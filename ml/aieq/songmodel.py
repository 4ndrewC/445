"""Song-level model: the tiny per-window CNN (unchanged, what the microcontroller runs) encodes each 3 s window
into a 128-value feature vector, and a small learned aggregator reads the sequence of window vectors (in time
order) to classify the whole clip.

Aggregators (all small enough to run on the STM32 once per window):
  attn   attention pooling: a learned score per window, softmax over the clip, weighted mean (+ max)
  gru    unidirectional GRU over the windows (streams one window at a time); mean + last hidden state
  tconv  1-D convolution across neighbouring windows, then mean + max over time
The CNN's own window head is kept and trained alongside (auxiliary per-window loss).
"""
import torch
import torch.nn as nn

from .model import GenreCNN


class SongModel(nn.Module):
    def __init__(self, cnn: GenreCNN, agg="gru", hidden=32, dropout=0.3, n_classes=10):
        super().__init__()
        self.cnn, self.agg = cnn, agg
        D = cnn.head[-1].in_features
        self.norm = nn.LayerNorm(D)
        if agg == "attn":
            self.score = nn.Sequential(nn.Linear(D, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            out = 2 * D
        elif agg == "gru":
            self.rnn = nn.GRU(D, hidden, batch_first=True)
            out = 2 * hidden
        elif agg == "tconv":
            self.tconv = nn.Sequential(nn.Conv1d(D, hidden, 3, padding=1), nn.ReLU())
            out = 2 * hidden
        else:
            raise ValueError(agg)
        self.song_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out, n_classes))

    def embed(self, x):
        return self.cnn.embed(x)

    def window_logits(self, h):
        return self.cnn.head_logits(h)

    def song_logits(self, h):
        """h: (n, k, D) window embeddings of n clips in time order -> (n, classes)."""
        z = self.norm(h)
        if self.agg == "attn":
            w = torch.softmax(self.score(z), dim=1)                 # (n, k, 1)
            f = torch.cat([(w * z).sum(1), z.amax(1)], dim=1)
        elif self.agg == "gru":
            o, last = self.rnn(z)
            f = torch.cat([o.mean(1), last[0]], dim=1)
        else:
            o = self.tconv(z.transpose(1, 2))                       # (n, hidden, k)
            f = torch.cat([o.mean(2), o.amax(2)], dim=1)
        return self.song_head(f)

    def forward(self, x, k):
        """x: (n*k, 1, F, T) windows, clip by clip in time order -> (song logits (n, C), window logits (n*k, C))."""
        h = self.embed(x)
        return self.song_logits(h.view(-1, k, h.shape[1])), self.window_logits(h)


def load_song_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cnn = GenreCNN(n_classes=len(ck["genres"]), **ck["model_cfg"])
    model = SongModel(cnn, **ck["song_cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck
