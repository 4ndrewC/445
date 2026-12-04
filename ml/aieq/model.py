"""Small CNN genre classifier (same architecture as the notebook, width configurable)."""
import torch
import torch.nn as nn


class GenreCNN(nn.Module):
    """Conv blocks (conv3x3 -> BN -> ReLU -> maxpool2), then global mean+max pool and a linear head.

    Default channels (32, 64, 128, 256) reproduce the notebook (~0.39M params).
    separable=True makes every block after the first depthwise 3x3 -> BN -> ReLU -> pointwise 1x1
    -> BN -> ReLU, which needs far fewer weights (used for the tiny ESP32 models).
    in_pool > 1 average-pools the log-mel input first (e.g. 2: 128x130 -> 64x65), cutting compute and RAM.
    """

    def __init__(self, n_classes=10, channels=(32, 64, 128, 256), dropout=0.3, separable=False, in_pool=1):
        super().__init__()
        layers, cin = ([nn.AvgPool2d(in_pool)] if in_pool > 1 else []), 1
        for i, cout in enumerate(channels):
            if separable and i > 0:
                layers += [nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False), nn.BatchNorm2d(cin),
                           nn.ReLU(inplace=True)]
                layers += [nn.Conv2d(cin, cout, 1, bias=False)]
            else:
                layers += [nn.Conv2d(cin, cout, 3, padding=1, bias=False)]
            layers += [nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            cin = cout
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * cin, n_classes))

    def embed(self, x):  # x: (batch, 1, n_mels, frames), already standardized -> (batch, 2C) mean+max pooled
        h = self.features(x)
        return torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)

    def head_logits(self, h):
        return self.head(h)

    def forward(self, x):
        return self.head_logits(self.embed(x))


def pool_clip(h, k):
    """Window embeddings (n*k, 2C) of n clips with k windows each -> clip embeddings (n, 2C): the mean half is
    averaged and the max half maxed over the clip's windows, i.e. the same global mean+max pooling, but over
    the whole clip instead of one 3 s window."""
    h = h.view(-1, k, h.shape[1])
    c = h.shape[2] // 2
    return torch.cat([h[:, :, :c].mean(1), h[:, :, c:].amax(1)], dim=1)


def spec_augment(x, max_f=16, max_t=20):
    """Blank one random frequency stripe and one random time stripe per example."""
    B, _, Fq, T = x.shape
    dev = x.device
    fw = torch.randint(0, max_f + 1, (B, 1, 1, 1), device=dev)
    tw = torch.randint(0, max_t + 1, (B, 1, 1, 1), device=dev)
    f0 = (torch.rand(B, 1, 1, 1, device=dev) * (Fq - fw)).long()
    t0 = (torch.rand(B, 1, 1, 1, device=dev) * (T - tw)).long()
    fi = torch.arange(Fq, device=dev).view(1, 1, Fq, 1)
    ti = torch.arange(T, device=dev).view(1, 1, 1, T)
    mask = ((fi >= f0) & (fi < f0 + fw)) | ((ti >= t0) & (ti < t0 + tw))
    return x.masked_fill(mask, 0.0)


def estimate_macs(channels, n_mels=128, frames=130, n_classes=10, separable=False):
    """Multiply-accumulates for one 3 s window (convs dominate). For ESP32 budgeting."""
    macs, h, w, cin = 0, n_mels, frames, 1
    for i, cout in enumerate(channels):
        macs += (cin * 9 + cin * cout) * h * w if separable and i > 0 else cin * cout * 9 * h * w
        h, w, cin = h // 2, w // 2, cout
    return macs + 2 * cin * n_classes


def peak_activation_bytes(channels, n_mels=128, frames=130, bytes_per_val=4):
    """Largest input+output activation pair of any conv (rough RAM need for inference)."""
    best, h, w, cin = 0, n_mels, frames, 1
    for cout in channels:
        best = max(best, (cin + cout) * h * w * bytes_per_val)
        h, w, cin = h // 2, w // 2, cout
    return best


def load_checkpoint(path, device="cpu"):
    """Rebuild a model from a checkpoint written by train.py. Returns (model, ckpt dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GenreCNN(n_classes=len(ckpt["genres"]), **ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt
