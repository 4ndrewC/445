"""Candidate window networks for the search, all with the GenreCNN interface (embed / head_logits), and an estimate of
the RAM each needs on the STM32 when run streaming, one time column at a time.

  ds  the deployed family: conv3x3 + depthwise-separable blocks, 2x2 max pooling (aieq/model.GenreCNN)
  bc  BC-ResNet-1 style (Kim et al. 2021, arXiv 2106.04140): frequency-wise depthwise conv on the 2-D map, then a
      temporal depthwise conv on its frequency average, broadcast back. Differences from the paper: 64 mel rows instead
      of 40, CAUSAL temporal convs (with centered ones the 2-D residual must be delayed by the dilation, ~9 KB of RAM),
      4 sub-bands, mean+max pooling over time before the linear head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import GenreCNN

PARAM_BUDGET = 12_500
DEPLOYED_RAM = 7_590          # device_ram() of ds16-32-64-64; the firmware has ~1.8 KB RAM left besides it
RAM_BUDGET = DEPLOYED_RAM + 1_000   # keeps ~0.8 KB spare


class SubSpectralNorm(nn.Module):
    def __init__(self, c, s):
        super().__init__()
        self.s, self.bn = s, nn.BatchNorm2d(c * s)

    def forward(self, x):
        n, c, f, t = x.shape
        return self.bn(x.reshape(n, c * self.s, f // self.s, t)).reshape(n, c, f, t)


class BCBlock(nn.Module):
    def __init__(self, cin, cout, stride, dil, drop, sub=4):
        super().__init__()
        self.trans = cin != cout or stride != 1
        self.pre = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU()) if self.trans else nn.Identity()
        self.f2 = nn.Conv2d(cout, cout, (3, 1), stride=(stride, 1), padding=(1, 0), groups=cout, bias=False)
        self.ssn = SubSpectralNorm(cout, sub)
        self.dil = dil
        self.tconv = nn.Conv2d(cout, cout, (1, 3), dilation=(1, dil), groups=cout, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.pw = nn.Conv2d(cout, cout, 1, bias=False)
        self.drop = nn.Dropout2d(drop)

    def forward(self, x):
        y = self.ssn(self.f2(self.pre(x)))
        z = y.mean(2, keepdim=True)
        z = self.drop(self.pw(F.silu(self.bn(self.tconv(F.pad(z, (2 * self.dil, 0)))))))
        out = y + z
        return F.relu(out if self.trans else out + x)


class BCResNet(nn.Module):
    STAGES = ((2, 8, 1, 1), (2, 12, 2, 2), (4, 16, 2, 4), (4, 20, 1, 8))      # n, c, stride, dilation (paper Table 1)

    def __init__(self, n_classes=10, tau=1.0, in_pool=2, dropout=0.1, stem=16, out=32):
        super().__init__()
        c = lambda v: max(4, int(round(v * tau / 4)) * 4)
        self.pool = nn.AvgPool2d(in_pool)
        self.stem = nn.Sequential(nn.ZeroPad2d((4, 0, 2, 2)), nn.Conv2d(1, stem, 5, stride=(2, 1), bias=False),
                                  nn.BatchNorm2d(stem), nn.ReLU())
        blocks, cin, self.cfg = [], stem, []
        for n, ch, s, d in self.STAGES:
            for i in range(n):
                blocks.append(BCBlock(cin, c(ch), s if i == 0 else 1, d, dropout)); cin = c(ch)
                self.cfg.append((cin, d))
        self.blocks = nn.Sequential(*blocks)
        self.dw = nn.Conv2d(cin, cin, (8, 1), groups=cin, bias=False)
        self.post = nn.Sequential(nn.Conv2d(cin, out, 1, bias=False), nn.BatchNorm2d(out), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * out, n_classes))

    def embed(self, x):
        h = self.post(self.dw(self.blocks(self.stem(self.pool(x)))))
        return torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], 1)

    def head_logits(self, h):
        return self.head(h)

    def forward(self, x):
        return self.head_logits(self.embed(x))


def build_window(arch):
    a = dict(arch); kind = a.pop("kind", "ds")
    if kind == "ds":
        return GenreCNN(n_classes=10, channels=tuple(a["channels"]), dropout=a.get("dropout", 0.3), separable=True, in_pool=2)
    return BCResNet(tau=a.get("tau", 1.0), dropout=a.get("dropout", 0.1), stem=a.get("stem", 16), out=a.get("out", 32))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def device_ram(arch):
    """Bytes of persistent int8 state to stream the window network (same accounting as stm32-fft/cnn.c for ds)."""
    if arch.get("kind", "ds") == "ds":
        ch, f, ram, cin = list(arch["channels"]), 64, 0, 1
        for c in ch:
            ram += 3 * cin * (f + 2) + c * (f // 2)       # 3-column ring + one pending pooled column
            f //= 2; cin = c
        return ram + 5 * ch[-1]                            # running sum (int32) + max (uint8)
    m = build_window(arch)
    return 5 * 64 + sum((2 * d + 1) * c for c, d in m.cfg) + 5 * arch.get("out", 32)


def scratch(arch):
    if arch.get("kind", "ds") == "ds":
        ch = arch["channels"]
        return max(ch[0] * 64, (ch[0] + ch[1]) * 32)
    return 2 * arch.get("stem", 16) * 32 * 2


def fits(arch):
    m = build_window(arch)
    return n_params(m) <= PARAM_BUDGET and device_ram(arch) <= RAM_BUDGET and scratch(arch) <= 4096


CANDIDATES = {
    "ds16-32-64-64": {"kind": "ds", "channels": [16, 32, 64, 64]},
    "ds12-24-48-96": {"kind": "ds", "channels": [12, 24, 48, 96]},
    "ds16-32-48-96": {"kind": "ds", "channels": [16, 32, 48, 96]},
    "ds16-32-64-80": {"kind": "ds", "channels": [16, 32, 64, 80]},
    "ds8-32-64-96": {"kind": "ds", "channels": [8, 32, 64, 96]},
    "ds16-24-48-64-64": {"kind": "ds", "channels": [16, 24, 48, 64, 64]},
    "bc1": {"kind": "bc", "tau": 1.0},
    "bc1.25": {"kind": "bc", "tau": 1.25},
}
