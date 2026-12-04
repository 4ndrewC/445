"""Quantization for the ESP32 build: fold BatchNorm, fake-quantize, pack into a flat binary.

Scheme (close to what TFLite-Micro / ESP-DL int8 kernels do):
- weights: symmetric, per output channel, `bits` wide (8, 4, ...), BN folded in first;
- activations: 8-bit with a fixed per-tensor scale calibrated on training data
  (input signed int8, everything after a ReLU unsigned uint8);
- per output channel, either
    "int32":   bias int32 in accumulator units (s_in * s_w) + requantization multiplier float32 (8 B), or
    "compact": multiplier float16 + bias float16 in output units, added after rescaling (4 B).
"""
import json
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P

from .model import GenreCNN


# ---------------------------------------------------------------- fake quantizers
class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


class WeightFQ(nn.Module):
    """Per-output-channel symmetric fake quantization (used as a weight parametrization)."""

    def __init__(self, bits):
        super().__init__()
        self.bits = bits
        self.qmax = 2 ** (bits - 1) - 1

    def scale(self, w):
        return w.detach().abs().flatten(1).amax(1).clamp_min(1e-8) / self.qmax

    def forward(self, w):
        s = self.scale(w).view(-1, *([1] * (w.dim() - 1)))
        return torch.clamp(_RoundSTE.apply(w / s), -self.qmax, self.qmax) * s


class ActFQ(nn.Module):
    """Per-tensor 8-bit activation fake quantization with a calibrated, then frozen, scale."""

    def __init__(self, signed, bits=8, pct=99.99):
        super().__init__()
        self.signed, self.bits, self.pct = signed, bits, pct
        self.qmin = -(2 ** (bits - 1)) + 1 if signed else 0
        self.qmax = 2 ** (bits - 1) - 1 if signed else 2 ** bits - 1
        self.register_buffer("scale", torch.tensor(0.0))
        self.calibrating = False
        self._obs = []

    def forward(self, x):
        if self.calibrating:
            v = x.detach().abs().flatten()
            if v.numel() > 2_000_000:
                v = v[torch.randint(0, v.numel(), (2_000_000,), device=v.device)]
            self._obs.append(torch.quantile(v.float(), self.pct / 100))
            return x
        s = self.scale.clamp_min(1e-8)
        return torch.clamp(_RoundSTE.apply(x / s), self.qmin, self.qmax) * s

    def finish_calibration(self):
        self.scale.fill_(float(torch.stack(self._obs).mean()) / self.qmax)
        self._obs, self.calibrating = [], False


# ---------------------------------------------------------------- folded / quantized model
class QuantGenreCNN(nn.Module):
    """GenreCNN with BN folded into the convs, fake-quantized weights and activations."""

    def __init__(self, model: GenreCNN, w_bits=8, dw_bits=None, first_bits=None, head_bits=None, a_bits=8):
        super().__init__()
        self.convs, self.pool_after, self.relu_after = nn.ModuleList(), [], []
        layers = list(model.features)
        self.in_pool = layers[0].kernel_size if isinstance(layers[0], nn.AvgPool2d) else 1
        i = 1 if self.in_pool > 1 else 0
        while i < len(layers):
            conv = layers[i]
            assert isinstance(conv, nn.Conv2d), type(conv)
            bn = layers[i + 1] if i + 1 < len(layers) and isinstance(layers[i + 1], nn.BatchNorm2d) else None
            i += 2 if bn is not None else 1
            relu = i < len(layers) and isinstance(layers[i], nn.ReLU)
            i += relu
            pool = i < len(layers) and isinstance(layers[i], nn.MaxPool2d)
            i += pool
            self.convs.append(_fold(conv, bn))
            self.relu_after.append(relu)
            self.pool_after.append(pool)
        self.head = nn.Linear(model.head[-1].in_features, model.head[-1].out_features)
        self.head.load_state_dict(model.head[-1].state_dict())

        dw_bits, first_bits, head_bits = dw_bits or w_bits, first_bits or w_bits, head_bits or w_bits
        self.w_bits = []
        for k, c in enumerate(self.convs):
            b = first_bits if k == 0 else dw_bits if c.groups > 1 else w_bits
            P.register_parametrization(c, "weight", WeightFQ(b))
            self.w_bits.append(b)
        P.register_parametrization(self.head, "weight", WeightFQ(head_bits))
        self.w_bits.append(head_bits)

        self.in_q = ActFQ(signed=True, bits=a_bits)
        self.act_q = nn.ModuleList(ActFQ(signed=not r, bits=a_bits) for r in self.relu_after)
        self.pool_q = ActFQ(signed=False, bits=a_bits)  # input to the head (mean+max pooled)

    def act_quantizers(self):
        return [self.in_q, *self.act_q, self.pool_q]

    def embed(self, x):
        """Mean+max pooled features of the last (quantized) conv layer, before the head's quantizer."""
        if self.in_pool > 1:
            x = F.avg_pool2d(x, self.in_pool)
        x = self.in_q(x)
        for conv, relu, pool, aq in zip(self.convs, self.relu_after, self.pool_after, self.act_q):
            x = conv(x)
            if relu:
                x = F.relu(x)
            x = aq(x)
            if pool:
                x = F.max_pool2d(x, 2)
        return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)

    def head_logits(self, h):
        """h: one window's features, or a clip's (windows' means averaged, maxes maxed) for clip-trained models."""
        return self.head(self.pool_q(h))

    def forward(self, x):
        return self.head_logits(self.embed(x))

    @torch.no_grad()
    def calibrate(self, batches):
        for q in self.act_quantizers():
            q.calibrating = True
        self.eval()
        for xb in batches:
            self(xb)
        for q in self.act_quantizers():
            q.finish_calibration()


def _fold(conv, bn):
    out = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    groups=conv.groups, bias=True)
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels)
    if bn is not None:
        g = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
        w = w * g.view(-1, 1, 1, 1)
        b = (b - bn.running_mean) * g + bn.bias.detach()
    out.weight.data.copy_(w)
    out.bias.data.copy_(b)
    return out


# ---------------------------------------------------------------- export
MAGIC = b"AIEQ"
FORMATS = ["int32", "compact"]


def _pack_bits(q, bits):
    """Signed ints -> little-endian two's-complement bitstream, padded to a whole byte."""
    u = (q.astype(np.int64) & ((1 << bits) - 1)).astype(np.uint8)
    bitarr = ((u[:, None] >> np.arange(bits, dtype=np.uint8)) & 1).astype(np.uint8).ravel()
    return np.packbits(bitarr, bitorder="little").tobytes()


def _unpack_bits(buf, bits, n):
    bitarr = np.unpackbits(np.frombuffer(buf, np.uint8), bitorder="little")[:n * bits].reshape(n, bits)
    u = (bitarr.astype(np.int64) << np.arange(bits)).sum(1)
    return np.where(u >= 1 << (bits - 1), u - (1 << bits), u)


def _layers(qm):
    """(module, w_bits, in_act_scale, out_act_scale) for every conv and the head, in order."""
    a = [q.scale.item() for q in qm.act_quantizers()]
    mods = list(qm.convs) + [qm.head]
    # conv k reads act a[k]. NOTE: the head gets a[7] (the last conv's output scale) here, although its real
    # input is the pooled-feature quantizer a[8]. export_blob and load_blob_into both use this, so model.bin
    # round-trips exactly, but the stored head multiplier is relative to a[7]: an integer runtime must use
    # mult * a[8] / a[7] to get logits (stm32-fft/tools/gen_genre.py does). Kept for existing model.bin files.
    return [(m, b, a[k], a[k + 1] if k < len(qm.convs) else None) for k, (m, b) in enumerate(zip(mods, qm.w_bits))]


@torch.no_grad()
def export_blob(qm, mean, std, fmt="compact"):
    """Pack a calibrated QuantGenreCNN into bytes. Returns (blob, manifest dict)."""
    acts = [q.scale.item() for q in qm.act_quantizers()]
    header = (MAGIC + struct.pack("<BBB", FORMATS.index(fmt), len(qm.convs), len(acts))
              + struct.pack(f"<{2 + len(acts)}f", mean, std, *acts))
    parts, manifest = [header], {"format": fmt, "header_bytes": len(header), "layers": []}
    for m, bits, s_in, s_out in _layers(qm):
        w = m.weight  # parametrized -> already fake-quantized
        fq = m.parametrizations.weight[0]
        s_w = fq.scale(m.parametrizations.weight.original).numpy()
        q = np.round(w.numpy().reshape(len(s_w), -1) / s_w[:, None]).astype(np.int64)
        assert np.abs(q).max() <= 2 ** (bits - 1) - 1
        wbytes = _pack_bits(q.ravel(), bits)
        # requantization multiplier (acc units -> output act units); the head outputs float logits
        s_o = s_out if s_out is not None else 1.0
        if fmt == "int32":
            bias_q = np.round(m.bias.numpy() / (s_in * s_w)).astype(np.int32)
            mult = (s_in * s_w / s_o).astype(np.float32)
        else:
            bias_q = (m.bias.numpy() / s_o).astype(np.float16)
            mult = (s_in * s_w / s_o).astype(np.float16)
        parts += [wbytes, bias_q.tobytes(), mult.tobytes()]
        manifest["layers"].append({
            "kind": "linear" if isinstance(m, nn.Linear) else ("depthwise" if m.groups > 1 else "conv"),
            "shape": list(w.shape), "w_bits": bits, "n_weights": int(q.size),
            "weight_bytes": len(wbytes), "bias_bytes": bias_q.nbytes, "mult_bytes": mult.nbytes})
    blob = b"".join(parts)
    manifest["total_bytes"] = len(blob)
    manifest["weight_bytes"] = sum(l["weight_bytes"] for l in manifest["layers"])
    return blob, manifest


@torch.no_grad()
def load_blob_into(qm, blob, manifest):
    """Inverse of export_blob (dequantize the bytes back into qm) -- verifies the packing."""
    off = manifest["header_bytes"]
    n_act = len(qm.act_quantizers())
    acts = struct.unpack_from(f"<{n_act}f", blob, len(MAGIC) + 3 + 8)
    fmt = FORMATS[blob[len(MAGIC)]]
    bias_t, mult_t = (np.int32, np.float32) if fmt == "int32" else (np.float16, np.float16)
    for q, s in zip(qm.act_quantizers(), acts):
        q.scale.fill_(s)
    for (m, bits, s_in, s_out), info in zip(_layers(qm), manifest["layers"]):
        n_out = info["shape"][0]
        q = _unpack_bits(blob[off:off + info["weight_bytes"]], bits, info["n_weights"]); off += info["weight_bytes"]
        bias_q = np.frombuffer(blob, bias_t, n_out, off).astype(np.float64); off += info["bias_bytes"]
        mult = np.frombuffer(blob, mult_t, n_out, off).astype(np.float64); off += info["mult_bytes"]
        s_o = s_out if s_out is not None else 1.0
        s_w = mult * s_o / s_in
        w = (q.reshape(n_out, -1) * s_w[:, None]).reshape(info["shape"])
        bias = bias_q * s_in * s_w if fmt == "int32" else bias_q * s_o
        # Write into the raw weight; re-quantizing it is exact because its per-channel max is on the grid.
        m.parametrizations.weight.original.copy_(torch.from_numpy(w.astype(np.float32)))
        m.bias.copy_(torch.from_numpy(bias.astype(np.float32)))
    assert off == len(blob)


def c_header(blob, name="aieq_model"):
    rows = [", ".join(f"0x{b:02x}" for b in blob[i:i + 16]) for i in range(0, len(blob), 16)]
    return (f"// Generated by quantize.py -- AI EQ genre classifier weights ({len(blob)} bytes)\n"
            f"#pragma once\n#include <stdint.h>\n\nstatic const unsigned int {name}_len = {len(blob)};\n"
            f"static const uint8_t {name}[{len(blob)}] = {{\n  " + ",\n  ".join(rows) + "\n};\n")


def save_manifest(path, manifest):
    path.write_text(json.dumps(manifest, indent=1))
