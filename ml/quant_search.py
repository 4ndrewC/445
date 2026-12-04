"""Quantize search winners for the STM32 (cluster only): fold BN, calibrate, quantization-aware fine-tuning with the run's
own data recipe (incl. teacher labels), export model.bin, reload the bytes and re-evaluate. Only `ds` networks with window
averaging (what the firmware runs).

  python ml/quant_search.py --ckpts work/runs/search/fin_*.pt ... [--epochs 30] [--test] --out results/deploy/<name>

Every checkpoint x bit layout is quantized; the output folder gets the one with the best VALIDATION score (measured on the
reloaded bytes). --test evaluates the test sets, for that one model only.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parent
sys.path.insert(0, str(ML))
BITS = {"w4_dw8_f8_h4": dict(w_bits=4, dw_bits=8, first_bits=8, head_bits=4), "w8": dict(w_bits=8)}


class Song:
    """evaluate() adapter: song = log of the mean window probability."""

    def __init__(self, q):
        self.q = q

    def eval(self):
        self.q.eval(); return self

    def embed(self, x):
        return self.q.embed(x)

    def song_logits(self, h):
        import torch
        return torch.log(torch.softmax(self.q.head_logits(h), -1).mean(1) + 1e-9)


def val_score(q, D):
    import search
    v = {s: search.evaluate(Song(q), D.ev[s], D.mean, D.std, D.device) for s in ("gtzan_val", "full_val")}
    return (v["gtzan_val"]["acc"] + v["full_val"]["bal"]) / 2, {s: {k: v[s][k] for k in ("acc", "bal")} for s in v}


def float_model(path):
    import torch
    from aieq import archs, songnets
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = songnets.SongNet(archs.build_window(archs.CANDIDATES[ck["cfg"]["arch"]]), agg=ck["cfg"]["agg"])
    net.load_state_dict(ck["model"])
    assert ck["cfg"]["agg"] == "win" and archs.CANDIDATES[ck["cfg"]["arch"]]["kind"] == "ds"
    return net.cnn.eval(), ck["cfg"], ck


def quantize(path, bits, D, epochs, lr):
    import torch
    import torch.nn.functional as F
    from aieq import gpudata
    from aieq.guard import require_fit
    from aieq.quant import QuantGenreCNN, export_blob, load_blob_into
    if epochs:
        require_fit("run quantization-aware training")
    cnn, cfg, ck = float_model(path)
    torch.manual_seed(0); np.random.seed(0)
    q = QuantGenreCNN(copy.deepcopy(cnn), **bits).to(D.device)
    bt = gpudata.Batcher(D.songs, {**cfg, "mixup": 0.0, "max_f": 0, "max_t": 0, "filter_db": 0.0, "mixstyle": 0.0}, D.mean, D.std)
    q.calibrate([bt(256, 1)[0] for _ in range(8)])                      # plain training windows
    fl, _ = val_score(cnn.to(D.device), D)
    ptq, _ = val_score(q, D)
    best, state = ptq, copy.deepcopy(q.state_dict())
    if epochs:
        bt = gpudata.Batcher(D.songs, cfg, D.mean, D.std)
        opt = torch.optim.AdamW(q.parameters(), lr=lr, weight_decay=0)
        steps = 13260 // cfg["batch"]
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
        for ep in range(epochs):
            q.train()
            for _ in range(steps):
                x, hard, soft = bt(cfg["batch"], 1)
                z = q(x)
                h = hard * (1 - cfg["smooth"]) + cfg["smooth"] / 10
                loss = -(h * F.log_softmax(z, 1)).sum(1).mean()
                if cfg["kd"] > 0:
                    T = cfg["kd_t"]
                    loss = (1 - cfg["kd"]) * loss + cfg["kd"] * T * T * -(soft * F.log_softmax(z / T, 1)).sum(1).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            sc, _ = val_score(q, D)
            if sc > best:
                best, state = sc, copy.deepcopy(q.state_dict())
    q.load_state_dict(state)
    q = q.cpu().eval()
    blob, man = export_blob(q, D.mean, D.std, "compact")
    chk = QuantGenreCNN(copy.deepcopy(cnn).cpu(), **bits)
    load_blob_into(chk, blob, man)
    chk = chk.to(D.device)
    sc, val = val_score(chk, D)
    return {"ckpt": str(path), "cfg": cfg, "bits": bits, "float_val": fl, "ptq_val": ptq, "qat_val": best, "bytes_val": sc, "val": val,
            "bytes": len(blob)}, blob, man, chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    import search
    from aieq.quant import c_header, save_manifest
    D = search.Data(search.device())
    out = ML / a.out; out.mkdir(parents=True, exist_ok=True)
    rows, best = [], None
    for p in a.ckpts:
        for name, bits in BITS.items():
            t = time.time()
            r, blob, man, q = quantize(ML / p, bits, D, a.epochs, a.lr)
            r["layout"] = name; rows.append(r)
            print(f"{Path(p).stem} {name}: val float {r['float_val']:.4f} ptq {r['ptq_val']:.4f} qat {r['qat_val']:.4f} bytes {r['bytes_val']:.4f} "
                  f"({r['bytes']} B, {(time.time() - t) / 60:.1f} min)", flush=True)
            if best is None or r["bytes_val"] > best[0]["bytes_val"]:
                best = (r, blob, man, q)
    r, blob, man, q = best
    if a.test:
        t = {s: search.evaluate(Song(q), D.ev[s], D.mean, D.std, D.device) for s in ("gtzan_test", "full_test")}
        r["test"] = {s: {k: t[s][k] for k in ("acc", "bal")} for s in t}
        np.savez(out / "pred.npz", **{f"{s}_p": t[s]["probs"] for s in t}, **{f"{s}_y": t[s]["y"] for s in t})
    (out / "model.bin").write_bytes(blob); (out / "model.h").write_text(c_header(blob)); save_manifest(out / "manifest.json", man)
    (out / "metrics.json").write_text(json.dumps({"chosen": r, "all": rows}, indent=1))
    print("chosen by validation:", Path(r["ckpt"]).stem, r["layout"], json.dumps(r.get("test", r["val"])))


if __name__ == "__main__":
    main()
