"""Quantize a trained checkpoint for the ESP32 and export it as a flat binary + C header.

Steps: fold BatchNorm -> fake-quantize weights (per-channel, --w-bits) and activations (int8) ->
calibrate activation scales -> evaluate (post-training quantization) -> quantization-aware
fine-tuning -> pack the weights into bytes -> reload the bytes and re-evaluate to check the packing.

Example:
    python quantize.py --run tiny_ds16 --w-bits 4 --dw-bits 8 --first-bits 8
Outputs go to work/runs/<run>/quant_<tag>/: model.bin, model.h, manifest.json, metrics.json, quant.log
"""
from aieq.guard import require_fit
import argparse
import copy
import json
import time

import numpy as np
import torch

from aieq.batches import BatchMaker, add_batch_args, soft_ce
from aieq.config import GENRES, RUNS_DIR
from aieq.data import build_all_features, make_splits, split_arrays
from aieq.model import load_checkpoint
from aieq.quant import QuantGenreCNN, c_header, export_blob, load_blob_into, save_manifest
from aieq.model import pool_clip
from train import clip_mode, clip_outputs, confusion, evaluate, seed_everything


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run folder under work/runs with best.pt")
    p.add_argument("--w-bits", type=int, default=8, help="pointwise conv weight bits")
    p.add_argument("--dw-bits", type=int, default=None, help="depthwise conv bits (default: --w-bits)")
    p.add_argument("--first-bits", type=int, default=None, help="first conv bits (default: --w-bits)")
    p.add_argument("--head-bits", type=int, default=None, help="classifier bits (default: --w-bits)")
    p.add_argument("--a-bits", type=int, default=8)
    p.add_argument("--epochs", type=int, default=20, help="quantization-aware fine-tuning epochs (0 = PTQ only)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--format", choices=["compact", "int32"], default="compact",
                   help="per-channel bias/scale storage: fp16 (4 B/channel) or int32+fp32 (8 B/channel)")
    p.add_argument("--tag", default=None)
    p.add_argument("--qat-data", choices=["train", "plain"], default="train",
                   help="train: QAT uses the run's own data/augmentation recipe (random crops, mixup, FMA...); "
                        "plain: GTZAN fixed windows + one SpecAugment mask (the old behaviour)")
    return p.parse_args()


def run_batch_args(ck, plain):
    """The training run's batch/augmentation settings (defaults for runs made before they existed)."""
    p = argparse.ArgumentParser(); add_batch_args(p)
    a = p.parse_args([])
    if not plain:
        for k, v in ck["args"].items():
            setattr(a, k, v)
    else:
        a.crop = "fixed"
    a.split, a.seed = ck["split"], ck["args"]["seed"]
    a.fma_frac = getattr(a, "fma_frac", 0.0) if not plain else 0.0
    return a


def main():
    args = parse_args()
    require_fit('run quantization-aware training (quantize.py)')
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    run_dir = RUNS_DIR / args.run
    bits = dict(w_bits=args.w_bits, dw_bits=args.dw_bits, first_bits=args.first_bits, head_bits=args.head_bits,
                a_bits=args.a_bits)
    tag = args.tag or "w{w_bits}_dw{dw_bits}_f{first_bits}_h{head_bits}".format(
        **{k: v or args.w_bits for k, v in bits.items()}) + ("" if args.format == "compact" else "_int32")
    out_dir = run_dir / f"quant_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "quant.log", "w")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n"); log_f.flush()

    model, ck = load_checkpoint(run_dir / "best.pt")
    mean, std = ck["mean"], ck["std"]
    feats = build_all_features()
    splits = make_splits(ck["split"], seed=ck["args"]["seed"])
    (Xtr, ytr, ctr), (Xva, yva, cva), (Xte, yte, cte) = (split_arrays(feats, splits[s]) for s in ("train", "val", "test"))
    Xtr, ytr, Xva, Xte = map(torch.from_numpy, (Xtr, ytr, Xva, Xte))
    norm = lambda x: ((x.float() - mean) / std).unsqueeze(1)

    emode = clip_mode(ck["args"])
    clip_train = ck["args"].get("clip_train", "none")
    k_clip = ck["args"].get("clip_windows", 8)

    def ev(m):
        seg, song, probs, labels = evaluate(m, Xte, yte, cte, mean, std, emode)
        vseg, vsong, _, _ = evaluate(m, Xva, yva, cva, mean, std, emode)
        return {"val_window": vseg, "val_song": vsong, "test_window": seg, "test_song": song}, probs, labels

    fp, _, _ = ev(model)
    log(f"== {args.run} -> {tag} | float model: {json.dumps({k: round(v, 3) for k, v in fp.items()})}")

    # ---- post-training quantization
    qm = QuantGenreCNN(model, **bits)
    qm.calibrate([norm(Xtr[idx]) for idx in torch.randperm(len(Xtr))[:2048].split(256)])
    if emode == "feat":
        # the head reads clip-pooled features (max over many windows runs higher): calibrate its quantizer on those
        with torch.no_grad():
            qm.eval()
            ctr_t = torch.from_numpy(ctr)
            ids = torch.unique(ctr_t)
            hs = [pool_clip(qm.embed(norm(Xtr[ctr_t == i][:10])), min(10, int((ctr_t == i).sum())))
                  for i in ids[torch.randperm(len(ids))[:200]]]
            qm.pool_q.calibrating = True
            qm.head_logits(torch.cat(hs))
            qm.pool_q.finish_calibration()
        log(f"head quantizer recalibrated on clip-pooled features (scale {qm.pool_q.scale.item():.5f})")
    ptq, _, _ = ev(qm)
    log(f"PTQ: {json.dumps({k: round(v, 3) for k, v in ptq.items()})}")

    # ---- quantization-aware fine-tuning (activation scales stay frozen)
    best_state, best = copy.deepcopy(qm.state_dict()), ptq["val_song"] + 0.01 * ptq["val_window"]
    if args.epochs:
        opt = torch.optim.AdamW(qm.parameters(), lr=args.lr, weight_decay=0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        ba = run_batch_args(ck, args.qat_data == "plain")
        batches = BatchMaker(ba, mean, std, seed=args.seed)
        steps = -(-10 * batches.n_gtzan // args.batch_size)
        smoothing = ck["args"].get("label_smoothing", 0.1)
        log(f"QAT data: {vars(ba)}")
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            qm.train()
            for _ in range(steps):
                if clip_train != "none" and args.qat_data == "train":
                    xb, _, tb = batches.clips(args.batch_size // k_clip, k_clip)
                    out, is_lp = clip_outputs(qm, xb, k_clip, clip_train)
                    loss = soft_ce(out, tb, smoothing, log_probs=is_lp)
                else:
                    xb, _, tb = batches(args.batch_size)
                    loss = soft_ce(qm(xb), tb, smoothing)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            vseg, vsong, _, _ = evaluate(qm, Xva, yva, cva, mean, std, emode)
            score = vsong + 0.01 * vseg
            better = score > best
            if better:
                best, best_state = score, copy.deepcopy(qm.state_dict())
            log(f"QAT epoch {epoch:2d} | val window {vseg:.3f} | val song {vsong:.3f} | {time.time() - t0:.1f}s"
                f"{' *' if better else ''}")
    qm.load_state_dict(best_state)
    qat, _, _ = ev(qm)
    log(f"QAT best: {json.dumps({k: round(v, 3) for k, v in qat.items()})}")

    # ---- export, then reload the bytes into a fresh model and re-evaluate
    qm.eval()
    blob, manifest = export_blob(qm, mean, std, args.format)
    check = QuantGenreCNN(copy.deepcopy(model), **bits)
    load_blob_into(check, blob, manifest)
    final, probs, labels = ev(check)
    log(f"from model.bin: {json.dumps({k: round(v, 3) for k, v in final.items()})}")
    (out_dir / "model.bin").write_bytes(blob)
    (out_dir / "model.h").write_text(c_header(blob))
    save_manifest(out_dir / "manifest.json", manifest)

    cm = confusion(labels, probs.argmax(1), len(GENRES))
    recall = {g: float(cm[i, i] / cm[i].sum()) for i, g in enumerate(GENRES)}
    n_w = sum(l["n_weights"] for l in manifest["layers"])
    metrics = {"run": args.run, "tag": tag, "bits": bits, "float": fp, "ptq": ptq, "qat": qat, "final": final,
               "n_weights": n_w, "weight_bytes": manifest["weight_bytes"], "total_bytes": manifest["total_bytes"],
               "test_recall": recall, "confusion": cm.tolist()}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log(f"model.bin: {manifest['total_bytes']} bytes total ({manifest['weight_bytes']} weight bytes for "
        f"{n_w} weights; rest is per-channel bias/scale + header)")
    for l in manifest["layers"]:
        log(f"  {l['kind']:9s} {str(l['shape']):18s} {l['w_bits']}b  w {l['weight_bytes']:5d}B  "
            f"bias+scale {l['bias_bytes'] + l['mult_bytes']:4d}B")
    log("test recall: " + ", ".join(f"{g} {r:.2f}" for g, r in recall.items()))


if __name__ == "__main__":
    main()
