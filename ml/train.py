"""Train the AI EQ genre CNN on GTZAN (script version of ai_eq_genre.ipynb, sections 2-5).

Example:
    python train.py --split filtered --run-name baseline_filtered
Outputs go to work/runs/<run-name>/: best.pt, last.pt, history.json, metrics.json, train.log
"""
from aieq.guard import require_fit
import argparse
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aieq.batches import BatchMaker, add_batch_args, soft_ce
from aieq.config import FEATURES, GENRES, RUNS_DIR
from aieq.data import build_all_features, ensure_gtzan, make_splits, split_arrays
from aieq.model import GenreCNN, estimate_macs, load_checkpoint, peak_activation_bytes, pool_clip


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["filtered", "random"], default="filtered")
    p.add_argument("--channels", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--separable", action="store_true", help="depthwise-separable blocks (tiny models)")
    p.add_argument("--in-pool", type=int, default=1, help="average-pool the input by this factor first")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay for weights (0 = off), e.g. 0.995")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=0, help="linear LR warmup epochs before the cosine decay")
    p.add_argument("--epoch-size", type=int, default=0, help="training windows per epoch (0 = 10 per GTZAN train clip)")
    p.add_argument("--teacher", default=None, help="checkpoint to distill from")
    p.add_argument("--kd-weight", type=float, default=0.0, help="weight of the distillation loss (0..1)")
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--clip-train", choices=["none", "prob", "feat"], default="none",
                   help="train on whole clips: each example is --clip-windows random 3 s windows of one clip. "
                        "feat: pool the windows' mean/max features over the clip, then the head (song-level "
                        "global pooling); prob: loss on the mean of the windows' probabilities")
    p.add_argument("--clip-windows", type=int, default=8, help="windows per clip in clip training")
    p.add_argument("--init", default=None, help="start from this checkpoint's weights ({seed} is replaced)")
    add_batch_args(p)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    p.add_argument("--workers", type=int, default=8, help="processes for feature extraction")
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume", action="store_true", help="continue from <run>/last.pt")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def window_embeddings(model, X, mean, std, bs=512):
    model.eval()
    return torch.cat([model.embed(((X[i:i + bs].float() - mean) / std).unsqueeze(1)) for i in range(0, len(X), bs)])


def clip_mode(args):
    """How a clip's windows are combined at evaluation: 'feat' (pooled features) or 'prob' (mean probability)."""
    return "feat" if args.get("clip_train", "none") == "feat" else "prob"


@torch.no_grad()
def evaluate(model, X, y, clip, mean, std, mode="prob"):
    """Window accuracy (each 3 s window alone) and song accuracy (the clip's windows combined: mean of window
    probabilities, or for mode 'feat' the head on the clip-pooled features)."""
    h = window_embeddings(model, X, mean, std)
    probs = F.softmax(model.head_logits(h), dim=1).cpu().numpy()
    seg_acc = float((probs.argmax(1) == y).mean())
    ids = np.unique(clip)
    if mode == "feat":
        c = h.shape[1] // 2
        hc = torch.stack([torch.cat([h[clip == i, :c].mean(0), h[clip == i, c:].amax(0)]) for i in ids])
        clip_probs = F.softmax(model.head_logits(hc), dim=1).cpu().numpy()
    else:
        clip_probs = np.stack([probs[clip == i].mean(0) for i in ids])
    clip_labels = np.array([y[clip == i][0] for i in ids])
    clip_acc = float((clip_probs.argmax(1) == clip_labels).mean())
    return seg_acc, clip_acc, clip_probs, clip_labels


def clip_outputs(model, x, k, mode):
    """Training outputs for n clips x k windows: (clip logits, False) for 'feat', or (log of the mean window
    probability, True) for 'prob'."""
    h = model.embed(x)
    if mode == "feat":
        return model.head_logits(pool_clip(h, k)), False
    lp = F.log_softmax(model.head_logits(h), dim=1).view(-1, k, len(GENRES))
    return torch.logsumexp(lp, dim=1) - math.log(k), True


def confusion(labels, preds, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    return cm


def main():
    args = parse_args()
    require_fit('train a window model (train.py)')
    run = args.run_name or f"cnn{'-'.join(map(str, args.channels))}_{args.split}_s{args.seed}"
    out_dir = RUNS_DIR / run
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "train.log", "a")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n"); log_f.flush()

    seed_everything(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"== run {run} | device {device} | args {vars(args)}")

    # ---- data
    ensure_gtzan()
    t0 = time.time()
    feats = build_all_features(workers=args.workers)
    splits = make_splits(args.split, seed=args.seed)
    Xtr, ytr, ctr = split_arrays(feats, splits["train"])
    Xva, yva, cva = split_arrays(feats, splits["val"])
    Xte, yte, cte = split_arrays(feats, splits["test"])
    del feats  # split arrays are copies; drop the full dict (~0.3 GB per process)
    # mean/std in chunks: avoids a float32 copy of the training set (several runs share one machine's RAM)
    s1 = s2 = 0.0
    for i in range(0, len(Xtr), 256):
        c = Xtr[i:i + 256].astype(np.float64)
        s1 += c.sum(); s2 += (c * c).sum()
    n = Xtr.size
    mean = float(s1 / n)
    std = float(np.sqrt(s2 / n - (s1 / n) ** 2))
    log(f"features ready in {time.time() - t0:.0f}s | train {Xtr.shape} val {Xva.shape} test {Xte.shape} "
        f"| clips {len(np.unique(ctr))}/{len(np.unique(cva))}/{len(np.unique(cte))} | mean {mean:.2f} std {std:.2f}")

    # Whole dataset fits on the GPU in fp16 (~0.3 GB), so batches are just index lookups.
    to_dev = lambda a: torch.from_numpy(a).to(device)
    Xva_t, Xte_t = to_dev(Xva), to_dev(Xte)
    batches = BatchMaker(args, mean, std, seed=args.seed)
    epoch_size = args.epoch_size or 10 * batches.n_gtzan
    steps = -(-epoch_size // args.batch_size)
    log(f"training windows/epoch {epoch_size} ({steps} steps) | GTZAN train clips {batches.n_gtzan} | FMA clips "
        f"{len(batches.fma.rows) if batches.fma else 0} (batch fraction {args.fma_frac})")
    clip_train = args.clip_train != "none"
    emode = clip_mode(vars(args))
    if clip_train:
        assert args.batch_size % args.clip_windows == 0 and not args.teacher, "clip training: batch = clips x windows"
        log(f"clip training ({args.clip_train}): {args.batch_size // args.clip_windows} clips x "
            f"{args.clip_windows} windows per step")
    teacher = None
    if args.teacher:
        teacher, tck = load_checkpoint(args.teacher, device)
        for q in teacher.parameters():
            q.requires_grad_(False)
        assert abs(tck["mean"] - mean) < 1e-3 and abs(tck["std"] - std) < 1e-3, "teacher normalization differs"
        log(f"teacher {args.teacher} ({sum(q.numel() for q in teacher.parameters())} params), "
            f"kd weight {args.kd_weight}, T {args.kd_temp}")

    # ---- model
    model_cfg = {"channels": list(args.channels), "dropout": args.dropout, "separable": args.separable,
                 "in_pool": args.in_pool}
    model = GenreCNN(n_classes=len(GENRES), **model_cfg).to(device)
    cl = torch.channels_last if device.type == "cpu" else torch.contiguous_format  # 1.6x faster on CPU
    model = model.to(memory_format=cl)
    if args.init:
        ip = args.init.format(seed=args.seed)
        ick = torch.load(ip, map_location=device, weights_only=False)
        assert abs(ick["mean"] - mean) < 1e-3 and abs(ick["std"] - std) < 1e-3, "init normalization differs"
        model.load_state_dict(ick["model"])
        log(f"initialized from {ip}")
    n_params = sum(p.numel() for p in model.parameters())
    frames = Xtr.shape[2]
    del Xtr, ytr  # training batches come from the whole-clip cache (BatchMaker)
    n_mels_in, frames_in = FEATURES["n_mels"] // args.in_pool, frames // args.in_pool
    macs = estimate_macs(args.channels, n_mels_in, frames_in, len(GENRES), args.separable)
    log(f"model: {n_params / 1e6:.3f}M params ({n_params * 4 / 1e6:.2f} MB fp32, {n_params / 1e6:.2f} MB int8) "
        f"| {macs / 1e6:.0f}M MACs/window | peak activations "
        f"{peak_activation_bytes(args.channels, n_mels_in, frames_in) / 1e6:.2f} MB fp32")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    def lr_factor(e):  # e = epochs completed
        if e < args.warmup:
            return (e + 1) / (args.warmup + 1)
        return 0.5 * (1 + np.cos(np.pi * (e - args.warmup) / max(1, args.epochs - args.warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    # Optional EMA of the weights (and BN stats): smooths the very noisy epoch-to-epoch val accuracy.
    ema = (torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema), use_buffers=True)
        if args.ema > 0 else None)
    eval_model = lambda: ema.module if ema is not None else model

    def checkpoint(epoch, best, bad_epochs, history, resumable=True):
        # "model" holds the weights used for evaluation (the EMA ones when --ema is on).
        ck = {"model": eval_model().state_dict(), "epoch": epoch, "best": best, "bad_epochs": bad_epochs,
              "history": history, "model_cfg": model_cfg, "genres": GENRES, "features": FEATURES,
              "mean": mean, "std": std, "split": args.split, "args": vars(args)}
        if resumable:  # optimizer state is ~2x the weights; only last.pt needs it
            ck.update(train_model=model.state_dict(), optimizer=optimizer.state_dict(),
                      scheduler=scheduler.state_dict(), ema=ema.state_dict() if ema is not None else None)
        return ck

    history = {"train_loss": [], "train_acc": [], "val_seg_acc": [], "val_clip_acc": []}
    start, best, bad_epochs = 1, -1.0, 0
    if args.resume and (out_dir / "last.pt").exists():
        ck = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck.get("train_model", ck["model"])); optimizer.load_state_dict(ck["optimizer"])
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(ck["ema"])
        scheduler.load_state_dict(ck["scheduler"])
        start, best, bad_epochs, history = ck["epoch"] + 1, ck["best"], ck["bad_epochs"], ck["history"]
        log(f"resumed from epoch {ck['epoch']}")

    # ---- train
    for epoch in range(start, args.epochs + 1):
        if bad_epochs >= args.patience:
            break
        model.train()
        t0, total_loss, correct = time.time(), 0.0, 0
        n_seen = 0
        for _ in range(steps):
            if clip_train:
                k = args.clip_windows
                xb, yb, tb = batches.clips(args.batch_size // k, k)
                xb, yb, tb = xb.to(device).contiguous(memory_format=cl), yb.to(device), tb.to(device)
                logits, is_lp = clip_outputs(model, xb, k, args.clip_train)
                loss = soft_ce(logits, tb, args.label_smoothing, log_probs=is_lp)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)
                total_loss += loss.item() * len(yb); n_seen += len(yb)
                correct += (logits.argmax(1) == yb).sum().item()
                continue
            xb, yb, tb = batches(args.batch_size)
            xb, yb, tb = xb.to(device).contiguous(memory_format=cl), yb.to(device), tb.to(device)
            logits = model(xb)
            loss = soft_ce(logits, tb, args.label_smoothing)
            if teacher is not None and args.kd_weight > 0:
                T = args.kd_temp
                with torch.no_grad():
                    pt = F.softmax(teacher(xb) / T, dim=1)
                kd = F.kl_div(F.log_softmax(logits / T, dim=1), pt, reduction="batchmean") * T * T
                loss = (1 - args.kd_weight) * loss + args.kd_weight * kd
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            if ema is not None:
                ema.update_parameters(model)
            total_loss += loss.item() * len(yb); n_seen += len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
        scheduler.step()

        val_seg, val_clip, _, _ = evaluate(eval_model(), Xva_t, yva, cva, mean, std, emode)
        history["train_loss"].append(total_loss / n_seen)
        history["train_acc"].append(correct / n_seen)
        history["val_seg_acc"].append(val_seg); history["val_clip_acc"].append(val_clip)

        score = val_clip + 0.01 * val_seg  # song accuracy first, window accuracy breaks ties
        improved = score > best
        if improved:
            best, bad_epochs = score, 0
            torch.save(checkpoint(epoch, best, bad_epochs, history, resumable=False), out_dir / "best.pt")
        else:
            bad_epochs += 1
        torch.save(checkpoint(epoch, best, bad_epochs, history), out_dir / "last.pt")
        log(f"epoch {epoch:3d} | loss {history['train_loss'][-1]:.3f} | train acc {history['train_acc'][-1]:.3f} "
            f"| val window {val_seg:.3f} | val song {val_clip:.3f} | {time.time() - t0:.1f}s{' *' if improved else ''}")
    if bad_epochs >= args.patience:
        log(f"early stopping (no val improvement for {args.patience} epochs)")
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))

    # ---- test the last epoch too (shows how much picking the best epoch on a noisy val set flatters)
    last_model = eval_model()
    _, test_clip_last, _, _ = evaluate(last_model, Xte_t, yte, cte, mean, std, emode)
    _, val_clip_last, _, _ = evaluate(last_model, Xva_t, yva, cva, mean, std, emode)
    # ---- test with the best checkpoint
    model, ck = load_checkpoint(out_dir / "best.pt", device)
    test_seg, test_clip, test_probs, test_labels = evaluate(model, Xte_t, yte, cte, mean, std, emode)
    cm = confusion(test_labels, test_probs.argmax(1), len(GENRES))
    per_genre = {}
    for gi, g in enumerate(GENRES):
        tp = cm[gi, gi]
        per_genre[g] = {"precision": float(tp / cm[:, gi].sum()) if cm[:, gi].sum() else 0.0,
                        "recall": float(tp / cm[gi].sum()) if cm[gi].sum() else 0.0}
    metrics = {"run": run, "split": args.split, "best_epoch": ck["epoch"], "params": n_params, "macs": macs,
               "val_song_acc": ck["history"]["val_clip_acc"][ck["epoch"] - 1],
               "test_window_acc": test_seg, "test_song_acc": test_clip, "test_songs": len(test_labels),
               "val_song_acc_last": val_clip_last, "test_song_acc_last": test_clip_last, "args": vars(args),
               "confusion": cm.tolist(), "per_genre": per_genre}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log(f"TEST (best epoch {ck['epoch']}): window acc {test_seg:.3f} | song acc {test_clip:.3f} "
        f"({len(test_labels)} songs) | last epoch: val song {val_clip_last:.3f} test song {test_clip_last:.3f}")
    log("genre       precision recall")
    for g, m in per_genre.items():
        log(f"{g:10s} {m['precision']:9.2f} {m['recall']:6.2f}")
    log(f"checkpoint: {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
