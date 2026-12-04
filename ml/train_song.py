"""Train a song-level genre model: the tiny per-window CNN + a learned aggregator over the clip's windows in
time order (aieq/songmodel.py). Each training example is one clip (--clip-windows random 3 s windows, sorted in
time); the loss is song-level cross-entropy plus --aux-weight x per-window cross-entropy (keeps the CNN's own
per-window head useful and gives it a training signal per window).

    python train_song.py --agg gru --init 'work/runs/s4_lr/lr3e-3_s{seed}/best.pt' --epochs 20 --run-name x
Writes work/runs/<run>/{best.pt,last.pt,metrics.json,history.json,train.log}; metrics use the same keys as
train.py so sweep.py / summarize.py work unchanged.
"""
from aieq.guard import require_fit
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from aieq.batches import BatchMaker, add_batch_args, soft_ce
from aieq.config import FEATURES, GENRES, RUNS_DIR
from aieq.data import build_all_features, ensure_gtzan, make_splits, split_arrays
from aieq.model import GenreCNN
from aieq.songmodel import SongModel, load_song_checkpoint
from train import confusion, seed_everything


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["filtered", "random"], default="filtered")
    p.add_argument("--channels", type=int, nargs="+", default=[16, 32, 64, 64])
    p.add_argument("--separable", action="store_true")
    p.add_argument("--in-pool", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--agg", choices=["attn", "gru", "tconv"], default="gru")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--aux-weight", type=float, default=0.5, help="weight of the per-window loss")
    p.add_argument("--clip-windows", type=int, default=8)
    p.add_argument("--init", default=None, help="window-model checkpoint for the CNN ({seed} is replaced)")
    p.add_argument("--freeze-cnn", action="store_true", help="train only the aggregator (needs --init)")
    p.add_argument("--cnn-lr-mult", type=float, default=1.0, help="CNN learning rate = lr x this")
    p.add_argument("--ema", type=float, default=0.995)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=64, help="windows per step (clips x --clip-windows)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--epoch-size", type=int, default=13260, help="training windows per epoch")
    add_batch_args(p)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--run-name", required=True)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


@torch.no_grad()
def evaluate_song(model, X, y, clip, mean, std, bs=512):
    """Window accuracy (CNN head on each window) and song accuracy (aggregator over the clip's windows in order)."""
    model.eval()
    h = torch.cat([model.embed(((X[i:i + bs].float() - mean) / std).unsqueeze(1)) for i in range(0, len(X), bs)])
    wl = model.window_logits(h)
    seg_acc = float((wl.argmax(1).numpy() == y).mean())
    ids = np.unique(clip)
    probs = torch.cat([F.softmax(model.song_logits(h[torch.from_numpy(clip == c)].unsqueeze(0)), dim=1) for c in ids])
    probs = probs.numpy()
    labels = np.array([y[clip == c][0] for c in ids])
    return seg_acc, float((probs.argmax(1) == labels).mean()), probs, labels


def main():
    a = parse_args()
    require_fit('train a song model (train_song.py)')
    out_dir = RUNS_DIR / a.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "train.log", "a")

    def log(msg):
        print(msg, flush=True); log_f.write(msg + "\n"); log_f.flush()

    seed_everything(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    log(f"== song run {a.run_name} | args {vars(a)}")

    ensure_gtzan()
    feats = build_all_features(workers=a.workers)
    sp = make_splits(a.split, seed=a.seed)
    Xtr, _, _ = split_arrays(feats, sp["train"])
    Xva, yva, cva = split_arrays(feats, sp["val"])
    Xte, yte, cte = split_arrays(feats, sp["test"])
    del feats
    s1 = s2 = 0.0
    for i in range(0, len(Xtr), 256):
        c = Xtr[i:i + 256].astype(np.float64); s1 += c.sum(); s2 += (c * c).sum()
    mean, std = float(s1 / Xtr.size), float(np.sqrt(s2 / Xtr.size - (s1 / Xtr.size) ** 2))
    del Xtr
    Xva_t, Xte_t = torch.from_numpy(Xva), torch.from_numpy(Xte)

    k = a.clip_windows
    assert a.batch_size % k == 0
    batches = BatchMaker(a, mean, std, seed=a.seed)
    steps = -(-a.epoch_size // a.batch_size)

    model_cfg = {"channels": list(a.channels), "dropout": a.dropout, "separable": a.separable, "in_pool": a.in_pool}
    song_cfg = {"agg": a.agg, "hidden": a.hidden, "dropout": a.dropout}
    cnn = GenreCNN(n_classes=len(GENRES), **model_cfg)
    if a.init:
        ip = a.init.format(seed=a.seed)
        ick = torch.load(ip, map_location="cpu", weights_only=False)
        assert abs(ick["mean"] - mean) < 1e-3 and abs(ick["std"] - std) < 1e-3
        cnn.load_state_dict(ick["model"])
        log(f"CNN initialized from {ip}")
    model = SongModel(cnn, **song_cfg)
    model.cnn.to(memory_format=torch.channels_last)
    n_cnn = sum(p.numel() for p in model.cnn.parameters())
    n_agg = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("cnn."))
    log(f"params: CNN {n_cnn} + aggregator/song head {n_agg} | {a.batch_size // k} clips x {k} windows per step, "
        f"{steps} steps/epoch")

    if a.freeze_cnn:
        for p in model.cnn.parameters():
            p.requires_grad_(False)
    groups = [{"params": [p for n, p in model.named_parameters() if not n.startswith("cnn.")], "lr": a.lr}]
    if not a.freeze_cnn:
        groups.append({"params": list(model.cnn.parameters()), "lr": a.lr * a.cnn_lr_mult})
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    lr_factor = lambda e: (e + 1) / (a.warmup + 1) if e < a.warmup else \
        0.5 * (1 + np.cos(np.pi * (e - a.warmup) / max(1, a.epochs - a.warmup)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema), use_buffers=True) if a.ema > 0 else None
    eval_model = lambda: ema.module if ema is not None else model

    def checkpoint(epoch, best, history, resumable=True):
        ck = {"model": eval_model().state_dict(), "epoch": epoch, "best": best, "history": history,
              "model_cfg": model_cfg, "song_cfg": song_cfg, "genres": GENRES, "features": FEATURES,
              "mean": mean, "std": std, "split": a.split, "args": vars(a), "kind": "song"}
        if resumable:
            ck.update(train_model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                      ema=ema.state_dict() if ema is not None else None)
        return ck

    history = {"train_loss": [], "train_acc": [], "val_seg_acc": [], "val_clip_acc": []}
    start, best = 1, -1.0
    if a.resume and (out_dir / "last.pt").exists():
        ck = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["train_model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(ck["ema"])
        start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        log(f"resumed from epoch {ck['epoch']}")

    for epoch in range(start, a.epochs + 1):
        model.train()
        if a.freeze_cnn:
            model.cnn.eval()
        t0, tot, correct, n_seen = time.time(), 0.0, 0, 0
        for _ in range(steps):
            xb, yb, tb = batches.clips(a.batch_size // k, k, ordered=True)
            xb = xb.contiguous(memory_format=torch.channels_last)
            song, win = model(xb, k)
            loss = soft_ce(song, tb, a.label_smoothing)
            if a.aux_weight > 0:
                loss = loss + a.aux_weight * soft_ce(win, tb.repeat_interleave(k, 0), a.label_smoothing)
            opt.zero_grad(); loss.backward(); opt.step()
            if ema is not None:
                ema.update_parameters(model)
            tot += loss.item() * len(yb); n_seen += len(yb)
            correct += (song.argmax(1) == yb).sum().item()
        sched.step()
        vseg, vsong, _, _ = evaluate_song(eval_model(), Xva_t, yva, cva, mean, std)
        history["train_loss"].append(tot / n_seen); history["train_acc"].append(correct / n_seen)
        history["val_seg_acc"].append(vseg); history["val_clip_acc"].append(vsong)
        score = vsong + 0.01 * vseg
        improved = score > best
        if improved:
            best = score
            torch.save(checkpoint(epoch, best, history, resumable=False), out_dir / "best.pt")
        torch.save(checkpoint(epoch, best, history), out_dir / "last.pt")
        log(f"epoch {epoch:3d} | loss {history['train_loss'][-1]:.3f} | train song acc {history['train_acc'][-1]:.3f} "
            f"| val window {vseg:.3f} | val song {vsong:.3f} | {time.time() - t0:.1f}s{' *' if improved else ''}")
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))

    _, test_last, _, _ = evaluate_song(eval_model(), Xte_t, yte, cte, mean, std)
    _, val_last, _, _ = evaluate_song(eval_model(), Xva_t, yva, cva, mean, std)
    model, ck = load_song_checkpoint(out_dir / "best.pt")
    tseg, tsong, probs, labels = evaluate_song(model, Xte_t, yte, cte, mean, std)
    cm = confusion(labels, probs.argmax(1), len(GENRES))
    per_genre = {g: {"recall": float(cm[i, i] / cm[i].sum()) if cm[i].sum() else 0.0} for i, g in enumerate(GENRES)}
    metrics = {"run": a.run_name, "best_epoch": ck["epoch"], "params_cnn": n_cnn, "params_agg": n_agg,
               "val_song_acc": ck["history"]["val_clip_acc"][ck["epoch"] - 1], "test_window_acc": tseg,
               "test_song_acc": tsong, "val_song_acc_last": val_last, "test_song_acc_last": test_last,
               "args": vars(a), "confusion": cm.tolist(), "per_genre": per_genre}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log(f"TEST (best epoch {ck['epoch']}): window acc {tseg:.3f} | song acc {tsong:.3f} | last epoch: val song "
        f"{val_last:.3f} test song {test_last:.3f}")
    log("test recall: " + ", ".join(f"{g} {m['recall']:.2f}" for g, m in per_genre.items()))


if __name__ == "__main__":
    main()
