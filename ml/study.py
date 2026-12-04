"""Whole-song study: does learning from the whole song beat averaging 3 s windows, and does full-length
training data help? Runs on the cluster only (aieq/guard.py); the laptop runs `study.py dry-run`.

Data (--data):
  base   GTZAN train + the FMA 30 s clips (today's data), minus FMA artists held out for evaluation
  full   base + ~7,700 full-length FMA songs (aieq/fullsong.py)
Stages:
  win    the window CNN trained on single 3 s windows with today's recipe (60 epochs); song = mean of windows
  song   fine-tuned from the `win` model of the same data and seed (20 epochs), each example a whole song
         (16 windows spread over it, in time order); --agg win (same, just trained longer: the fair control)
         | pool | attn | gru (aieq/songnets.py). Loss: song cross-entropy + 0.5 x per-window cross-entropy.
Evaluation (song level): GTZAN val/test (30 s clips, 10 windows) and FMA full-length val/test songs (up to 40
evenly spaced windows covering the whole song). Model selection uses validation only:
score = (GTZAN val song acc + FMA-full val balanced acc) / 2.

  python ml/study.py train --stage win --data full --seed 0
  python ml/study.py train --stage song --agg attn --data full --seed 0
  python ml/study.py grid --stage win|song [--parallel 6 --threads 2]   # every run not finished yet
  python ml/study.py dry-run                                            # laptop: no fitting

Each finished run becomes ml/checkpoints/<YYYYMMDD-HHMMSS>_<win|song>_<data>-<agg>-s<seed>/ (manifest.json,
model.pt, REPORT.md, history.json, train.log, DONE) plus ml/results/runs/<run_id>.json.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parent
sys.path.insert(0, str(ML))

STUDY_RUNS = "study"            # in-progress runs: <WORK>/runs/study/<name>/
CKPT_DIR = ML / "checkpoints"
RESULTS_DIR = ML / "results"
MODEL_CFG = {"channels": [16, 32, 64, 64], "dropout": 0.3, "separable": True, "in_pool": 2}
MIX = {"base": {"gtzan": 0.25, "fma30": 0.75}, "full": {"gtzan": 0.25, "fma30": 0.25, "full": 0.5}}
SEEDS = (0, 1, 2)
STAGE_DEFAULTS = {  # today's recipe for the window stage; the s6 fine-tune recipe for the song stage
    "win": dict(epochs=60, lr=3e-3, batch=64, k=1),
    "song": dict(epochs=20, lr=1e-3, batch=128, k=16),
}
EVAL_WINDOWS = 40
PARAM_BUDGET = 12_500


def run_name(stage, agg, data, seed):
    return f"{data}-{agg}-s{seed}" if stage == "song" else f"{data}-s{seed}"


def family(stage):
    return "win" if stage == "win" else "song"


def finished(stage, name):
    return any((RESULTS_DIR / "runs").glob(f"*_{family(stage)}_{name}.json"))


# ======================================================================== data
class ClipCache:
    """GTZAN / FMA 30 s whole-clip caches (absolute dB float16)."""

    def __init__(self, X, rows, lengths, labels):
        self.X, self.rows, self.lengths, self.labels = X, rows, np.asarray(lengths), np.asarray(labels)

    def window(self, i, s):
        from aieq.fullsong import WIN
        return self.X[self.rows[i], :, s:s + WIN].astype(np.float32)


def train_sources(data):
    from aieq import fullsong
    from aieq.batches import fma_clips, gtzan_train_clips
    from aieq.config import GENRES
    from aieq.fma import FMA_DIR
    src = {"gtzan": ClipCache(*gtzan_train_clips("filtered", 42))}
    X, rows, lengths, labels = fma_clips()
    artist = {f"{s['track_id']:06d}": s["artist"] for s in json.loads((FMA_DIR / "selection.json").read_text())}
    from aieq import fullclip
    keys = json.loads(fullclip.CACHE_DIR.joinpath(f"full_fma_{X.shape[1]}.json").read_text())["keys"]
    keep = np.array([not fullsong.heldout_artist(artist[k]) for k in keys])
    src["fma30"] = ClipCache(X, rows[keep], lengths[keep], labels[keep])
    if data == "full":
        src["full"] = fullsong.FullSongs("train")
    return src


class Sampler:
    """Cycles through one source's songs in random order."""

    def __init__(self, src, rng):
        self.src, self.rng = src, rng
        self.order, self.pos = rng.permutation(len(src.lengths)), 0

    def ids(self, n):
        out = []
        while len(out) < n:
            if self.pos >= len(self.order):
                self.order, self.pos = self.rng.permutation(len(self.src.lengths)), 0
            take = self.order[self.pos:self.pos + n - len(out)]
            out += list(take); self.pos += len(take)
        return out

    def draw(self, n, k):
        """n songs x k windows (k=1: one random window per song; k>1: one random window in each of k equal
        parts of the song, so they cover it in time order). -> (n*k, F, WIN) float32 dB, labels (n,)."""
        from aieq.fullsong import WIN, normalize_windows
        ids = self.ids(n)
        out = np.empty((n * k, 128, WIN), np.float32)
        for j, i in enumerate(ids):
            L = int(self.src.lengths[i])
            edges = np.linspace(0, L - WIN, k + 1)
            for w in range(k):
                lo, hi = int(edges[w]), int(edges[w + 1]) if k > 1 else L - WIN
                out[j * k + w] = self.src.window(i, int(self.rng.integers(lo, max(lo, hi) + 1)))
        return normalize_windows(out), self.src.labels[ids]


class Batches:
    def __init__(self, data, mean, std, seed, a):
        self.rng = np.random.default_rng(seed)
        self.src = train_sources(data)
        self.samplers = {k: Sampler(v, self.rng) for k, v in self.src.items()}
        self.mix, self.mean, self.std, self.a = MIX[data], mean, std, a

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)
        for smp in self.samplers.values():
            smp.rng = self.rng

    def __call__(self, n, k):
        import torch
        import torch.nn.functional as F
        from aieq.batches import spec_augment
        names = list(self.mix)
        counts = [int(round(n * self.mix[s])) for s in names[:-1]]
        counts.append(n - sum(counts))
        parts = [self.samplers[s].draw(c, k) for s, c in zip(names, counts) if c > 0]
        x = torch.from_numpy(np.concatenate([p[0] for p in parts]))
        y = torch.from_numpy(np.concatenate([p[1] for p in parts]).astype(np.int64))
        x = ((x - self.mean) / self.std).unsqueeze(1)
        x = spec_augment(x, 1, 16, 1, 20)
        t = F.one_hot(y, 10).float()
        lam = float(self.rng.beta(0.4, 0.4))                       # mixup 0.4 (whole songs when k > 1)
        perm = torch.randperm(n)
        xs = x.view(n, k, *x.shape[1:])
        x = (lam * xs + (1 - lam) * xs[perm]).view_as(x)
        return x, y, lam * t + (1 - lam) * t[perm]


def norm_stats():
    """Mean/std of the GTZAN training windows (as train.py; identical across runs)."""
    from aieq.data import build_all_features, make_splits, split_arrays
    feats = build_all_features()
    X, _, _ = split_arrays(feats, make_splits("filtered")["train"])
    s1 = s2 = 0.0
    for i in range(0, len(X), 256):
        c = X[i:i + 256].astype(np.float64); s1 += c.sum(); s2 += (c * c).sum()
    return float(s1 / X.size), float(np.sqrt(s2 / X.size - (s1 / X.size) ** 2))


def to_codes(x):
    """Peak-normalized dB windows (multiples of 0.5 dB, 0 .. -80) -> exact uint8 codes."""
    return np.clip(np.round(-np.asarray(x, np.float32) * 2), 0, 255).astype(np.uint8)


def eval_sets():
    """{'gtzan_val', 'gtzan_test', 'full_val', 'full_test'}: dict(codes, groups [(start, end)], labels (songs,)).
    codes: (N, F, WIN) peak-normalized dB windows; float16 for GTZAN, exact uint8 codes (-0.5 dB steps) for FMA full."""
    from aieq import fullsong
    from aieq.data import build_all_features, make_splits, split_arrays
    out = {}
    feats = build_all_features()
    sp = make_splits("filtered")
    for split in ("val", "test"):
        X, y, clip = split_arrays(feats, sp[split])
        starts = np.flatnonzero(np.r_[True, clip[1:] != clip[:-1]])
        ends = np.r_[starts[1:], len(clip)]
        out[f"gtzan_{split}"] = {"codes": np.ascontiguousarray(X, np.float16),   # already peak-normalized dB
                                 "groups": list(zip(starts, ends)), "labels": y[starts]}
    songs = fullsong.load_index()
    for split in ("val", "test"):
        fs = fullsong.FullSongs(split, songs)
        if not fs.songs:
            continue
        codes, groups, n = [], [], 0
        for i in range(len(fs.songs)):
            w = fullsong.normalize_windows(np.stack([fs.window(i, s) for s in fs.eval_starts(i, EVAL_WINDOWS)]))
            codes.append(to_codes(w)); groups.append((n, n + len(w))); n += len(w)
        out[f"full_{split}"] = {"codes": np.concatenate(codes), "groups": groups, "labels": fs.labels}
    return out


# ======================================================================== evaluation
def evaluate(model, ev, mean, std, device, bs=2048):
    import torch
    import torch.nn.functional as F
    model.eval()
    codes = ev["codes_t"] if "codes_t" in ev else torch.from_numpy(ev["codes"])
    with torch.no_grad():
        def db(c):
            c = c.to(device)
            return c.float() * -0.5 if c.dtype == torch.uint8 else c.float()
        h = torch.cat([model.embed(((db(codes[i:i + bs]) - mean) / std).unsqueeze(1)) for i in range(0, len(codes), bs)])
        wpred = model.window_logits(h).argmax(1).cpu().numpy()
        probs = torch.stack([F.softmax(model.song_logits(h[s:e][None])[0], 0) for s, e in ev["groups"]]).cpu().numpy()
    y = np.asarray(ev["labels"])
    wy = np.concatenate([[y[j]] * (e - s) for j, (s, e) in enumerate(ev["groups"])])
    pred = probs.argmax(1)
    recall = {int(c): float((pred[y == c] == c).mean()) for c in np.unique(y)}
    return {"song_acc": float((pred == y).mean()), "balanced_acc": float(np.mean(list(recall.values()))),
            "window_acc": float((wpred == wy).mean()), "recall": recall, "n_songs": int(len(y))}


def val_score(m):
    parts = [m["gtzan_val"]["song_acc"]] + ([m["full_val"]["balanced_acc"]] if "full_val" in m else [])
    return float(np.mean(parts))


# ======================================================================== training
def code_version():
    h = hashlib.sha1()
    for p in sorted(list(ML.glob("*.py")) + list((ML / "aieq").glob("*.py"))):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def hardware():
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return {"gpu": gpu, "cpu_threads": torch.get_num_threads(), "host": socket.gethostname(),
            "slurm_job": os.environ.get("SLURM_JOB_ID", ""), "torch": torch.__version__, "python": platform.python_version()}


def train(a):
    from aieq.guard import require_fit
    require_fit(f"train {a.stage} run")
    import torch
    from aieq import songnets
    from aieq.batches import soft_ce
    from aieq.config import FEATURES, GENRES, RUNS_DIR

    cfg = {**STAGE_DEFAULTS[a.stage], **{k: v for k, v in vars(a).items() if k in ("epochs", "lr") and v is not None}}
    agg = a.agg if a.stage == "song" else "win"
    name = run_name(a.stage, agg, a.data, a.seed)
    if finished(a.stage, name):
        print(f"{name}: already finished"); return
    out = RUNS_DIR / STUDY_RUNS / f"{a.stage}-{name}"
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    log(f"== {a.stage} {name} | {cfg} | device {dev} | {hardware()}")
    mean, std = norm_stats()
    ev = eval_sets()
    for e in ev.values():
        e["codes_t"] = torch.from_numpy(e["codes"]).to(dev)
    log("eval sets: " + ", ".join(f"{k} {len(v['groups'])} songs / {len(v['codes'])} windows" for k, v in ev.items()))
    batches = Batches(a.data, mean, std, a.seed, a)
    log("train sources: " + ", ".join(f"{k} {len(v.lengths)} songs" for k, v in batches.src.items()))

    model = songnets.build(agg, MODEL_CFG, len(GENRES), a.gru_hidden)
    if a.stage == "song":
        init = RUNS_DIR / STUDY_RUNS / f"win-{run_name('win', 'win', a.data, a.seed)}" / "best.pt"
        if not init.exists():
            raise SystemExit(f"missing window model {init} (the win stage must finish first)")
        ck = torch.load(init, map_location="cpu", weights_only=False)
        model.cnn.load_state_dict({k[4:]: v for k, v in ck["model"].items() if k.startswith("cnn.")})
        log(f"CNN initialized from {init}")
    model.to(dev)
    desc = songnets.describe(model)
    assert desc["params_total"] <= PARAM_BUDGET, desc
    log(f"params: {desc}")

    k, n = cfg["k"], cfg["batch"] // cfg["k"]
    steps = -(-13260 // cfg["batch"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.5 * (1 + np.cos(np.pi * e / cfg["epochs"])))
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.995),
                                              use_buffers=True)
    history, start, best = [], 1, -1.0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        ema.load_state_dict(ck["ema"]); start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        batches.reseed(a.seed + 1000 * start)
        log(f"resumed after epoch {ck['epoch']}")

    def save_best(epoch, metrics):
        torch.save({"model": ema.module.state_dict(), "agg": agg, "model_cfg": MODEL_CFG, "gru_hidden": a.gru_hidden,
                    "mean": mean, "std": std, "genres": GENRES, "features": FEATURES, "epoch": epoch,
                    "val": metrics}, out / "best.pt")

    for epoch in range(start, cfg["epochs"] + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for _ in range(steps):
            x, y, t = batches(n, k)
            x, t = x.to(dev, non_blocking=True), t.to(dev)
            song, win = model(x, k)
            if agg == "win":
                loss = soft_ce(win, t.repeat_interleave(k, 0), 0.1)
            else:
                loss = soft_ce(song, t, 0.1) + 0.5 * soft_ce(win, t.repeat_interleave(k, 0), 0.1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); ema.update_parameters(model)
            tot += loss.item()
        sched.step()
        m = {s: evaluate(ema.module, ev[s], mean, std, dev) for s in ev if s.endswith("_val")}
        score = val_score(m)
        history.append({"epoch": epoch, "loss": tot / steps, "val_score": score,
                        **{f"{s}_{q}": m[s][q] for s in m for q in ("song_acc", "balanced_acc", "window_acc")}})
        if score > best:
            best = score; save_best(epoch, m)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "ema": ema.state_dict(), "epoch": epoch, "best": best, "history": history}, out / "last.pt")
        log(f"epoch {epoch:3d} | loss {tot / steps:.3f} | " + " | ".join(
            f"{s} song {m[s]['song_acc']:.3f} bal {m[s]['balanced_acc']:.3f}" for s in m)
            + f" | score {score:.3f}{' *' if score == best else ''} | {time.time() - t0:.0f}s")

    # ---- final: best (EMA) checkpoint on every split
    ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    final = {s: evaluate(model, ev[s], mean, std, dev) for s in ev}
    last = {s: evaluate(ema.module, ev[s], mean, std, dev) for s in ev}
    train_s = time.time() - t_start
    log("FINAL (best epoch %d): " % ck["epoch"] + " | ".join(
        f"{s} song {final[s]['song_acc']:.3f} bal {final[s]['balanced_acc']:.3f}" for s in final))
    (out / "history.json").write_text(json.dumps(history, indent=1))
    export(a, cfg, agg, name, out, desc, final, last, ck["epoch"], batches, train_s, history)


def dataset_info(data, batches=None):
    info = {"name": "GTZAN (fault-filtered split) + FMA 30 s clips" + (" + FMA full-length songs" if data == "full" else ""),
            "mix_per_batch": MIX[data]}
    if batches is not None:
        info["train_songs"] = {k: int(len(v.lengths)) for k, v in batches.src.items()}
        info["train_hours"] = {k: round(float(v.lengths.sum()) * 512 / 22050 / 3600, 1) for k, v in batches.src.items()}
    p = RESULTS_DIR / "data_summary.json"
    if p.exists():
        info["fma_full"] = json.loads(p.read_text())
    info["split"] = ("GTZAN: 443/197/290 songs train/val/test (artist-disjoint). FMA: by artist, 80/10/10 "
                     "train/val/test; FMA 30 s clips by val/test artists are left out of training")
    return info


def export(a, cfg, agg, name, out, desc, final, last, best_epoch, batches, train_s, history):
    from aieq.config import GENRES
    fam = family(a.stage)
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{fam}_{name}"
    arch = {"window_cnn": "depthwise-separable CNN ds16-32-64-64 on a 64x65 pooled log-mel (3 s), global mean+max "
                          "pooling, linear head", "song_part": agg, **desc,
            "gru_hidden": a.gru_hidden if agg == "gru" else None, "model_cfg": MODEL_CFG}
    metrics = {**{f"{s}_{q}": final[s][q] for s in final for q in ("song_acc", "balanced_acc", "window_acc")},
               **{f"{s}_song_acc_last": last[s]["song_acc"] for s in last},
               "val_score": val_score(final), "best_epoch": best_epoch,
               "recall": {s: {GENRES[c]: r for c, r in final[s]["recall"].items()} for s in final},
               "n_songs": {s: final[s]["n_songs"] for s in final}}
    manifest = {"run_id": run_id, "family": fam, "stage": a.stage, "agg": agg, "data": a.data, "seed": a.seed,
                "num_parameters": desc["params_total"], "architecture": arch, "dataset": dataset_info(a.data, batches),
                "training": {"time_s": round(train_s), "hardware": hardware(), "seed": a.seed, "epochs": cfg["epochs"],
                             "lr": cfg["lr"], "batch_windows": cfg["batch"], "windows_per_song": cfg["k"],
                             "recipe": "AdamW wd 1e-4, cosine, label smoothing 0.1, mixup 0.4, SpecAugment 1x16/1x20, EMA 0.995",
                             "code_version": code_version()},
                "metrics": metrics}
    tmp = CKPT_DIR / ".exporting" / run_id          # hidden parent: never listed or pulled while incomplete
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    shutil.copy(out / "best.pt", tmp / "model.pt")
    for f in ("history.json", "train.log"):
        shutil.copy(out / f, tmp / f)
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (tmp / "REPORT.md").write_text(run_report(manifest))
    subprocess.run([sys.executable, str(ML / "tools" / "validate_checkpoint.py"), "--no-done", str(tmp)], check=True)
    dest = CKPT_DIR / run_id
    tmp.rename(dest)
    (RESULTS_DIR / "runs").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "runs" / f"{run_id}.json").write_text(json.dumps(manifest, indent=1))
    (dest / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S\n"))
    print(f"exported {dest}")


def run_report(m):
    mt = m["metrics"]
    rows = "\n".join(f"| {s} | {mt[f'{s}_song_acc']:.3f} | {mt[f'{s}_balanced_acc']:.3f} | {mt[f'{s}_window_acc']:.3f} | "
                     f"{mt['n_songs'][s]} |" for s in ("gtzan_val", "gtzan_test", "full_val", "full_test") if f"{s}_song_acc" in mt)
    return f"""# {m['run_id']}

Stage `{m['stage']}`, song part `{m['agg']}`, data `{m['data']}`, seed {m['seed']}.
**{m['num_parameters']} parameters** (window CNN {m['architecture']['params_cnn']} + song part {m['architecture']['params_song']}).
Trained {m['training']['time_s'] / 60:.0f} min on {m['training']['hardware']['gpu']}; best epoch {mt['best_epoch']} of {m['training']['epochs']} (by validation).

| split | song acc | balanced acc | window acc | songs |
|---|---|---|---|---|
{rows}

Balanced accuracy = mean per-genre recall (FMA full is imbalanced). Float weights, not quantized.
"""


# ======================================================================== grid
def grid(a):
    from aieq.guard import require_fit
    require_fit("run the training grid")
    from aieq.config import RUNS_DIR
    aggs = ["win"] if a.stage == "win" else a.aggs
    todo = [(agg, d, s) for d in a.datas for agg in aggs for s in SEEDS
            if not finished(a.stage, run_name(a.stage, agg, d, s))]
    print(f"{a.stage}: {len(todo)} runs to do, {a.parallel} at a time", flush=True)
    procs, failed = [], []
    env = {**os.environ, "OMP_NUM_THREADS": str(a.threads), "MKL_NUM_THREADS": str(a.threads)}
    while todo or procs:
        while todo and len(procs) < a.parallel:
            agg, d, s = todo.pop(0)
            name = run_name(a.stage, agg, d, s)
            if a.stage == "song" and not (RUNS_DIR / STUDY_RUNS / f"win-{run_name('win', 'win', d, s)}" / "best.pt").exists():
                print(f"skip {name}: its window model is missing", flush=True); failed.append(name); continue
            logp = RUNS_DIR / STUDY_RUNS / f"{a.stage}-{name}.stdout"
            logp.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(ML / "study.py"), "train", "--stage", a.stage, "--agg", agg, "--data", d,
                   "--seed", str(s), "--threads", str(a.threads)]
            procs.append((name, subprocess.Popen(cmd, stdout=open(logp, "a"), stderr=subprocess.STDOUT, env=env)))
            print(f"start {name}", flush=True)
        time.sleep(10)
        for name, p in list(procs):
            if p.poll() is not None:
                procs.remove((name, p))
                print(f"{'done' if p.returncode == 0 else 'FAILED'} {name} (exit {p.returncode})", flush=True)
                if p.returncode:
                    failed.append(name)
    print(f"grid {a.stage} finished; failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


# ======================================================================== dry run (laptop)
def dry_run(a):
    """No fitting: builds every model, runs a synthetic batch through it, checks the streaming forms and the
    parameter budget, exports a run folder with the real exporter and validates it."""
    import torch
    from aieq import songnets
    os.environ["NO_FIT"] = "1"
    torch.manual_seed(0)
    for agg in songnets.AGGS:
        m = songnets.build(agg, MODEL_CFG).eval()
        d = songnets.describe(m)
        assert d["params_total"] <= PARAM_BUDGET, d
        x = torch.randn(2 * 5, 1, 128, 130)
        song, win = m(x, 5)
        assert song.shape == (2, 10) and win.shape == (10, 10)
        hs = m.embed(x[:5]).detach()
        diff = (m.song_logits(hs[None])[0] - m.stream_song_logits(hs)).abs().max().item()
        assert diff < 1e-4, (agg, diff)
        print(f"  {agg:5s} params {d['params_total']:6d} (song part {d['params_song']:5d}) | streaming == batch "
              f"(max diff {diff:.1e})")
    # exporter + contract, with fake metrics
    with tempfile.TemporaryDirectory() as td:
        global CKPT_DIR, RESULTS_DIR
        CKPT_DIR, RESULTS_DIR = Path(td) / "checkpoints", Path(td) / "results"
        out = Path(td) / "run"; out.mkdir()
        m = songnets.build("attn", MODEL_CFG)
        torch.save({"model": m.state_dict()}, out / "best.pt")
        (out / "history.json").write_text("[]"); (out / "train.log").write_text("dry run\n")
        fake = {"song_acc": 0.1, "balanced_acc": 0.1, "window_acc": 0.1, "recall": {0: 0.1}, "n_songs": 1}
        ev = {s: fake for s in ("gtzan_val", "gtzan_test", "full_val", "full_test")}
        ns = argparse.Namespace(stage="song", data="full", seed=0, gru_hidden=12)
        export(ns, {**STAGE_DEFAULTS["song"]}, "attn", "full-attn-s0", out, songnets.describe(m), ev, ev, 1, None, 1.0, [])
        runs = list(CKPT_DIR.glob("*_song_full-attn-s0"))
        assert len(runs) == 1 and (runs[0] / "DONE").exists() and (RESULTS_DIR / "runs" / f"{runs[0].name}.json").exists()
        print(f"  export ok: {runs[0].name} ({', '.join(sorted(p.name for p in runs[0].iterdir()))})")
    print("dry run OK (nothing was fitted)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--stage", choices=["win", "song"], required=True)
    t.add_argument("--agg", default="win")
    t.add_argument("--data", choices=["base", "full"], required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=None)
    t.add_argument("--lr", type=float, default=None)
    t.add_argument("--gru-hidden", type=int, default=12)
    t.add_argument("--threads", type=int, default=2)
    g = sub.add_parser("grid")
    g.add_argument("--stage", choices=["win", "song"], required=True)
    g.add_argument("--aggs", nargs="+", default=["win", "pool", "attn", "gru"])
    g.add_argument("--datas", nargs="+", default=["base", "full"])
    g.add_argument("--parallel", type=int, default=6)
    g.add_argument("--threads", type=int, default=2)
    sub.add_parser("dry-run")
    a = ap.parse_args()
    {"train": train, "grid": grid, "dry-run": dry_run}[a.cmd](a)


if __name__ == "__main__":
    main()
