"""Broad search for the best genre model that fits the STM32 (cluster only; see RUNBOOK "Search").

  python ml/search.py list                         the configurations
  python ml/search.py run --shard I --of N         stage 1: this shard's configs, 1 seed, VALIDATION ONLY
  python ml/search.py final [--top 6]              stage 2: best configs by validation + the reference recipe, new seeds,
                                                   then song-level fine-tunes; the winner is chosen by mean VALIDATION
                                                   score, and only then are the test sets evaluated
  python ml/search.py report                       results/SEARCH.md

Selection score: (GTZAN val song acc + FMA full-length val balanced acc) / 2, songs scored by averaging windows.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parent
sys.path.insert(0, str(ML))
import study  # noqa: E402
from aieq import archs  # noqa: E402

OUT = ML / "results" / "search"
BASE = dict(arch="ds16-32-64-64", mix=(0.25, 0.25, 0.5), balance=1.0, kd=0.0, kd_t=2.0, lr=3e-3, wd=1e-4, epochs=60,
            batch=64, mixup=0.4, smooth=0.1, max_f=16, max_t=20, filter_db=0.0, mixstyle=0.0, ema=0.995, seed=0,
            agg="win", song_epochs=0)
REFERENCE = {**BASE, "mix": (0.25, 0.75, 0.0), "balance": 0.0}       # today's recipe and data
FINAL_SEEDS = (10, 11, 12, 13, 14)


def key(c):
    return hashlib.sha1(json.dumps({k: c[k] for k in sorted(c)}, sort_keys=True).encode()).hexdigest()[:10]


def group(c):
    return key({k: v for k, v in c.items() if k != "seed"})


def configs():
    """Stage-1 grid: first the data/teacher/architecture questions on their own, then random combinations."""
    out = [REFERENCE]
    add = lambda **kw: out.append({**BASE, **kw})
    for bal in (0.0, 0.5, 1.0):                                         # fixes the sampling flaw of the first study
        for mix in ((0.25, 0.75, 0.0), (0.25, 0.25, 0.5), (0.4, 0.2, 0.4), (0.15, 0.15, 0.7), (0.5, 0.5, 0.0)):
            add(mix=mix, balance=bal)
    for kd in (0.5, 0.8, 0.95):                                         # distillation
        for t in (1.0, 2.0, 4.0):
            for mix in ((0.25, 0.75, 0.0), (0.25, 0.25, 0.5)):
                add(kd=kd, kd_t=t, mix=mix)
    for arch in archs.CANDIDATES:                                       # architectures, with and without the teacher
        for kd in (0.0, 0.8):
            for ep in (60, 150):
                add(arch=arch, kd=kd, epochs=ep)
    rng = np.random.default_rng(0)
    ch = lambda *v: v[int(rng.integers(len(v)))]
    for _ in range(120):
        add(arch=ch(*archs.CANDIDATES), kd=ch(0.0, 0.5, 0.8, 0.95), kd_t=ch(1.0, 2.0, 3.0), balance=ch(0.5, 1.0),
            mix=ch((0.25, 0.75, 0.0), (0.25, 0.25, 0.5), (0.4, 0.2, 0.4), (0.4, 0.1, 0.5), (0.15, 0.15, 0.7)),
            lr=ch(1.5e-3, 3e-3, 5e-3), epochs=ch(100, 200), mixup=ch(0.0, 0.2, 0.4), smooth=ch(0.0, 0.1),
            max_f=ch(0, 8, 16), max_t=ch(0, 20, 40), filter_db=ch(0.0, 4.0, 8.0), mixstyle=ch(0.0, 0.4), batch=ch(64, 128))
    seen, uniq = set(), []
    for c in out:
        if key(c) not in seen and archs.fits(archs.CANDIDATES[c["arch"]]):
            seen.add(key(c)); uniq.append(c)
    return uniq


# ------------------------------------------------------------------------------------------------ evaluation
def evaluate(net, ev, mean, std, device):
    import torch
    net.eval()
    codes = ev["codes_t"]
    with torch.no_grad():
        db = lambda c: c.float() * -0.5 if c.dtype == torch.uint8 else c.float()
        h = torch.cat([net.embed(((db(codes[i:i + 2048].to(device)) - mean) / std).unsqueeze(1)) for i in range(0, len(codes), 2048)])
        probs = torch.stack([torch.softmax(net.song_logits(h[s:e][None])[0], 0) for s, e in ev["groups"]]).cpu().numpy()
    y = np.asarray(ev["labels"]); p = probs.argmax(1)
    return {"acc": float((p == y).mean()), "bal": float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)])), "probs": probs, "y": y}


class Data:
    def __init__(self, device):
        import torch
        from aieq import gpudata
        self.device = device
        self.mean, self.std = study.norm_stats()
        self.ev = study.eval_sets()
        for e in self.ev.values():
            e["codes_t"] = torch.from_numpy(e["codes"]).to(device)
        self.songs = gpudata.load_train(device)
        from teacher import tdir
        f = tdir() / "logits.npz"
        if f.exists():
            d = np.load(f); self.songs.attach_teacher(d["ids"], d["logits"])
        print(f"data: {len(self.songs.ids)} songs, {self.songs.X.numel() / 1e9:.1f} GB, teacher {'yes' if f.exists() else 'NO'}", flush=True)


def train_one(cfg, D, test=False):
    """Train one configuration; returns a record (validation metrics; test metrics and per-song probabilities only if test)."""
    from aieq.guard import require_fit
    require_fit("train a search run")
    import torch
    import torch.nn.functional as F
    from aieq import gpudata, songnets
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    if cfg["kd"] > 0 and D.songs.teacher is None:
        raise RuntimeError("distillation config but no teacher logits")
    dev, t0 = D.device, time.time()
    net = songnets.SongNet(archs.build_window(archs.CANDIDATES[cfg["arch"]]), agg=cfg["agg"]).to(dev)
    assert archs.n_params(net) <= archs.PARAM_BUDGET
    bt = gpudata.Batcher(D.songs, cfg, D.mean, D.std)

    def ce(logits, hard, soft):
        hard = hard * (1 - cfg["smooth"]) + cfg["smooth"] / 10
        l = -(hard * F.log_softmax(logits, 1)).sum(1).mean()
        if cfg["kd"] > 0:
            T = cfg["kd_t"]
            l = (1 - cfg["kd"]) * l + cfg["kd"] * T * T * -(soft * F.log_softmax(logits / T, 1)).sum(1).mean()
        return l

    best, state, hist = -1.0, None, []
    for phase, (epochs, lr, k, bs) in enumerate(((cfg["epochs"], cfg["lr"], 1, cfg["batch"]), (cfg["song_epochs"], cfg["lr"] / 3, 16, 128))):
        if epochs == 0:
            continue
        if phase == 1:                                                  # song fine-tune starts from the best window model
            net.load_state_dict(state); best = -1.0
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg["wd"])
        steps = 13260 // bs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps, pct_start=0.05)
        ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg["ema"]), use_buffers=True)
        every = max(1, epochs // 20)
        for ep in range(1, epochs + 1):
            net.train()
            for _ in range(steps):
                x, hard, soft = bt(bs // k, k)
                song, win = net(x, k)
                loss = ce(win, hard.repeat_interleave(k, 0), soft.repeat_interleave(k, 0))
                if phase == 1 and cfg["agg"] != "win":
                    loss = ce(song, hard, soft) + 0.5 * loss
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); ema.update_parameters(net)
            if ep % every == 0 or ep == epochs:
                # phase 0 is always scored by averaging windows, whatever song part follows
                agg, ema.module.agg = ema.module.agg, ("win" if phase == 0 else ema.module.agg)
                v = {s: evaluate(ema.module, D.ev[s], D.mean, D.std, dev) for s in ("gtzan_val", "full_val")}
                ema.module.agg = agg
                sc = (v["gtzan_val"]["acc"] + v["full_val"]["bal"]) / 2
                hist.append([phase, ep, round(sc, 4)])
                if sc > best:
                    best, state = sc, {n: t.detach().clone() for n, t in ema.module.state_dict().items()}
                    val = {s: {q: v[s][q] for q in ("acc", "bal")} for s in v}
    net.load_state_dict(state)
    rec = {"cfg": cfg, "key": key(cfg), "group": group(cfg), "params": archs.n_params(net), "ram": archs.device_ram(archs.CANDIDATES[cfg["arch"]]),
           "val_score": best, "val": val, "minutes": round((time.time() - t0) / 60, 2), "history": hist}
    if test:
        t = {s: evaluate(net, D.ev[s], D.mean, D.std, dev) for s in ("gtzan_test", "full_test")}
        rec["test"] = {s: {q: t[s][q] for q in ("acc", "bal")} for s in t}
        rec["_pred"] = {s: t[s]["probs"] for s in t}; rec["_y"] = {s: t[s]["y"] for s in t}
    return rec, net


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(a):
    from aieq.guard import require_fit
    require_fit("run the search")
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [c for i, c in enumerate(configs()) if i % a.of == a.shard and not (OUT / f"s1_{key(c)}.json").exists()]
    print(f"shard {a.shard}/{a.of}: {len(todo)} configs", flush=True)
    D, bad = Data(device()), 0
    for c in todo:
        try:
            rec, _ = train_one(c, D)
            (OUT / f"s1_{rec['key']}.json").write_text(json.dumps(rec))
            print(f"{rec['key']} {c['arch']:18s} kd {c['kd']} bal {c['balance']} mix {c['mix']} val {rec['val_score']:.4f} ({rec['minutes']} min)", flush=True)
        except Exception as e:
            bad += 1; print(f"FAILED {key(c)}: {type(e).__name__}: {e}", flush=True)
    print(f"shard {a.shard} finished, {bad} failed")
    sys.exit(1 if bad and bad == len(todo) else 0)


def smoke(a):
    """Every code path once, for real but tiny (1 epoch): plain, distilled with a fake teacher, BC-ResNet, song fine-tune."""
    from aieq.guard import require_fit
    require_fit("run the search smoke test")
    import torch
    D = Data(device())
    if D.songs.teacher is None:
        D.songs.attach_teacher(D.songs.ids, np.random.default_rng(0).normal(size=(len(D.songs.ids), 10)).astype(np.float32))
    for c in (dict(epochs=2), dict(epochs=2, arch="bc1", kd=0.8, filter_db=4.0, mixstyle=1.0), dict(epochs=1, agg="attn", song_epochs=1),
              dict(epochs=1, agg="pool", song_epochs=1, arch="bc1.25")):
        rec, net = train_one({**BASE, **c}, D, test=True)
        assert np.isfinite(rec["val_score"]) and rec["_pred"]["gtzan_test"].shape == (290, 10)
        print(f"smoke ok {c}: val {rec['val_score']:.3f}, {rec['minutes']} min for {c['epochs']} epochs, gpu {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


def s1_records():
    return sorted((json.loads(p.read_text()) for p in OUT.glob("s1_*.json")), key=lambda r: -r["val_score"])


def final(a):
    """Retrain the top configs with fresh seeds (their stage-1 score is optimistic), try song parts on the best three,
    pick by mean validation score, evaluate the winner and the reference on test."""
    from aieq.guard import require_fit
    require_fit("run the final stage")
    import torch
    D = Data(device())
    ref = {**REFERENCE}
    top = [r["cfg"] for r in s1_records() if r["group"] != group(ref)][:a.top]
    runs = {}

    def trained(cfg, seed):
        c = {**cfg, "seed": seed}
        f = OUT / f"fin_{key(c)}.json"
        if not f.exists():
            rec, net = train_one(c, D, test=True)
            np.savez(OUT / f"fin_{rec['key']}_pred.npz", **{f"{s}_p": v for s, v in rec.pop("_pred").items()},
                     **{f"{s}_y": v for s, v in rec.pop("_y").items()})
            d = study.ML / "work" / "runs" / "search"; d.mkdir(parents=True, exist_ok=True)
            torch.save({"model": net.state_dict(), "cfg": c, "mean": D.mean, "std": D.std}, d / f"fin_{rec['key']}.pt")
            f.write_text(json.dumps(rec))
        return json.loads(f.read_text())
    def mean_val(cfg):
        rs = [trained(cfg, s) for s in FINAL_SEEDS]
        runs[group(cfg)] = rs
        m = float(np.mean([r["val_score"] for r in rs]))
        print(f"{group(cfg)} {cfg['arch']} agg {cfg['agg']} kd {cfg['kd']} mean val {m:.4f}", flush=True)
        return m
    scored = [(mean_val(c), c) for c in [ref] + top]
    best3 = [c for _, c in sorted((x for x in scored if x[1] is not ref), key=lambda x: -x[0])[:3]]
    for c in best3:
        for agg in ("win", "attn", "pool"):
            cc = {**c, "agg": agg, "song_epochs": 20}
            scored.append((mean_val(cc), cc))
    win = max(scored, key=lambda x: x[0])
    out = {"winner": win[1], "winner_group": group(win[1]), "reference_group": group(ref),
           "table": [{"group": group(c), "cfg": c, "mean_val": m, "keys": [r["key"] for r in runs[group(c)]]} for m, c in sorted(scored, key=lambda x: -x[0])]}
    (OUT / "final.json").write_text(json.dumps(out, indent=1))
    report(a)


def paired(ref, win, s, n_boot=2000):
    """Accuracy difference (winner - reference), seeds averaged, with a bootstrap over test songs."""
    P = lambda ks: np.stack([np.load(OUT / f"fin_{k}_pred.npz")[f"{s}_p"].argmax(1) for k in ks])
    y = np.load(OUT / f"fin_{ref[0]}_pred.npz")[f"{s}_y"]
    d = (P(win) == y).mean(0) - (P(ref) == y).mean(0)
    rng = np.random.default_rng(0)
    b = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(n_boot)]
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def report(a=None):
    R = s1_records()
    if not R:
        print("no search results yet"); return
    L = ["# Search results", "", f"{len(R)} stage-1 runs (one seed each, validation only). Generated by `ml/search.py report`.", "",
         "## Stage 1: top 25 by validation (optimistic: best of many)", "",
         "| val score | GTZAN val | FMA val bal | arch | params | RAM est. | kd (T) | mix | balance | epochs | lr | augment |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R[:25]:
        c = r["cfg"]
        L.append(f"| {r['val_score']:.3f} | {r['val']['gtzan_val']['acc']:.3f} | {r['val']['full_val']['bal']:.3f} | {c['arch']} | {r['params']} | {r['ram']} | "
                 f"{c['kd']} ({c['kd_t']}) | {c['mix']} | {c['balance']} | {c['epochs']} | {c['lr']} | mixup {c['mixup']} filt {c['filter_db']} fms {c['mixstyle']} |")
    f = OUT / "final.json"
    if f.exists():
        F_ = json.loads(f.read_text())
        rec = lambda ks: [json.loads((OUT / f"fin_{k}.json").read_text()) for k in ks]
        L += ["", f"## Final: {len(FINAL_SEEDS)} fresh seeds each, sorted by validation (winner = first row)", "",
              "| config | song part | params | mean val |", "|---|---|---|---|"]
        for t in F_["table"]:
            c = t["cfg"]
            L.append(f"| {t['group']} {c['arch']} kd {c['kd']} mix {c['mix']} bal {c['balance']}{' (reference recipe)' if t['group'] == F_['reference_group'] else ''} "
                     f"| {c['agg']}{'+ft' if c['song_epochs'] else ''} | {rec(t['keys'][:1])[0]['params']} | {t['mean_val']:.4f} |")
        tab = {t["group"]: t["keys"] for t in F_["table"]}
        w, rf = tab[F_["winner_group"]], tab[F_["reference_group"]]
        L += ["", "## Test, winner vs reference recipe only", "", "| split | reference | winner | difference (95 % bootstrap over songs) |", "|---|---|---|---|"]
        for s in ("gtzan_test", "full_test"):
            ms = lambda ks, q: (lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}")([x["test"][s][q] for x in rec(ks)])
            d, lo, hi = paired(rf, w, s)
            L.append(f"| {s} accuracy | {ms(rf, 'acc')} | {ms(w, 'acc')} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
            L.append(f"| {s} balanced | {ms(rf, 'bal')} | {ms(w, 'bal')} | |")
        L += ["", "Float weights, not quantized. RAM is an estimate from the streaming buffers, not measured on the board."]
    (ML / "results" / "SEARCH.md").write_text("\n".join(L) + "\n")
    print("wrote", ML / "results" / "SEARCH.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "smoke", "run", "final", "report"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--top", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "list":
        C = configs()
        print(len(C), "configs; epochs total", sum(c["epochs"] for c in C))
    else:
        {"smoke": smoke, "run": run, "final": final, "report": report}[a.cmd](a)
