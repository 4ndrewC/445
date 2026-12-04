"""Round 2: controlled experiments around the best stage-1 recipe, one change at a time, 3 seeds each, VALIDATION ONLY.
Separate files from search.py (results/search2/), so a pending search_final job is not affected.

  python ml/search2.py list | run --shard I --of N | report
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parent
sys.path.insert(0, str(ML))
import search  # noqa: E402
from aieq import archs  # noqa: E402

OUT = ML / "results" / "search2"
CENTER = dict(search.BASE, arch="ds16-32-64-64", mix=(0.25, 0.75, 0.0), balance=1.0, kd=0.5, kd_t=1.0, lr=5e-3, epochs=200,
              batch=64, mixup=0.0, smooth=0.1, max_f=8, max_t=0, filter_db=8.0, mixstyle=0.4)
SEEDS = (20, 21, 22)
CHANGES = {
    "center": {}, "reference recipe": search.REFERENCE,
    "kd 0": dict(kd=0.0), "kd 0.8": dict(kd=0.8), "kd 0.95": dict(kd=0.95), "kd 0.5 T2": dict(kd_t=2.0),
    "lr 3e-3": dict(lr=3e-3), "lr 8e-3": dict(lr=8e-3), "lr 1.2e-2": dict(lr=1.2e-2),
    "epochs 100": dict(epochs=100), "epochs 400": dict(epochs=400), "epochs 800": dict(epochs=800),
    "no mixstyle": dict(mixstyle=0.0), "mixstyle 0.8": dict(mixstyle=0.8),
    "no random EQ": dict(filter_db=0.0), "random EQ 12": dict(filter_db=12.0),
    "no mixstyle, no EQ": dict(mixstyle=0.0, filter_db=0.0),
    "mixup 0.2": dict(mixup=0.2), "mixup 0.4": dict(mixup=0.4),
    "specaug 16/20": dict(max_f=16, max_t=20), "specaug off": dict(max_f=0), "no smoothing": dict(smooth=0.0),
    "batch 128": dict(batch=128), "batch 256": dict(batch=256), "wd 1e-2": dict(wd=1e-2), "ema 0.999": dict(ema=0.999),
    "balance 0.5": dict(balance=0.5), "mix .4/.1/.5 full songs": dict(mix=(0.4, 0.1, 0.5)),
    "mix .25/.25/.5 full songs": dict(mix=(0.25, 0.25, 0.5)), "mix .5/.5/0": dict(mix=(0.5, 0.5, 0.0)),
    **{f"arch {a}": dict(arch=a) for a in archs.CANDIDATES if a != "ds16-32-64-64"},
}


def configs():
    """[(name, cfg)] round-robin by seed, so every change gets seed 1 before any gets seed 2."""
    return [(n, {**CENTER, **c, "seed": s}) for s in SEEDS for n, c in CHANGES.items()]


def run(a):
    from aieq.guard import require_fit
    require_fit("run the round-2 search")
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(n, c) for i, (n, c) in enumerate(configs()) if i % a.of == a.shard and not (OUT / f"{search.key(c)}.json").exists()]
    print(f"shard {a.shard}/{a.of}: {len(todo)} runs", flush=True)
    D, bad = search.Data(search.device()), 0
    for n, c in todo:
        try:
            rec, net = search.train_one(c, D)
            import torch
            d = ML / "work" / "runs" / "search2"; d.mkdir(parents=True, exist_ok=True)
            torch.save({"model": net.state_dict(), "cfg": c, "mean": D.mean, "std": D.std}, d / f"{rec['key']}.pt")
            (OUT / f"{rec['key']}.json").write_text(json.dumps({**rec, "name": n}))
            print(f"{n:28s} seed {c['seed']} val {rec['val_score']:.4f} ({rec['minutes']} min)", flush=True)
        except Exception as e:
            bad += 1; print(f"FAILED {n}: {type(e).__name__}: {e}", flush=True)
    sys.exit(1 if bad and bad == len(todo) else 0)


def report(a=None):
    by = {}
    for p in OUT.glob("*.json"):
        r = json.loads(p.read_text()); by.setdefault(r["name"], {})[r["cfg"]["seed"]] = r
    if "center" not in by:
        print("no results yet"); return
    c0 = by["center"]
    L = ["# Round 2: one change at a time around the best stage-1 recipe", "",
         "Validation only. Mean ± sample sd over seeds; difference to `center` is paired by seed.", "",
         "| change | seeds | val score | vs center (per seed) | GTZAN val | FMA val bal | params |", "|---|---|---|---|---|---|---|"]
    for n in sorted(by, key=lambda n: -np.mean([r["val_score"] for r in by[n].values()])):
        g = by[n]; v = [r["val_score"] for r in g.values()]
        d = [g[s]["val_score"] - c0[s]["val_score"] for s in g if s in c0]
        L.append(f"| {n} | {len(v)} | {np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f} | {np.mean(d):+.3f} ({', '.join(f'{x:+.3f}' for x in d)}) | "
                 f"{np.mean([r['val']['gtzan_val']['acc'] for r in g.values()]):.3f} | {np.mean([r['val']['full_val']['bal'] for r in g.values()]):.3f} | {list(g.values())[0]['params']} |")
    (ML / "results" / "SEARCH2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "run", "report"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "list":
        C = configs(); print(len(CHANGES), "settings,", len(C), "runs, epochs", sum(c["epochs"] for _, c in C), "unique", len({search.key(c) for _, c in C}))
    else:
        {"run": run, "report": report}[a.cmd](a)
