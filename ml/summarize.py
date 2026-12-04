"""Summarize a sweep: mean +- std over seeds of val/test song accuracy.  python summarize.py <sweep>"""
import json
import sys
from collections import defaultdict

import numpy as np

from aieq.config import RUNS_DIR


def summarize(sweep, sort="val", quiet=False):
    groups = defaultdict(list)
    for m in sorted((RUNS_DIR / sweep).glob("*/metrics.json")):
        name = m.parent.name.rsplit("_s", 1)[0]
        groups[name].append(json.loads(m.read_text()))
    rows = []
    for name, ms in groups.items():
        g = lambda k: np.array([x[k] for x in ms])
        rows.append((name, len(ms), g("val_song_acc"), g("test_song_acc"), g("val_song_acc_last"), g("test_song_acc_last")))
    # rank by validation only (never test): mean of best-epoch and last-epoch val song accuracy
    key = {"val": lambda r: -(r[2].mean() + r[4].mean()), "test": lambda r: -r[3].mean()}[sort]
    rows.sort(key=key)
    if quiet:
        return rows
    f = lambda a: f"{a.mean():.3f}±{a.std():.3f}"
    print(f"\n{sweep}: mean±std over seeds (song accuracy; 'best' = epoch picked on val, 'last' = final epoch)")
    print(f"{'config':34s} n  {'val best':12s} {'test best':12s} {'val last':12s} {'test last':12s}")
    for name, n, vb, tb, vl, tl in rows:
        print(f"{name:34s} {n}  {f(vb):12s} {f(tb):12s} {f(vl):12s} {f(tl):12s}")
    return rows


if __name__ == "__main__":
    summarize(sys.argv[1], *(sys.argv[2:3]))
