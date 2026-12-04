"""Run many train.py configs x seeds in parallel, then print a summary table.

    python sweep.py sweeps/s1_aug.txt --seeds 0 1 2 --parallel 8 --threads 2 --common "--channels 16 32 64 64 ..."
A config file has one run per line: "<name> <train.py args...>" (lines starting with # are skipped).
Runs land in work/runs/<sweep>/<name>_s<seed>; finished runs (metrics.json present) are skipped and
interrupted ones resume from last.pt, so a killed sweep can simply be restarted. Works on CPU or GPU (several small runs share one GPU fine).
"""
import argparse
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aieq.config import RUNS_DIR
from summarize import summarize


def read_config(path):
    """{name: [args...]} in file order."""
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, *rest = shlex.split(line)
            out[name] = rest
    return out


def run_sweep(config, seeds=(0, 1, 2), parallel=8, threads=2, common="", extra="", script="train.py"):
    """common goes before each line's args, extra after (so extra overrides, e.g. for a quick smoke test)."""
    sweep = Path(config).stem
    jobs = []
    for name, rest in read_config(config).items():
        for seed in seeds:
            run = f"{sweep}/{name}_s{seed}"
            if (RUNS_DIR / run / "metrics.json").exists():
                continue
            cmd = [sys.executable, script, *shlex.split(common), *rest, *shlex.split(extra),
                   "--seed", str(seed), "--threads", str(threads), "--run-name", run]
            if (RUNS_DIR / run / "last.pt").exists():  # interrupted earlier: continue from its last epoch
                cmd.append("--resume")
            jobs.append((run, cmd))
    print(f"[{sweep}] {len(jobs)} runs to do", flush=True)
    t0, failed = time.time(), []

    def go(job):
        run, cmd = job
        (RUNS_DIR / run).mkdir(parents=True, exist_ok=True)
        with open(RUNS_DIR / run / "stdout.log", "a") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode:
            failed.append(run)
        print(f"[{time.time() - t0:6.0f}s] {run} {'ok' if r.returncode == 0 else 'FAILED (see stdout.log)'}", flush=True)

    with ThreadPoolExecutor(parallel) as ex:
        list(ex.map(go, jobs))
    rows = summarize(sweep)
    if failed:
        raise RuntimeError(f"{len(failed)} runs failed: {failed}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--common", default="", help="extra args added to every run (before the line's args)")
    ap.add_argument("--extra", default="", help="args added after the line's args (override them)")
    ap.add_argument("--script", default="train.py", help="training script (train.py or train_song.py)")
    a = ap.parse_args()
    run_sweep(a.config, a.seeds, a.parallel, a.threads, a.common, a.extra, a.script)


if __name__ == "__main__":
    main()
