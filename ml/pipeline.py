"""End-to-end training + tuning pipeline for the tiny ESP32 genre model (ds16-32-64-64, ~10K params).

    python pipeline.py all                 # every stage below, in order (skips finished work)
    python pipeline.py setup s2 teacher    # just some stages
    python pipeline.py all --quick         # smoke test: 2 short epochs, 1 seed, separate run folders

Stages (results in work/runs/<sweep>/, logs in work/logs/pipeline.log):
  setup    download GTZAN (1.2 GB) + the chosen FMA tracks (4.2 GB, range requests), build feature caches
  s1       augmentation ablation on GTZAN only (optional; tiny model gains <=1 pt from augmentation)
  s2       FMA extra data: fraction of each batch drawn from FMA (0 / 0.25 / 0.5 / 0.75)
  teacher  393K-param CNN trained on GTZAN + FMA, used for distillation
  s3       distillation (KD weight / temperature) on top of the best s2 recipe
  s4       learning rate / weight decay / dropout / length on top of the best s3 recipe
  final    quantize every seed of the best recipe (4-bit pointwise, 8-bit depthwise/first, 4-bit head) and
           write work/runs/final/summary.json + the deployable model.bin/model.h of the best-val seed
Selection between configs always uses validation accuracy (mean of best-epoch and last-epoch val song
accuracy over seeds), never the test set. Test numbers are reported only.
"""
import argparse
import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from aieq.config import RUNS_DIR, WORK_DIR
from summarize import summarize
from sweep import read_config, run_sweep

ROOT = Path(__file__).resolve().parent
SWEEPS = ROOT / "sweeps"
STUDENT = "--channels 16 32 64 64 --separable --in-pool 2 --epochs 60 --patience 1000 --ema 0.995"
LONG = "--crop random --mixup 0.4 --epoch-size 13260"  # 3x the GTZAN-only epoch (more data -> longer)
TEACHER = ("--channels 32 64 128 256 --in-pool 2 --crop random --mixup 0.4 --epoch-size 13260 --epochs 40 "
           "--patience 1000 --ema 0.995 --fma-frac 0.5")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    (WORK_DIR / "logs").mkdir(parents=True, exist_ok=True)
    with open(WORK_DIR / "logs" / "pipeline.log", "a") as f:
        f.write(line + "\n")


class P:
    def __init__(self, a):
        self.a = a
        self.q = "_quick" if a.quick else ""
        self.extra = "--epochs 2 --epoch-size 256" if a.quick else ""
        self.seeds = [0] if a.quick else a.seeds

    def sweep(self, name, lines, seeds=None, common=STUDENT, parallel=None, threads=None):
        SWEEPS.mkdir(exist_ok=True)
        path = SWEEPS / f"{name}{self.q}.txt"
        path.write_text("\n".join(f"{n}  {args}" for n, args in lines) + "\n")
        log(f"stage {name}: {len(lines)} configs x {len(seeds or self.seeds)} seeds")
        run_sweep(path, seeds or self.seeds, parallel or self.a.parallel, threads or self.a.threads, common, self.extra)
        return path

    def best(self, name):
        """(config name, its args) with the best validation score in a finished sweep."""
        sweep = f"{name}{self.q}"
        rows = summarize(sweep, quiet=True)
        top = rows[0][0]
        args = " ".join(shlex.quote(x) for x in read_config(SWEEPS / f"{sweep}.txt")[top])
        log(f"best of {sweep}: {top}  ({args})")
        return top, args

    # ---------------------------------------------------------------- stages
    def setup(self):
        from aieq.batches import fma_clips, gtzan_train_clips
        from aieq.data import build_all_features, ensure_gtzan
        log("setup: GTZAN")
        ensure_gtzan()
        build_all_features(workers=self.a.workers)
        gtzan_train_clips()
        log("setup: FMA tracks (range requests out of fma_large.zip, ~4.2 GB)")
        subprocess.run([sys.executable, "fetch_fma.py", "--per-genre", "500", "--per-artist", "10",
                        "--max-gb", "4.6", "--threads", "16"], check=True)
        X, _, _, y = fma_clips()
        log(f"setup done: FMA clips per genre {np.bincount(y).tolist()}")

    def s1(self):
        self.sweep("s1_aug", [
            ("ref_fixed", "--crop fixed"),
            ("crop", "--crop random"),
            ("crop_mix", "--crop random --mixup 0.4"),
            ("crop_spec2", "--crop random --fmasks 2 --tmasks 2"),
            ("crop_fshift", "--crop random --freq-shift 4"),
            ("crop_all", "--crop random --mixup 0.4 --fmasks 2 --tmasks 2 --freq-shift 4"),
        ])

    def s2(self):
        self.sweep("s2_fma", [
            ("g_long", LONG),
            ("fma25_long", f"{LONG} --fma-frac 0.25"),
            ("fma50_long", f"{LONG} --fma-frac 0.5"),
            ("fma75_long", f"{LONG} --fma-frac 0.75"),
        ])

    def teacher_path(self):
        return RUNS_DIR / f"t_teacher{self.q}" / "t393_fma50_s0" / "best.pt"

    def teacher(self):
        # one big run: give it more threads than the small student runs
        self.sweep("t_teacher", [("t393_fma50", TEACHER)], seeds=[0], common="", parallel=1,
                   threads=max(self.a.threads, self.a.teacher_threads))
        m = json.loads((self.teacher_path().parent / "metrics.json").read_text())
        log(f"teacher: val song {m['val_song_acc']:.3f} test song {m['test_song_acc']:.3f}")

    def s3(self):
        _, base = self.best("s2_fma")
        t = self.teacher_path()
        if not t.exists():
            raise FileNotFoundError(f"{t} missing: run the teacher stage first")
        kd = f"{base} --teacher {t}"
        self.sweep("s3_kd", [
            ("kd50_T2", f"{kd} --kd-weight 0.5 --kd-temp 2"),
            ("kd80_T2", f"{kd} --kd-weight 0.8 --kd-temp 2"),
            ("kd50_T4", f"{kd} --kd-weight 0.5 --kd-temp 4"),
            ("kd80_T4", f"{kd} --kd-weight 0.8 --kd-temp 4"),
        ])

    def s4(self):
        # compare the best KD recipe against the best no-KD one by val; tune on top of the winner
        s2n, s2a = self.best("s2_fma")
        s3n, s3a = self.best("s3_kd")
        r2 = summarize(f"s2_fma{self.q}", quiet=True)[0]
        r3 = summarize(f"s3_kd{self.q}", quiet=True)[0]
        base = s3a if (r3[2].mean() + r3[4].mean()) >= (r2[2].mean() + r2[4].mean()) else s2a
        log(f"s4 base recipe: {base}")
        self.sweep("s4_lr", [
            ("base", base),
            ("lr3e-3", f"{base} --lr 3e-3"),
            ("lr3e-4", f"{base} --lr 3e-4"),
            ("wd1e-2", f"{base} --weight-decay 1e-2"),
            ("lr3e-3_wd1e-2", f"{base} --lr 3e-3 --weight-decay 1e-2"),
            ("drop0.1", f"{base} --dropout 0.1"),
            ("ls0", f"{base} --label-smoothing 0"),
            ("ep120", f"{base} --epochs 120"),
        ])

    def final(self):
        # best recipe across all finished student sweeps, by validation
        cands = []
        for name in ("s2_fma", "s3_kd", "s4_lr"):
            for r in summarize(f"{name}{self.q}", quiet=True) if (RUNS_DIR / f"{name}{self.q}").exists() else []:
                cands.append((r[2].mean() + r[4].mean(), f"{name}{self.q}", r[0]))
        _, sweep, cfg = max(cands)
        runs = sorted((RUNS_DIR / sweep).glob(f"{cfg}_s*/metrics.json"))
        log(f"final recipe: {sweep}/{cfg} ({len(runs)} seeds)")
        qargs = ["--w-bits", "4", "--dw-bits", "8", "--first-bits", "8", "--head-bits", "4",
                 "--epochs", "2" if self.a.quick else "20", "--threads", str(self.a.teacher_threads)]
        results = []
        for m in runs:
            run = f"{sweep}/{m.parent.name}"
            qdir = RUNS_DIR / run / "quant_w4_dw8_f8_h4"
            if not (qdir / "metrics.json").exists():
                log(f"quantizing {run}")
                with open(RUNS_DIR / run / "quantize.log", "w") as f:
                    subprocess.run([sys.executable, "quantize.py", "--run", run, *qargs], check=True,
                                   stdout=f, stderr=subprocess.STDOUT)
            qm = json.loads((qdir / "metrics.json").read_text())
            fm = json.loads(m.read_text())
            results.append({"run": run, "float_val_song": fm["val_song_acc"], "float_test_song": fm["test_song_acc"],
                            "quant_val_song": qm["final"]["val_song"], "quant_test_song": qm["final"]["test_song"],
                            "bytes": qm["total_bytes"], "dir": str(qdir)})
        pick = max(results, key=lambda r: r["quant_val_song"])
        out = RUNS_DIR / f"final{self.q}"
        out.mkdir(parents=True, exist_ok=True)
        for f in ("model.bin", "model.h", "manifest.json", "metrics.json"):
            shutil.copy(Path(pick["dir"]) / f, out / f)
        mean = lambda k: float(np.mean([r[k] for r in results]))
        summary = {"recipe": f"{sweep}/{cfg}", "seeds": results, "picked": pick["run"],
                   "mean_quant_test_song": mean("quant_test_song"), "mean_float_test_song": mean("float_test_song")}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        log(f"FINAL {sweep}/{cfg}: quantized test song {summary['mean_quant_test_song']:.3f} mean over seeds "
            f"(float {summary['mean_float_test_song']:.3f}); deployable model ({pick['bytes']} B) from {pick['run']} "
            f"-> {out}/model.bin")


STAGES = ["setup", "s1", "s2", "teacher", "s3", "s4", "final"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=STAGES + ["all"])
    ap.add_argument("--parallel", type=int, default=6, help="runs at once (CPU: cores/threads; one GPU: 6-12)")
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads per run")
    ap.add_argument("--teacher-threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8, help="processes for feature extraction")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--skip-s1", action="store_true", help="with 'all': skip the augmentation ablation")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 tiny epochs, 1 seed, *_quick folders")
    a = ap.parse_args()
    stages = [s for s in STAGES if s != "s1" or not a.skip_s1] if "all" in a.stages else a.stages
    p = P(a)
    for s in stages:
        t0 = time.time()
        getattr(p, s)()
        log(f"stage {s} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
