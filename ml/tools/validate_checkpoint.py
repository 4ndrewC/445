#!/usr/bin/env python3
"""Check run folders against the checkpoint contract. Usage: validate_checkpoint.py [--no-done] RUN_DIR...
Exit 0 if every run passes. Adapt REQUIRED_KEYS and the model-file check to the project."""
import json, os, re, sys

REQUIRED_KEYS = ["run_id", "family", "num_parameters", "architecture", "dataset", "training", "metrics"]
NAME = re.compile(r"^\d{8}-\d{6}_[a-z0-9]+_[A-Za-z0-9._-]+$")

def check(run, need_done):
    errs = []
    name = os.path.basename(os.path.normpath(run))
    if not NAME.match(name):
        errs.append(f"folder name {name!r} is not <YYYYMMDD-HHMMSS>_<family>_<name>")
    try:
        m = json.load(open(os.path.join(run, "manifest.json")))
        errs += [f"manifest.json: missing {k!r}" for k in REQUIRED_KEYS if k not in m]
        if m.get("run_id") not in (None, name):
            errs.append(f"manifest run_id {m.get('run_id')!r} != folder name")
    except (OSError, ValueError) as e:
        errs.append(f"manifest.json: {e}")
    if not any(f.startswith("model.") for f in os.listdir(run)):
        errs.append("no model.* file")
    if not os.path.isfile(os.path.join(run, "REPORT.md")):
        errs.append("no REPORT.md")
    if need_done and not os.path.isfile(os.path.join(run, "DONE")):
        errs.append("no DONE marker")
    return errs

def main():
    args = sys.argv[1:]
    need_done = "--no-done" not in args
    runs = [a for a in args if a != "--no-done"]
    bad = 0
    for r in runs:
        e = check(r, need_done)
        print(("ok    " if not e else "FAIL  ") + os.path.basename(os.path.normpath(r)))
        for x in e:
            print("      " + x)
        bad += bool(e)
    sys.exit(1 if bad or not runs else 0)

if __name__ == "__main__":
    main()
