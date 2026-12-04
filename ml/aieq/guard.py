"""The laptop never trains (AGENT_INSTRUCTIONS.md, CLUSTER_PIPELINE.md rule 1).

Every entry point that fits a model calls require_fit() first. Fitting is allowed only inside a Slurm job
(SLURM_JOB_ID is set) or with AIEQ_ALLOW_FIT=1 on a machine that may train; NO_FIT=1 always refuses (dry runs).
"""
import os


def fit_allowed():
    if os.environ.get("NO_FIT") == "1":
        return False
    return bool(os.environ.get("SLURM_JOB_ID")) or os.environ.get("AIEQ_ALLOW_FIT") == "1"


def require_fit(what="train a model"):
    if not fit_allowed():
        raise SystemExit(
            f"refusing to {what}: fitting runs only inside Slurm jobs on the cluster (NO_FIT={os.environ.get('NO_FIT', '')!r}, "
            f"no SLURM_JOB_ID). Submit it with `make train` (see ml/RUNBOOK.md), or use the dry run: `make dry`.")
