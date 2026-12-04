# Laptop → Slurm cluster pipeline: run jobs remotely, pull results and checkpoints back

**For:** an AI coding agent setting up ML training for a new project. The person codes on a weak
laptop and trains on a Slurm cluster (built for NCSA Delta: password + Duo login, no SSH keys).
**Follow this document as the method.** It was built and tested on a real project. Every script in
§12 has been syntax-checked and tested end to end in local mode.

## 1. The idea in one paragraph

- **Code is written on the laptop.** The laptop never trains models.
- **The person logs in once** in their own terminal (password + Duo). That opens a shared SSH
  connection (OpenSSH `ControlMaster`) that stays open for 8 hours.
- **Every other step reuses that connection without prompting,** so an agent can run them
  unattended:
  - push code and data with rsync;
  - create the Python environment;
  - submit Slurm jobs;
  - watch the queue and read logs;
  - pull results and trained checkpoints back.
- **Jobs write run folders** that follow a fixed contract, with a `DONE` marker written last.
- **The laptop pulls only finished, validated runs,** so it never sees a half-written checkpoint.

```
laptop (code, small data, playtesting)                      cluster (Slurm)
  make connect   ── ssh ControlMaster (password+Duo) ───────►  login node
  make push      ── rsync, no --delete ─────────────────────►  $CLUSTER_DIR (project copy)
  make setup     ── module load + venv + pip ───────────────►  $CLUSTER_DIR/.venv
  make train     ── sbatch (dry run first, then afterok) ───►  compute nodes write
                                                                ml/checkpoints/<run>/ (DONE last)
                                                                ml/results/RESULTS.md
  make pull-results ◄── rsync ml/results/ ───────────────────
  make pull         ◄── rsync runs that have DONE → .incoming → validate → ml/checkpoints/
```

## 2. Rules (keep them; they prevent real problems)

1. **The laptop never trains, not even tiny fits.**
   - Give the training code a dry-run mode that builds, exports and validates every model with no
     fitting. Use an env var (e.g. `NO_FIT=1`) that every fitting function checks, refusing to run
     when it is set.
   - Only dry runs happen on the laptop.
2. **Train only inside Slurm jobs.** Login nodes are for editing, `pip install`, `squeue` and quick
   checks. Clusters kill real work on login nodes.
3. **Only the person runs `connect`** (it asks for password + Duo). Never store passwords. The
   agent runs everything else.
4. **Push never deletes on the cluster** (`rsync` without `--delete`), so results written there
   are safe.
5. **Fixes made on the cluster must come back to the laptop before the next push.** If an agent
   on the cluster edits code, a later push from the laptop silently overwrites the fix.
   - The cluster agent writes a handoff file listing every change.
   - The laptop agent pulls those files down, diffs them and applies them before pushing again.
6. **Personal settings** (`ml/cluster.env`) are never pushed, zipped or committed.
7. **Every trained model reports:**
   - exact parameter count and architecture;
   - dataset name, frames/rows and bytes, and the train/val/test split;
   - training time, hardware, and metrics.

   These go in its `manifest.json` and `REPORT.md`, and an aggregate script collects them into
   `ml/results/RESULTS.md`.
8. **Always submit a dry-run job first,** and make the real jobs depend on it (`--dependency=afterok`).
9. **Ask the person before anything much bigger than the estimated budget** (GPU-hours or SUs).

## 3. Project layout

Everything for ML lives under `ml/` at the project root. The scripts assume this; if you use
another folder name, change `ml/` in them.

```
<project>/
  ml/
    cluster.env            personal settings (never pushed or committed); copy of cluster.env.example
    cluster.env.example    template, committed
    requirements-cluster.txt
    tools/
      cluster_common.sh    shared helpers (sourced)
      cluster.sh           connect / push / setup / submit / queue / logs / wait / cancel / accounts / run / pull
      pull_checkpoints.sh  pull finished runs (DONE), validate, install
      pull_results.sh      pull ml/results/
      validate_checkpoint.py  the run-folder contract checker
    cluster/
      jobs/_env.sh         sourced by every job: modules + venv + job metadata
      jobs/*.slurm         one file per job
      jobs/submit_all.sh   (optional) the whole study with dependencies
      logs/                Slurm output on the cluster (<job-name>-<jobid>.out)
      jobs.log             local ledger of submitted jobs
      site.env             written on the cluster by push (module names)
    checkpoints/<YYYYMMDD-HHMMSS>_<family>_<name>/   pulled runs
    results/RESULTS.md     pulled results
  cluster.mk               make targets (included from the root Makefile)
```

## 4. One-time setup on the laptop

1. **Settings.** Copy `ml/cluster.env.example` to `ml/cluster.env` and fill it in (§12.1).
   - Put `cluster.env`, `ml/checkpoints/*/` and the logs in `.gitignore`.
   - Add the project's laptop-only folders to `SYNC_EXCLUDES` in `cluster_common.sh`.
2. **SSH alias (optional).** If the person already has a `Host` alias in `~/.ssh/config`, use the
   alias as `CLUSTER_HOST`.
3. **Make targets.** Add `include cluster.mk` to the root Makefile (§12.8). Then `make cluster-help`
   lists everything.
4. **Find the account and partition.** The person runs `make connect` in their own terminal. Then
   run `make accounts` and set `SLURM_ACCOUNT`, `SLURM_PARTITION` and `SLURM_EXTRA_ARGS`.
5. **Python environment.** Write `ml/requirements-cluster.txt` and run `make setup`. That pushes,
   then creates `.venv` in `$CLUSTER_DIR` from those requirements, on the login node.
6. **Smoke job.** Run a tiny job (`make smoke`) to prove modules, venv and Slurm work before
   anything real.

## 5. The everyday loop

```bash
make connect          # the person, in their own terminal: password then Duo (lasts 8 h, not across sleep)
make train            # pushes, submits the dry run, then the real jobs gated on it (afterok)
make queue            # squeue for this user
make logs JOB=123 N=200 ; make follow JOB=123
make wait JOB=123     # polls every 60 s until the job leaves the queue, prints sacct + log tail
make pull-results && make results
make pull             # finished, validated checkpoints → ml/checkpoints/
```

**Notes for agents:**
- **Check the login first.** Before any cluster step, run `make status`. If it says not connected,
  ask the person to run `make connect`. Never try to log in yourself; it needs Duo.
- **Don't poll faster than about 60 s.** Use `make wait JOB=<last job id>` instead of loops.
- **Expect queue waits.** A GPU partition can have thousands of pending jobs, and on the first
  project the gate job waited about 12 hours. Say so instead of assuming something broke.
- **Use the ledger.** `ml/cluster/jobs.log` records every submission (time, job id, job file,
  extra args).
- **`make remote CMD='...'` runs on the login node, for quick checks only.** The command passes
  through the laptop's shell first, so wrap pipes and redirects:
  `make remote CMD="bash -c 'ls ml/checkpoints | wc -l'"`.

## 6. Checkpoint contract

The whole pull side rests on this contract.

- **One run = one folder:** `ml/checkpoints/<YYYYMMDD-HHMMSS>_<family>_<name>/`. The timestamp
  prefix makes "newest" a plain sort.
- **Contents:** `manifest.json`, the model file (`model.*`), `REPORT.md`, optional `native/`
  (framework checkpoint), and **`DONE`**.
- **`manifest.json`** holds at least: `run_id` (equal to the folder name), `family`,
  `num_parameters`, `architecture`, `dataset` (name, rows, bytes, split), `training` (time,
  hardware, seed, code version), and `metrics`.
- **The training job writes `DONE` last,** and only after
  `python3 ml/tools/validate_checkpoint.py --no-done <run>` passes. A crashed job leaves no `DONE`,
  so it is never pulled.
- **The pull side:**
  1. lists remote runs that have `DONE`;
  2. copies each one to `ml/checkpoints/.incoming/<run>`;
  3. validates it again;
  4. only then moves it into place.

  It never deletes local runs, and it keeps 2 GB of disk free.
- **Superseded or broken runs stay on the cluster with `DONE` and will be pulled again.** Delete
  them on the cluster too (ask the person first), or keep a skip list.

## 7. Results contract

- Each run also writes a JSON record to `ml/results/runs/<run_id>.json`.
- An `aggregate.py` (written per project) turns those records into `ml/results/RESULTS.md`, with
  one table of every model (params, architecture, dataset, metrics, time, hardware), then
  experiment-specific sections.
- Run it at the end of every job, so `RESULTS.md` is always current.
- `make pull-results` copies `ml/results/` down. Large files (per-row predictions) go in
  `ml/results/preds/`, which can be skipped with `ARGS=--no-preds` and stays out of pushes.

## 8. Jobs

Every job script:
- is submitted from the project root (`cluster.sh submit` does this, so paths are relative);
- sources `ml/cluster/jobs/_env.sh` first;
- sets its own resources in `#SBATCH` lines;
- uses `$SLURM_CPUS_PER_TASK` for worker counts.

`cluster.sh submit` adds the account, partition, output path (`ml/cluster/logs/%x-%j.out`), the
file-system constraint and `SLURM_EXTRA_ARGS`, so job files never hard-code them.

```bash
#!/bin/bash
# What this job does, and how to submit it by hand.
#SBATCH --job-name=proj-train_mlp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=02:00:00
##SBATCH --array=0-2          # one model per array task, read $SLURM_ARRAY_TASK_ID
source ml/cluster/jobs/_env.sh
python ml/train.py --task "${SLURM_ARRAY_TASK_ID:-0}" --workers "$SLURM_CPUS_PER_TASK"
python ml/aggregate.py
```

**The whole study with dependencies** (`submit_all.sh`; the pattern, not a full script):

```bash
# From the laptop: each submit goes through cluster.sh (push once, then --no-push).
ml/tools/cluster.sh push
sub() { ml/tools/cluster.sh submit "$1" --no-push -- "${@:2}" | grep -oE 'job [0-9]+' | cut -d' ' -f2; }
DRY=$(sub ml/cluster/jobs/dryrun.slurm)
PREP=$(sub ml/cluster/jobs/prep.slurm --dependency=afterok:$DRY)
A=$(sub ml/cluster/jobs/train_a.slurm --dependency=afterok:$PREP)
B=$(sub ml/cluster/jobs/train_b.slurm --dependency=afterok:$PREP)
sub ml/cluster/jobs/report.slurm --dependency=afterany:$A:$B   # afterany: report even if one failed
```

The dry-run job runs the unit tests, then every entry point with the no-fit flag. It fails loudly
if a framework (e.g. torch) is missing, so those code paths are never silently skipped.

## 9. Lessons from the first project

These went wrong once, on NCSA Delta, November 2026.

| problem | fix |
|---|---|
| The default Slurm account (`noalloc`) cannot run jobs | Run `accounts`; use the project's `*-delta-gpu` / `*-delta-cpu` account explicitly |
| GPU partitions bill every job per GPU-hour, even CPU-only ones | With only a GPU allocation, still pass `--gpus-per-node=1` and use the GPU where it helps |
| `module load gcc python` failed (no plain `gcc` module after an OS image update) and every job died at that line | Keep module names in one variable; `push` writes them to `ml/cluster/site.env`, which `_env.sh` sources. Today it is just `python` |
| The shared `/work/hdd` project space was over quota | Use HOME (`/u/<user>/<project>`) or ask for space. Add `--constraint=work` only when the project is on /work (the script does this from the path) |
| An agent on the cluster fixed 4 bugs; the next laptop push would have overwritten them | Handoff file on the cluster; pull, diff and apply on the laptop before pushing (rule 5) |
| Training was much faster than estimated (minutes, not hours); the queue wait dominated | Estimate both and report both. Long gate waits are normal |
| Linear models trained with few large-batch steps never converged (bias started at 0, targets in ms) | Start biases at the target quantiles, or solve closed-form (least squares, LP) where possible |
| Tests never ran on the laptop because torch was missing there | The cluster dry run sets a `REQUIRE_TORCH`-style flag so missing frameworks fail |
| The connection silently died after laptop sleep | Every command checks `master_alive` and tells the person to run `make connect` |

## 10. Cluster facts (NCSA Delta)

**Read the cluster's own documentation first, and trust what the system reports over this table**
(`accounts`, `quota`, `module avail`, `sinfo`). Modules and quotas change without notice. On
another cluster, fetch its docs and fill in the same facts before writing job scripts.

- Docs: https://docs.ncsa.illinois.edu/systems/delta/en/latest/
  - [running jobs](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/running_jobs.html)
  - [login](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/login.html)
  - [data management](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/data_mgmt.html)
  - [software](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/software.html)
- Status: https://support.access-ci.org/outages

| partition | node | max time | charge factor |
|---|---|---|---|
| `gpuA40x4` | 4× A40, AMD EPYC 7763 | 48 h | 0.5 per GPU-hour (cheapest GPU) |
| `gpuA40x4-preempt` | same | 48 h | 0.25 (can be killed after 10 min; only with checkpointing) |
| `gpuA40x4-interactive` | same | 1 h | 1.0 (one job at a time) |
| `gpuA100x4` / `gpuA100x8` | A100 | 48 h | 1.0 / 1.5 |
| `gpuH200x8` | H200 | 48 h | 3.0 |
| `cpu` / `cpu-preempt` / `cpu-interactive` | 128-core EPYC | 48 h / 48 h / 1 h | 1.0 / 0.5 / 2.0 (needs a `*-delta-cpu` account) |

- **Accounts:**
  - `accounts` lists them with balances;
  - `jobcharge -a <account> -d 10` shows recent charges;
  - the default account `noalloc` cannot run jobs.
- **Defaults:** 30 min and 1000 MB per core. Always set `--time` and `--mem`. Nodes are shared,
  and jobs are not requeued unless you pass `--requeue`.
- **Preemption:** jobs get SIGTERM, then 5 minutes, then SIGKILL.
- **File systems:**

  | path | quota | use |
  |---|---|---|
  | HOME `/u/$USER` | 100 GB, 750k files, with snapshots | where this pipeline ran |
  | `/projects/<code>` | 500 GB | shared data and results |
  | `/work/hdd/<code>` | 1000 GB, no purge | job I/O; was over quota on the first project; declare with `--constraint=work` |
  | `/tmp` on compute nodes | about 1.5 TB on GPU nodes | fast; wiped after each job |

  Avoid many thousands of small files in one directory.
- **Login nodes** (`dt-login01..04`, `login.delta.ncsa.illinois.edu`):
  - password + Duo; SSH keys are disabled;
  - limits of about 16 cores and 37–62 GB per user;
  - scripts kill application-like processes;
  - use `tmux` on a specific `dt-loginNN` for long shells.
- **Transfers:** rsync/scp through the login nodes for modest sizes; Globus ("NCSA Delta"
  collection) for large ones.
- **Python:**
  - `module load python` gives 3.13 (there is no plain `gcc` module);
  - make a venv in the project folder (CUDA torch makes it about 5.6 GB);
  - `pip install --user` can clash between Python versions, so prefer the venv.
- **Support requests:** include `module list` output and the failing job's stdout/stderr.

## 11. Adapting it

- **Another cluster:** `CLUSTER_HOST`, `CLUSTER_USER`, `CLUSTER_DIR`, `SLURM_*` and
  `CLUSTER_MODULES` in `cluster.env`. Clusters that allow SSH keys work too: set `SSH_KEY`, and
  `connect` still opens the shared connection.
- **No cluster yet:** set `CLUSTER_HOST=local` and `CLUSTER_DIR=/some/local/folder`. Push, pull and
  validate then work locally, which is how these scripts were tested. `submit` needs `sbatch`.
- **Another ML layout:** change `ml/` in the scripts, `REQUIRED_KEYS` in the validator, and the
  requirements file name in `cluster.sh setup`.

## 12. The scripts

Create these files exactly, `chmod +x ml/tools/*.sh`, then run `bash -n` on each.

### 12.1 `ml/cluster.env.example`

```bash
# Copy to cluster.env (same folder) and fill in. cluster.env is personal: never pushed or committed.
# No passwords are stored. Log in once with `make connect` (ml/tools/cluster.sh connect).
CLUSTER_HOST=login.delta.ncsa.illinois.edu   # or an ~/.ssh/config Host alias, or "local" for testing
CLUSTER_USER=
CLUSTER_PORT=22
SSH_KEY=                                      # empty on Delta (keys are disabled there)
CONTROL_PERSIST=8h                            # how long the shared login stays open
CLUSTER_DIR=                                  # absolute project path on the cluster, e.g. /u/<user>/<project>
SLURM_ACCOUNT=                                # from `accounts`, e.g. abcd-delta-gpu
SLURM_PARTITION=gpuA40x4                      # match the account type (cpu, gpuA40x4, ...)
SLURM_EXTRA_ARGS="--gpus-per-node=1"          # added to every sbatch; GPU partitions need a GPU request
CLUSTER_MODULES="python"                      # modules for the venv and every job
```

### 12.2 `ml/tools/cluster_common.sh`

```bash
# Shared helpers for cluster.sh, pull_checkpoints.sh and pull_results.sh. Source this file; don't run it.
#
# Provides: FT_DIR, PROJECT_ROOT, LOCAL_CKPT, load_cluster_env, remote_bash, remote_rsync_target,
#           RSYNC_SSH, SYNC_EXCLUDES, master_alive, need_master.

COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FT_DIR="$(dirname "$COMMON_DIR")"                       # ml/
PROJECT_ROOT="$(cd "$FT_DIR/.." && pwd)"                # the project root (parent of ml/)
LOCAL_CKPT="$FT_DIR/checkpoints"
DEFAULT_ENV_FILE="$FT_DIR/cluster.env"

die() { echo "error: $*" >&2; exit 1; }

# What never goes to the cluster (rsync filter syntax, relative to PROJECT_ROOT).
SYNC_EXCLUDES=(
  --exclude '/.git/' --exclude '/.venv/' --exclude '/build/'
  --exclude '/ml/cluster.env'            # personal settings
  --exclude '/ml/checkpoints/*/'         # local copies of pulled runs (the README is kept)
  --exclude '/ml/results/preds/'         # large pulled prediction files
  --exclude '/ml/cluster/logs/'
  --exclude '__pycache__/' --exclude '*.pyc' --exclude '*.o' --exclude '*.d'
  # Add the project's laptop-only folders here (raw data you never train on, scratch output, ...).
)

load_cluster_env() {
  local env_file="${1:-$DEFAULT_ENV_FILE}"
  [[ -f "$env_file" ]] || die "no settings file at $env_file
  Copy $FT_DIR/cluster.env.example to cluster.env and fill it in."
  # shellcheck disable=SC1090
  source "$env_file"
  : "${CLUSTER_HOST:=}" "${CLUSTER_USER:=}" "${CLUSTER_PORT:=22}" "${SSH_KEY:=}" "${CLUSTER_DIR:=}"
  : "${CONTROL_PERSIST:=8h}" "${SLURM_ACCOUNT:=}" "${SLURM_PARTITION:=cpu}" "${CLUSTER_MODULES:=python}"
  : "${SLURM_EXTRA_ARGS:=}"
  [[ -n "$CLUSTER_HOST" ]] || die "CLUSTER_HOST is empty in $env_file"
  [[ -n "$CLUSTER_DIR" ]] || die "CLUSTER_DIR is empty in $env_file"
  [[ "$CLUSTER_DIR" == /* ]] || die "CLUSTER_DIR must be an absolute path"
  [[ "$CLUSTER_PORT" =~ ^[0-9]+$ ]] || die "CLUSTER_PORT must be a number"
  CLUSTER_DIR="${CLUSTER_DIR%/}"
  REMOTE_CKPT="$CLUSTER_DIR/ml/checkpoints"

  TARGET="$CLUSTER_HOST"; [[ -n "$CLUSTER_USER" ]] && TARGET="$CLUSTER_USER@$CLUSTER_HOST"
  # One shared, already-authenticated connection (opened by `cluster.sh connect`).
  CONTROL_PATH="$HOME/.ssh/spark-cm-%C"
  SSH_BASE=(-p "$CLUSTER_PORT" -o "ControlPath=$CONTROL_PATH")
  [[ -n "$SSH_KEY" ]] && SSH_BASE+=(-i "$SSH_KEY")
  # Everything except `connect` only reuses the shared connection and never prompts.
  SSH_OPTS=("${SSH_BASE[@]}" -o ControlMaster=no -o BatchMode=yes -o ConnectTimeout=20)
  RSYNC_SSH="ssh $(printf '%q ' "${SSH_OPTS[@]}")"
}

is_local() { [[ "$CLUSTER_HOST" == local ]]; }

master_alive() {
  is_local && return 0
  ssh "${SSH_BASE[@]}" -O check "$TARGET" >/dev/null 2>&1
}

need_master() {
  master_alive || die "not connected to the cluster. Run this in your own terminal first (it asks for password + Duo):
    $FT_DIR/tools/cluster.sh connect"
}

# remote_bash [--login] ARG... <<'EOF' script EOF
# Runs a bash script from stdin on the cluster; ARGs become $1, $2, ...
# --login loads the login environment (needed for `module`), but may print banners.
remote_bash() {
  local login=()
  if [[ "${1:-}" == --login ]]; then login=(-l); shift; fi
  if is_local; then
    bash "${login[@]}" -s -- "$@"
  else
    local q=() a
    for a in "$@"; do q+=("$(printf '%q' "$a")"); done
    ssh "${SSH_OPTS[@]}" "$TARGET" bash "${login[@]}" -s -- "${q[@]}"
  fi
}

# rsync destination/source string for a path on the cluster.
remote_rsync_target() {
  if is_local; then echo "$1"; else echo "$TARGET:$(printf '%q' "$1")"; fi
}

rsync_remote() {  # rsync with the right transport; args as for rsync
  if is_local; then rsync "$@"; else rsync -z -e "$RSYNC_SSH" "$@"; fi
}
```

### 12.3 `ml/tools/cluster.sh`

```bash
#!/usr/bin/env bash
# Run training jobs on a Slurm cluster (built for NCSA Delta) from the laptop.
#
#   cluster.sh connect            log in once (password + Duo); later commands reuse this login
#   cluster.sh status             is the shared login open?
#   cluster.sh disconnect         close it
#
#   cluster.sh push               copy the project (code + data) to $CLUSTER_DIR; never deletes there
#   cluster.sh setup              create/update the Python venv on the cluster (light; login node)
#   cluster.sh submit JOB [--no-push] [-- SBATCH_ARGS...]
#                                 push, then sbatch JOB (path relative to the project root),
#                                 e.g. cluster.sh submit ml/cluster/jobs/smoke.slurm
#   cluster.sh queue              your jobs in the Slurm queue
#   cluster.sh logs JOBID [-f] [-n LINES]
#                                 show (or follow) a job's output
#   cluster.sh wait JOBID [--pull] [--every SECONDS]
#                                 wait until the job ends, show its result, optionally pull checkpoints
#   cluster.sh cancel JOBID       scancel
#   cluster.sh accounts           list Slurm accounts / balances (Delta `accounts` command)
#   cluster.sh run CMD...         run a short command in $CLUSTER_DIR on the LOGIN node
#                                 (quick checks only: Delta kills real work on login nodes)
#   cluster.sh pull [ARGS...]     same as tools/pull_checkpoints.sh ARGS...
#
# Global option (before the command): --env FILE   settings file (default ml/cluster.env)
#
# Only `connect` is interactive. Everything else runs unattended over the shared login, so it is
# safe to call from scripts and agents once you have connected.

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cluster_common.sh"

usage() { sed -n '2,29p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

ENV_FILE="$DEFAULT_ENV_FILE"
if [[ "${1:-}" == --env ]]; then [[ $# -ge 2 ]] || die "--env needs a file"; ENV_FILE="$2"; shift 2; fi
CMD="${1:-}"; [[ $# -gt 0 ]] && shift
case "$CMD" in ""|-h|--help|help) usage; exit 0 ;; esac

load_cluster_env "$ENV_FILE"
JOBS_LEDGER="$FT_DIR/cluster/jobs.log"
REMOTE_LOGS_REL="ml/cluster/logs"

need_slurm_account() {
  [[ -n "$SLURM_ACCOUNT" ]] || die "SLURM_ACCOUNT is empty in $ENV_FILE (run: cluster.sh accounts)"
}

# Delta asks jobs to declare which shared file system they use.
fs_constraint() {
  case "$CLUSTER_DIR" in
    /work/hdd/*) echo work ;;
    /projects/*) echo projects ;;
    *) echo "" ;;
  esac
}

valid_jobid() { [[ "$1" =~ ^[0-9]+(_[0-9]+)?$ ]] || die "not a job id: $1"; }

cmd_connect() {
  is_local && { echo "local mode: nothing to connect"; return; }
  if master_alive; then echo "Already connected to $TARGET."; return; fi
  mkdir -p "$HOME/.ssh"; chmod 700 "$HOME/.ssh"
  echo "Logging in to $TARGET (password, then Duo). The login stays open for $CONTROL_PERSIST."
  [[ "$CLUSTER_HOST" == *delta.ncsa.illinois.edu ]] && echo "Delta host key (ED25519) should be SHA256:mIv7OqNSuuWnu1tlY//wG4gWAn4z0mbE11KkBXDAY/g"
  ssh "${SSH_BASE[@]}" -o ControlMaster=yes -o "ControlPersist=$CONTROL_PERSIST" -fN "$TARGET"
  master_alive && echo "Connected. Other commands will reuse this login." || die "login did not stay open"
}

cmd_status() {
  if master_alive; then echo "connected to $TARGET (project dir: $CLUSTER_DIR)"
  else echo "not connected (run: cluster.sh connect)"; return 1; fi
}

cmd_disconnect() {
  is_local && return 0
  ssh "${SSH_BASE[@]}" -O exit "$TARGET" 2>/dev/null && echo "Disconnected." || echo "Was not connected."
}

cmd_push() {
  need_master
  echo "Pushing $PROJECT_ROOT -> $TARGET:$CLUSTER_DIR"
  remote_bash "$CLUSTER_DIR" "$CLUSTER_MODULES" <<'EOF'
set -e
mkdir -p "$1/ml/cluster/logs"
printf 'CLUSTER_MODULES=%q\n' "$2" > "$1/ml/cluster/site.env"
EOF
  # No --delete: results written on the cluster are never removed by a push.
  rsync_remote -a --human-readable --info=stats1 "${SYNC_EXCLUDES[@]}" \
    --exclude '/ml/cluster/jobs.log' --exclude '/ml/cluster/site.env' \
    "$PROJECT_ROOT/" "$(remote_rsync_target "$CLUSTER_DIR")/"
}

cmd_setup() {
  need_master
  local req="ml/requirements-cluster.txt"
  [[ -f "$PROJECT_ROOT/$req" ]] || die "missing $req"
  cmd_push
  echo "Setting up the Python venv on the cluster (modules: $CLUSTER_MODULES) ..."
  remote_bash --login "$CLUSTER_DIR" "$CLUSTER_MODULES" "$req" <<'EOF'
set -e
cd "$1"
module reset >/dev/null 2>&1 || true
# shellcheck disable=SC2086
module load $2
python3 -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r "$3"
echo "venv ready: $(.venv/bin/python --version)"
.venv/bin/python -m pip list --format=freeze | grep -i -E '^(numpy|pandas|scikit-learn|lightgbm|torch)=' || true
EOF
}

cmd_submit() {
  need_master; need_slurm_account
  local job="${1:-}"; [[ -n "$job" ]] || die "usage: cluster.sh submit JOB [--no-push] [-- SBATCH_ARGS...]"
  shift
  local push=1 extra=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --no-push) push=0 ;;
      --) shift; extra=("$@"); break ;;
      *) die "unknown option: $1" ;;
    esac
    shift
  done
  job="${job#./}"
  [[ "$job" != /* && "$job" != *..* ]] || die "JOB must be a path inside the project, relative to its root"
  [[ -f "$PROJECT_ROOT/$job" ]] || die "no such job script: $PROJECT_ROOT/$job"
  [[ $push -eq 1 ]] && cmd_push

  local args=(--parsable "--account=$SLURM_ACCOUNT" "--partition=$SLURM_PARTITION"
              "--output=$REMOTE_LOGS_REL/%x-%j.out")
  local c; c="$(fs_constraint)"; [[ -n "$c" ]] && args+=("--constraint=$c")
  # Site-wide extras from cluster.env (e.g. --gpus-per-node=1), split on spaces.
  local site_extra=(); read -r -a site_extra <<< "$SLURM_EXTRA_ARGS"
  args+=("${site_extra[@]}" "${extra[@]}" "$job")

  local out jobid
  out="$(remote_bash --login "$CLUSTER_DIR" "${args[@]}" <<'EOF'
set -e
cd "$1"; shift
mkdir -p ml/cluster/logs
sbatch "$@"
EOF
)" || die "sbatch failed: $out"
  jobid="$(printf '%s\n' "$out" | grep -E '^[0-9]+(;.*)?$' | tail -1 | cut -d';' -f1)"
  [[ -n "$jobid" ]] || die "could not read a job id from sbatch output: $out"
  mkdir -p "$(dirname "$JOBS_LEDGER")"
  printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$jobid" "$job" "${extra[*]:-}" >> "$JOBS_LEDGER"
  echo "Submitted job $jobid ($job). Follow it with: cluster.sh logs $jobid -f   or   cluster.sh wait $jobid --pull"
}

cmd_queue() {
  need_master
  remote_bash --login <<'EOF'
squeue -u "$USER" -o '%.10i %.14P %.24j %.8T %.10M %.10l %R'
EOF
}

cmd_logs() {
  need_master
  local jobid="${1:-}"; [[ -n "$jobid" ]] || die "usage: cluster.sh logs JOBID [-f] [-n LINES]"; valid_jobid "$jobid"; shift
  local follow=0 lines=60
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -f) follow=1 ;;
      -n) [[ "${2:-}" =~ ^[0-9]+$ ]] || die "-n needs a number"; lines="$2"; shift ;;
      *) die "unknown option: $1" ;;
    esac
    shift
  done
  remote_bash "$CLUSTER_DIR/$REMOTE_LOGS_REL" "$jobid" "$lines" "$follow" <<'EOF'
cd "$1" 2>/dev/null || { echo "no logs folder yet"; exit 1; }
f=$(ls -1 -- *-"$2".out 2>/dev/null | head -1)
[ -n "$f" ] || { echo "no log for job $2 yet (still queued?)"; exit 1; }
echo "== $f"
if [ "$4" = 1 ]; then exec tail -n "$3" -f -- "$f"; else tail -n "$3" -- "$f"; fi
EOF
}

cmd_wait() {
  need_master
  local jobid="${1:-}"; [[ -n "$jobid" ]] || die "usage: cluster.sh wait JOBID [--pull] [--every SECONDS]"; valid_jobid "$jobid"; shift
  local pull=0 every=60
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --pull) pull=1 ;;
      --every) [[ "${2:-}" =~ ^[0-9]+$ ]] || die "--every needs seconds"; every="$2"; shift ;;
      *) die "unknown option: $1" ;;
    esac
    shift
  done
  (( every >= 15 )) || every=15   # don't hammer the scheduler
  local state last=""
  while :; do
    master_alive || die "the shared login closed while waiting (run cluster.sh connect, then wait again)"
    state="$(remote_bash --login "$jobid" <<'EOF'
squeue -h -j "$1" -o '%T' 2>/dev/null | head -1
EOF
)" || state="?"
    state="$(printf '%s\n' "$state" | tail -1)"
    [[ -z "$state" ]] && break
    [[ "$state" != "$last" ]] && echo "$(date +%T) job $jobid: $state"
    last="$state"
    sleep "$every"
  done
  echo "Job $jobid finished:"
  remote_bash --login "$jobid" <<'EOF'
sacct -j "$1" -X -n -o JobID,JobName%24,State,ExitCode,Elapsed,AllocCPUS,MaxRSS 2>/dev/null || true
EOF
  cmd_logs "$jobid" -n 25 || true
  if [[ $pull -eq 1 ]]; then
    "$COMMON_DIR/pull_checkpoints.sh" --env "$ENV_FILE"
  fi
}

cmd_cancel() {
  need_master
  local jobid="${1:-}"; [[ -n "$jobid" ]] || die "usage: cluster.sh cancel JOBID"; valid_jobid "$jobid"
  remote_bash --login "$jobid" <<'EOF'
scancel "$1" && echo "cancelled $1"
EOF
}

cmd_accounts() {
  need_master
  remote_bash --login <<'EOF'
if command -v accounts >/dev/null 2>&1; then accounts; else sacctmgr -n show assoc user="$USER" format=Account%30,Partition%20; fi
EOF
}

cmd_run() {
  need_master
  [[ $# -gt 0 ]] || die "usage: cluster.sh run CMD..."
  remote_bash --login "$CLUSTER_DIR" "$@" <<'EOF'
cd "$1" 2>/dev/null || { echo "project dir $1 does not exist yet (run: cluster.sh push)"; exit 1; }
shift
"$@"
EOF
}

case "$CMD" in
  connect) cmd_connect ;;
  status) cmd_status ;;
  disconnect) cmd_disconnect ;;
  push) cmd_push ;;
  setup) cmd_setup ;;
  submit) cmd_submit "$@" ;;
  queue) cmd_queue ;;
  logs) cmd_logs "$@" ;;
  wait) cmd_wait "$@" ;;
  cancel) cmd_cancel "$@" ;;
  accounts) cmd_accounts ;;
  run) cmd_run "$@" ;;
  pull) exec "$COMMON_DIR/pull_checkpoints.sh" --env "$ENV_FILE" "$@" ;;
  *) die "unknown command: $CMD (see cluster.sh --help)" ;;
esac
```

### 12.4 `ml/tools/pull_checkpoints.sh`

```bash
#!/usr/bin/env bash
# Pull finished model checkpoints from the cluster into ml/checkpoints/.
#
# Usage:
#   tools/pull_checkpoints.sh                 pull every finished run you don't have yet
#   tools/pull_checkpoints.sh --list          list finished runs on the cluster (pulls nothing)
#   tools/pull_checkpoints.sh --latest        pull only the newest finished run
#   tools/pull_checkpoints.sh --run ID ...    pull specific run(s) (repeatable)
#
# Options:
#   --skip-native   don't copy native/ (framework checkpoints); the game only needs model.spkm
#   --force         re-pull runs that already exist locally (replaces them)
#   --dry-run       show what would be pulled, copy nothing
#   --env FILE      settings file (default: ml/cluster.env)
#
# Settings come from cluster.env (copy cluster.env.example). Login uses your normal SSH keys/config.
# Only runs with a DONE marker are pulled. Each run is copied to checkpoints/.incoming/ first,
# checked with validate_checkpoint.py, and only then moved into checkpoints/, so the game never
# sees a half-copied or broken run. Local runs are never deleted.
#
# Needs the shared login from `tools/cluster.sh connect` (password + Duo, once per session).
# Testing without a cluster: set CLUSTER_HOST=local and CLUSTER_DIR to a local folder.

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cluster_common.sh"
INCOMING="$LOCAL_CKPT/.incoming"
VALIDATOR="$COMMON_DIR/validate_checkpoint.py"
ENV_FILE="$DEFAULT_ENV_FILE"

MODE=pull; LATEST=0; SKIP_NATIVE=0; FORCE=0; DRY=0; RUNS=()

usage() { sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --list) MODE=list ;;
    --latest) LATEST=1 ;;
    --run) [[ $# -ge 2 ]] || die "--run needs an ID"; RUNS+=("$2"); shift ;;
    --skip-native) SKIP_NATIVE=1 ;;
    --force) FORCE=1 ;;
    --dry-run) DRY=1 ;;
    --env) [[ $# -ge 2 ]] || die "--env needs a file"; ENV_FILE="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (see --help)" ;;
  esac
  shift
done

load_cluster_env "$ENV_FILE"
need_master

# --- list finished runs on the cluster: "<run_id>\t<size_kb>", oldest first ---
list_remote() {
  remote_bash "$REMOTE_CKPT" <<'EOF'
set -e
cd "$1" 2>/dev/null || { echo "__NO_DIR__"; exit 0; }
for d in */; do
  d="${d%/}"
  [[ "$d" == .* || ! -f "$d/DONE" ]] && continue
  printf '%s\t%s\n' "$d" "$(du -sk "$d" | cut -f1)"
done | sort
EOF
}

echo "Checking $TARGET:$REMOTE_CKPT ..."
LISTING="$(list_remote)" || die "could not reach the cluster (ssh failed). Try: tools/cluster.sh status"
[[ "$LISTING" == "__NO_DIR__" ]] && die "$REMOTE_CKPT does not exist on the cluster. Is CLUSTER_DIR the folder you unzipped into?"

declare -A SIZE_KB=()
ALL=()
while IFS=$'\t' read -r id kb; do
  [[ -z "$id" ]] && continue
  [[ "$id" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "skipping run with unsafe name: $id" >&2; continue; }
  ALL+=("$id"); SIZE_KB["$id"]="$kb"
done <<<"$LISTING"

if [[ "$MODE" == list ]]; then
  if [[ ${#ALL[@]} -eq 0 ]]; then echo "No finished runs on the cluster yet."; exit 0; fi
  printf '%-60s %10s  %s\n' RUN SIZE LOCAL
  for id in "${ALL[@]}"; do
    have=no; [[ -d "$LOCAL_CKPT/$id" ]] && have=yes
    printf '%-60s %8s KB  %s\n' "$id" "${SIZE_KB[$id]}" "$have"
  done
  exit 0
fi

# --- choose what to pull ----------------------------------------------------
WANT=()
if [[ ${#RUNS[@]} -gt 0 ]]; then
  for id in "${RUNS[@]}"; do
    [[ -n "${SIZE_KB[$id]+x}" ]] || die "run '$id' is not a finished run on the cluster (try --list)"
    WANT+=("$id")
  done
elif [[ $LATEST -eq 1 ]]; then
  [[ ${#ALL[@]} -gt 0 ]] && WANT=("${ALL[-1]}")   # run IDs start with a timestamp, so last = newest
else
  WANT=("${ALL[@]}")
fi

TODO=()
for id in "${WANT[@]}"; do
  if [[ -d "$LOCAL_CKPT/$id" && $FORCE -eq 0 ]]; then
    echo "have   $id"
  else
    TODO+=("$id")
  fi
done
if [[ ${#TODO[@]} -eq 0 ]]; then echo "Nothing new to pull."; exit 0; fi

total_kb=0; for id in "${TODO[@]}"; do total_kb=$(( total_kb + SIZE_KB[$id] )); done
free_kb=$(df -Pk "$LOCAL_CKPT" | awk 'NR==2 {print $4}')
echo "To pull: ${#TODO[@]} run(s), up to $(awk -v k="$total_kb" 'BEGIN{printf "%.1f", k/1024}') MB$([[ $SKIP_NATIVE -eq 1 ]] && echo ' (less without native/)'). Free here: $(( free_kb / 1024 )) MB."
# Keep at least 2 GB free on the laptop.
(( total_kb + 2*1024*1024 < free_kb )) || die "not enough free disk space (keeping 2 GB spare). Try --skip-native or --run ID."

if [[ $DRY -eq 1 ]]; then
  for id in "${TODO[@]}"; do echo "would pull  $id  (${SIZE_KB[$id]} KB)"; done
  exit 0
fi

# --- pull, validate, move into place ---------------------------------------
RSYNC_OPTS=(-a --partial --human-readable)
[[ $SKIP_NATIVE -eq 1 ]] && RSYNC_OPTS+=(--exclude 'native/')

mkdir -p "$INCOMING"
ok=(); failed=()
for id in "${TODO[@]}"; do
  echo "pull   $id"
  stage="$INCOMING/$id"
  rm -rf "$stage"
  if ! rsync_remote "${RSYNC_OPTS[@]}" "$(remote_rsync_target "$REMOTE_CKPT/$id")/" "$stage/"; then
    echo "  rsync failed; left nothing in checkpoints/" >&2; rm -rf "$stage"; failed+=("$id"); continue
  fi
  if ! python3 "$VALIDATOR" "$stage" >/dev/null; then
    echo "  run does not follow the model contract:" >&2
    python3 "$VALIDATOR" "$stage" >&2 || true
    echo "  kept for inspection in $stage (not installed)" >&2
    failed+=("$id"); continue
  fi
  rm -rf "$LOCAL_CKPT/$id"
  mv "$stage" "$LOCAL_CKPT/$id"
  ok+=("$id")
done
rmdir "$INCOMING" 2>/dev/null || true

echo
if [[ ${#ok[@]} -gt 0 ]]; then
  echo "Installed ${#ok[@]} run(s):"
  python3 "$VALIDATOR" "${ok[@]/#/$LOCAL_CKPT/}"
fi
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Failed: ${failed[*]}" >&2
  exit 1
fi
```

### 12.5 `ml/tools/pull_results.sh`

```bash
#!/usr/bin/env bash
# Copy ml/results/ (RESULTS.md, run records, controller/importance reports, test
# predictions) from the cluster to the laptop. Checkpoints come with tools/pull_checkpoints.sh.
#   ml/train/pull_results.sh [--no-preds] [--env FILE]
# Needs the shared login (tools/cluster.sh connect). Never deletes local files.
set -euo pipefail
FT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$FT/tools/cluster_common.sh"
ENV_FILE="$DEFAULT_ENV_FILE"; PREDS=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) ENV_FILE="$2"; shift ;;
    --no-preds) PREDS=0 ;;
    *) die "unknown option $1" ;;
  esac
  shift
done
load_cluster_env "$ENV_FILE"
need_master
ex=(); [[ $PREDS == 0 ]] && ex=(--exclude '/preds/')
mkdir -p "$FT/results"
rsync_remote -a --info=stats1 "${ex[@]}" "$(remote_rsync_target "$CLUSTER_DIR/ml/results")/" "$FT/results/"
echo "results in $FT/results (start with RESULTS.md)"
```

### 12.6 `ml/tools/validate_checkpoint.py`

A generic contract check. Extend it per project, for example to load the model file and compare
its parameter count with the manifest.

```python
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
```

### 12.7 `ml/cluster/jobs/_env.sh`

```bash
# Source this at the top of every Slurm job script:
#   source ml/cluster/jobs/_env.sh
# Jobs are submitted from the project root (cluster.sh does this), so paths are relative to it.
# Loads the modules, activates the venv made by `cluster.sh setup`, and prints job metadata.

set -euo pipefail
PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
[[ -d ml ]] || { echo "run jobs from the project root (got $PROJECT_ROOT)" >&2; exit 1; }

CLUSTER_MODULES="python"
# shellcheck disable=SC1091
[[ -f ml/cluster/site.env ]] && source ml/cluster/site.env

module reset >/dev/null 2>&1 || true
# shellcheck disable=SC2086
module load $CLUSTER_MODULES
[[ -f .venv/bin/activate ]] || { echo "no .venv: run 'cluster.sh setup' (or see CLAUDE.md) first" >&2; exit 1; }
# shellcheck disable=SC1091
source .venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1

echo "job ${SLURM_JOB_ID:-local} '${SLURM_JOB_NAME:-}' on $(hostname) at $(date -u +%FT%TZ)"
echo "cpus=${SLURM_CPUS_PER_TASK:-?} mem=${SLURM_MEM_PER_NODE:-?}MB python=$(python --version 2>&1)"
module list 2>&1 | tail -n +2 || true
```

### 12.8 `cluster.mk` (root; add `include cluster.mk` to the Makefile)

```make
# Cluster shortcuts. Included by the root Makefile (`include cluster.mk`). Run from the project root.
# Only `connect` is interactive (password + Duo); everything else reuses that login.
# Variables: JOB=<slurm id>  RUN=<checkpoint run id>  CMD="<command>"  ARGS="<extra args>"  N=<lines>
CLUSTER := ml/tools/cluster.sh
JOBDIR  := ml/cluster/jobs
N ?= 80

.PHONY: cluster-help connect status disconnect push setup accounts smoke dryrun train queue logs follow \
        wait wait-pull cancel jobs-log remote pull pull-list pull-latest pull-run pull-dry pull-results \
        results pull-all need-job

cluster-help:
	@echo "login:   make connect | status | disconnect"
	@echo "setup:   make push | setup | accounts | smoke"
	@echo "run:     make dryrun | train  (train = dry run, then the study gated on it)"
	@echo "watch:   make queue | logs JOB=id [N=200] | follow JOB=id | wait JOB=id | wait-pull JOB=id | cancel JOB=id | jobs-log"
	@echo "         make remote CMD='ls -la'   (login node, quick checks only)"
	@echo "results: make pull-results | results | pull-list | pull | pull-latest | pull-run RUN=id | pull-dry | pull-all"

need-job:
	@test -n "$(JOB)" || { echo "give a job id: make $(MAKECMDGOALS) JOB=<id>"; exit 2; }

connect:    ; $(CLUSTER) connect
status:     ; $(CLUSTER) status
disconnect: ; $(CLUSTER) disconnect
push:       ; $(CLUSTER) push
setup:      ; $(CLUSTER) setup
accounts:   ; $(CLUSTER) accounts
smoke:      ; $(CLUSTER) submit $(JOBDIR)/smoke.slurm
dryrun:     ; $(CLUSTER) submit $(JOBDIR)/dryrun.slurm
train:      ; $(JOBDIR)/submit_all.sh $(ARGS)
queue:      ; $(CLUSTER) queue
logs: need-job      ; $(CLUSTER) logs $(JOB) -n $(N)
follow: need-job    ; $(CLUSTER) logs $(JOB) -f
wait: need-job      ; $(CLUSTER) wait $(JOB)
wait-pull: need-job ; $(CLUSTER) wait $(JOB) --pull
cancel: need-job    ; $(CLUSTER) cancel $(JOB)
jobs-log:
	@cat ml/cluster/jobs.log 2>/dev/null || echo "no jobs submitted from this laptop yet"
remote:
	@test -n "$(CMD)" || { echo "give a command: make remote CMD='ls -la'"; exit 2; }
	$(CLUSTER) run $(CMD)
pull:         ; ml/tools/pull_checkpoints.sh $(ARGS)
pull-list:    ; ml/tools/pull_checkpoints.sh --list
pull-latest:  ; ml/tools/pull_checkpoints.sh --latest
pull-dry:     ; ml/tools/pull_checkpoints.sh --dry-run
pull-run:
	@test -n "$(RUN)" || { echo "give a run id: make pull-run RUN=<id> (make pull-list)"; exit 2; }
	ml/tools/pull_checkpoints.sh --run $(RUN)
pull-results: ; ml/tools/pull_results.sh $(ARGS)
results:
	@cat ml/results/RESULTS.md 2>/dev/null || echo "no RESULTS.md yet (make pull-results)"
pull-all: pull-results pull
```
