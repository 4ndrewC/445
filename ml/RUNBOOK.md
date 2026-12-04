# Runbook: train on the cluster, pull results to the laptop

**For:** whoever runs the training (the person or an agent). The laptop never trains. Training runs only
in Slurm jobs on NCSA Delta. The method is `../CLUSTER_PIPELINE.md`, and the house rules are in
`../AGENT_INSTRUCTIONS.md`. Run every command below from the project root (`445/`).

## Layout

```
445/
  Makefile, cluster.mk     make targets (make help)
  ml/                      the genre model: code, cluster tooling, pulled results
    study.py               the whole-song study (train / grid / dry-run)
    prep.py                data download + features (cluster only)
    aggregate.py           results/runs/*.json -> results/RESULTS.md
    aieq/                  library: songnets.py (song-level models), fullsong.py (full-length FMA data), ...
    train.py, quantize.py  window-model training and QAT export to model.bin (older pipeline; cluster only now)
    tests/                 unit tests (no fitting)
    tools/                 cluster.sh, pull_checkpoints.sh, pull_results.sh, validate_checkpoint.py
    cluster/jobs/          smoke / dryrun / prep / study .slurm, submit_all.sh, _env.sh
    checkpoints/           pulled runs (only finished, validated ones)
    results/               pulled RESULTS.md, runs/*.json, data_summary.json
    cluster.env            personal settings (never pushed); template: cluster.env.example
    work/                  laptop-only: old data, caches, runs (never pushed)
    legacy/                laptop-era scripts (run_local.sh, old sbatch files); kept for reference
  stm32-fft/               firmware + demo (uses ml/.venv and ml/work/runs/final)
```

## First time

1. Copy `ml/cluster.env.example` to `ml/cluster.env` and fill in your cluster user, Slurm account,
   partition (we used `gpuA40x4`) and project folder (for example `/u/<user>/aieq`).
2. The person runs `make connect` in their own terminal (password + Duo; the login stays open 24 h).
3. `make accounts` to check the balance. `make setup` pushes the code and builds the venv on the login node
   (torch with CUDA, about 5–6 GB in HOME).
4. `make smoke`, then `make logs JOB=<id>`. This checks the GPU, torch, mp3 decoding, internet from compute
   nodes and the quota.

## Run the study

```bash
make train            # push, then dry run -> prep -> study, each gated with afterok
make queue            # wait; gate jobs can sit in the queue for hours
make wait JOB=<study job id>
make pull-results && make results      # ml/results/RESULTS.md
make pull             # finished runs -> ml/checkpoints/ (about 0.1 MB each)
```

What runs, and estimates. The queue wait is not included; on the voice project the gate job waited up to 12 h.

| job | does | resources | expected time | SU (0.5 per A40 GPU-hour) |
|---|---|---|---|---|
| dryrun | unit tests, `study.py dry-run`, internet check | 4 CPU, 1 GPU | 2 min | ~0 |
| prep | GTZAN + FMA 30 s clips (5.4 GB kept) + ~9,100 full-length FMA songs (~68 GB streamed, ~12 GB features kept) | 16 CPU, 1 GPU, ≤ 12 h | 1–4 h (download speed is unknown) | ≤ 6 |
| study | 6 window runs (60 epochs), then 24 song runs (20 epochs), 6 at a time on one A40 | 16 CPU, 1 GPU, ≤ 10 h | 2–4 h | ≤ 5 |

Disk in HOME (100 GB quota): venv ~6 GB, data + caches ~20 GB.

`make train ARGS=--skip-prep` reruns the study without prep. Resubmitting a job continues where it stopped:
finished runs are skipped, interrupted runs resume from `last.pt`, and finished prep shards are kept.

## Search (many models, pick the best that fits the chip)

`make search` after `make setup` (new package: transformers). It submits four jobs in a chain:

| job | does | time limit |
|---|---|---|
| search_smoke | tests, then every training path for 1-2 epochs and the teacher on 6 songs; everything else waits for it | 40 min |
| teacher | MERT + AST embeddings of every song (full songs streamed again), genre probe, out-of-fold soft labels | 6 h |
| search | 183 configurations on 8 GPUs (array), **validation only** -> `results/search/s1_*.json` | 6 h |
| search_final | top 6 + the reference recipe with 5 fresh seeds, song-level fine-tunes of the best 3; the winner is picked by mean validation, then test is evaluated for winner and reference -> `results/SEARCH.md` | 12 h |

Expected about 10-15 SU; at most 33 SU if every job hits its limit. Candidates must fit the chip: at most 12,500
parameters and 8,590 bytes of streaming state (`aieq/archs.py`; an estimate, not a board measurement).

## Laptop-side checks (no fitting)

```bash
make test     # unit tests: models, streaming == batch, data sampling, guard
make dry      # builds every model, exports and validates a run folder
```

Every fitting entry point (`study.py train|grid`, `train.py`, `train_song.py`, `quantize.py`) calls
`aieq/guard.py`. Outside a Slurm job it refuses to run.

## Rules

- Only the person runs `make connect`. Never store passwords.
- Push never deletes on the cluster. If code is fixed on the cluster, pull those files back and apply them
  here before the next push.
- Ask the person before anything much bigger than the estimates above.
- Data stays on the cluster. Only `ml/results/` and `ml/checkpoints/` come back.
