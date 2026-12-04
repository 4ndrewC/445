# AI EQ genre classifier: progress report

Goal: predict a song's genre (and from it, an EQ curve) with a model small enough to run eventually on an
ESP32 (8 MB flash + PSRAM). Starting point: `ai_eq_genre.ipynb`.

---

## 2026-10-30: Notebook review

What the notebook does:
- **Data:** GTZAN (10 genres × 100 clips × 30 s, 22.05 kHz mono).
- **Features:** each clip is cut into ten 3 s windows → 128 × 130 log-mel image (n_fft 2048, hop 512, per-window peak normalization, 80 dB floor), then standardized with the training-set mean/std.
- **Model:** 4 blocks of conv3x3 → BN → ReLU → maxpool2 (32/64/128/256 channels), global mean+max pooling, dropout 0.3, linear. **393K params.**
- **Training:** SpecAugment (one frequency + one time mask), label smoothing 0.1, AdamW (lr 1e-3, wd 1e-4), cosine LR, 40 epochs, early stopping (patience 8) on validation **song** accuracy (window probabilities averaged per clip).
- **EQ:** genre probabilities blend 10 hand-tuned 10-band presets; the result is applied as peaking biquads.
- **Reported:** 85.1 % window / 91.3 % song test accuracy.

Problems found:
1. **Junk files counted as clips.** The archive contains 1012 macOS `._*` AppleDouble files. The notebook counted them as clips ("200 clips" per genre). They fail to load and are skipped, so no damage was done, but the split percentages were computed over the wrong list. Fixed: they're filtered out (and deleted from the extracted data).
2. **Inflated accuracy.** A random split puts the same artists (and sometimes the same songs) in train and test, which GTZAN is known for. The 91 % will not carry over to new music.

## 2026-10-30: Dataset choice

Kept **GTZAN**, but the default split is now the **Sturm/Kereliuk "fault-filtered" split**: 443 train / 197 val / 290 test clips, no artist overlap, repeats and distortions removed. Its accuracy is the honest number for a device that will hear unseen music. The notebook-style random split is still available (`--split random`) for comparison.

Why not a bigger dataset now:
- **FMA:** `fma_small` has 8 genres, several of them vague for EQ (Experimental, International, Instrumental). `fma_medium` (16 genres, about 22 GB) is heavily unbalanced, and the shared project storage is nearly full.
- **GTZAN's genres** map directly onto the EQ presets.

FMA-medium is the most likely next step if more training data is needed.

## 2026-10-30: Implementation (Python scripts, no notebook)

```
aieq/config.py     paths, genre list, feature settings
aieq/features.py   log-mel windowing (same as notebook)
aieq/data.py       GTZAN download/extract, splits, cached multiprocess feature extraction
aieq/model.py      GenreCNN (channel widths configurable), SpecAugment, MAC/RAM estimates
aieq/eq.py         presets, probability blend, peaking biquads
train.py           training + eval; writes work/runs/<run>/{best.pt,last.pt,metrics.json,history.json,train.log}
predict.py         genre + EQ for any audio file from a checkpoint (optionally writes EQ'd audio)
jobs/train.sbatch  Slurm job (1× A100, gpuA100x4, our allocation account)
```

Changes from the notebook:
- **Whole dataset on the GPU.** All features sit on the GPU in fp16 (about 0.3 GB), so batching is just index lookups.
- **Self-contained checkpoints.** Each one stores weights, model config, feature config, normalization mean/std and genre list, so `predict.py`/export need nothing else. A `last.pt` also allows `--resume`.
- **Width as a flag.** `--channels` sets the channel widths, ready for shrinking the model for the ESP32.

Environment: `module load pytorch-conda/2.8` (torch 2.8, CUDA 12.8) plus a venv `.venv` (built with `--system-site-packages`) that adds `librosa` and `soundfile`.

Checks done on the login node:
- Splits resolve: no missing files, exactly 100 clips per genre, `jazz.00054.wav` (corrupt) skipped.
- Model has 393,450 params.
- 2-epoch CPU dry run on fake features, plus a resume test.

### ESP32 budget of the current (notebook-size) model
| | value |
|---|---|
| parameters | 393 K → 1.6 MB fp32, **~0.4 MB int8** (fits in flash easily) |
| compute | **232 M MACs per 3 s window** (blocks 2–4 are about 75 M each) |
| peak activations | 2.2 MB fp32 / ~0.55 MB int8 (needs PSRAM, which is available) |

The size is fine. Compute is the concern: on an ESP32-S3 with ESP-NN/ESP-DL int8 kernels, a rough guess is a few hundred ms to over 1 s per window. That's acceptable for analyzing a track once at the start (10 windows ≈ several seconds), but worth reducing. Options:
- Int8 post-training quantization or quantization-aware training.
- Fewer channels (e.g. 16/32/64/128 gives about 4× fewer MACs).
- Depthwise-separable convolutions.
- Fewer mel bands (64) or a strided first layer.

The log-mel front end (2048-point FFT) also has to run on the device.

## 2026-10-30: Training jobs submitted

| job | split | run dir |
|---|---|---|
| 23361525 | fault-filtered (main) | `work/runs/baseline_filtered` |
| 23361526 | random (notebook comparison) | `work/runs/baseline_random` |

Command: `sbatch jobs/train.sbatch --split <split> --run-name <name>`. Logs go to `work/logs/aieq-train-<jobid>.out`.

## 2026-10-31: Results of the first training runs

Both jobs completed (about 1 min each on an A100; about 1 s per epoch).

| run | split | best epoch | train acc (window) | val acc (window / song) | test acc (window / song) |
|---|---|---|---|---|---|
| baseline_filtered | filtered | 13 | 0.757 | 0.610 / 0.655 | 0.563 / 0.621 (290 songs) |
| baseline_random | random | 9 | 0.806 | 0.831 / 0.880 | 0.726 / 0.760 (100 songs) |

### Per-epoch: baseline_filtered

| epoch | train loss | train acc | val window acc | val song acc |
|---|---|---|---|---|
| 1 | 1.806 | 0.402 | 0.350 | 0.360 |
| 2 | 1.499 | 0.548 | 0.293 | 0.299 |
| 3 | 1.438 | 0.594 | 0.504 | 0.503 |
| 4 | 1.365 | 0.623 | 0.517 | 0.533 |
| 5 | 1.319 | 0.652 | 0.544 | 0.604 |
| 6 | 1.234 | 0.687 | 0.452 | 0.503 |
| 7 | 1.208 | 0.712 | 0.468 | 0.462 |
| 8 | 1.185 | 0.717 | 0.556 | 0.579 |
| 9 | 1.148 | 0.736 | 0.529 | 0.553 |
| 10 | 1.098 | 0.763 | 0.506 | 0.497 |
| 11 | 1.101 | 0.766 | 0.559 | 0.579 |
| 12 | 1.090 | 0.764 | 0.493 | 0.497 |
| 13 | 1.102 | 0.757 | 0.610 | 0.655 ← best |
| 14 | 1.035 | 0.802 | 0.569 | 0.589 |
| 15 | 1.003 | 0.808 | 0.615 | 0.650 |
| 16 | 0.989 | 0.825 | 0.584 | 0.624 |
| 17 | 0.999 | 0.822 | 0.527 | 0.538 |
| 18 | 0.975 | 0.820 | 0.477 | 0.487 |
| 19 | 0.995 | 0.813 | 0.543 | 0.558 |
| 20 | 0.917 | 0.856 | 0.532 | 0.543 |
| 21 | 0.936 | 0.836 | 0.485 | 0.497 |

Test per-genre recall: blues 0.35, classical 1.00, country 0.57, disco 0.83, hiphop 0.78, jazz 0.74, metal 0.85, pop 0.30, reggae 0.77, rock 0.12

### Per-epoch: baseline_random

| epoch | train loss | train acc | val window acc | val song acc |
|---|---|---|---|---|
| 1 | 1.756 | 0.429 | 0.581 | 0.630 |
| 2 | 1.435 | 0.580 | 0.642 | 0.660 |
| 3 | 1.298 | 0.658 | 0.735 | 0.770 |
| 4 | 1.209 | 0.701 | 0.727 | 0.790 |
| 5 | 1.157 | 0.730 | 0.753 | 0.810 |
| 6 | 1.104 | 0.755 | 0.661 | 0.680 |
| 7 | 1.067 | 0.776 | 0.788 | 0.840 |
| 8 | 1.036 | 0.791 | 0.768 | 0.810 |
| 9 | 1.003 | 0.806 | 0.831 | 0.880 ← best |
| 10 | 0.959 | 0.830 | 0.809 | 0.880 |
| 11 | 0.945 | 0.837 | 0.803 | 0.830 |
| 12 | 0.913 | 0.857 | 0.825 | 0.860 |
| 13 | 0.890 | 0.862 | 0.819 | 0.850 |
| 14 | 0.881 | 0.871 | 0.797 | 0.850 |
| 15 | 0.857 | 0.884 | 0.772 | 0.800 |
| 16 | 0.846 | 0.889 | 0.812 | 0.880 |
| 17 | 0.824 | 0.903 | 0.808 | 0.840 |

Test per-genre recall: blues 1.00, classical 0.90, country 0.80, disco 0.80, hiphop 0.80, jazz 0.90, metal 0.90, pop 0.80, reggae 0.60, rock 0.10

### Observations
- **Honest accuracy is about 62 % per song** on the artist-separated split (chance is 10 %). Classical, metal, hiphop and reggae do well. Rock (12 % recall), pop (30 %) and blues (35 %) are weak, and many of those songs are predicted as disco or jazz.
- **The random split gives 76 % per song, not the notebook's 91 %.** Removing the `._` junk files changed the random shuffle, so the test songs differ from the notebook's. With only 100 test songs, a single split varies by roughly ±5–10 %. The notebook's 91 % was likely a lucky split as well as inflated by artist leakage.
- **Validation accuracy is very noisy from epoch to epoch** (e.g. 0.65 → 0.49 → 0.65), so early stopping with patience 8 ended both runs early (epochs 21 and 17 of 40). Train accuracy keeps rising (0.76–0.86), so there's a train/val gap of about 10–20 points: the model overfits with this little data.
- **Next steps for accuracy:**
  - Run the full 40 epochs (or more patience) and keep an EMA of the weights to smooth out the noise.
  - Average over 3+ seeds.
  - Use mixup and random-crop windows instead of fixed 3 s cuts.
  - Get more data (FMA-medium). This matters most, because GTZAN's filtered train set is only 442 songs.

## 2026-10-31: Packaged for local use

`aieq_model.zip` (21 MB) contains:
- the code, job script, `requirements.txt`, this report and the original notebook;
- both run folders (checkpoints, metrics, history, logs);
- the fault-filtered split lists.

It leaves out the GTZAN audio (1.3 GB; `train.py` re-downloads it), the feature cache (317 MB; rebuilt automatically) and `.venv`.

## 2026-10-31: Tiny models + quantization (trained locally on CPU)

Local setup: `.venv` (Python 3.12, CPU torch, librosa); GTZAN downloaded and extracted to `work/data/gtzan`,
features cached (999 clips; `jazz.00054.wav` is corrupt). Training on 4–8 CPU threads takes about 6–12 s per epoch.

New options:
- `train.py --separable` uses depthwise-separable blocks after the first conv.
- `--in-pool 2` average-pools the 128×130 log-mel input to 64×65 first. That gives 4× less compute and RAM, and is what makes CPU training fast.
- `--ema 0.995` evaluates and saves an EMA of the weights.
- `best.pt` no longer stores optimizer state.
- `quantize.py`:
  - folds BatchNorm into the convs and fake-quantizes the weights per output channel (bit widths set per layer type);
  - quantizes activations to int8 with calibrated scales and fine-tunes for 20 epochs;
  - writes `model.bin` + `model.h` (a C array);
  - reloads `model.bin` and re-evaluates it, which checks that the packing is correct.
- Per-channel bias and scale are stored as fp16 (`--format compact`, 4 B per channel).

Float models (filtered split, 60 epochs, no early stopping; channels per block):

| run | params | MACs/window | val song | test song |
|---|---|---|---|---|
| baseline (notebook size) | 393 K | 232 M | 0.655 | 0.621 |
| ds16-32-64-128 | 15 K | 2 M | 0.614 | 0.528 |
| ds16-32-64-64 (EMA) | 10 K | 2 M | 0.624 | 0.534 |
| ds16-32-64-64 (no EMA) | 10 K | 2 M | 0.619 | 0.521 |
| ds8-16-32-64 | 5 K | 1 M | 0.584 | 0.507 |

Quantized (`model.bin` size; weight bits pointwise/depthwise/first conv/head; accuracy re-measured from the packed bytes):

| model | bits | model.bin | val song | test song |
|---|---|---|---|---|
| ds16-32-64-64 | 8/8/8/8 | 10.3 KB | 0.645 | 0.541 |
| ds16-32-64-64 | 4/8/8/4 | **6.4 KB** | 0.635 | **0.534** |
| ds16-32-64-64 | 4/4/4/4 | 5.8 KB | 0.635 | 0.521 |
| ds16-32-64-64 | 2/4/4/4 | 4.1 KB | 0.609 | 0.490 |
| ds8-16-32-64 | 8/8/8/8 | 5.3 KB | 0.594 | 0.493 |
| ds8-16-32-64 | 4/8/8/4 | 3.4 KB | 0.609 | 0.490 |
| ds8-16-32-64 | 4/4/4/4 | 3.1 KB | 0.614 | 0.503 |
| ds8-16-32-64 | 2/4/4/4 | **2.4 KB** | 0.558 | **0.503** |

Observations:
- **Shrinking 40× costs about 9 points** of test song accuracy (62 % → 53 %). Quantization itself costs almost nothing once fine-tuned.
  - 8-bit and 4-bit come out equal to the float model.
  - 2-bit pointwise loses about 0–4 points.
  - Without fine-tuning, 2-bit fails completely (10–19 %).
- With 290 test songs, the noise is about ±3 points, so most rows within one model are statistically tied.
- **Recommended for the ESP32:** `work/runs/ds16-32-64-64/quant_w4_dw8_f8_h4/model.{bin,h}`.
  - 6.4 KB, 53 % test song.
  - 2 M MACs per window (100× fewer than the baseline).
  - About 70 KB of int8 activation RAM, so it doesn't need PSRAM.
- **Smallest:** `work/runs/ds8-16-32-64/quant_w2_dw4_f4_h4/model.{bin,h}`. 2.4 KB at 50 %; of that, 0.8 KB is per-channel bias and scale.
- Not done yet: integer inference kernels on the device. The blob layout is described in `aieq/quant.py`, and each run's `manifest.json` lists the layers. The log-mel front end (FFT plus mel filterbank) still has to be implemented on the device.

## 2026-11-01: Tuning round 1 (augmentation, FMA data, distillation): in progress

New pieces:
- **Random-crop training windows.** Whole-clip log-mels are cached (`aieq/fullclip.py`). Each training
  window is a random 3 s crop, re-normalized to its own peak, which matches the device's per-window
  normalization. Evaluation is unchanged (the fixed 10 windows), so results stay comparable with earlier ones.
- **More augmentation:** mixup, more SpecAugment masks, and a random mel-bin shift (`aieq/batches.py`).
- **FMA extra training data, without the 22–100 GB archives.** `fetch_fma.py` pulls only the selected mp3s
  out of the remote `fma_large.zip` using HTTP range requests.
  - Selection: tracks whose FMA genre tags map unambiguously to one GTZAN genre, with at most 10 per artist
    and 500 per genre (`aieq/fma.py`).
  - Result: 4,588 clips (disco 185, blues 465, country 442, the rest about 500).
  - Total downloaded: 4.2 GB.
  - GTZAN val/test are still the only evaluation sets.
- **Distillation** from a bigger teacher: `--teacher`, `--kd-weight`, `--kd-temp`.
- **Warmup** (`--warmup`) and test accuracy logged at the last epoch too, to show how much picking the best
  epoch on validation flatters the result.
- **Faster CPU training:** channels-last memory format is 1.6× faster for the depthwise convs.
- **QAT fine-tuning** in `quantize.py` now uses the run's own data and augmentation recipe.
- **Sweep tooling:** `sweep.py` + `summarize.py` run config × seed grids. `pipeline.py` runs every stage and
  picks winners by validation only. `RUNBOOK.md` explains how to run it all on another machine.

All runs: tiny `ds16-32-64-64` model, 60 epochs, EMA 0.995. Each number is test song accuracy, mean ± std
over 3 seeds; "best" is the epoch picked on validation, "last" is the final epoch.

| config | val best | test best | test last |
|---|---|---|---|
| s1 ref (old recipe: fixed windows) | 0.621 | 0.545 ± 0.006 | 0.543 |
| s1 random crop | 0.614 | 0.544 | 0.545 |
| s1 crop + mixup 0.4 | 0.621 | 0.553 | 0.555 |
| s1 crop + 2×2 SpecAugment masks | 0.607 | 0.552 | 0.559 |
| s1 crop + frequency shift ±4 | 0.614 | 0.539 | 0.543 |
| s1 everything combined | 0.607 | 0.532 | 0.532 |
| s2 crop + mixup, 3× longer epochs (GTZAN only) | 0.640 | 0.585 ± 0.019 | 0.602 |
| s2 same + 25 % FMA per batch | 0.670 | 0.591 | 0.590 |

Observations so far:
- **Augmentation alone moves the tiny model by about 1 point or less,** within seed noise. Stacking every
  augmentation hurts. The model is capacity-limited, not overfitting.
- **Training longer helps a lot:** about +4 points from 3× the steps.
- **FMA data raises validation accuracy** (0.64 → 0.67). Test gains are small so far. The 50 % and 75 % FMA
  runs were interrupted.
- **The teacher** (393K params, 50 % FMA) reached 0.71 val song by epoch 23 of 40 before it was interrupted.
- **Still to do:** finish s2, run s3 (distillation) and s4 (lr / weight decay), then quantize. The plan is to
  run these with `pipeline.py` on a GPU server (see `RUNBOOK.md`).

## 2026-11-02: Tuning round 1 results (finished)

Note: the laptop ran out of memory and crashed partway through s2. Per-run RAM went from 1.6 GB to about
0.55 GB; the remaining runs used 8 of the 16 threads (`run_local.sh`) and resumed from `last.pt`.

Test song accuracy, mean ± std over 3 seeds. Winners were picked on validation only.

| stage | best config (by val) | val song | test song |
|---|---|---|---|
| previous recommended model | ds16-32-64-64, old recipe | 0.624 | 0.534 |
| s2 FMA data | 75 % FMA per batch, 3× epochs, mixup | 0.682 | 0.598 ± 0.010 |
| teacher | 393K CNN, 50 % FMA | 0.731 | 0.693 |
| s3 distillation | KD weight 0.8, T 4 | 0.679 | 0.605 ± 0.006 |
| s4 tuning | 75 % FMA + **lr 3e-3** (no KD) | 0.689 | **0.638 ± 0.006** |
| final, quantized (4/8/8/4-bit, 6.4 KB) | s4 lr3e-3, all 3 seeds | 0.694 | **0.647** |

Details:
- **s2:** more FMA data helps. On val: 0 % 0.640, 25 % 0.665, 50 % 0.665, 75 % 0.682.
- **s3:** distillation is a tie with no distillation on val (0.679 vs 0.682), and +0.7 points on test.
- **s4:**
  - lr 3e-3 is the clear winner (+3 points on test over lr 1e-3).
  - lr 3e-4 is much worse (0.51).
  - lr 3e-3 + wd 1e-2 is a tie with lr 3e-3.
  - Label smoothing 0, dropout 0.1, wd 1e-2 alone and 120 epochs did not help.
- **Quantization** costs nothing: 0.647 quantized vs 0.638 float, i.e. within noise.

**Deployable model:** `work/runs/final/model.{bin,h}` (from seed 2, the best on val).
- Size and cost: 6,363 bytes, 2 M MACs per window, same layer layout as before. On-device code written
  for the old `model.bin` reads it unchanged.
- Accuracy: test song 0.655, test window 0.600.
- Test recall per genre:

  | genre | recall |
  |---|---|
  | classical | 1.00 |
  | metal | 0.89 |
  | hiphop | 0.74 |
  | disco | 0.69 |
  | reggae | 0.69 |
  | blues | 0.68 |
  | pop | 0.67 |
  | jazz | 0.52 |
  | country | 0.47 |
  | rock | 0.25 |

Overall: about +11 points over the previous tiny model (0.534 → 0.647), with no change in size. It also
beats the original 393K-parameter notebook model (0.621).

Next to try: lr 3e-3 combined with distillation (KD 0.8, T 4). The pipeline never tested this combination,
because s4 tuned on top of the no-KD recipe (val tie). Rock is still the weakest genre.

## 2026-11-18: Training on whole clips instead of 3 s windows

**Question:** does training on the whole 30 s clip help, instead of treating each 3 s window as its own
example with the song's label? The data stayed the same. GTZAN and FMA are both 30 s clips. Full-length
FMA songs would be about 30 GB of downloads.

**New option:** `train.py --clip-train feat|prob --clip-windows 8`. Each training example is one clip, as 8
random 3 s windows, and the loss is computed once per clip:
- **`feat`:** the windows' pooled features are combined before the head: mean of the means, max of the
  maxes. This is global pooling over the whole clip.
- **`prob`:** the loss is on the average of the windows' genre probabilities.

Supporting changes:
- **Evaluation** (song accuracy), `quantize.py` (QAT on clips; the head quantizer is calibrated on
  clip-pooled features) and `predict.py` all use the run's clip mode.
- **`--init`** starts from an existing checkpoint (`{seed}` in the path is replaced by the run's seed).
- **Recipe:** the same as the current best (`s4_lr/lr3e-3`). 3 seeds each; half the CPU; ~46 min for all
  9 runs.

| config | val song | test song | test window (single 3 s) |
|---|---|---|---|
| current: window training (`s4_lr/lr3e-3`) | 0.689 ± 0.002 | 0.638 ± 0.006 | 0.587 |
| clip `feat`, from scratch, 60 epochs | 0.592 ± 0.019 | 0.524 ± 0.015 | 0.462 |
| clip `prob`, from scratch, 60 epochs | 0.648 ± 0.016 | 0.594 ± 0.038 | 0.549 |
| clip `feat`, fine-tuned from the current model, 20 epochs | 0.692 ± 0.005 | 0.647 ± 0.018 | 0.587 |

Observations:
- **From scratch, clip training is clearly worse** (−4 to −11 points). At equal compute it sees 8× fewer
  labeled examples per epoch (8 clips per step instead of 64 windows). It also gets no per-window training
  signal, which this small model seems to need.
- **Fine-tuning the window model on clips is a tie:** +0.3 points on val, +0.9 on test, with seed noise
  of about ±1–2. Single-window accuracy is unchanged.
- **Conclusion:** keep window-level training, with song-level averaging at inference. Whole-clip training
  doesn't improve this model. The current deployed model (`work/runs/final`) is unchanged.

## 2026-11-18: Song-level architecture (learned aggregator over windows)

**Why:** the previous test only pooled or averaged windows, so the model couldn't use song structure.
`aieq/songmodel.py` keeps the per-window CNN unchanged (what the STM32 runs) and adds a small learned layer
that reads the clip's window vectors (128 values each) in time order:
- **`attn`:** attention pooling, a learned weight per window (+7.0K params).
- **`gru`:** a GRU with 32 hidden units, which streams one window at a time (+16.5K).
- **`tconv`:** a 1-D conv across neighbouring windows (+13.2K).

**Training** (`train_song.py`):
- **Examples:** each one is a clip, as 8 random windows sorted in time.
- **Loss:** song cross-entropy + 0.5 × per-window cross-entropy.
- **Two variants:** fine-tuned from the current window model (20 epochs, lr 1e-3), or the GRU from scratch
  (60 epochs, lr 3e-3).
- **Recipe otherwise unchanged:** 75 % FMA, mixup.
- **Runs:** 3 seeds each, half the CPU, ~35 min for all 12 runs.

| model | val song | test song | test song (last epoch) | test window |
|---|---|---|---|---|
| current: window CNN + mean of probabilities | 0.689 ± 0.002 | 0.638 ± 0.006 | 0.640 | 0.587 |
| clip pooling, fine-tuned (s5) | 0.692 ± 0.005 | 0.647 ± 0.018 | 0.646 | 0.587 |
| attention, fine-tuned | 0.699 ± 0.017 | 0.633 ± 0.016 | 0.643 | 0.582 |
| GRU, fine-tuned | 0.675 ± 0.004 | 0.624 ± 0.013 | 0.645 | 0.581 |
| temporal conv, fine-tuned | **0.704** ± 0.006 | 0.623 ± 0.011 | 0.630 | 0.575 |
| GRU, from scratch | 0.682 ± 0.013 | 0.590 ± 0.016 | 0.598 | 0.487 |

Observations:
- **No song-level model beats the plain average on test.**
  - The best by validation (temporal conv, +1.5 points) is 1.5 points *worse* on test.
  - Every test difference is within about ±2 points, which is the noise level of 290 test songs plus seeds.
  - The learned aggregators mostly fit the validation set.
- **The per-window loss fixed from-scratch training** (GRU 0.682 val vs 0.592 for clip pooling in s5), but
  from scratch is still behind fine-tuning.
- **Likely reason: the data has little song structure to learn.**
  - Each example is a 30 s excerpt, usually one section of the song: no intro, verse/chorus or bridge
    sequence.
  - At the song level there are only ~5,000 training clips, of which 443 are GTZAN.
  - With that, the best a song model can do is roughly "average the windows", which the simple mean already
    does.
- **What would be needed:** full-length tracks with real structure, in large numbers. FMA full tracks are
  ~8 MB each, so 1,000+ songs would exceed the 5 GB download limit. MTG-Jamendo (full songs, genre tags,
  low-bitrate audio available) is the likely candidate.
- **Decision:** the deployed model stays the window CNN + averaging. The song-model code stays for future
  data.

## 2026-11-28: Training moved to the cluster; whole-song study design (results: next entry)

**Outcome so far.** Nothing has been trained yet; the next step is the person logging in to the cluster.
- **Restructure:** `aieq_model/` is now `ml/`. It follows `CLUSTER_PIPELINE.md`: push code, train in Slurm
  jobs on NCSA Delta, pull back only finished, validated runs and a `RESULTS.md`.
- **New study:** `ml/study.py` tests two separate questions on the cluster, using about 9,100 full-length
  songs that were never available before:
  1. Does training on full-length songs help?
  2. Does a model that reads the whole song beat today's average of 3 s windows?
- **Checks on the laptop, all without fitting:** 11 unit tests pass; the dry run passes; push → (simulated)
  cluster → pull was tested end to end in the scripts' local mode; a 3-song download through the real
  full-song pipeline worked.

### Why the data had to change

The 2026-11-18 entries found no gain from whole-clip training or learned song aggregators. The likely reason
is the data. Every example was a 30 s excerpt, and there were only about 5,000 of them. The 5 GB laptop limit
ruled out full-length songs. On the cluster that limit is gone.

**Literature check** (done by two Haiku subagents; several sources were read as abstracts only. Of the numbers
below I have checked only Won et al. against the paper):
- **Won et al. 2020** ("Evaluation of CNN-based Automatic Music Tagging Models", arXiv 2006.00751). A CNN on
  short 3.7 s chunks with averaged predictions beat models given 29 s inputs: MTG-Jamendo ROC-AUC 0.832 vs
  0.826, MTAT 0.913 vs 0.901. The authors credit the many more training examples that chunking gives.
- **Pons et al. 2018** (arXiv 1711.02520). Averaging predictions over a moving window beat predicting the
  whole song at once.
- **Aggregation methods:** I found no clean head-to-head of mean, attention and recurrent song-level layers
  on one benchmark. Attention (multiple-instance) pooling has been used for AudioSet (Kong et al. 2018,
  arXiv 1711.00927; from search summaries, paper not read).
- **What this means here:** averaging windows is a strong baseline, not a strawman. Any song-level model has
  to be compared against it with equal training, which the study does.

### Data: full-length FMA songs

- **Source:** FMA `fma_full`, 106,574 untrimmed tracks, CC licensed.
- **Selection:** songs whose genre tags map to exactly one GTZAN genre (the same rule as the 30 s FMA clips),
  1–10 minutes long, at most 10 per artist and 1,500 per genre. That gives 9,123 songs, 588 hours.
- **Size:** about 68 GB of mp3. Each song is fetched with one HTTP range request out of the remote zip,
  decoded on the node, and deleted. Only uint8 log-mel features are kept (about 12 GB): 0.5 dB steps below the
  song's loudest bin, so each window is still normalized exactly as on the device.
- **Split by artist:** about 80/10/10 train/val/test. FMA 30 s clips by val/test artists are now left out of
  training, which leaves 3,644 of the 4,588 clips. The new `base` baseline therefore has about 20 % less FMA
  data than the deployed model had. That isn't a fair comparison with the old numbers, but within the study
  every model gets the same data.

| genre | train | val | test (songs) | test artists |
|---|---|---|---|---|
| blues | 358 | 44 | 42 | 9 |
| classical | 744 | 118 | 113 | 23 |
| country | 336 | 13 | 79 | 16 |
| disco | 138 | 23 | 11 | 3 |
| hiphop | 1,165 | 193 | 142 | 31 |
| jazz | 960 | 90 | 165 | 32 |
| metal | 654 | 36 | 116 | 25 |
| pop | 1,205 | 113 | 182 | 55 |
| reggae | 458 | 80 | 45 | 13 |
| rock | 1,181 | 185 | 134 | 47 |

The genres are imbalanced, and disco is very thin (11 test songs from 3 artists). FMA-full results are
therefore reported as **balanced accuracy** (the mean of per-genre recall) as well as plain accuracy. The
disco numbers will be noise. FMA genre tags are chosen by the artists themselves, so the labels are noisier
than GTZAN's.

### Models

Every model shares the window CNN unchanged: ds16-32-64-64 depthwise-separable, 64×65 pooled log-mel input
(3 s), global mean+max pooling, linear head, **9,674 parameters** (counting BatchNorm). A song-level part reads
the song's window embeddings in time order. Each one also runs streaming: one window at a time with a few
hundred bytes of state, which the STM32 needs. The unit tests check that the streaming form gives the same
output as the batched form.

| song part | what it does | extra params | total | state on device |
|---|---|---|---|---|
| `win` | mean of the window probabilities (today's method) | 0 | 9,674 | 10 values |
| `pool` | running mean and running max of the window embeddings over the whole song → the CNN's own head (the CNN's pooling stretched from 3 s to the song) | 0 | 9,674 | 128 values |
| `attn` | attention pooling: a learned score per window, softmax over the song computed online, weighted mean → CNN head | 129 | 9,803 | 130 values |
| `gru` | LayerNorm → Linear 128→12 → GRU(12) → head on [mean of states, last state] | 2,734 | 12,408 | 24 values |

### Experiment design

- **Stage `win`:** the window CNN trained on single windows with today's recipe (60 epochs, lr 3e-3, mixup,
  EMA), on `base` (GTZAN + FMA 30 s) or `full` (base + full songs, half of each batch). 3 seeds. This answers
  question 1.
- **Stage `song`:** every song part is fine-tuned for 20 epochs from the stage-`win` model with the same data
  and seed. Each example is a whole song: 16 windows, one from each sixteenth of the song, in time order. The
  loss is song cross-entropy plus 0.5 × per-window cross-entropy. `win` is trained the same 20 extra epochs as
  the control, so every model gets equal compute. This answers question 2.
- **Evaluation, song level:**
  - GTZAN val/test: 197/290 clips of 30 s, 10 windows each; comparable with every earlier entry.
  - FMA full-length val/test: about 900 songs each, up to 40 evenly spaced windows covering the whole song.
  - Model and epoch selection use validation only: the mean of GTZAN val accuracy and FMA val balanced
    accuracy.
- **Total:** 30 runs, all float. If a song part wins, it then needs quantization-aware training and a C port
  (see below).

### Limitations
- FMA genres are artist-assigned and are mapped to GTZAN's 10 genres. Full-length test accuracy is therefore
  a noisy measure, especially for disco and country.
- 3 seeds. Earlier entries showed seed noise of about ±1–2 points on GTZAN test, so differences under about
  2 points will not be meaningful.
- Download speed from the FMA server is unknown. On the laptop, 3 songs took 12 s, not counting reading
  the zip directory.

### Open questions / next steps
1. **Run it.** The person runs `make connect`, then `make setup && make smoke && make train`. Expected about
   5–10 SU (A40 at 0.5 SU per GPU-hour), plus queue time.
2. If `full` data helps the window model: quantize it (`quantize.py`, QAT ≈ 20 min) and regenerate the STM32
   weights with `make -C stm32-fft genre-model`. Cost: one more small job.
3. If a song part helps on validation and holds on test: port it to C. `pool` and `attn` are a few lines in
   `genre.c` (running sums). `gru` needs about 3K int8 weights and a fixed-point GRU. On the board, a song is
   then analyzed as a stream of windows.
4. If neither helps: try more data before more architecture. MTG-Jamendo has 55k full tracks, but is
   non-commercial and 150+ GB; whether its audio is full-length or 30 s is unverified. Another option is
   longer training on `full`.

## 2026-11-29: Whole-song study results: no clear win; the full-length-data test was confounded

**Outcome.**
- **No song-level model clearly beats averaging 3 s windows.** Attention pooling (+129 parameters) has the best
  validation score and is ahead on FMA full-length songs by 1.5 points, but ties on GTZAN (+0.2).
- **The small GRU is clearly worse** (6 to 7 points lower on GTZAN test on `base`).
- **"Does full-length data help?" is not answered.** My sampling was unbalanced by genre (below).
- **The deployed model stays.** All numbers are float; nothing was quantized or ported.

30 runs (3 seeds each) on one A40; code version 14579b25e8e6. Data prep took 51 min (67 GB fetched at 35 MB/s; 9,107
of 9,123 songs decoded) and training 20 min: about 0.6 SU, against my estimate of 5-10. Full tables:
`results/RESULTS.md`. Mean of 3 seeds, sample sd in brackets (RESULTS.md shows population sd, which is smaller):

| stage / data / song part | params | val score | GTZAN test | FMA test | FMA test balanced | balanced without disco |
|---|---|---|---|---|---|---|
| win / base (window average, **reference**) | 9,674 | 0.582 (0.007) | 0.624 (0.012) | 0.482 (0.013) | 0.490 (0.002) | 0.514 |
| song / base / win (20 more epochs, control) | 9,674 | 0.578 (0.001) | 0.611 (0.005) | 0.473 (0.005) | 0.468 (0.001) | 0.507 |
| song / base / pool | 9,674 | 0.585 (0.005) | 0.629 (0.022) | 0.481 (0.010) | 0.472 (0.011) | 0.507 |
| song / base / attn | 9,803 | **0.594** (0.001) | 0.626 (0.019) | 0.497 (0.009) | 0.507 (0.008) | 0.526 |
| song / base / gru | 12,408 | 0.503 (0.024) | 0.556 (0.041) | 0.443 (0.011) | 0.431 (0.011) | 0.472 |
| win / full | 9,674 | 0.556 (0.016) | 0.621 (0.015) | 0.520 (0.002) | 0.458 (0.004) | 0.509 |
| song / full / win | 9,674 | 0.553 (0.018) | 0.606 (0.019) | 0.523 (0.009) | 0.465 (0.010) | 0.517 |
| song / full / pool | 9,674 | 0.567 (0.022) | 0.634 (0.012) | 0.521 (0.009) | 0.457 (0.008) | 0.508 |
| song / full / attn | 9,803 | 0.572 (0.018) | 0.631 (0.010) | 0.531 (0.009) | 0.481 (0.012) | 0.524 |
| song / full / gru | 12,408 | 0.508 (0.015) | 0.580 (0.043) | 0.486 (0.011) | 0.426 (0.006) | 0.470 |

**Which baseline.** The control (the window model trained 20 epochs longer) got slightly worse, so comparing with it
flatters the song models. The fair reference is the better one, `win / base`. Against it, attention's paired
per-seed differences are GTZAN test -1.4, +1.4, +0.7 points; FMA test +0.8, +1.4, +2.3; FMA balanced +0.6, +2.1, +2.4.
All three FMA seeds agree in sign, but they share one test set of 1,028 songs and per-song predictions were not
saved, so no significance test was possible. I would call this suggestive, not established. Against the weaker
control the balanced gain looks like +3.8 points, but half of it is disco, which has 11 test songs.

**Why the full-data question is confounded (my mistake).** The FMA 30 s set is close to balanced (500 clips per
genre, disco 185). The full-length set is not (138 disco to 1,199 pop), and the sampler draws songs uniformly, so half
of every `full` batch followed that skewed distribution. Plain FMA accuracy rose (0.482 to 0.520) while balanced
accuracy fell (0.490 to 0.458) and disco recall went to 0. That is what a shifted genre prior does. Without disco,
balanced accuracy is about equal (0.514 vs 0.509). The two effects cannot be separated in these runs. The `full`
models were also still improving slowly (best epochs 41-57 of 60), so equal training length may be short for them.

**Absolute level.** On full-length FMA songs every model gets only 44-53 %, against 56-63 % on GTZAN. FMA's labels are
noisier and its music differs. Blues recall is 1-13 % everywhere.

**Next.** (1) Genre-balanced sampling of the full-length songs, for `win` and `attn`, and save per-song test
predictions for a paired test; no new data prep, about 20 min, under 0.5 SU. (2) If attention holds up there,
quantize it and port it to C. The GRU can be dropped.

## 2026-11-29: Search set up (183 configurations); not submitted yet, no results

**Why these ideas** (I opened each source named here):
- **Distillation from a pretrained teacher.** On GTZAN, with probes on frozen models, MERT-95M reports 0.786, MERT-330M
  0.793, MusiCNN 0.790 and Jukebox 0.797 (MERT paper, Table 1, arXiv 2306.00107). MARBLE (arXiv 2306.10548) uses the
  fault-filtered split we use; I have not confirmed the MERT paper's split file is identical. Our 10K-parameter model
  is at 0.62-0.65. CP-Mobile, the DCASE 2023 low-complexity winner, lost 3.4 points without distillation (Schmid et al.
  2023; a larger student on acoustic scenes, so the gain may not transfer). Our earlier distillation used a weak
  0.71-validation teacher.
- **BC-ResNet-1** (arXiv 2106.04140): under 10K parameters, 96.6 % on speech commands. Reimplemented with causal
  temporal convolutions (see `aieq/archs.py`): centered ones would need about 9 KB more RAM. This is a variant, not an
  exact reproduction.
- **Freq-MixStyle and random EQ** against the GTZAN/FMA recording differences; **genre-balanced sampling** to fix the
  flaw in the first study.

**Teacher** (`teacher.py`): MERT-95M (CC BY-NC, non-commercial) and AST embeddings averaged over up to 8 x 10 s of each
song, so the soft label reflects the whole song. Training songs get out-of-fold predictions grouped by artist. The
pretrained models may have heard GTZAN or FMA audio without labels (MERT) or other audio with tags (AST).

**Protocol against picking a lucky model.** Stage 1: 183 configurations, one seed, validation only. Stage 2: the top 6
and the current recipe with 5 new seeds; song-level fine-tunes of the best 3; the winner is chosen by mean validation;
test is then computed for the winner and the reference, with a paired bootstrap over songs. The GTZAN test set has
been looked at in many earlier entries, so it is no longer pristine.

**Checked without fitting:** 39 unit tests (balanced sampling, batch values, streaming equality of every architecture,
causality, chip limits); real caches load; MERT loads as a plain HuBERT with all weights matching. The training loop
and the teacher have not been run; `search_smoke` does that on the cluster before anything else starts.

## 2026-11-30: Search stage 1 finished (validation only); final round still queued

183 of 183 runs finished, none failed (9.7 GPU-hours, about 5 SU). The reference recipe in the new code scores 0.5816 on
validation (old code 0.582 +- 0.007). No student test scores have been computed.

- **Teacher:** MERT layers 5, 8, 11 + AST with an MLP probe, chosen by validation: GTZAN val 0.787, FMA full val 0.667
  (balanced 0.591). Its log also printed test accuracy (GTZAN 0.848, FMA full 0.638), which played no part in any
  choice. GTZAN out-of-fold accuracy on training songs is 0.867, inflated because GTZAN has no artist ids to group
  by. Both pretrained models may have heard GTZAN audio, so 0.848 may be optimistic.
- **Distillation, which I expected to help most, shows no average benefit in the random part** (120 runs, kd 0 / 0.5 /
  0.8 / 0.95: 0.615 / 0.616 / 0.616 / 0.606). In the small 60-epoch grids it gained -0.3 to +3 points, one seed each.
- **Differences in the random part's averages:** learning rate 5e-3 vs 1.5e-3 +2.2 points; random EQ 8 dB vs none
  +1.5; Freq-MixStyle +1.4; 200 vs 100 epochs +1.4; balanced sampling (1.0 vs 0.5) +0.8. These are averages over
  other random settings, one seed, not controlled comparisons.
- **The unbalanced-sampling flaw is confirmed as real:** with 70 % full-length songs, validation goes 0.537
  (uniform) -> 0.596 (balanced). Balanced full-length data is then no worse than the old mix (0.583-0.596 vs
  0.584), but not clearly better.
- **Best single run:** 0.662 (the best of 183, so optimistic), ds16-32-64-64, the deployed network's size. BC-ResNet
  reaches 0.649 with about a third of the estimated RAM.

## 2026-11-30: Search final round finished: the new recipe holds up on fresh seeds (float; not quantized yet)

**Outcome.** On 5 fresh seeds the winner beats today's recipe on the 290 GTZAN test songs, 0.728 +- 0.019 vs 0.632 +- 0.017
(difference +9.6 points, 95 % bootstrap over songs +5.3 to +13.8), and on full-length FMA songs, 0.523 vs 0.495 (+2.8, +0.7 to
+4.8; balanced 0.571 vs 0.523). Same network size, 9,674 parameters. Float weights; the deployed model is unchanged.

- **Run:** job 24779255, 80 runs, 5 h 12 min on one A40 (about 2.6 SU, under the 3.3 expected). Table: `results/SEARCH.md`.
- **Winner by mean validation (the planned rule):** ds16-32-64-64, kd 0.8, mix (.25, .75, 0), balanced sampling, `pool` song part
  with 20 fine-tuning epochs, 0.6684. The top three (`pool` 0.6684, `attn` 0.6674, plain window average 0.6666) are within
  0.002, less than the spread between seeds (0.654-0.686 for `pool`). The song part therefore adds nothing detectable;
  what changed is the training recipe (reference: 0.5825).
- **Seed-to-seed test range of the winner:** 0.700-0.752 on GTZAN.
- **GTZAN test recall, reference -> winner (mean of 5 seeds):** blues .50 -> .47, classical 1.0 -> 1.0, country .49 -> .75, disco
  .62 -> .95, hiphop .64 -> .81, jazz .59 -> .93, metal .90 -> .84, pop .81 -> .57, reggae .69 -> .72, rock .12 -> .31. Pop got
  clearly worse; rock is still weak.
- **Caveats.** (1) The bootstrap covers songs, not the choice of configuration; that is what the fresh seeds and validation-only
  choice are for. (2) The GTZAN test set has been looked at in many entries. (3) The teacher's pretrained models (MERT, AST) may have
  heard GTZAN audio. The student only sees teacher labels for training songs, but the effect cannot be ruled out. (4) Several
  recipe changes were made together, so this run does not say which one helps; round 2 is for that. (5) The deployed quantized
  model (0.655) was trained on more FMA 30 s clips than the reference here, so compare 0.728 with 0.632, not with 0.655.
- **Next.** Quantization job 24819451 (group ae40c69fb1, window average, 5 seeds x 2 bit layouts; seed and layout chosen by
  validation, test scored once). I chose the window-average model because it ties on validation and needs no new firmware
  code; its training-from-scratch test scores have not been looked at. Round 2 (24794005) is still queued.

## 2026-12-01: New model quantized for the chip (8-bit, 75.5 % GTZAN test); round 2 finds no better recipe

**Outcome.** The quantized model of the new recipe scores **0.755 on the 290 GTZAN test songs** (deployed model: 0.655) and
0.523 on full-length FMA test songs (balanced 0.579). It is 8-bit, 10,331 bytes, the same ds16-32-64-64 network (9,088 weights),
so the firmware needs no code change. Round 2 (111 runs) finds no single change that beats the recipe by more than seed noise.

- **Jobs:** quantization 24819451 (15 min) and round 2 24794005 (8 tasks, 58-80 min each), both on A40s, finished 3:50 and
  4:50 PM. They had waited about a day: round 2 was submitted with `--nice=500` so it would wait behind the final round, and I
  forgot to remove that afterwards. On Dec 1 I removed it and let both jobs also use the A100 and preemptible queues. Both then
  ran on regular A40s: 9.1 GPU-hours, about 4.6 SU.
- **Quantization** (`results/deploy/ae40c69fb1/`): 5 seeds x 2 bit layouts, 30 epochs of quantization-aware training each,
  chosen by validation on the reloaded bytes. 8-bit beat the 4-bit layout (6,363 bytes) on every seed (validation
  0.664-0.684 vs 0.657-0.675). The chosen seed (11) is 0.684 on validation, float 0.669: quantization-aware training
  gained, not lost. Only that one model was scored on test.
- **Test recall, GTZAN:** blues .58, classical 1.0, country .73, disco .93, hiphop .78, jazz .96, metal .93, pop .63, reggae .77,
  rock .31. **FMA full:** blues .12, classical .64, country .46, disco 1.0 (11 songs), hiphop .67, jazz .42, metal .76, pop .20,
  reggae .89, rock .63.
- **Caveat.** 0.755 is one seed. It was chosen on validation, so test did not pick it, but the float seeds ranged 0.700-0.752
  on GTZAN test, so expect about 0.73 from this recipe in general.
- **Round 2** (`results/SEARCH2.md`; validation only, 3 seeds, center 0.667 +- 0.015): nothing beats the center by more than
  +0.004, well inside the seed spread. What matters, by how much removing it hurts: MixStyle (-0.027), MixStyle and random EQ
  together (-0.049), balanced sampling (0.5: -0.021), distillation (kd 0: -0.016), random EQ (-0.013). Adding full-length
  windows to the mix hurts (-0.013 to -0.018). Larger networks within the chip limit, BC-ResNet, longer training, other
  learning rates, mixup and stronger SpecAugment do not help. So no retraining: the recipe is at a plateau for this network size.
- **Firmware:** C tables regenerated from this model (see the STM32 log, `REPORT.md` in the project root).
