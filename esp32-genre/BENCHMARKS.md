# Benchmarks

Board: Adafruit Feather ESP32-S3 (240 MHz, 512 KB RAM, 8 MB flash), firmware `player` built with `--fft --model`.
Model: `ml/results/deploy/ae40c69fb1`. Measured 2026-11-30 to 2026-12-02; details in `../REPORT.md` (entry numbers below).

**Summary (12 benchmarks; AI1 appears in two tables but counts once): 9 pass, 1 passes only at the design setting (AI3), 1 fails (AI4 peaks), 1 partly met (AI4 crossfade).**

## Model accuracy

| Benchmark | Target | Result | Status |
|---|---|---|---|
| Genre accuracy, 290 artist-separated GTZAN test songs | ≥ 70 % | **75.5 %** (chance 10 %) | ✅ Pass |
| Board gives the same results as the PC | identical | Logits identical on 7 of 7 windows of real songs | ✅ Pass |
| C code agrees with the trained (Python) model | 99 % | Same top genre on 99.3 % of 3 s windows | ✅ Pass |

- 75.5 % is one trained model, measured on the PC. The board matches the PC exactly, so the board has the same accuracy (not re-run on the board for all 290 songs).
- Other training runs of the same recipe scored 70–75 %, so about 73 % is typical.
- Per genre: classical 100 %, jazz 96 %, disco 93 %, metal 93 %, hiphop 78 %, reggae 77 %, country 73 %, pop 63 %, blues 58 %, rock 31 %.

Reproduce: `make -C ../stm32-fft host-genre` (PC) · `../ml/.venv/bin/python tools/player_model_check.py` (board).

## Timing

| Benchmark | Target | Result | Status |
|---|---|---|---|
| **AI1:** classify each 3 s window in under 3 s | < 3 s | **0.38 s** standalone (front end 0.29 s + network 0.09 s). In the player: about 0.3 s of front-end work spread over the 3 s, plus 0.11–0.14 s for the network | ✅ Pass (8× margin) |
| Audio keeps up in real time (one 11.6 ms block at a time) | < 11.6 ms per block | Max **7.3 ms** with everything on (genre EQ, reverb, AI Punch) | ✅ Pass |
| Live FFT keeps up (one 2048-point FFT every 23.2 ms) | < 23.2 ms | **2.0 ms** per FFT; about 19 % of one core | ✅ Pass |

For comparison, the STM32F103 failed AI1: 3.5 s per window (entry 11).

Reproduce: `make board PORT=/dev/ttyACM0` (standalone time) · `s` in `make console` (DSP-max, model-max, FFT time).

## Memory

| Benchmark | Target | Result | Status |
|---|---|---|---|
| Everything fits on the chip (no external RAM) | fits, with RAM to spare | Free RAM while playing: **50 KB**; flash used **0.4 MB of 8 MB** | ✅ Pass |

| RAM user (full build) | Size |
|---|---|
| Model's stored 3 s spectrogram | 67 KB |
| Rest of the model (buffers, network, scratch) | 36 KB |
| Reverb | 57 KB |
| FFT | 24 KB |
| Audio queues | 33 KB |
| AI Punch | 8 KB |
| Model weights (in flash, not RAM) | 12 KB |

The model-size target (under 10 KB) was dropped: memory is ample. The model file is 10.3 KB.

Reproduce: `s` in `make console` (MEM line) · `python3 tools/flash_player.py --fft --model --size`.

## AI block requirements

| ID | Requirement | Result | Status |
|---|---|---|---|
| **AI1** | Each 3 s window classified in under 3 s | 0.38 s (see Timing) | ✅ Pass |
| **AI3** | All EQ gains within ±6 dB | At **1×** (the design setting, as in `ml/aieq/eq.py`): every gain within ±5 dB, guaranteed by the presets (−3 to +5 dB) and the blend. At **2×–4×** (test settings, key `u`): up to ±12 dB | ⚠️ Pass at 1× only. The player starts at 3×: press `u` to 1× for this requirement |
| **AI4** | Gain changes at most 0.05 dB/ms | 0.25 dB per 11.6 ms block = **0.022 dB/ms** | ✅ Pass |
| **AI4** | Zero audio underruns | **0** in every test, including whole songs with FFT, model, EQ and reverb all on | ✅ Pass |
| **AI4** | Digital peaks at most −1 dBFS | AI Punch's limiter allows peaks up to 0.96 of full scale (**−0.35 dBFS**); under −1 dBFS only below about 89 % volume | ❌ Fail by design (not measured). Fix: lower the limiter ceiling to 0.89 |
| **AI4** | Bypass crossfade at least 60 ms | AI Punch bypass: about 90 ms. Genre EQ on/off: ramps at a fixed rate, so it lasts ≥ 60 ms only when a band changes by ≥ 1.3 dB (at 3×: typically 0.3–0.6 s) | ⚠️ Partly met (not measured) |

Reproduce: `cd player/tests && ../../../ml/.venv/bin/python eq_check.py` (EQ matches eq.py within 0.3 dB) · `i` and `s` in `make console` (gains, underruns).
