# How the player works (1-minute version)

**What it is:** a music player on an ESP32-S3 that listens to the song it is playing, guesses its genre with a small neural network, and sets a 10-band equalizer to match. Everything runs on the board; nothing goes to a PC or the internet.

## Hardware

Adafruit Feather ESP32-S3 (2 cores at 240 MHz, 512 KB RAM, 8 MB flash) · microSD card (songs) · PCM5122 DAC → headphone amplifier · 128×64 OLED and rotary encoder.

## Signal path

```
SD card (WAV, 44.1 kHz stereo) ─┬─► genre EQ ─► reverb (optional) ─► AI Punch ─► DAC ─► headphones     core 0
                                └─► 22,050 Hz mono ─► FFT (43 per second) ─► OLED bars / PC viewer    core 1
                                                    └─► genre model, every 3 s ─► sets the genre EQ
```

The model and FFT hear the song as stored, before any effects.

## The genre model

- **Input:** 3 s of audio → 130 FFTs → 128 mel bands, in dB relative to the window's loudest point → shrunk to 64×65.
- **Network:** small convolutional network. A 3×3 convolution with 16 channels, then 3 depthwise-separable blocks of 32, 64 and 64 channels (each followed by pooling), then mean and max over the whole window → 10 genre scores. **9,674 weights**, 8-bit integers.
- **Output:** probabilities for blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock. The song's genre is the average over all its 3 s windows so far.
- **Speed:** about 0.3 s of FFT work spread over each 3 s, plus 0.13 s for the network.
- **Matches the PC:** the board's results are identical to the PC version's.

## Data and accuracy

- **Trained** on the NCSA Delta GPU cluster, never on the laptop.
- **Data:** GTZAN (10 genres, 30 s clips) plus about 4,600 matching FMA clips (each training batch is 1/4 GTZAN, 3/4 FMA). The model also learned from a large pretrained "teacher" model (distillation).
- **Test:** GTZAN's artist-separated split, where no artist appears in both training and test: **75.5 % of 290 test songs** correct (chance is 10 %); other training runs of the same recipe scored 70–75 %. Best: classical 100 %, jazz 96 %, disco and metal 93 %. Weakest: rock 31 %, blues 58 %, pop 63 %.

## The equalizer

- **Filters:** 10 peaking filters, 31 Hz to 16 kHz.
- **Gains:** each genre has a preset curve; the curves are mixed by the song's genre probabilities.
- **Strength:** ×1 to ×4 (start: ×3), each band limited to ±12 dB. The whole song is turned down by the largest boost, so it can't clip.
- **Smooth:** it changes gradually, so new results every 3 s don't click.

**AI Punch** (from the earlier Arduino sketch, separate from the model): a bass boost (+4 to +9 dB, less for bass-heavy songs), a +2 dB treble lift, automatic loudness evening, and a limiter. Switch it off (`a`) when testing the EQ.

## Memory (full build: player + FFT + model)

| | Size |
|---|---|
| Flash used | 0.4 MB of 8 MB (model weights: 12 KB) |
| RAM used by our code, largest parts | model's 3 s spectrogram 67 KB · rest of the model 36 KB · reverb 57 KB · FFT 24 KB · AI Punch 8 KB · audio queues 33 KB |
| RAM still free while playing | about 50 KB |

## Timing (measured)

Each 11.6 ms block of audio takes at most about 7 ms with everything on (EQ, reverb, AI Punch). FFT work uses about 19 % of core 1. Zero audio dropouts in every test.

Commands: see `COMMANDS.md`. Full history and measurements: `../REPORT.md`.
