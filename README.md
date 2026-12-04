# Digital audio player with an onboard AI equalizer (ECE 445, Fall 2026)

A music player on an ESP32-S3. While a song plays it listens to the audio, a small neural network guesses the genre
every 3 s, and a 10-band equalizer is set from the genre. Everything runs on the board.

- **Model:** a 9,674-parameter CNN, 8-bit, 10 genres (GTZAN labels). **75.5 %** of the 290 artist-separated GTZAN test
  songs right (chance is 10 %), 0.38 s per 3 s window on the ESP32-S3. The board's output is bit-identical to the PC build.
- **Measured results:** [`esp32-genre/BENCHMARKS.md`](esp32-genre/BENCHMARKS.md). How it works:
  [`esp32-genre/SYSTEM.md`](esp32-genre/SYSTEM.md). Full work log: [`REPORT.md`](REPORT.md) (firmware) and
  [`ml/REPORT.md`](ml/REPORT.md) (model).

## Hardware

| Part | Notes |
|---|---|
| Adafruit Feather ESP32-S3, 8 MB flash, no PSRAM | 2 cores at 240 MHz, 512 KB RAM |
| Adafruit microSD card breakout (SPI) | card formatted FAT32 |
| PCM5122 I2S DAC board | no MCLK wired: the board must make its own clock from BCK |
| Headphone amplifier after the DAC | keep its volume low at first |
| SSD1306 128 x 64 OLED, I2C (address 0x3D or 0x3C) | on the Feather's STEMMA QT port |
| Adafruit I2C QT rotary encoder (seesaw), address **0x37** | A0 address jumper closed (default is 0x36) |

### Wiring

| Signal | Feather ESP32-S3 GPIO |
|---|---|
| SD SCK / MOSI (DI) / MISO (DO) / CS | 36 / 35 / 37 / 5 |
| DAC BCK / LRCK (WSEL) / DIN | 9 / 10 / 11 |
| STEMMA QT SDA / SCL (OLED, encoder) | 3 / 4; GPIO 7 switches STEMMA QT power (the firmware turns it on) |

## Software setup (Linux)

1. **ESP-IDF v5.4** ([install guide](https://docs.espressif.com/projects/esp-idf/en/v5.4.2/esp32s3/get-started/linux-macos-setup.html)),
   target esp32s3. The scripts source `~/esp/env.sh` by default. With a standard install, point them at its export script:
   `export ESP_ENV=$HOME/esp/esp-idf/export.sh`.
2. **Python 3.12** for the PC tools and checks:

       python3 -m venv ml/.venv
       ml/.venv/bin/pip install -r ml/requirements.txt matplotlib pytest

3. Your user needs access to the serial port (`/dev/ttyACM0`, usually the `dialout` group). The STM32 parts also need
   the Arm GNU toolchain (`arm-none-eabi-gcc`) and `stlink-tools`.

## Run it on the board

All commands from `esp32-genre/`. Full list: [`esp32-genre/COMMANDS.md`](esp32-genre/COMMANDS.md).

1. **Put songs on the card:** WAV, 44.1 kHz, stereo, 16-bit, in the card's root folder (played in name order, from
   `TRACK001.WAV`). Either copy them with a card reader, or keep the card in the breakout and use the loader:

       make flash-sdload PORT=/dev/ttyACM0
       ../ml/.venv/bin/python tools/sd_put.py put song.mp3 --start 30 --seconds 30   # converts and copies, CRC-checked
       ../ml/.venv/bin/python tools/sd_put.py ls

2. **Flash the player** with the live spectrum and the genre model:

       python3 tools/flash_player.py --fft --model

   If flashing cannot connect: hold BOOT, tap RESET, release BOOT, and try again.
3. **Control it:** the encoder (tap: play/pause, turn: volume, hold 0.8 s: AI Punch on/off), or the keyboard console:

       make console PORT=/dev/ttyACM0     # p play, n/b next/previous, g genre so far, e genre EQ on/off, s status

   It starts paused at 10 % volume, with the genre EQ off (press `e`). `make player-live PORT=/dev/ttyACM0` shows the
   spectrum and genre in a window on the PC.

## Check that your board matches ours

    ../ml/.venv/bin/python tools/player_model_check.py    # board vs PC on real windows: logits must be identical
    python3 tools/player_check.py                         # FFT packets and 3 frames vs numpy (muted)

On the PC, without a board (needs the GTZAN dataset, downloaded to `ml/work/data` by `ml/aieq/data.py`):

    make -C stm32-fft host-genre     # C pipeline vs the Python model on all 290 test songs: 0.755 both
    make test                        # unit tests of the training code (no training)

## The model

The deployed model is [`ml/results/deploy/ae40c69fb1/`](ml/results/deploy/ae40c69fb1): `model.bin` (10,331 bytes),
its metrics, and `float.pt` (the float checkpoint it was quantized from). The C weights in `stm32-fft/genre_model.c` are
generated from it; to change models, regenerate and reflash:

    make -C stm32-fft genre-model                     # or: tools/gen_genre.py --model-dir <folder>
    cd esp32-genre && python3 tools/flash_player.py --fft --model

**Retraining** runs on a Slurm GPU cluster (we used NCSA Delta; the laptop never trains). Method:
[`CLUSTER_PIPELINE.md`](CLUSTER_PIPELINE.md); steps: [`ml/RUNBOOK.md`](ml/RUNBOOK.md). In short: copy
`ml/cluster.env.example` to `ml/cluster.env` and fill it in, `make connect`, `make setup`, `make prep` (downloads GTZAN and
FMA on the cluster), then the search (`ml/search.py`, `ml/search2.py`) and quantization (`ml/quant_search.py`,
`ml/cluster/jobs/quant.slurm`), and `make pull-results`. One search round is a few A40 GPU-hours.

## Layout

| Folder | What |
|---|---|
| `esp32-genre/player/` | the player firmware (ESP-IDF): SD playback, genre EQ, reverb, AI Punch, OLED, encoder, FFT, model |
| `esp32-genre/` | other ESP32-S3 firmware (classifier test, SD test, FFT monitor, SD loader) and the PC tools |
| `stm32-fft/` | the portable C pipeline shared by both boards (FFT front end, mel spectrogram, integer CNN, generated model) and the older STM32 NUCLEO-F103RB firmware |
| `ml/` | the genre model: data, training, search, quantization, cluster tooling, results |
| `stm32-blink/` | first STM32 toolchain test |
| `prevcode.cpp` | the original Arduino player sketch (AI Punch comes from it) |

## Not included

- **Datasets and audio:** GTZAN, FMA and DEAM are downloaded by the code; the test songs and WAV files are not in the repo.
- **`stm32-fft/genre_clip.c`**, the 3 s GTZAN test clip built into the STM32 firmware and the ESP32 classifier test
  (`esp32-genre/main`). Make it with `make -C stm32-fft genre-clip` once GTZAN is downloaded. The player does not need it.
- **Training runs and checkpoints** other than the deployed model; teacher models (MERT, AST) are downloaded on the cluster.
