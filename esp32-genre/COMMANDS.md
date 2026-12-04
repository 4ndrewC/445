# ESP32-S3 commands

All commands run from `~/Programming/445/esp32-genre`. The board is `/dev/ttyACM0` (check with `ls /dev/ttyACM*`).

Only one program can use the board's port at a time: close the console or the live viewer before flashing or starting the other one.

## Flash the music player

```bash
python3 tools/flash_player.py                  # player only
python3 tools/flash_player.py --fft            # + live spectrum (OLED bars, live viewer)
python3 tools/flash_player.py --model          # + genre classifier and genre EQ
python3 tools/flash_player.py --fft --model    # everything (the usual build)
```

| Option | Does |
|---|---|
| `--port /dev/ttyACM0` | Board port (this is the default) |
| `--build-only` | Compile without flashing |
| `--size` | Print the memory summary after building |

The same thing through make: `make flash-player PORT=/dev/ttyACM0 FFT=1 MODEL=1`.

The player starts paused at 10 % volume. Keep the amplifier knob low before playing.

If flashing keeps failing: hold BOOT, tap RESET, release BOOT, and try again.

## Console (keyboard control)

```bash
make console PORT=/dev/ttyACM0
```

Each key acts immediately (no Enter). The console echoes the key, and the board confirms what it did.

**Playback**

| Key | Does |
|---|---|
| `p` | Play / pause |
| `n` | Next song (wraps around) |
| `b` | Previous song (wraps around) |
| `l` | List the song queue, numbered (`>` marks the current one) |
| *number*, then Enter | Play that song of the queue, e.g. `3` Enter (Backspace corrects, Esc cancels) |
| `r` | Back to the start of the current song |
| `+` / `-` | Volume up / down by 1 % |

**Sound**

| Key | Does |
|---|---|
| `a` | AI Punch on / off (bypass keeps its peak limiter) |
| `R` | AI Punch: forget what it learned and learn again (capital R) |
| `v` | Extreme reverb on / off |
| `e` | Genre EQ on / off (`--model` builds; off at start) |
| `u` | Genre EQ strength: 1× → 2× → 3× → 4× (starts at 3×; each band limited to ±12 dB) |
| `t` | Genre EQ from the blend of genres (default) or the top genre's preset only |

**Analysis** (the model needs the FFT and the EQ needs the model, so these switch each other as needed)

| Key | Does |
|---|---|
| `F` | FFT on / off (capital F). Off also turns the model and EQ off. |
| `m` | Model on / off. On also turns the FFT on; off also turns the EQ off. |
| `g` | The song's predicted genre so far: top 3, how many 3 s windows, and the last 3 s |
| `i` | The song's EQ before vs after classification, per band: flat, the 1× genre mix, the current setting, with pre-gain, the top genre's preset, and what is applied now |

**Information**

| Key | Does |
|---|---|
| `s` | Status: song, play state, switches, timings, genre and EQ, memory, I2C devices |
| `q` | Quit the console (doesn't change the board) |

For an EQ A/B test: press `a` (AI Punch off, so its own bass boost and compressor don't mask the EQ), then toggle `e`. The EQ
lowers the whole song by its largest boost so it can't clip (about −6 dB at 1×, up to −15 dB at 3×), so raise the volume with
`+` while it is on.

## Board controls (encoder)

| Action | Does |
|---|---|
| Tap | Play / pause |
| Turn | Volume (printed in the console when you stop turning) |
| Hold 0.8 s | AI Punch on / off |

## Live FFT viewer

```bash
make player-live PORT=/dev/ttyACM0             # window: spectrum + 10 s spectrogram, genre in the title
make player-live PORT=/dev/ttyACM0 TEXT=1      # one status line per second, no window
```

It only updates while a song plays; tap the encoder to play. Close the window or press Ctrl-C to stop.

## Songs on the SD card

The player plays every WAV file (44.1 kHz, stereo, 16-bit) in the card's root folder, in name order.

To change the songs without taking the card out, flash the loader (this replaces the player until you flash it again):

```bash
make flash-sdload PORT=/dev/ttyACM0
```

Then:

```bash
../ml/.venv/bin/python tools/sd_put.py ls                     # list files and free space
../ml/.venv/bin/python tools/sd_put.py put song.mp3           # convert and copy one song (whole song)
../ml/.venv/bin/python tools/sd_put.py put song.mp3 --start 30 --seconds 30 --name mysong.wav
../ml/.venv/bin/python tools/sd_put.py test                   # 10 GTZAN test clips, one per genre, random (--seed 445)
../ml/.venv/bin/python tools/sd_put.py demo                   # first GTZAN test clip of each genre + 2 DEAM songs
../ml/.venv/bin/python tools/sd_put.py rm mysong.wav          # delete one file
```

- Existing files are only replaced with `--force`.
- Each file is checked twice (data received, then read back from the card) before it gets its final name.
- About 15 s per 30 s song.

When done, put the player back: `python3 tools/flash_player.py --fft --model`.

## Checks (all muted: volume 0, restored afterwards)

```bash
python3 tools/player_check.py                              # FFT packets + 3 frames vs numpy (--fft builds)
python3 tools/player_song.py                               # whole song's FFTs + OLED pictures -> track001_player_fft.png
../ml/.venv/bin/python tools/player_model_check.py         # board's genre results vs the PC, must be identical (--model builds)
cd player/tests && ../../../ml/.venv/bin/python eq_check.py    # genre EQ vs ml/aieq/eq.py (PC only, no board)
g++ -O2 -std=c++17 -Iplayer/main player/tests/reverb_test.cpp -o /tmp/rt && /tmp/rt    # reverb (PC only)
```

## Changing the genre model

The board's model comes from `../stm32-fft/genre_model.c`. After a new model appears in `ml/results/deploy/`:

```bash
cd ../stm32-fft && ../ml/.venv/bin/python tools/gen_genre.py --model-dir ../ml/results/deploy/<new id> && cd ../esp32-genre
python3 tools/flash_player.py --fft --model       # rebuild and flash
```

`make -C ../stm32-fft genre-model` does the same for the current default folder (`ml/results/deploy/ae40c69fb1`).

## Other firmware (older tests)

| Command | Does |
|---|---|
| `make board PORT=/dev/ttyACM0` | Classifier test on a 3 s clip stored in flash; compares with the PC |
| `make qemu` / `make check` | The same classifier test in the emulator, no board needed |
| `make sdtest PORT=/dev/ttyACM0` | SD card wiring test |
| `make flash-live PORT=/dev/ttyACM0`, then `make live PORT=/dev/ttyACM0` | FFT-only firmware and its live viewer |
| `make monitor PORT=/dev/ttyACM0` | Print the board's serial output (read-only) |
| `make clean` | Delete all build folders |

Each of these replaces the player; flash it back with `python3 tools/flash_player.py --fft --model`.
