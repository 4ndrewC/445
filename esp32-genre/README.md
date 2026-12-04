# Genre classifier on the ESP32 / ESP32-S3

The STM32 pipeline (`../stm32-fft/{genre,melspec,lac,cnn,genre_model,genre_tables}.c`, shared, not copied) as an
ESP-IDF 5.4 project. `main/main.c` is the only ESP32-specific source. `GENRE_ONE_PASS` keeps the 66 KB
spectrogram in RAM, so the FFT front end runs once instead of twice.

    make qemu                                # run in Espressif's QEMU and compare with the PC build
    make check T=esp32 N=10                  # 10 GTZAN test windows
    make board T=esp32s3 PORT=/dev/ttyACM0   # real board: build, flash, run, compare, print timings
    make board T=esp32 PORT=/dev/ttyUSB0 SONG=../stm32-fft/songs/brad_sucks-bad_sign.mp3 WINDOWS=3

Pick `T` to match the chip: `. ~/esp/env.sh && esptool.py --port <PORT> chip_id`. If flashing cannot connect, hold BOOT,
tap RESET, release BOOT. ESP32-C3/C6 (RISC-V) are not set up.

Toolchain: `~/esp` (trimmed ESP-IDF v5.4.5 + xtensa gcc 14.2 + QEMU 9.2; no sudo, no WiFi/Bluetooth libraries).
`source ~/esp/env.sh` to use `idf.py` by hand. A different install: `ESP_ENV=/path/to/export.sh make ...`.

## SD card (Feather ESP32-S3 + Adafruit microSD breakout)

CLK → SCK (GPIO 36), DI → MO (35), DO → MI (37), CS → D5 (5). `make sdtest PORT=/dev/ttyACM0` flashes a read-only test
(`sdtest/`) that lists the card, shows WAV formats and measures read speed. The card must be FAT32. The classifier does
not read the card yet.

`ffttrack/` + `tools/fft_track.py`: times the 2048-point FFTs over 10 s of `TRACK001.wav` on the card and checks them against
numpy. Flash with `cd ffttrack && idf.py -B build -D SDKCONFIG=build/sdkconfig -D IDF_TARGET=esp32s3 -p /dev/ttyACM0 flash`.

**Live FFT monitor:** `make flash-live PORT=/dev/ttyACM0` once, then `make live PORT=/dev/ttyACM0 [FILE=x.wav] [START=sec] [TEXT=1]`.
Streams a 44.1 kHz stereo 16-bit WAV from the card at real speed and shows every FFT (`ffttrack/`, `tools/live_fft.py`).

## Music player, with optional live FFT and genre classifier (`player/`)

Build and flash, choosing the parts (same as `make flash-player PORT=/dev/ttyACM0 [FFT=1] [MODEL=1]`):

    python3 tools/flash_player.py                    # player only
    python3 tools/flash_player.py --fft              # + live spectrum
    python3 tools/flash_player.py --model            # + genre classifier
    python3 tools/flash_player.py --fft --model      # both
    (--port /dev/ttyACM0 is the default; --build-only compiles without flashing; --size prints the memory summary)

**Player** (always): ESP-IDF version of `../prevcode.cpp` (no Arduino). Plays the WAV files (44.1 kHz stereo 16-bit) in the SD
card's root folder as a queue, sorted by name, starting at `TRACK001.WAV`; a song that ends goes on to the next, and it stops after
the last. Sound: SD -> genre EQ -> reverb -> AI Punch (`main/aipunch.h`, copied unchanged from `prevcode.cpp`) -> PCM5122. OLED
and encoder on STEMMA QT. Starts paused at 10 % volume.
`make console PORT=/dev/ttyACM0` sends keys: `p` play/pause, `n`/`b` next/previous song, `l` list the queue, a number then
Enter plays that song, `+`/`-` volume, `a` AI Punch on/off, `v` extreme reverb, `F` FFT on/off, `m` model on/off, `e` genre EQ
on/off, `r` back to the start, `R` AI Punch relearn,
`g` the song's predicted genre so far (top 3, from how many windows, and the last 3 s), `i` the song's EQ before vs after
classification (flat / the genre-mix curve / with pre-gain / the top genre's preset / what is applied now), `s` status (memory,
timings, I2C scan), `q` quits the console. Every key is echoed by the console and confirmed by the board; other keys get the key
list. The console switches the binary FFT packets off at start (they are for `make player-live`); use one of the two at a time.
Keys for the PC tools: `f`/`x` FFT packets on/off, `c` FFT capture, `W` classifier window dump, `o` OLED picture.
`F`/`m`/`e` follow the dependencies: the model needs the FFT and the EQ needs the model, so switching one off also switches off
what depends on it, and switching one on also switches on what it needs (they only exist in builds that have them).
Reverb (`main/reverb.h`): Freeverb design with one comb bank shared by both channels, RT60 5.6 s, before AI Punch. PC check:
`g++ -O2 -std=c++17 -Iplayer/main player/tests/reverb_test.cpp -o /tmp/rt && /tmp/rt`.

**`--fft`:** `main/spectrum.c` (core 1) converts the song's samples, as read from the card, to 22050 Hz mono and runs the
2048-point FFT every 512 samples (43 per second), with the same code as `ffttrack`. OLED: spectrum bars under the text lines.
- `make player-live PORT=/dev/ttyACM0 [TEXT=1]`: live window on the PC (tap the encoder to play); shows the genre too.
- `python3 tools/player_check.py`: muted check of the packets and of 3 frames against numpy.
- `python3 tools/player_song.py`: plays the whole song muted, saves every FFT as `track001_player_fft.png` with OLED pictures.

**`--model`:** `main/classify.c` classifies consecutive 3 s windows of the same 22050 Hz audio while the song plays (core 1, low
priority). It computes each window's 130 log-mel frames as the audio arrives, and then runs the shared `stm32-fft/genre.c`
unchanged on them (compiled with `melspec_frame` pointing at the stored frames). The model is `stm32-fft/genre_model.c`, made by
`make -C ../stm32-fft genre-model` from `ml/results/deploy/<id>`: regenerate it, then reflash, to change models.
OLED: `Song:` (average of the song's windows so far) and `Now:` (last window). Serial: one `GENRE window ...` line per window.
**Genre EQ** (`main/eq.h`, in `--model` builds, off at start, key `e`): the project's EQ (`ml/aieq/eq.py`): 10 peaking filters,
31 Hz-16 kHz, Q 1.41, gains = the genre presets blended by the song's average genre probabilities (clipped to +-6 dB), and a
pre-gain of minus the response's peak so it cannot clip (so EQ-on is 1-6 dB quieter). Gains move at most 0.25 dB per 11.6 ms,
so new results every 3 s change the sound smoothly. Keys `u` (strength 1x-4x, starts at 3x, limit +-12 dB) and `t` (blend of
genres or the top genre's preset only) make it stronger than eq.py's 1x. PC check against eq.py: `cd player/tests && ../../../ml/.venv/bin/python
eq_check.py` (all presets within 0.3 dB).
- `../ml/.venv/bin/python tools/player_model_check.py`: muted; the board sends the exact samples of a window it classified, the
  PC runs the C pipeline on them, and the logits must be identical.

It replaces whatever firmware was on the board; `make flash-live` puts the older FFT-only firmware back.

## SD card loader (`sdload/`, separate from the player)

Copies songs onto the microSD card in the breakout through the ESP32-S3, so the card can stay on the breadboard.

    make flash-sdload PORT=/dev/ttyACM0                                   # replaces the player until you flash it again
    ../ml/.venv/bin/python tools/sd_put.py ls                             # files and free space
    ../ml/.venv/bin/python tools/sd_put.py put song.mp3 --start 30 --seconds 30 [--name x.wav] [--force]
    ../ml/.venv/bin/python tools/sd_put.py demo                           # first GTZAN test clip of each genre + 2 DEAM songs
    ../ml/.venv/bin/python tools/sd_put.py test [--seed 445]              # one random GTZAN test clip per genre
    ../ml/.venv/bin/python tools/sd_put.py rm x.wav
    python3 tools/flash_player.py --fft --model                           # the player back

Songs are converted to WAV, 44.1 kHz stereo 16-bit (GTZAN's 22050 Hz mono clips are resampled and copied to both channels).
The data is sent in 4 KB blocks, at most 3 unanswered, so the board needs only a few KB of RAM whatever the file size. Each file
is written as `<name>.part`, checked by CRC-32 twice (data received, then the file read back from the card), and only then
renamed; on any error the `.part` file is deleted. Existing files are replaced only with `--force`. The card is never formatted.
