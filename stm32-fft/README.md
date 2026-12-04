# NUCLEO-F103RB: simulated signal + Q15 FFT

The board simulates a sampled signal, runs a 256-point fixed-point FFT on it,
and streams the spectrum and detected peaks over the ST-LINK serial port
(`/dev/ttyACM0`, 115200 8N1). The green LED toggles once per frame (every
250 ms). The blue button B1 toggles between a Hann and a rectangular window.

## Commands

    make              # build fft.elf / fft.bin
    make host-test    # check the FFT code against numpy on the PC
    make flash        # flash (or: make flash-openocd)
    make view         # live spectrum plot (numpy + matplotlib)
    make tables N=2048 # regenerate the sine / Hann tables (sets the largest FFT size)

Audio clip mode (FFT of 0.25 s of a WAV file):

    make clip WAV=audios/audio.wav   # pick 0.25 s, mono, 8 kHz -> audio_clip.c (+ audio_clip.wav to listen)
    make flash-audio                 # 512-point FFTs over 7 overlapping segments, averaged (Welch)
    make flash-audio AUDIO_N=2048    # or: one zero-padded 2048-point FFT of the whole clip
    make view                        # plot it
    make flash                       # back to the simulated-signal demo

To see the raw serial text: `screen /dev/ttyACM0 115200`.

## Genre classifier demo: music -> FFT -> model -> genre

The board runs the trained genre CNN from `../ml` on 3 s of music. It does the FFT front end
(2048-point FFTs, 128 mel bands, dB) and the integer CNN, and prints the genre probabilities and an EQ
curve. One command does everything for any song:

    make demo SONG=path/to/song.mp3            # 3 windows spread over the song (default: a random GTZAN validation song)
    make demo SONG=song.mp3 WINDOWS=5 PLAY=1   # 5 windows, play each one while it's analyzed
    make demo SONG=song.mp3 START="30 75"      # windows starting at 30 s and 75 s
    make demo NOBOARD=1                        # without the board: runs the board's C code on the PC
    make demo NOSHOW=1                         # only save the figure, no window
    make demo POOL=test                        # random song from the GTZAN test split (POOL=songs: songs/ folder)

For each window it encodes the audio into the firmware, builds and flashes it, and reads the board's result
from the serial port. It also checks the result against the same C code on the PC and the original PyTorch
model. The song's genre is the average over its windows. A summary figure is saved to
`build-host/demo_<song>.png` and shown on screen.

With the board, each window takes about 15–20 s: build ~2 s, flash ~10 s, compute 3.5 s on the board.

Lower-level commands:

    make genre / make flash-genre          # build / flash the classifier for the current clip
    make genre-clip WAV=x.wav START=12     # choose the 3 s clip (genre_clip.c)
    make genre-model                       # regenerate the weights from ../ml/work/runs/final
    make host-genre SONGS=20               # compare the C pipeline with PyTorch on GTZAN test songs
    make monitor                           # print the board's serial output

Genre files: `main_genre.c` (board loop), `genre.c` (pipeline), `melspec.c` (FFT front end), `cnn.c`
(streamed CNN), `lac.c` (audio codec), `genre_model.c` / `genre_tables.c` (generated), `genre_clip.c`
(generated), `tools/demo.py`, `tools/clip_genre.py`, `tools/gen_genre.py`, `tools/host_genre_test.py`.

## Files

| File | What |
|---|---|
| `main.c` | Main loop: generate the signal, window, FFT, find peaks, print |
| `fft.c/h` | Q15 radix-2 FFT, window, magnitude (portable C) |
| `siggen.c/h` | Signal simulator: sine tones + noise (portable C) |
| `tables.c/h` | Sine and Hann tables (2048 entries, shared by all FFT sizes), from `tools/gen_tables.py` |
| `audio_clip.c/h` | 0.25 s audio clip as a C array, from `tools/wav_to_c.py` |
| `board.c/h` | 64 MHz clock, LED, button, UART, cycle counter |
| `startup.c`, `stm32f103rb.ld` | Vector table, reset handler, memory layout |
| `tools/host_test.py` | Compiles `fft.c` + `siggen.c` for the PC and compares with numpy |
| `tools/wav_to_c.py` | Cuts a clip from a WAV (auto-picks a loud section without clipping or gaps), resamples, writes C |
| `tools/view_spectrum.py` | Live plot from the serial port (`--save x.png` for one frame) |

## Simulated signal

Sample rate 1024 Hz, N = 256, so each bin is 4 Hz wide.

| Component | Frequency | Amplitude |
|---|---|---|
| Tone A | 100 Hz (bin 25) | 0.40 |
| Tone B | 260 Hz (bin 65) | 0.20 |
| Sweep | 20 to 490 Hz, +1.75 Hz per frame (mostly between bins) | 0.10 |
| Noise | uniform | ±0.05 |

Amplitudes are relative to full scale (1.0 = 32768 in Q15).
