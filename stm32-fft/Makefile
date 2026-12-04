TARGET   = fft
SRCS     = main.c board.c fft.c siggen.c tables.c startup.c
LDSCRIPT = stm32f103rb.ld

# Use the Arm toolchain in ~/opt if it isn't already on PATH
TOOLCHAIN ?= $(HOME)/opt/arm-gnu-toolchain-14.3.rel1-x86_64-arm-none-eabi/bin
ifeq ($(shell command -v arm-none-eabi-gcc),)
PREFIX  = $(TOOLCHAIN)/arm-none-eabi-
else
PREFIX  = arm-none-eabi-
endif

CC      = $(PREFIX)gcc
OBJCOPY = $(PREFIX)objcopy
SIZE    = $(PREFIX)size

CFLAGS  = -mcpu=cortex-m3 -mthumb -O2 -g -Wall -Wextra -ffreestanding -ffunction-sections -fdata-sections
LDFLAGS = -T $(LDSCRIPT) -nostdlib -Wl,--gc-sections -Wl,-Map=$(TARGET).map -lgcc

all: $(TARGET).bin

$(TARGET).elf: $(SRCS) $(wildcard *.h) $(LDSCRIPT)
	$(CC) $(CFLAGS) $(SRCS) $(LDFLAGS) -o $@
	$(SIZE) $@

$(TARGET).bin: $(TARGET).elf
	$(OBJCOPY) -O binary $< $@

# --- Audio-clip build: 2048-point FFT of a 0.25 s WAV clip ----------------------
#   make clip WAV=audios/audio.wav   (re)make audio_clip.c from a WAV (auto-picks 0.25 s)
#   make audio / make flash-audio      FFT size per segment: AUDIO_N (default 512)
#   e.g. make flash-audio AUDIO_N=2048  (one zero-padded FFT of the whole clip)
WAV ?= audios/audio.wav
AUDIO_N ?= 512
clip:
	python3 -I tools/wav_to_c.py $(WAV) --out audio_clip

audio: fft_audio.bin

# Always rebuilt (cheap), so a different AUDIO_N takes effect
fft_audio.elf: $(SRCS) audio_clip.c $(wildcard *.h) $(LDSCRIPT) FORCE
	$(CC) $(CFLAGS) -DAUDIO_CLIP -DAUDIO_FFT_N=$(AUDIO_N) $(SRCS) audio_clip.c $(subst $(TARGET).map,fft_audio.map,$(LDFLAGS)) -o $@
	$(SIZE) $@

fft_audio.bin: fft_audio.elf
	$(OBJCOPY) -O binary $< $@

flash-audio: fft_audio.bin
	st-flash --reset write $< 0x08000000

# --- Genre classifier: FFT front end + CNN on the board ------------------------
#   make genre / make flash-genre     build / flash it (prints results on the serial port)
#   make genre-model                  regenerate genre_model.c / genre_tables.c from the trained model.bin
#   make genre-clip WAV=x.wav START=12.0   pick the 3 s clip (default: a GTZAN test song)
#   make host-genre [SONGS=n]         check the C pipeline against the Python model on the GTZAN test split
#   make monitor                      print the serial output
PY ?= ../ml/.venv/bin/python
GENRE_SRCS = main_genre.c board.c genre.c melspec.c lac.c cnn.c genre_model.c genre_tables.c genre_clip.c startup.c

genre: genre.bin

genre.elf: $(GENRE_SRCS) $(wildcard *.h) $(LDSCRIPT)
	$(CC) $(CFLAGS) $(GENRE_SRCS) $(subst $(TARGET).map,genre.map,$(LDFLAGS)) -o $@
	$(SIZE) $@

genre.bin: genre.elf
	$(OBJCOPY) -O binary $< $@

flash-genre: genre.bin
	st-flash --reset write $< 0x08000000

genre-model:
	$(PY) -I tools/gen_genre.py

genre-clip:
	cd tools && ../$(PY) clip_genre.py $(if $(filter command line,$(origin WAV)),$(abspath $(WAV))) $(if $(START),--start $(START))

host-genre:
	cd tools && ../$(PY) host_genre_test.py $(if $(SONGS),--songs $(SONGS))

monitor:
	python3 tools/monitor.py

# Demo: music -> FFT -> model -> genre on the board (or its C code on the PC if no board is connected)
#   make demo [SONG=song.mp3] [WINDOWS=3] [START="12 60"] [NOBOARD=1] [PLAY=1] [NOSHOW=1]
demo:
	cd tools && ../$(PY) demo.py $(if $(SONG),$(abspath $(SONG))) $(if $(WINDOWS),--windows $(WINDOWS)) \
		$(if $(START),--start $(START)) $(if $(NOBOARD),--no-board) $(if $(PLAY),--play) $(if $(NOSHOW),--no-show) $(if $(POOL),--pool $(POOL))

# Regenerate the sine / Hann tables (sets the largest FFT size, default 2048)
N ?= 2048
tables:
	python3 tools/gen_tables.py $(N)

# Check the FFT code against numpy on the PC
host-test:
	python3 tools/host_test.py

flash: $(TARGET).bin
	st-flash --reset write $< 0x08000000

# Holds the chip in reset while connecting. Use this if 'make flash' can't connect.
flash-openocd: $(TARGET).elf
	openocd -f interface/stlink.cfg -c "reset_config srst_only srst_nogate connect_assert_srst" -f target/stm32f1x.cfg -c "program $< verify reset exit"

# Live spectrum plot from the board
view:
	python3 tools/view_spectrum.py

clean:
	rm -rf $(TARGET).elf $(TARGET).bin $(TARGET).map fft_audio.elf fft_audio.bin fft_audio.map genre.elf genre.bin genre.map build-host

.PHONY: all tables host-test flash flash-openocd view clean clip audio flash-audio genre flash-genre genre-model genre-clip host-genre monitor demo FORCE
FORCE:
