# Genre classifier on ESP32 / ESP32-S3 (see README.md)
#   make qemu  [T=esp32s3|esp32] [SONG=x.mp3] [START="12 60"] [WINDOWS=3]     emulator, no board needed
#   make board PORT=/dev/ttyUSB0 [T=...] [SONG=...]                           flash a board, run, compare with the PC
#   make check [T=...] [N=10]                                                 N test-split windows in QEMU
#   make sdtest PORT=/dev/ttyACM0                                             flash the SD card wiring test and watch it
#   make flash-live PORT=/dev/ttyACM0      FFT-from-SD-card firmware, then:
#   make live PORT=/dev/ttyACM0 [FILE=TRACK001.wav] [START=60] [TEXT=1]       watch the FFTs in real time
#   make flash-player PORT=/dev/ttyACM0 [FFT=1] [MODEL=1]   music player, optionally with the live spectrum and/or the
#                                          genre classifier (same as python3 tools/flash_player.py [--fft] [--model])
#   make player-live PORT=/dev/ttyACM0 [TEXT=1]   watch the player's FFTs of the song it plays (tap the encoder to play)
#   make console PORT=/dev/ttyACM0      type player commands (p play, +/- volume, a AI Punch, v reverb, s status)
#   make flash-sdload PORT=/dev/ttyACM0   SD card loader (not the player); then ../ml/.venv/bin/python tools/sd_put.py ls|put|demo|rm
#   make monitor PORT=/dev/ttyUSB0                                            print the serial output
T ?= esp32s3
N ?= 10
PY := ../ml/.venv/bin/python
ARGS = --target $(T) $(if $(SONG),"$(abspath $(SONG))") $(if $(START),--start $(START)) $(if $(WINDOWS),--windows $(WINDOWS))

.PHONY: qemu board check monitor sdtest flash-live flash-player live player-live console flash-sdload clean need-port
ESP_ENV ?= $(HOME)/esp/env.sh
qemu:  ; $(PY) tools/run.py $(ARGS)
check: ; $(PY) tools/run.py --target $(T) --check $(N)
need-port:
	@test -n "$(PORT)" || { echo "give the port: PORT=/dev/ttyUSB0 or /dev/ttyACM0 (ls /dev/ttyUSB* /dev/ttyACM*)"; exit 2; }
board: need-port ; $(PY) tools/run.py $(ARGS) --port $(PORT)
monitor: need-port ; python3 ../stm32-fft/tools/monitor.py --port $(PORT)
sdtest: need-port
	bash -c '. $(ESP_ENV) && cd sdtest && idf.py -B build -D SDKCONFIG=build/sdkconfig -D IDF_TARGET=esp32s3 -p $(PORT) flash'
	sleep 3; python3 ../stm32-fft/tools/monitor.py --port $(PORT)
flash-live: need-port
	bash -c '. $(ESP_ENV) && cd ffttrack && for i in 1 2 3; do idf.py -B build -D SDKCONFIG=build/sdkconfig -D IDF_TARGET=esp32s3 -p $(PORT) flash && exit 0; sleep 4; done; exit 1'
flash-player: need-port
	python3 tools/flash_player.py --port $(PORT) $(if $(FFT),--fft) $(if $(MODEL),--model)
live: need-port
	python3 -W ignore tools/live_fft.py --port $(PORT) $(if $(FILE),--file "$(FILE)") $(if $(START),--start $(START)) $(if $(TEXT),--text)
flash-sdload: need-port
	bash -c '. $(ESP_ENV) && cd sdload && for i in 1 2 3; do idf.py -B build -D SDKCONFIG=build/sdkconfig -D IDF_TARGET=esp32s3 -p $(PORT) flash && exit 0; sleep 4; done; exit 1'
player-live: need-port
	python3 -W ignore tools/live_fft.py --player --port $(PORT) $(if $(TEXT),--text)
console: need-port
	python3 tools/console.py --port $(PORT)
clean: ; rm -rf build-esp32 build-esp32s3 sdtest/build ffttrack/build player/build sdload/build
