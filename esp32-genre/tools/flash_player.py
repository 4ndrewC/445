#!/usr/bin/env python3
"""Build and flash the music player, choosing what goes in:
  python3 tools/flash_player.py                    player only (SD -> AI Punch / reverb -> DAC, OLED, encoder)
  python3 tools/flash_player.py --fft              + live spectrum (OLED bars, packets for make player-live)
  python3 tools/flash_player.py --model            + genre classifier (song and current genre on the OLED and serial)
  python3 tools/flash_player.py --fft --model      both
Options: --port /dev/ttyACM0 (default), --build-only (compile, do not flash), --size (print the memory summary)."""
import argparse, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "player"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--fft", action="store_true", help="add the live spectrum")
ap.add_argument("--model", action="store_true", help="add the genre classifier")
ap.add_argument("--port", default="/dev/ttyACM0")
ap.add_argument("--build-only", action="store_true")
ap.add_argument("--size", action="store_true", help="print idf.py size after building")
a = ap.parse_args()

parts = ["player"] + (["fft"] if a.fft else []) + (["model"] if a.model else [])
print("building:", " + ".join(parts), flush=True)
env_sh = os.environ.get("ESP_ENV", str(Path.home() / "esp" / "env.sh"))  # ESP-IDF environment script (e.g. $IDF_PATH/export.sh)
base = (f". {env_sh} && cd {HERE} && idf.py -B build -D SDKCONFIG=build/sdkconfig -D IDF_TARGET=esp32s3 "
        f"-D PLAYER_FFT={int(a.fft)} -D PLAYER_MODEL={int(a.model)}")
steps = ["build"] + (["size"] if a.size else []) + ([] if a.build_only else [f"-p {a.port} flash"])
for step in steps:
    tries = 3 if "flash" in step else 1                 # the board drops off USB when it enters flashing mode
    for i in range(tries):
        r = subprocess.run(["bash", "-c", f"{base} {step}"])
        if r.returncode == 0:
            break
        if i + 1 < tries:
            print(f"flash attempt {i + 1} failed, retrying in 4 s", flush=True); time.sleep(4)
    else:
        sys.exit(f"failed: idf.py {step}")
if not a.build_only:
    print(f"flashed: {' + '.join(parts)}. It starts paused at 10 % volume; tap the encoder or use make console PORT={a.port}.")
