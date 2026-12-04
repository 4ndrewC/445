# NUCLEO-F103RB (MB1136 C-05) bare-metal test

Blinks LD2 (green), blinks faster while B1 (blue) is held, and prints to the
ST-LINK virtual COM port at 115200 baud.

## One-time setup (Linux Mint / Ubuntu)

    sudo apt install stlink-tools openocd screen
    sudo usermod -aG dialout $USER     # serial port access; log out/in afterwards

Compiler: the official Arm GNU Toolchain 14.3.rel1 is unpacked in
`~/opt/arm-gnu-toolchain-14.3.rel1-x86_64-arm-none-eabi` (no root needed).
The Makefile uses it automatically if `arm-none-eabi-gcc` isn't on PATH.

stlink-tools installs udev rules so you can flash without sudo. Unplug the board
and plug it back in after installing.

## Use

    st-info --probe      # check the board is detected
    make                 # build blink.elf / blink.bin
    make flash           # flash with st-flash
    make flash-openocd   # or flash with OpenOCD
    make monitor         # view UART output (Ctrl-A, K to quit)

## If flashing fails

- Make sure both CN2 jumpers on the ST-LINK part are fitted (that's the default).
- Old ST-LINK firmware can cause trouble. Update it with ST's STLinkUpgrade tool.
- "Can not connect to target": the program already on the chip is probably
  blocking the debug connection. `make flash-openocd` holds the chip in reset
  while connecting, which gets around this. After that, `make flash` works too.
