TARGET  = blink
SRCS    = main.c startup.c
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

CFLAGS  = -mcpu=cortex-m3 -mthumb -Os -g -Wall -Wextra -ffreestanding -ffunction-sections -fdata-sections
LDFLAGS = -T $(LDSCRIPT) -nostdlib -Wl,--gc-sections -Wl,-Map=$(TARGET).map

all: $(TARGET).bin

$(TARGET).elf: $(SRCS) $(LDSCRIPT)
	$(CC) $(CFLAGS) $(SRCS) $(LDFLAGS) -o $@
	$(SIZE) $@

$(TARGET).bin: $(TARGET).elf
	$(OBJCOPY) -O binary $< $@

# Flash with stlink-tools
flash: $(TARGET).bin
	st-flash --reset write $< 0x08000000

# Alternative: flash with OpenOCD
flash-openocd: $(TARGET).elf
	openocd -f interface/stlink.cfg -c "reset_config srst_only srst_nogate connect_assert_srst" -f target/stm32f1x.cfg -c "program $< verify reset exit"

# Open the ST-LINK virtual COM port to see the UART output (Ctrl-A then K to quit)
monitor:
	screen /dev/ttyACM0 115200

clean:
	rm -f $(TARGET).elf $(TARGET).bin $(TARGET).map

.PHONY: all flash flash-openocd monitor clean
