/*
 * SD card loader for the Feather ESP32-S3 (not part of the player): receives files over USB and writes them to the microSD
 * card in the Adafruit breakout (SCK 36, MOSI 35, MISO 37, CS 5). Used by tools/sd_put.py; one command per line:
 *   HELLO                         -> "SDLOAD free=<bytes> total=<bytes>"
 *   LS                            -> "FILE <size> <name>" per file in the card's root, then "END"
 *   PUT <size> <crc32 hex> <overwrite 0|1> <name>
 *                                 -> "READY"; then the PC sends <size> bytes in 4096-byte blocks (the last one shorter), and
 *                                    the board answers "K <bytes so far>" after writing each block (the PC keeps at most 3
 *                                    blocks unanswered). The data goes to <name>.part; at the end the board checks the CRC-32 of
 *                                    what it received, reads the file back from the card and checks it again, and only then
 *                                    renames it to <name> -> "DONE ..." or "ERROR ..." (the .part file is deleted on any error).
 *   RM <name>                     -> "DELETED <name>" or "ERROR ..."
 *   MV <old name><TAB><new name>  -> "MOVED <old> -> <new>" or "ERROR ..." (never replaces an existing file)
 * It never formats the card and only changes the file it is told to write or delete.
 */
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "driver/gpio.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "sdmmc_cmd.h"

#define PIN_SCK  36
#define PIN_MOSI 35
#define PIN_MISO 37
#define PIN_CS   5
#define SPI_KHZ  10000
#define BLOCK    4096

static uint8_t blk[BLOCK] __attribute__((aligned(4)));

static void say(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    fflush(stdout);
}

static int read_exact(uint8_t *p, int n, int timeout_ms)
{
    int got = 0;
    while (got < n) {
        int r = usb_serial_jtag_read_bytes(p + got, n - got, pdMS_TO_TICKS(timeout_ms));
        if (r <= 0) break;
        got += r;
    }
    return got;
}

static int read_line(char *s, int max)
{
    int n = 0;
    for (;;) {
        uint8_t c;
        if (usb_serial_jtag_read_bytes(&c, 1, portMAX_DELAY) != 1) continue;
        if (c == '\r') continue;
        if (c == '\n') break;
        if (n < max - 1) s[n++] = (char)c;
    }
    s[n] = 0;
    return n;
}

static int name_ok(const char *name)
{
    size_t n = strlen(name);
    return n > 0 && n <= 100 && !strchr(name, '/') && !strchr(name, '\\') && strcmp(name, ".") && strcmp(name, "..");
}

static void do_ls(void)
{
    DIR *d = opendir("/sd");
    if (!d) { say("ERROR cannot open the card's root folder"); return; }
    struct dirent *e;
    char path[300];
    while ((e = readdir(d))) {
        struct stat st;
        snprintf(path, sizeof path, "/sd/%s", e->d_name);
        if (stat(path, &st) == 0 && S_ISREG(st.st_mode)) say("FILE %ld %s", (long)st.st_size, e->d_name);
    }
    closedir(d);
    say("END");
}

static void do_put(const char *args)
{
    unsigned size, crc, overwrite;
    char name[128], path[140], part[150];
    if (sscanf(args, "%u %x %u %127[^\n]", &size, &crc, &overwrite, name) != 4 || !name_ok(name)) {
        say("ERROR bad PUT line");
        return;
    }
    snprintf(path, sizeof path, "/sd/%s", name);
    snprintf(part, sizeof part, "/sd/%s.part", name);
    struct stat st;
    if (stat(path, &st) == 0 && !overwrite) { say("ERROR %s already exists (use --force to replace it)", name); return; }
    uint64_t total = 0, free_b = 0;
    if (esp_vfs_fat_info("/sd", &total, &free_b) == ESP_OK && size + 65536ull > free_b) { say("ERROR not enough free space"); return; }
    int fd = open(part, O_WRONLY | O_CREAT | O_TRUNC);
    if (fd < 0) { say("ERROR cannot create %s.part", name); return; }
    say("READY");
    int64_t t0 = esp_timer_get_time(), write_us = 0;
    uint32_t got = 0, c = 0;
    const char *err = NULL;
    while (got < size) {
        int n = size - got < BLOCK ? (int)(size - got) : BLOCK;
        if (read_exact(blk, n, 5000) != n) { err = "no data from the PC for 5 s"; break; }
        c = esp_rom_crc32_le(c, blk, n);
        int64_t w = esp_timer_get_time();
        if (write(fd, blk, n) != n) { err = "write to the card failed (card full or removed?)"; break; }
        write_us += esp_timer_get_time() - w;
        got += n;
        say("K %u", (unsigned)got);
    }
    if (!err && fsync(fd) != 0) err = "fsync failed";
    close(fd);
    int64_t t1 = esp_timer_get_time();
    if (!err && c != crc) err = "CRC of the received data does not match";
    uint32_t c2 = 0, back = 0;
    if (!err) {                                                      /* read the file back from the card */
        fd = open(part, O_RDONLY);
        if (fd < 0) err = "cannot reopen the file";
        else {
            int r;
            while ((r = read(fd, blk, BLOCK)) > 0) { c2 = esp_rom_crc32_le(c2, blk, r); back += r; }
            close(fd);
            if (back != size || c2 != crc) err = "read-back from the card does not match";
        }
    }
    if (err) {
        unlink(part);
        while (usb_serial_jtag_read_bytes(blk, BLOCK, pdMS_TO_TICKS(200)) > 0) { }   /* drop what the PC still sends */
        say("ERROR %s", err);
        return;
    }
    if (stat(path, &st) == 0) unlink(path);
    if (rename(part, path) != 0) { say("ERROR rename to %s failed (the data is in %s.part)", name, name); return; }
    int64_t t2 = esp_timer_get_time();
    say("DONE %s %u bytes crc=%08x receive+write %lld ms (card writes %lld ms) read-back %lld ms", name, size, (unsigned)crc,
        (long long)((t1 - t0) / 1000), (long long)(write_us / 1000), (long long)((t2 - t1) / 1000));
}

void app_main(void)
{
    usb_serial_jtag_driver_config_t uc = { .tx_buffer_size = 4096, .rx_buffer_size = 16384 };
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&uc));
    usb_serial_jtag_vfs_use_driver();
    spi_bus_config_t bus = { .mosi_io_num = PIN_MOSI, .miso_io_num = PIN_MISO, .sclk_io_num = PIN_SCK,
                             .quadwp_io_num = -1, .quadhd_io_num = -1, .max_transfer_sz = BLOCK };
    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    host.max_freq_khz = SPI_KHZ;
    ESP_ERROR_CHECK(spi_bus_initialize(host.slot, &bus, SDSPI_DEFAULT_DMA));
    gpio_pullup_en(PIN_MISO);
    sdspi_device_config_t dev = SDSPI_DEVICE_CONFIG_DEFAULT();
    dev.gpio_cs = PIN_CS;
    dev.host_id = host.slot;
    esp_vfs_fat_sdmmc_mount_config_t mc = { .format_if_mount_failed = false, .max_files = 2 };
    sdmmc_card_t *card;
    esp_err_t e;
    while ((e = esp_vfs_fat_sdspi_mount("/sd", &host, &dev, &mc, &card)) != ESP_OK) {
        say("ERROR SD mount failed: %s (retrying)", esp_err_to_name(e));
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
    char line[200];
    for (;;) {
        read_line(line, sizeof line);
        if (!strcmp(line, "HELLO")) {
            uint64_t total = 0, free_b = 0;
            esp_vfs_fat_info("/sd", &total, &free_b);
            say("SDLOAD free=%llu total=%llu", (unsigned long long)free_b, (unsigned long long)total);
        } else if (!strcmp(line, "LS")) do_ls();
        else if (!strncmp(line, "PUT ", 4)) do_put(line + 4);
        else if (!strncmp(line, "RM ", 3)) {
            char path[210];
            if (!name_ok(line + 3)) { say("ERROR bad name"); continue; }
            snprintf(path, sizeof path, "/sd/%s", line + 3);
            say(unlink(path) == 0 ? "DELETED %s" : "ERROR cannot delete %s", line + 3);
        } else if (!strncmp(line, "MV ", 3)) {
            char *tab = strchr(line + 3, '\t'), from[210], to[210];
            if (!tab) { say("ERROR MV needs <old><TAB><new>"); continue; }
            *tab = 0;
            if (!name_ok(line + 3) || !name_ok(tab + 1)) { say("ERROR bad name"); continue; }
            snprintf(from, sizeof from, "/sd/%s", line + 3);
            snprintf(to, sizeof to, "/sd/%s", tab + 1);
            struct stat st;
            if (stat(to, &st) == 0) { say("ERROR %s already exists", tab + 1); continue; }
            say(rename(from, to) == 0 ? "MOVED %s -> %s" : "ERROR cannot rename %s to %s", line + 3, tab + 1);
        } else if (line[0]) say("ERROR unknown command: %s", line);
    }
}
