/*
 * SD card wiring test for the Feather ESP32-S3 + Adafruit microSD breakout (SPI, CS on D5). Read only: it never writes or
 * formats the card. Every 5 s until it works, then every 5 s again: mount, card info, root folder listing,
 * WAV headers, and the read speed of the largest file.
 */
#include <stdio.h>
#include <string.h>
#include <dirent.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "esp_attr.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "driver/gpio.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "sdmmc_cmd.h"

#define PIN_SCK  36
#define PIN_MOSI 35
#define PIN_MISO 37
#define PIN_CS   5                        /* Feather D5 */
#define SPI_KHZ  10000                   /* conservative for breadboard wires */

static DMA_ATTR WORD_ALIGNED_ATTR char buf[16384];

static void wav_info(FILE *f)
{
    uint8_t h[36];
    if (fread(h, 1, 12, f) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4)) return;
    while (fread(h, 1, 8, f) == 8) {                       /* find the "fmt " chunk */
        uint32_t len = h[4] | h[5] << 8 | h[6] << 16 | (uint32_t)h[7] << 24;
        if (!memcmp(h, "fmt ", 4)) {
            if (len >= 16 && fread(h, 1, 16, f) == 16)
                printf("  [WAV format %u, %u ch, %u Hz, %u-bit]", h[0] | h[1] << 8, h[2] | h[3] << 8,
                       (unsigned)(h[4] | h[5] << 8 | h[6] << 16 | h[7] << 24), h[14] | h[15] << 8);
            return;
        }
        if (fseek(f, len + (len & 1), SEEK_CUR)) return;
    }
}

static void test_card(void)
{
    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    host.max_freq_khz = SPI_KHZ;
    sdspi_device_config_t dev = SDSPI_DEVICE_CONFIG_DEFAULT();
    dev.gpio_cs = PIN_CS;
    dev.host_id = host.slot;
    esp_vfs_fat_sdmmc_mount_config_t mc = { .format_if_mount_failed = false, .max_files = 4 };
    sdmmc_card_t *card;
    esp_err_t e = esp_vfs_fat_sdspi_mount("/sd", &host, &dev, &mc, &card);
    if (e != ESP_OK) {
        printf("SD FAIL %s: %s\n", esp_err_to_name(e),
               e == ESP_ERR_TIMEOUT ? "no answer from the card (power, wiring, CS pin, or no card inserted)" :
               e == ESP_FAIL ? "the card answers but has no FAT/FAT32 volume (exFAT is not supported)" :
               "see the log lines above");
        return;
    }
    printf("SD OK\n");
    sdmmc_card_print_info(stdout, card);
    char path[300], best[300] = "";
    long best_size = 0;
    DIR *d = opendir("/sd");
    struct dirent *de;
    int n = 0;
    while (d && (de = readdir(d)) && n < 40) {
        struct stat st;
        snprintf(path, sizeof path, "/sd/%s", de->d_name);
        if (stat(path, &st)) continue;
        printf("  %s%s %ld bytes", de->d_name, S_ISDIR(st.st_mode) ? "/" : "", (long)st.st_size);
        if (!S_ISDIR(st.st_mode)) {
            FILE *f = fopen(path, "rb");
            if (f) { wav_info(f); fclose(f); }
            if (st.st_size > best_size) { best_size = st.st_size; strcpy(best, path); }
        }
        printf("\n");
        n++;
    }
    if (d) closedir(d);
    printf("LIST %d entries\n", n);
    int fd = best[0] ? open(best, O_RDONLY) : -1;       /* read(), not stdio: unbuffered fread goes byte by byte */
    if (fd >= 0) {
        long total = 0;
        int got;
        int64_t t0 = esp_timer_get_time();
        while (total < 1 << 20 && (got = read(fd, buf, sizeof buf)) > 0) total += got;
        int64_t us = esp_timer_get_time() - t0;
        printf("READ %s: %ld bytes in %lld us = %.0f KB/s\n", best, total, (long long)us, total / 1024.0 / (us / 1e6));
        close(fd);
    }
    esp_vfs_fat_sdcard_unmount("/sd", card);
}

void app_main(void)
{
    spi_bus_config_t bus = { .mosi_io_num = PIN_MOSI, .miso_io_num = PIN_MISO, .sclk_io_num = PIN_SCK,
                             .quadwp_io_num = -1, .quadhd_io_num = -1, .max_transfer_sz = 16384 };
    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    ESP_ERROR_CHECK(spi_bus_initialize(host.slot, &bus, SDSPI_DEFAULT_DMA));
    gpio_pullup_en(PIN_MISO);
    for (int run = 0; ; run++) {
        printf("\nSDTEST run=%d pins SCK=%d MOSI=%d MISO=%d CS=%d %d kHz\n", run, PIN_SCK, PIN_MOSI, PIN_MISO, PIN_CS, SPI_KHZ);
        test_card();
        fflush(stdout);
        vTaskDelay(pdMS_TO_TICKS(5000));
    }
}
