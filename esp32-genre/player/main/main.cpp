/*
 * FeatherPlayer v3 (../../../prevcode.cpp) without Arduino: ESP-IDF version. Plays the WAV files (44.1 kHz stereo 16-bit) in
 * the SD card's root folder as a queue, sorted by name (numbers by value), starting at TRACK001.WAV if it is there, through the PCM5122 with the
 * status on the OLED. A song that ends goes on to the next one; after the last one it stops. Optional parts, chosen when building (tools/flash_player.py --fft --model):
 *   PLAYER_FFT:   live spectrum (spectrum.c, core 1): the song's samples as read from the card -> 22050 Hz mono -> 2048-point
 *                 FFT every 512 samples; bars on the OLED, packets to the PC (tools/live_fft.py --player).
 *   PLAYER_MODEL: genre classifier (classify.c + stm32-fft/genre.c, core 1) on consecutive 3 s windows of the same 22050 Hz
 *                 audio; the song's genre (average over its windows) and the current window's genre on the OLED and serial;
 *                 and the genre equalizer (eq.h): the presets blended by the song's genre probabilities, applied to the sound.
 * Switches at run time (serial): F = FFT, m = model, e = genre EQ. The model needs the FFT and the EQ needs the model, so
 * switching one off also switches off what depends on it, and switching one on also switches on what it needs.
 * Sound path: SD -> genre EQ -> reverb -> AI Punch -> DAC. The FFT and the model see the song as stored (before all of these).
 * Wiring, controls and audio processing (aipunch.h, copied verbatim) are those of prevcode.cpp:
 *   SD SCK 36, MOSI 35, MISO 37, CS 5 | DAC BCK 9, WSEL 10, DIN 11 | STEMMA QT (SDA 3, SCL 4, power GPIO7): SSD1306 + encoder 0x37
 *   Encoder: tap = play/pause, turn = volume, hold 0.8 s = AI Punch / bypass.
 *   USB serial: p play/pause, + / - volume, a AI toggle, r relearn, s status.  Starts PAUSED at 10 %.
 *   g (model builds): the song's predicted genre so far; i: the song's EQ before vs after classification.
 *   u: EQ strength 1x / 2x / 3x / 4x (starts at 3x; limit +-12 dB); t: EQ from the blend of genres or the top genre only.
 *   W (model builds): send the next 3 s window's 22050 Hz samples ("MON1" + uint16 n + n int16) and print its logits, to
 *   check the board's result against the PC (tools/player_model_check.py).
 *   f / x: start / stop sending FFT packets (format of ffttrack, for tools/live_fft.py --player); c: send one FFT input
 *   window and its power spectrum ("CAP1" + 2048 int16 + 1025 float) to check against numpy (tools/player_check.py).
 *   n / b: next / previous song (wraps around); l: list the queue; "#<number>" + Enter: play that song of the queue
 *   (the console sends this when you type a number and press Enter).
 *   r (or 0): back to the start of the song; R: AI Punch learns again; o: send the OLED picture ("OLD1" + 1024 bytes, SSD1306 page order).
 *   v: extreme reverb on / off (reverb.h; applied before AI Punch, so the FFT still sees the song as stored).
 */
#include <atomic>
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <dirent.h>
#include <strings.h>
#include <ctype.h>
#include <stdlib.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/message_buffer.h"
#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "driver/i2s_std.h"
#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_cpu.h"
#include "esp_rom_sys.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "sdmmc_cmd.h"
#include "aipunch.h"
#include "font5x7.h"
#include "spectrum.h"
#include "reverb.h"

#ifndef PLAYER_FFT
#define PLAYER_FFT 0
#endif
#ifndef PLAYER_MODEL
#define PLAYER_MODEL 0
#endif
#define PLAYER_ANALYSIS (PLAYER_FFT || PLAYER_MODEL)         // the task that turns the song into 22050 Hz mono
#if PLAYER_MODEL
#include "classify.h"
#include "eq.h"
#endif

constexpr gpio_num_t I2C_POWER = GPIO_NUM_7, I2C_SDA = GPIO_NUM_3, I2C_SCL = GPIO_NUM_4;
constexpr gpio_num_t SD_SCK = GPIO_NUM_36, SD_MOSI = GPIO_NUM_35, SD_MISO = GPIO_NUM_37, SD_CS = GPIO_NUM_5;
constexpr gpio_num_t DAC_BCK = GPIO_NUM_9, DAC_WSEL = GPIO_NUM_10, DAC_DIN = GPIO_NUM_11;
constexpr uint8_t ENCODER_ADDRESS = 0x37;
constexpr uint32_t ENCODER_BUTTON = 1u << 24;
constexpr uint32_t SAMPLE_RATE = 44100;
constexpr size_t FRAMES = 512;

static uint32_t millis() { return uint32_t(esp_timer_get_time() / 1000); }
static void delayMs(uint32_t ms) { vTaskDelay(pdMS_TO_TICKS(ms)); }

static int track = -1;                                   // the open song (audio task after start-up)

// Song queue: the card's WAV files, scanned once at start-up (read-only afterwards)
constexpr int MAX_SONGS = 64;
static char songName[MAX_SONGS][104];
static int songCount;
static std::atomic<int> current{0}, songRequest{-1};    // songRequest: index the audio task should switch to
static std::atomic<uint32_t> songSerial{0};              // +1 whenever a song (re)starts from its beginning
static uint32_t dataStart, dataBytes;
static bool oledOK, encoderOK;
static uint8_t oledAddress;
static i2s_chan_handle_t audio;
static AIPunch punchAI;                                  // owned by the audio task
static std::atomic<bool> restartRequested{false}, reverbOn{false};
static std::atomic<bool> fftOn{PLAYER_ANALYSIS}, modelOn{PLAYER_MODEL}, eqOn{false};   // run-time switches (F, m, e)
static std::atomic<int> eqStrength{3};                   // u: the genre EQ curve times 1..4 (eq.py: 1)
static std::atomic<bool> eqTopOnly{false};               // t: the top genre's preset instead of the blend
constexpr float EQ_LIMIT_DB = 12;                        // per band, after the strength (eq.py: 6)
static void printControls();
#if PLAYER_MODEL
static void eqApply(int16_t *lr, size_t frames);                // genre EQ on one block (audio task)
#endif
static Reverb reverb;                                    // owned by the audio task after begin()
static TaskHandle_t audioHandle, fftHandle;
#if PLAYER_MODEL
static TaskHandle_t clsHandle;
#endif
static std::atomic<bool> playing{false}, ended{false}, aiEnabled{true}, aiResetRequested{false}, aiReady{false};
static std::atomic<int> volumePercent{10}, audioError{0}, aiBassTenths{60}, aiLevelTenths{0}, aiLimitTenths{0};
static std::atomic<uint32_t> bytesPlayed{0}, dspMaxMicros{0}, readMaxMicros{0}, underruns{0}, i2cErrors{0};

// Analysis: the audio task hands each block it read from the card to fftTask through fftQueue (never waiting)
struct Block { uint32_t pos, serial; uint8_t pcm[FRAMES * 4]; }; // pos = byte offset in the song's data; serial = songSerial
static MessageBufferHandle_t fftQueue;
static std::atomic<bool> streaming{false}, captureRequested{false};
static std::atomic<uint32_t> fftFrames{0}, fftSkipped{0}, packetsDropped{0}, fftMaxMicros{0}, fftLoadPermille{0};
#if PLAYER_FFT
constexpr int BARS = 128, BAR_H = 48;
static uint8_t bars[BARS];                                      // latest spectrum for the OLED, 0..BAR_H pixels
static uint16_t barLo[BARS], barHi[BARS];
#endif

// ---------------------------------------------------------------- I2C: OLED and encoder
static i2c_master_bus_handle_t bus;
static i2c_master_dev_handle_t oled, enc;
static uint8_t fb[1 + 1024];                             // 0x40 (data) + 128x64, one byte = 8 rows
static int curX, curY;

static bool oledCommands(const uint8_t *c, size_t n)
{
    uint8_t b[32] = {0x00};
    memcpy(b + 1, c, n);
    return i2c_master_transmit(oled, b, n + 1, 100) == ESP_OK;
}

static bool oledBegin()
{
    static const uint8_t init[] = {0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0x20, 0x00, 0xA1, 0xC8,
                                   0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0x2E, 0xAF};
    return oledCommands(init, sizeof init);
}

static void oledClear() { memset(fb, 0, sizeof fb); fb[0] = 0x40; curX = curY = 0; }

static void oledText(const char *s)                      // 21 columns x 8 rows, wraps
{
    for (; *s; s++) {
        if (*s == '\n') { curX = 0; curY++; continue; }
        if (curX >= 21) { curX = 0; curY++; }
        if (curY >= 8) return;
        unsigned c = (unsigned char)*s;
        if (c < 0x20 || c > 0x7E) c = '?';
        memcpy(fb + 1 + curY * 128 + curX * 6, font5x7[c - 0x20], 5);
        curX++;
    }
}

static void oledShow()
{
    static const uint8_t window[] = {0x21, 0, 127, 0x22, 0, 7};
    if (!oledCommands(window, sizeof window) || i2c_master_transmit(oled, fb, sizeof fb, 100) != ESP_OK) { i2cErrors++; oledOK = false; }
}

static bool seesawWrite(uint8_t module, uint8_t reg, const uint8_t *data, size_t n)
{
    uint8_t b[8] = {module, reg};
    if (n) memcpy(b + 2, data, n);
    return i2c_master_transmit(enc, b, n + 2, 50) == ESP_OK;
}

static bool seesawRead32(uint8_t module, uint8_t reg, uint32_t *v)
{
    uint8_t b[4];
    if (!seesawWrite(module, reg, nullptr, 0)) { i2cErrors++; return false; }
    esp_rom_delay_us(300);
    if (i2c_master_receive(enc, b, 4, 50) != ESP_OK) { i2cErrors++; return false; }
    *v = uint32_t(b[0]) << 24 | uint32_t(b[1]) << 16 | uint32_t(b[2]) << 8 | b[3];
    return true;
}

static bool encoderPositionRead(int32_t *p) { return seesawRead32(0x11, 0x30, reinterpret_cast<uint32_t *>(p)); }

static bool encoderBegin()
{
    const uint8_t all = 0xFF, pin[4] = {ENCODER_BUTTON >> 24, 0, 0, 0};
    seesawWrite(0x00, 0x7F, &all, 1);                    // software reset
    delayMs(100);
    for (int i = 0; i < 10 && i2c_master_probe(bus, ENCODER_ADDRESS, 30) != ESP_OK; i++) delayMs(50);
    return seesawWrite(0x01, 0x03, pin, 4) &&            // button pin: input,
           seesawWrite(0x01, 0x0B, pin, 4) &&            // pull enabled,
           seesawWrite(0x01, 0x05, pin, 4);              // pulled up
}

static i2c_master_dev_handle_t addDevice(uint8_t address)
{
    i2c_device_config_t c = {};
    c.dev_addr_length = I2C_ADDR_BIT_LEN_7;
    c.device_address = address;
    c.scl_speed_hz = 400000;
    c.scl_wait_us = 5000;                                // the encoder's chip stretches the clock
    i2c_master_dev_handle_t d;
    ESP_ERROR_CHECK(i2c_master_bus_add_device(bus, &c, &d));
    return d;
}

static void i2cScan()
{
    printf("I2C devices:");
    for (int a = 8; a < 0x78; a++) if (i2c_master_probe(bus, a, 30) == ESP_OK) printf(" 0x%02X", a);
    printf("\n");
}

static void oledFind()                                   // also called every 2 s while the screen is missing
{
    uint8_t a = i2c_master_probe(bus, 0x3D, 30) == ESP_OK ? 0x3D : i2c_master_probe(bus, 0x3C, 30) == ESP_OK ? 0x3C : 0;
    if (!a) return;
    if (oled) i2c_master_bus_rm_device(oled);
    oled = addDevice(a);
    oledAddress = a;
    oledOK = oledBegin();
}

static void i2cBegin()
{
    gpio_set_direction(I2C_POWER, GPIO_MODE_OUTPUT);
    gpio_set_level(I2C_POWER, 1);
    delayMs(100);
    i2c_master_bus_config_t c = {};
    c.i2c_port = I2C_NUM_0;
    c.sda_io_num = I2C_SDA;
    c.scl_io_num = I2C_SCL;
    c.clk_source = I2C_CLK_SRC_DEFAULT;
    c.glitch_ignore_cnt = 7;
    c.flags.enable_internal_pullup = true;
    ESP_ERROR_CHECK(i2c_new_master_bus(&c, &bus));
    i2cScan();
    oledFind();
    printf("OLED: %s (0x%02X)\n", oledOK ? "OK" : "NOT FOUND", oledAddress);
    if (i2c_master_probe(bus, ENCODER_ADDRESS, 30) == ESP_OK) { enc = addDevice(ENCODER_ADDRESS); encoderOK = encoderBegin(); }
    printf("%s\n", encoderOK ? "Encoder 0x37: OK" : "Encoder 0x37 missing. Check A0; serial p still works.");
}

static void message(const char *a, const char *b)
{
    printf("%s\n%s\n", a, b);
    if (!oledOK) return;
    oledClear();
    oledText("FEATHER PLAYER\n\n"); oledText(a); oledText("\n"); oledText(b);
    oledShow();
}

static void fatal(const char *a, const char *b)
{
    playing = false;
    for (;;) { message(a, b); delayMs(2000); }
}

// ---------------------------------------------------------------- SD card
static bool sdBegin()
{
    spi_bus_config_t b = {};
    b.mosi_io_num = SD_MOSI; b.miso_io_num = SD_MISO; b.sclk_io_num = SD_SCK;
    b.quadwp_io_num = -1; b.quadhd_io_num = -1; b.max_transfer_sz = 4096;
    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    host.max_freq_khz = 10000;
    static bool busReady = false;
    if (!busReady && spi_bus_initialize(spi_host_device_t(host.slot), &b, SDSPI_DEFAULT_DMA) != ESP_OK) return false;
    busReady = true;
    gpio_pullup_en(SD_MISO);
    sdspi_device_config_t dev = SDSPI_DEVICE_CONFIG_DEFAULT();
    dev.gpio_cs = SD_CS;
    dev.host_id = spi_host_device_t(host.slot);
    esp_vfs_fat_sdmmc_mount_config_t mc = {};            // format_if_mount_failed = false
    mc.max_files = 2;
    sdmmc_card_t *card;
    esp_err_t e = esp_vfs_fat_sdspi_mount("/sd", &host, &dev, &mc, &card);
    if (e != ESP_OK) printf("SD: %s\n", esp_err_to_name(e));
    return e == ESP_OK;
}

static uint16_t le16(const uint8_t *p) { return p[0] | p[1] << 8; }
static uint32_t le32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | uint32_t(p[3]) << 24; }

static bool parseWav(int fd, uint32_t &start_, uint32_t &bytes_, bool verbose)   // walks the RIFF chunks, as in prevcode.cpp
{
    uint8_t h[16];
    struct stat st;
    if (fstat(fd, &st) || read(fd, h, 12) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4)) return false;
    uint64_t riffEnd = uint64_t(le32(h + 4)) + 8, pos = 12;
    bool haveFormat = false, haveData = false;
    if (riffEnd > uint64_t(st.st_size)) return false;
    while (pos + 8 <= riffEnd && !(haveFormat && haveData)) {
        if (lseek(fd, pos, SEEK_SET) < 0 || read(fd, h, 8) != 8) return false;
        uint32_t length = le32(h + 4);
        uint64_t start = pos + 8, next = start + length + (length & 1);
        if (next > riffEnd) return false;
        if (!memcmp(h, "fmt ", 4)) {
            if (length < 16 || read(fd, h, 16) != 16) return false;
            if (verbose) printf("WAV: format=%u, channels=%u, rate=%lu, bits=%u\n", le16(h), le16(h + 2), (unsigned long)le32(h + 4), le16(h + 14));
            if (le16(h) != 1 || le16(h + 2) != 2 || le32(h + 4) != SAMPLE_RATE || le16(h + 14) != 16 ||
                le16(h + 12) != 4 || le32(h + 8) != SAMPLE_RATE * 4) return false;
            haveFormat = true;
        } else if (!memcmp(h, "data", 4) && !haveData) {
            start_ = uint32_t(start); bytes_ = length; haveData = true;
        }
        pos = next;
    }
    return haveFormat && haveData && bytes_ > 0 && bytes_ % 4 == 0 && lseek(fd, start_, SEEK_SET) >= 0;
}

static bool isWavName(const char *n)
{
    size_t l = strlen(n);
    return l > 4 && l < sizeof songName[0] && strncmp(n, "._", 2) && !strcasecmp(n + l - 4, ".wav");
}

static void scanSongs()                                  // every valid WAV in the card's root, sorted by name
{
    DIR *d = opendir("/sd");
    if (!d) return;
    struct dirent *e;
    char path[120];
    while ((e = readdir(d)) && songCount < MAX_SONGS) {
        if (!isWavName(e->d_name)) continue;
        snprintf(path, sizeof path, "/sd/%s", e->d_name);
        int fd = open(path, O_RDONLY);
        uint32_t s, n;
        if (fd < 0) continue;
        if (parseWav(fd, s, n, false)) strcpy(songName[songCount++], e->d_name);
        else printf("Skipped %s: not a 44.1 kHz stereo 16-bit PCM WAV\n", e->d_name);
        close(fd);
    }
    closedir(d);
    qsort(songName, songCount, sizeof songName[0], [](const void *x, const void *y) {   // numbers by value: track2 < track10
        const char *a = static_cast<const char *>(x), *b = static_cast<const char *>(y);
        while (*a && *b) {
            if (isdigit((unsigned char)*a) && isdigit((unsigned char)*b)) {
                char *ea, *eb;
                unsigned long na = strtoul(a, &ea, 10), nb = strtoul(b, &eb, 10);
                if (na != nb) return na < nb ? -1 : 1;
                a = ea; b = eb;
                continue;
            }
            int d = tolower((unsigned char)*a) - tolower((unsigned char)*b);
            if (d) return d;
            a++; b++;
        }
        return int((unsigned char)*a) - int((unsigned char)*b);
    });
}

static bool openSong(int i)                              // start-up and audio task: make song i the open one
{
    char path[120];
    snprintf(path, sizeof path, "/sd/%s", songName[i]);
    int fd = open(path, O_RDONLY);
    uint32_t s, n;
    if (fd < 0 || !parseWav(fd, s, n, true)) {
        if (fd >= 0) close(fd);
        printf("ERROR cannot play %s\n", songName[i]);
        return false;
    }
    if (track >= 0) close(track);
    track = fd; dataStart = s; dataBytes = n;
    current = i;
    printf("SONG %d/%d %s (%lu:%02lu)\n", i + 1, songCount, songName[i], (unsigned long)(n / 176400 / 60),
           (unsigned long)(n / 176400 % 60));
    return true;
}

static void listSongs()
{
    for (int i = 0; i < songCount; i++) printf("%s %2d %s\n", i == current.load() ? "QUEUE>" : "QUEUE ", i + 1, songName[i]);
}
// ---------------------------------------------------------------- audio
static bool IRAM_ATTR onUnderrun(i2s_chan_handle_t, i2s_event_data_t *, void *) { underruns.fetch_add(1); return false; }

static esp_err_t i2sBegin()
{
    i2s_chan_config_t c = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);
    c.dma_desc_num = 6;
    c.dma_frame_num = 256;                               // 6 x 256 frames = 35 ms of buffered sound
    c.auto_clear = true;
    esp_err_t e = i2s_new_channel(&c, &audio, nullptr);
    if (e != ESP_OK) return e;
    i2s_std_config_t s = {};
    s.clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE);
    s.slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO);
    s.gpio_cfg.mclk = I2S_GPIO_UNUSED;
    s.gpio_cfg.bclk = DAC_BCK;
    s.gpio_cfg.ws = DAC_WSEL;
    s.gpio_cfg.dout = DAC_DIN;
    s.gpio_cfg.din = I2S_GPIO_UNUSED;
    if ((e = i2s_channel_init_std_mode(audio, &s)) != ESP_OK) return e;
    i2s_event_callbacks_t cb = {};
    cb.on_send_q_ovf = onUnderrun;
    if ((e = i2s_channel_register_event_callback(audio, &cb, nullptr)) != ESP_OK) return e;
    return i2s_channel_enable(audio);
}

static void maxOf(std::atomic<uint32_t> &m, uint32_t v) { if (v > m.load()) m.store(v); }

static void audioTask(void *)                            // same logic as prevcode.cpp
{
    static uint8_t input[FRAMES * 4] __attribute__((aligned(4)));
    static int32_t output[FRAMES * 2];
    uint32_t remaining = dataBytes;
    punchAI.reset();
    for (;;) {
        if (aiResetRequested.exchange(false)) punchAI.relearn();
        bool play = playing.load() && !audioError.load();
        int req = songRequest.exchange(-1);
        if (req >= 0 && openSong(req)) {                       // n / b / end of a song: another song, from its start
            remaining = dataBytes; bytesPlayed = 0; ended = false; punchAI.reset(); songSerial++;
        }
        if (restartRequested.exchange(false)) {                 // serial '0': back to the start of the song
            if (lseek(track, dataStart, SEEK_SET) < 0) { audioError = 1; playing = false; play = false; }
            else { remaining = dataBytes; bytesPlayed = 0; ended = false; punchAI.reset(); songSerial++; }
        }
        if (play && remaining == 0) {
            if (lseek(track, dataStart, SEEK_SET) < 0) { audioError = 1; playing = false; play = false; }
            else { remaining = dataBytes; bytesPlayed = 0; ended = false; punchAI.reset(); songSerial++; }
        }
        bool feed = play || punchAI.fading();            // short gain ramps hide start / pause / volume steps
        size_t count = 0;
        if (feed && remaining && !audioError.load()) {
            size_t wanted = remaining < sizeof input ? remaining : sizeof input;
            int64_t t = esp_timer_get_time();
            int got = read(track, input, wanted);
            maxOf(readMaxMicros, uint32_t(esp_timer_get_time() - t));
            if (got != int(wanted)) { audioError = 1; playing = false; play = false; }
            else {
                static Block blk;
                blk.pos = dataBytes - remaining;
                blk.serial = songSerial.load();
                memcpy(blk.pcm, input, wanted);
                if (fftQueue && !xMessageBufferSend(fftQueue, &blk, 8 + wanted, 0)) fftSkipped++;   // behind: skip, never delay sound
                count = wanted; remaining -= count; bytesPlayed.fetch_add(count);
            }
        }
        int64_t t = esp_timer_get_time();
#if PLAYER_MODEL
        if (count) eqApply(reinterpret_cast<int16_t *>(input), count / 4);
#endif
        if (count) reverb.process(reinterpret_cast<int16_t *>(input), count / 4, reverbOn.load());
        punchAI.process(input, count, output, play ? volumePercent.load() / 100.0f : 0.0f, aiEnabled.load());
        aiReady = punchAI.ready();
        aiBassTenths = int(lroundf(punchAI.bassDb() * 10));
        aiLevelTenths = int(lroundf(punchAI.levelDb() * 10));
        aiLimitTenths = int(lroundf(punchAI.limitDb() * 10));
        maxOf(dspMaxMicros, uint32_t(esp_timer_get_time() - t));
        size_t sent = 0;
        if (i2s_channel_write(audio, output, sizeof output, &sent, 1000) != ESP_OK || sent != sizeof output) {
            audioError = 2; playing = false;
            i2s_channel_disable(audio);
            vTaskDelete(nullptr);
        }
        if (count && remaining == 0) {                          // song over: the next one, or stop after the last
            if (current.load() + 1 < songCount) songRequest = current.load() + 1;
            else { playing = false; ended = true; }
        }
        vTaskDelay(1);
    }
}

// ---------------------------------------------------------------- FFT and genre classifier input
static void sendAll(const void *p, size_t n)
{
    for (size_t o = 0; o < n; ) {
        int w = usb_serial_jtag_write_bytes(static_cast<const uint8_t *>(p) + o, n - o < 512 ? n - o : 512, pdMS_TO_TICKS(500));
        if (w <= 0) return;
        o += w;
    }
}

#if PLAYER_FFT
struct __attribute__((packed)) FftPacket {                     // same layout as ffttrack's, so tools/live_fft.py reads it
    char     magic[4];                                          // "FFT1"
    uint32_t frame, pos_ms, dropped, late_frames;               // late_frames = audio blocks skipped because the FFT was behind
    int32_t  slack_us;                                          // unused here (0)
    uint16_t fft_us, load_permille;                             // one FFT; share of core 1 the FFT task used in the last second
    uint8_t  level[SP_BINS];                                    // amplitude, 0.5 dB steps, 0 = -120 dBFS or below
    uint8_t  sum;
};
static FftPacket pkt;
#endif
static uint32_t frameIndex, streamStart;                        // FFT task only

#if PLAYER_FFT
static void onFrame(const float *power, const int16_t *win, uint32_t cycles)
{
    const float k = 16.0f / (float(SP_NFFT) * SP_NFFT * 32768.0f * 32768.0f);   // amplitude of a sine = 4 |X| / N (Hann)
    for (int i = 0; i < SP_BINS; i++) {
        float v = power ? 2 * (10.0f * log10f(power[i] * k + 1e-13f) + 120) + 0.5f : 0;
        pkt.level[i] = v < 0 ? 0 : v > 255 ? 255 : uint8_t(v);
    }
    for (int b = 0; b < BARS; b++) {                            // OLED: loudest bin per band, -90..-10 dBFS -> 0..BAR_H
        uint8_t m = 0;
        for (int i = barLo[b]; i < barHi[b]; i++) m = pkt.level[i] > m ? pkt.level[i] : m;
        int h = (int(m) - 60) * BAR_H / 160;
        bars[b] = uint8_t(h < 0 ? 0 : h > BAR_H ? BAR_H : h);
    }
    fftFrames++;
    maxOf(fftMaxMicros, cycles / 240);
    if (captureRequested.exchange(false)) {
        static float zero[SP_BINS];
        const char head[] = "CAP1";
        sendAll(head, 4);
        sendAll(win, SP_NFFT * 2);
        sendAll(power ? power : zero, SP_BINS * 4);
    }
    if (streaming.load()) {
        pkt.frame = frameIndex;
        pkt.pos_ms = uint32_t(uint64_t(streamStart / 4) * 1000 / SAMPLE_RATE + uint64_t(frameIndex) * 512000 / 22050);
        pkt.dropped = packetsDropped.load();
        pkt.late_frames = fftSkipped.load();
        pkt.slack_us = 0;
        pkt.fft_us = uint16_t(cycles / 240);
        pkt.load_permille = uint16_t(fftLoadPermille.load());
        uint8_t s = 0;
        for (size_t i = 0; i < sizeof pkt - 1; i++) s += reinterpret_cast<uint8_t *>(&pkt)[i];
        pkt.sum = s;
        if (usb_serial_jtag_write_bytes(&pkt, sizeof pkt, 0) != int(sizeof pkt)) packetsDropped++;   // PC slow or absent
    }
    frameIndex++;
}
#endif

#if PLAYER_MODEL
// ---------------------------------------------------------------- genre classifier: its own task (core 1, low priority)
struct ClsMsg { int32_t resetPos, newSong; int16_t x[SP_MAX_IN / 2 + 1]; };   // resetPos >= 0: new stream from there
static MessageBufferHandle_t clsQueue;
static std::atomic<uint32_t> clsDropped{0}, clsWindows{0}, clsFrontMaxUs{0}, clsModelMaxUs{0};
static uint32_t monoPos;                                        // analysis task only: song position, 22050 Hz samples
static bool monoNeedReset, monoNewSong;                        // newSong: also forget the song's genre so far
struct GenreView {
    uint32_t windows, songWindows;                              // all windows / classified (not silent) ones in this song
    bool nowSilent;
    int nowTop, nowPct, songTop, songPct;
    int16_t eq[EQ_BANDS];                                       // the song's EQ blend so far, 1/256 dB
    float blendDb[EQ_BANDS];                                    // presets blended by songP, 1x, not clipped (as eq.py)
    int songTopIdx;                                             // top genre, for t (top genre only)
    float eqDb[EQ_BANDS], preDb;                                // the EQ target: blend or top, x strength, +-12 dB; pre-gain
    float songP[GENRE_N];                                       // the song's average genre probabilities so far
    float nowP[GENRE_N];                                        // the last window's
};
static GenreEq genreEq;                                         // owned by the audio task
static GenreView gview;
static portMUX_TYPE gviewLock = portMUX_INITIALIZER_UNLOCKED;

static void eqApply(int16_t *lr, size_t frames)
{
    float eqDb[EQ_BANDS], preDb;
    portENTER_CRITICAL(&gviewLock);
    memcpy(eqDb, gview.eqDb, sizeof eqDb); preDb = gview.preDb;
    portEXIT_CRITICAL(&gviewLock);
    genreEq.process(lr, frames, eqDb, preDb, eqOn.load());
}

static void eqTarget(GenreView &v)                              // the EQ target from the song's genres and the u / t settings
{
    float s = float(eqStrength.load());
    for (int b = 0; b < EQ_BANDS; b++) {
        float d = s * (eqTopOnly.load() ? float(eq_presets_db[v.songTopIdx][b]) : v.blendDb[b]);
        v.eqDb[b] = d > EQ_LIMIT_DB ? EQ_LIMIT_DB : d < -EQ_LIMIT_DB ? -EQ_LIMIT_DB : d;
    }
    float peak = GenreEq::maxResponseDb(v.eqDb);
    v.preDb = peak > 0 ? -peak : 0;
}

static void eqSettingsChanged()                                 // main task, after u / t: recompute the current song's target
{
    GenreView v;
    portENTER_CRITICAL(&gviewLock); v = gview; portEXIT_CRITICAL(&gviewLock);
    if (v.songWindows) eqTarget(v);
    portENTER_CRITICAL(&gviewLock);
    memcpy(gview.eqDb, v.eqDb, sizeof v.eqDb); gview.preDb = v.preDb;
    portEXIT_CRITICAL(&gviewLock);
}
static float songProb[GENRE_N];                                 // classify task only

static bool clsSend(int32_t resetPos, bool newSong, const int16_t *x, int n)
{
    static ClsMsg m;
    m.resetPos = resetPos;
    m.newSong = newSong;
    if (n) memcpy(m.x, x, size_t(n) * 2);
    return xMessageBufferSend(clsQueue, &m, 8 + 2 * size_t(n), 0) != 0;
}

static void onMono(const int16_t *x, int n)                     // analysis task: hand the 22050 Hz samples on, never wait
{
    if (monoNeedReset) {
        if (!clsSend(int32_t(monoPos), monoNewSong, nullptr, 0)) { clsDropped++; monoPos += n; return; }
        monoNeedReset = monoNewSong = false;
    }
    if (!clsSend(-1, false, x, n)) { clsDropped++; monoNeedReset = true; }   // classifier behind: start a new window after the gap
    monoPos += n;
}

static void dumpMono(const int16_t *x, int n)
{
    const uint8_t h[6] = {'M', 'O', 'N', '1', uint8_t(n), uint8_t(n >> 8)};
    sendAll(h, 6);
    sendAll(x, size_t(n) * 2);
}

static void onGenre(const cls_window_t *w)                      // classify task, once per 3 s window
{
    clsWindows++;
    maxOf(clsFrontMaxUs, w->front_us);
    maxOf(clsModelMaxUs, w->model_us);
    GenreView v;
    portENTER_CRITICAL(&gviewLock); v = gview; portEXIT_CRITICAL(&gviewLock);
    v.windows++;
    v.nowSilent = w->silent;
    int second = -1;
    if (!w->silent) {
        v.songWindows++;
        for (int g = 0; g < GENRE_N; g++) songProb[g] += w->r.prob_q15[g] / 32768.0f;
        v.nowTop = w->r.top;
        for (int g = 0; g < GENRE_N; g++) { v.nowP[g] = w->r.prob_q15[g] / 32768.0f; v.songP[g] = songProb[g] / (v.songWindows); }
        v.nowPct = (w->r.prob_q15[w->r.top] * 100 + 16384) >> 15;
        for (int g = 0; g < GENRE_N; g++) if (g != w->r.top && (second < 0 || w->r.prob_q15[g] > w->r.prob_q15[second])) second = g;
        int top = 0;
        for (int g = 1; g < GENRE_N; g++) if (songProb[g] > songProb[top]) top = g;
        v.songTop = top;
        v.songPct = int(songProb[top] * 100 / v.songWindows + 0.5f);
        for (int b = 0; b < EQ_BANDS; b++) {                   // the same blend as genre.c, on the song's average
            float acc = 0;
            for (int g = 0; g < GENRE_N; g++) acc += songProb[g] / v.songWindows * eq_presets_db[g][b];
            v.blendDb[b] = acc;
            acc = acc > 6 ? 6 : acc < -6 ? -6 : acc;
            v.eq[b] = int16_t(lroundf(acc * 256));
        }
        v.songTopIdx = top;
        eqTarget(v);
    }
    portENTER_CRITICAL(&gviewLock); gview = v; portEXIT_CRITICAL(&gviewLock);
    unsigned a = unsigned(w->start / 22050), e = unsigned((w->start + MS_WIN_SAMPLES) / 22050);
    if (w->silent)
        printf("GENRE window %lu %u:%02u-%u:%02u: silent, not classified\n", (unsigned long)w->window, a / 60, a % 60, e / 60, e % 60);
    else
        printf("GENRE window %lu %u:%02u-%u:%02u: %s %d%% (then %s %d%%) | song so far: %s %d%% over %lu windows | "
               "frames %.1f ms, model %.1f ms\n", (unsigned long)w->window, a / 60, a % 60, e / 60, e % 60,
               genre_names[w->r.top], v.nowPct, genre_names[second], (w->r.prob_q15[second] * 100 + 16384) >> 15,
               genre_names[v.songTop], v.songPct, (unsigned long)v.songWindows, w->front_us / 1000.0, w->model_us / 1000.0);
    if (w->dumped) {
        printf("GENREDUMP start=%lu silent=%d input_sum=%ld logits", (unsigned long)w->start, w->silent, (long)w->r.input_sum);
        for (int g = 0; g < GENRE_N; g++) printf(" %ld", (long)w->r.logits_q16[g]);
        printf("\n");
    }
    fflush(stdout);
}

static void clearSong()
{
    memset(songProb, 0, sizeof songProb);
    portENTER_CRITICAL(&gviewLock); gview = GenreView(); portEXIT_CRITICAL(&gviewLock);
}

static void classifyTask(void *)
{
    static ClsMsg m;
    uint32_t pos = 0;
    for (;;) {
        size_t len = xMessageBufferReceive(clsQueue, &m, sizeof m, portMAX_DELAY);
        if (len < 8) continue;
        if (m.resetPos >= 0) {
            if (m.newSong) clearSong();                         // another song, or the same one from its start
            pos = uint32_t(m.resetPos);
            cls_reset(pos);
            continue;
        }
        int n = int(len - 8) / 2;
        cls_push(m.x, n, onGenre);
        pos += n;
    }
}
#endif

static void fftTask(void *)
{
    static Block b;
    uint32_t expect = UINT32_MAX, serial = UINT32_MAX;
    int64_t t0 = esp_timer_get_time(), busy = 0;
    for (;;) {
        size_t n = xMessageBufferReceive(fftQueue, &b, sizeof b, pdMS_TO_TICKS(200));
        int64_t s = esp_timer_get_time();
        if (n > 8 && !fftOn.load()) expect = UINT32_MAX;            // FFT off (so the model too): skip; start afresh when back on
        else if (n > 8) {
            if (b.pos != expect || b.serial != serial) {        // new song, new start, or after a gap: new stream
                sp_reset(); streamStart = b.pos; frameIndex = 0;
#if PLAYER_MODEL
                monoPos = b.pos / 8; monoNeedReset = true;      // bytes -> 44.1 kHz frames -> 22050 Hz samples
                if (b.serial != serial) monoNewSong = true;
#endif
                serial = b.serial;
            }
            expect = b.pos + (n - 8);
#if PLAYER_FFT
            sp_frame_fn frameFn = onFrame;
#else
            sp_frame_fn frameFn = nullptr;
#endif
#if PLAYER_MODEL
            static bool wasModel = true;
            bool m = modelOn.load();
            if (m && !wasModel) { monoPos = b.pos / 8; monoNeedReset = true; }   // model back on: new window from here
            wasModel = m;
            sp_mono_fn monoFn = m ? onMono : nullptr;
#else
            sp_mono_fn monoFn = nullptr;
#endif
            sp_feed(reinterpret_cast<const int16_t *>(b.pcm), (n - 8) / 4, frameFn, monoFn);
        }
        int64_t e = esp_timer_get_time();
        busy += e - s;
        if (e - t0 >= 1000000) { fftLoadPermille = uint32_t(busy * 1000 / (e - t0)); busy = 0; t0 = e; }
    }
}

static void analysisBegin()
{
#if PLAYER_FFT
    memcpy(pkt.magic, "FFT1", 4);
    for (int b = 0; b < BARS; b++) {                            // 128 log-spaced bands, 40 Hz .. 11 kHz
        float f0 = 40.0f * powf(11025.0f / 40, float(b) / BARS), f1 = 40.0f * powf(11025.0f / 40, float(b + 1) / BARS);
        int lo = int(f0 * SP_NFFT / 22050 + 0.5f), hi = int(f1 * SP_NFFT / 22050 + 0.5f);
        barLo[b] = uint16_t(lo < 1 ? 1 : lo);
        barHi[b] = uint16_t(hi > barLo[b] ? (hi > SP_BINS ? SP_BINS : hi) : barLo[b] + 1);
    }
#endif
#if PLAYER_MODEL
    clsQueue = xMessageBufferCreate(16384);                     // about 0.37 s of 22050 Hz audio
    if (!clsQueue || xTaskCreatePinnedToCore(classifyTask, "genre", 6144, nullptr, 1, &clsHandle, 1) != pdPASS)
        fatal("Genre task failed", "Insufficient memory");
#endif
    fftQueue = xMessageBufferCreate(8 * (sizeof(Block) + 4));   // 8 blocks = 93 ms of audio
    if (!fftQueue || xTaskCreatePinnedToCore(fftTask, "fft", 6144, nullptr, 4, &fftHandle, 1) != pdPASS)
        fatal("FFT task failed", "Insufficient memory");
}

static const char *buildName() { return PLAYER_FFT && PLAYER_MODEL ? "player + fft + model" : PLAYER_FFT ? "player + fft" :
                                        PLAYER_MODEL ? "player + model" : "player"; }

// ---------------------------------------------------------------- user interface
static void toggleAI()
{
    aiEnabled = !aiEnabled.load();
    printf("%s\n", aiEnabled.load() ? "AI Punch ON" : "AI Punch BYPASS");
}

static void printStatus()
{
    printf("AI=%s model=%s bass=+%.1f dB level=%+.1f dB limiter=%.1f dB DSP-max=%lu us (block=11610 us)\n",
           aiEnabled.load() ? "PUNCH" : "BYPASS", aiReady.load() ? "ADAPTED" : "LEARNING", aiBassTenths.load() / 10.0,
           aiLevelTenths.load() / 10.0, aiLimitTenths.load() / 10.0, (unsigned long)dspMaxMicros.load());
    printf("STATE %s volume=%d%% played=%.2f s of %.2f s SD-read-max=%lu us underruns=%lu i2c-errors=%lu error=%d\n",
           playing.load() ? "PLAYING" : ended.load() ? "END" : "PAUSED", volumePercent.load(),
           bytesPlayed.load() / (SAMPLE_RATE * 4.0), dataBytes / (SAMPLE_RATE * 4.0), (unsigned long)readMaxMicros.load(),
           (unsigned long)underruns.load(), (unsigned long)i2cErrors.load(), audioError.load());
    printf("BUILD %s\n", buildName());
    printf("SONG %d/%d %s\n", current.load() + 1, songCount, songName[current.load()]);
    printControls();
#if PLAYER_FFT
    printf("FFT frames=%lu skipped-blocks=%lu packets-dropped=%lu fft-max=%lu us fft-task-load=%.1f%% of core 1 streaming=%s\n",
           (unsigned long)fftFrames.load(), (unsigned long)fftSkipped.load(), (unsigned long)packetsDropped.load(),
           (unsigned long)fftMaxMicros.load(), fftLoadPermille.load() / 10.0, streaming.load() ? "on" : "off");
#endif
#if PLAYER_ANALYSIS
    printf("ANALYSIS skipped-blocks=%lu task-load=%.1f%% of core 1\n", (unsigned long)fftSkipped.load(), fftLoadPermille.load() / 10.0);
#endif
#if PLAYER_MODEL
    GenreView g;
    portENTER_CRITICAL(&gviewLock); g = gview; portEXIT_CRITICAL(&gviewLock);
    printf("MODEL windows=%lu (this song %lu, classified %lu) dropped-chunks=%lu frames-max=%.1f ms model-max=%.1f ms song=%s",
           (unsigned long)clsWindows.load(), (unsigned long)g.windows, (unsigned long)g.songWindows, (unsigned long)clsDropped.load(),
           clsFrontMaxUs.load() / 1000.0, clsModelMaxUs.load() / 1000.0, g.songWindows ? genre_names[g.songTop] : "-");
    if (g.songWindows) {
        printf(" %d%% EQ(dB, 31 Hz..16 kHz)", g.songPct);
        for (int b = 0; b < EQ_BANDS; b++) printf(" %+.1f", g.eq[b] / 256.0);
    }
    printf(" stack-unused=%u\n", (unsigned)uxTaskGetStackHighWaterMark(clsHandle));
    printf("EQ %s %s %dx now(dB):", eqOn.load() ? "on" : "off", eqTopOnly.load() ? "top-genre" : "blend", eqStrength.load());
    for (int b = 0; b < EQ_BANDS; b++) printf(" %+.1f", genreEq.gain(b));
    printf(" pre-gain %+.1f dB, soft-limited-samples=%lu\n", genreEq.preDb(), (unsigned long)genreEq.clipped());
#endif
    printf("REVERB %s soft-limited-samples=%lu delay-lines=%u bytes\n", reverbOn.load() ? "on" : "off",
           (unsigned long)reverb.clipped(), (unsigned)reverb.bytes());
    printf("MEM heap-free=%u heap-min-free=%u largest-block=%u internal-total=%u stack-unused audio=%u fft=%u main=%u\n",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT), (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_8BIT),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT), (unsigned)heap_caps_get_total_size(MALLOC_CAP_8BIT),
           (unsigned)uxTaskGetStackHighWaterMark(audioHandle), fftHandle ? (unsigned)uxTaskGetStackHighWaterMark(fftHandle) : 0u,
           (unsigned)uxTaskGetStackHighWaterMark(nullptr));
    i2cScan();
    printf("I2C OLED=%s (0x%02X) encoder=%s\n", oledOK ? "OK" : "NOT FOUND", oledAddress, encoderOK ? "OK" : "NOT FOUND");
}

static void printControls()
{
    printf("CONTROL fft=%s model=%s eq=%s\n", fftOn.load() ? "on" : "off", modelOn.load() ? "on" : "off", eqOn.load() ? "on" : "off");
}

#if PLAYER_MODEL
static void top3(const float *p, int *idx)                     // indices of the 3 largest
{
    for (int k = 0; k < 3; k++) {
        idx[k] = -1;
        for (int g = 0; g < GENRE_N; g++) {
            bool used = false;
            for (int j = 0; j < k; j++) used |= idx[j] == g;
            if (!used && (idx[k] < 0 || p[g] > p[idx[k]])) idx[k] = g;
        }
    }
}

static bool genreReady(const GenreView &g)
{
    if (!modelOn.load()) { printf("MODEL is off: press m to switch it on, then wait 3 s\n"); return false; }
    if (!g.songWindows) {
        printf("No genre yet for %s: the first result comes 3 s after the song starts playing%s\n", songName[current.load()],
               playing.load() ? "" : " (it is paused: press p)");
        return false;
    }
    return true;
}

static void sayGenre()                                          // key g
{
    GenreView g;
    portENTER_CRITICAL(&gviewLock); g = gview; portEXIT_CRITICAL(&gviewLock);
    if (!genreReady(g)) return;
    int s[3], n[3];
    top3(g.songP, s); top3(g.nowP, n);
    printf("GENRE of %s: %s (%.0f%%), then %s (%.0f%%), %s (%.0f%%); from %lu windows = the first %lu s played\n",
           songName[current.load()], genre_names[s[0]], 100 * g.songP[s[0]], genre_names[s[1]], 100 * g.songP[s[1]],
           genre_names[s[2]], 100 * g.songP[s[2]], (unsigned long)g.songWindows, (unsigned long)(3 * g.windows));
    if (g.nowSilent) printf("      last 3 s: silent\n");
    else printf("      last 3 s: %s (%.0f%%), %s (%.0f%%), %s (%.0f%%)\n", genre_names[n[0]], 100 * g.nowP[n[0]],
                genre_names[n[1]], 100 * g.nowP[n[1]], genre_names[n[2]], 100 * g.nowP[n[2]]);
}

static void sayEq()                                             // key i
{
    GenreView g;
    portENTER_CRITICAL(&gviewLock); g = gview; portEXIT_CRITICAL(&gviewLock);
    if (!genreReady(g)) return;
    int s[3];
    top3(g.songP, s);
    printf("EQ of %s, from its genre mix: %s %.0f%%, %s %.0f%%, %s %.0f%% (%lu windows)\n", songName[current.load()],
           genre_names[s[0]], 100 * g.songP[s[0]], genre_names[s[1]], 100 * g.songP[s[1]], genre_names[s[2]],
           100 * g.songP[s[2]], (unsigned long)g.songWindows);
    static const char *hz[EQ_BANDS] = {"31", "62", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"};
    static const float zero[EQ_BANDS] = {};
    float withPre[EQ_BANDS], preset[EQ_BANDS];
    for (int k = 0; k < EQ_BANDS; k++) { withPre[k] = g.eqDb[k] + g.preDb; preset[k] = eq_presets_db[s[0]][k]; }
    char label[32];
    auto row = [](const char *lab, const float *v, const char *tail) {
        printf("      %-18s", lab);
        for (int k = 0; k < EQ_BANDS; k++) printf(" %+5.1f", v[k]);
        printf(" dB%s\n", tail);
    };
    printf("      %-18s", "band (Hz)");
    for (int k = 0; k < EQ_BANDS; k++) printf(" %5s", hz[k]);
    printf("\n");
    row("before (no genre)", zero, ", pre-gain  0.0");
    row("genre mix, 1x", g.blendDb, " (the project's EQ, eq.py)");
    snprintf(label, sizeof label, "after: %s, %dx", eqTopOnly.load() ? "top" : "mix", eqStrength.load());
    char tail[96];
    snprintf(tail, sizeof tail, ", pre-gain %+.1f (u: strength, t: mix / top genre)", g.preDb);
    row(label, g.eqDb, tail);
    row("after + pre-gain", withPre, " (vs EQ off, at the band centres)");
    snprintf(label, sizeof label, "%s preset", genre_names[s[0]]);
    row(label, preset, " (the top genre alone, 1x)");
    if (eqOn.load()) {
        float now[EQ_BANDS];
        for (int k = 0; k < EQ_BANDS; k++) now[k] = genreEq.gain(k);
        snprintf(tail, sizeof tail, ", pre-gain %+.1f (EQ on; moves 0.25 dB per 11.6 ms toward 'after')", genreEq.preDb());
        row("applied now", now, tail);
    } else printf("      applied now: nothing, the EQ is off (press e to apply 'after')\n");
}
#endif

// The model needs the FFT and the EQ needs the model: switching off cascades down, switching on brings up what is needed.
static void setFft(bool on)
{
    if (!PLAYER_ANALYSIS) { printf("ERROR no FFT in this build (flash with --fft or --model)\n"); return; }
    bool had = modelOn.load() || eqOn.load();
    if (!on) { eqOn = false; modelOn = false; }
    fftOn = on;
    printf("FFT %s%s\n", on ? "ON" : "OFF", !on && had ? " (so the model and EQ are off too)" : "");
    printControls();
}

static void setModel(bool on)
{
    if (!PLAYER_MODEL) { printf("ERROR no model in this build (flash with --model)\n"); return; }
    bool hadFft = fftOn.load(), hadEq = eqOn.load();
    if (on) fftOn = true; else eqOn = false;
    modelOn = on;
    printf("MODEL %s%s\n", on ? "ON" : "OFF", on && !hadFft ? " (FFT switched on too: the model needs it)"
                                             : !on && hadEq ? " (so the EQ is off too)" : "");
    printControls();
}

static void setEq(bool on)
{
    if (!PLAYER_MODEL) { printf("ERROR no genre EQ in this build (flash with --model)\n"); return; }
    bool hadModel = modelOn.load();
    if (on) { fftOn = true; modelOn = true; }
    eqOn = on;
    printf("GENRE EQ %s%s\n", on ? "ON" : "OFF", on && !hadModel ? " (FFT and model switched on too: the EQ needs them)" : "");
    printControls();
}

static void togglePlayback()
{
    if (audioError.load()) return;
    playing = !playing.load();
    printf("%s\n", playing.load() ? "PLAYING" : "PAUSED");
}

static void changeVolume(int64_t d)
{
    int64_t v = volumePercent.load() + d;
    volumePercent = int(v < 0 ? 0 : v > 100 ? 100 : v);
}

static void drawStatus()     // text lines, then (fft builds) the spectrum in the rest of the screen (40 Hz .. 11 kHz, log)
{
    if (!oledOK) return;
    char b[64];
    int lines = 0;
    oledClear();
    if (audioError.load()) {
        oledText(songName[current.load()]); oledText("\nAI PUNCH v3  44.1kHz\n");
        oledText(audioError.load() == 1 ? "SD READ ERROR\n" : "I2S WRITE ERROR\n");
        oledText("See USB serial");
        oledShow();
        return;
    }
    {                                                           // song name, without .wav, cut to the screen width
        char nm[22];
        snprintf(nm, sizeof nm, "%.*s", int(strlen(songName[current.load()]) - 4), songName[current.load()]);
        oledText(nm); oledText("\n"); lines++;
    }
    unsigned long sec = bytesPlayed.load() / (SAMPLE_RATE * 4), total = dataBytes / (SAMPLE_RATE * 4);
    snprintf(b, sizeof b, "%-5s %lu:%02lu/%lu:%02lu %3d%%\n", playing.load() ? "PLAY" : ended.load() ? "END" : "PAUSE",
             sec / 60, sec % 60, total / 60, total % 60, volumePercent.load());
    oledText(b); lines++;
#if PLAYER_MODEL
    GenreView g;
    portENTER_CRITICAL(&gviewLock); g = gview; portEXIT_CRITICAL(&gviewLock);
    if (!modelOn.load()) snprintf(b, sizeof b, "Song: (model off)\n");
    else if (g.songWindows) snprintf(b, sizeof b, "Song: %s %d%%\n", genre_names[g.songTop], g.songPct);
    else snprintf(b, sizeof b, "Song: listening...\n");
    oledText(b);
    if (!g.windows || !modelOn.load()) snprintf(b, sizeof b, "Now : -\n");
    else if (g.nowSilent) snprintf(b, sizeof b, "Now : (silence)\n");
    else snprintf(b, sizeof b, "Now : %s %d%%\n", genre_names[g.nowTop], g.nowPct);
    oledText(b); lines += 2;
#endif
    if (reverbOn.load() || eqOn.load())
        snprintf(b, sizeof b, "%s%s%s%s\n", aiEnabled.load() ? "PUNCH" : "BYPASS",
                 !eqOn.load() ? "" : eqTopOnly.load() ? " +EQtop" : " +EQ", eqOn.load() ? (eqStrength.load() == 1 ? "1x" :
                 eqStrength.load() == 2 ? "2x" : eqStrength.load() == 3 ? "3x" : "4x") : "", reverbOn.load() ? " +REV" : "");
    else if (aiEnabled.load()) snprintf(b, sizeof b, "PUNCH b+%.1f lim-%.1f\n", aiBassTenths.load() / 10.0, aiLimitTenths.load() / 10.0);
    else snprintf(b, sizeof b, "BYPASS\n");
    oledText(b); lines++;
#if PLAYER_FFT
    static uint8_t shown[BARS];
    int room = fftOn.load() ? 64 - 8 * lines : 0;               // 40 or 24 pixels (none while the FFT is off)
    for (int x = 0; x < BARS; x++) {                           // fast rise, slow fall
        int h = bars[x], s = shown[x] > 2 ? shown[x] - 2 : 0;
        shown[x] = uint8_t(h > s ? h : s);
        for (int y = 64 - shown[x] * room / BAR_H; y < 64; y++) fb[1 + (y / 8) * 128 + x] |= uint8_t(1 << (y % 8));
    }
#else
    oledText("Tap:play Hold:AI");
#endif
    oledShow();
}

extern "C" void app_main()
{
    usb_serial_jtag_driver_config_t uc = {};
    uc.tx_buffer_size = 16384;
    uc.rx_buffer_size = 256;
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&uc));
    usb_serial_jtag_vfs_use_driver();
    delayMs(1200);
    printf("\nFeatherPlayer v3 - AI Punch (ESP-IDF), build: %s\n", buildName());
    if (!reverb.begin()) printf("Reverb: not enough memory, off\n");   // early, before other allocations split the heap
    i2cBegin();
    message("Opening microSD...", "USB power required");
    for (int tries = 1; !sdBegin(); tries++) {                  // keep trying: reseating the card recovers without a reset
        message("SD mount failed", "Check card/wires; retrying");
        delayMs(2000);
    }
    scanSongs();
    if (!songCount) fatal("No songs on the card", "WAV 44.1k stereo 16b");
    int first = 0;
    for (int i = 0; i < songCount; i++) if (!strcasecmp(songName[i], "TRACK001.WAV")) first = i;
    printf("%d songs on the card:\n", songCount);
    listSongs();
    if (!openSong(first)) fatal("Cannot open song", songName[first]);
    if (i2sBegin() != ESP_OK) fatal("I2S init failed", "See USB serial");
    if (PLAYER_ANALYSIS) analysisBegin();
    if (xTaskCreatePinnedToCore(audioTask, "audio", 8192, nullptr, 5, &audioHandle, 0) != pdPASS) fatal("Audio task failed", "Insufficient memory");
    printf("READY (paused, 10%%). Tap encoder: play/pause; turn: volume; hold 0.8s: AI toggle.\n"
           "Serial: p play/pause, n/b next/previous song, l list, #<n> + Enter play song n, r restart, +/- volume,\n"
           "a AI toggle, R AI relearn, v extreme reverb, F FFT, m model, e genre EQ, s status.\n"
           "Start with the amplifier knob LOW.\n");

    int32_t position = 0, last = 0;
    if (encoderOK) encoderPositionRead(&last);
    uint32_t lastPoll = 0, lastDraw = 0, lastFind = 0, buttonChanged = 0, buttonDown = 0;
    bool raw = false, stable = false, longDone = false;
    uint32_t volTurned = 0;                                     // last encoder turn; its volume is printed once it stops
    int pick = -1;                                              // song number being received after '#', or -1
    int reported = 0;
    for (;;) {
        uint32_t now = millis(), in;
        if (encoderOK && now - lastPoll >= 20) {
            lastPoll = now;
            if (encoderPositionRead(&position)) {
                int64_t d = int64_t(last) - position;    // this encoder counts down clockwise
                last = position;
                if (d >= -20 && d <= 20 && d) { changeVolume(d); volTurned = now; }
            }
            if (seesawRead32(0x01, 0x04, &in)) {
                bool pressed = !(in & ENCODER_BUTTON);
                if (pressed != raw) { raw = pressed; buttonChanged = now; }
                if (now - buttonChanged >= 40 && stable != raw) {
                    stable = raw;
                    if (stable) { buttonDown = now; longDone = false; }
                    else if (!longDone) togglePlayback();
                }
            }
        }
        if (encoderOK && stable && raw && !longDone && now - buttonDown >= 800) { longDone = true; toggleAI(); }
        if (volTurned && now - volTurned >= 300) { volTurned = 0; printf("VOLUME %d%% (encoder)\n", volumePercent.load()); }
        uint8_t c;
        while (usb_serial_jtag_read_bytes(&c, 1, 0) == 1) {
            if (pick >= 0) {                                     // "#<number>\n": play song <number> of the queue
                if (c >= '0' && c <= '9') { pick = pick < 1000 ? pick * 10 + (c - '0') : pick; continue; }
                if (c == '\n' || c == '\r') {
                    if (pick >= 1 && pick <= songCount) {
                        songRequest = pick - 1;
                        if (!audioError.load()) playing = true;
                        printf("PICK -> %d/%d %s, playing\n", pick, songCount, songName[pick - 1]);
                    } else printf("ERROR there is no song %d (1..%d); l lists the queue\n", pick, songCount);
                    pick = -1;
                    continue;
                }
                pick = -1;                                       // anything else cancels the number and is handled below
            }
            if (c == '#') { pick = 0; continue; }
            if (c == 'p' || c == 'P') { if (audioError.load()) printf("ERROR cannot play: %s error\n", audioError.load() == 1 ? "SD" : "I2S"); togglePlayback(); }
            if (c == '+' || c == '-') { changeVolume(c == '+' ? 1 : -1); printf("VOLUME %d%%\n", volumePercent.load()); }
            if (c == 'a' || c == 'A') toggleAI();
            if (c == 'R') { aiResetRequested = true; printf("AI Punch: learning again from scratch\n"); }
            if (c == 's' || c == 'S') printStatus();
#if PLAYER_FFT
            if (c == 'f') { streaming = true; printf("STREAM ON\n"); }
            if (c == 'x') { streaming = false; printf("STREAM OFF\n"); }
            if (c == 'c') captureRequested = true;
#else
            if (c == 'f' || c == 'c') printf("ERROR no FFT in this build (flash with --fft)\n");
#endif
#if PLAYER_MODEL
            if (c == 'W') { cls_dump_next(dumpMono); printf("DUMP the next window\n"); }
            if (c == 'g' || c == 'G') sayGenre();
            if (c == 'u' || c == 'U') {
                eqStrength = eqStrength.load() % 4 + 1;
                eqSettingsChanged();
                printf("EQ STRENGTH %dx (limit +-%.0f dB)%s\n", eqStrength.load(), EQ_LIMIT_DB, eqOn.load() ? "" : "; the EQ is off: press e");
            }
            if (c == 't' || c == 'T') {
                eqTopOnly = !eqTopOnly.load();
                eqSettingsChanged();
                printf("EQ FROM %s%s\n", eqTopOnly.load() ? "THE TOP GENRE ONLY" : "THE BLEND OF GENRES", eqOn.load() ? "" : "; the EQ is off: press e");
            }
            if (c == 'i' || c == 'I') sayEq();
#endif
            if (c == '0' || c == 'r') { restartRequested = true; printf("RESTART: back to the start of %s\n", songName[current.load()]); }
            if (c == 'n' || c == 'N' || c == 'b' || c == 'B') {          // from a switch not done yet, if any (keys pressed fast)
                int from = songRequest.load() >= 0 ? songRequest.load() : current.load();
                int to = (c == 'n' || c == 'N') ? (from + 1) % songCount : (from + songCount - 1) % songCount;
                songRequest = to;
                printf("%s -> %d/%d %s\n", (c == 'n' || c == 'N') ? "NEXT" : "PREVIOUS", to + 1, songCount, songName[to]);
            }
            if (c == 'l' || c == 'L') listSongs();
            if (c == 'F') setFft(!fftOn.load());
            if (c == 'm' || c == 'M') setModel(!modelOn.load());
            if (c == 'e' || c == 'E') setEq(!eqOn.load());
            if (!strchr("pP+-aArRsSfxcFmMeEvVnNbBlL0oWgGiIuUtT#\r\n ", c) && c >= 0x20 && c < 0x7F)
                printf("? '%c' is not a command; s = status (the console lists the keys)\n", c);
            if (c == 'v' || c == 'V') { reverbOn = !reverbOn.load(); printf("REVERB %s\n", reverbOn.load() ? "ON (extreme)" : "OFF"); }
            if (c == 'o') { fflush(stdout); sendAll("OLD1", 4); sendAll(fb + 1, 1024); }
        }
        int err = audioError.load();
        if (err && err != reported) {
            reported = err;
            printf("ERROR: %s failed; check wiring and reset.\n", err == 1 ? "SD read/seek" : "I2S write");
        }
        if (!oledOK && now - lastFind >= 2000) {
            lastFind = now;
            oledFind();
            if (oledOK) printf("OLED found at 0x%02X\n", oledAddress);
        }
        if (now - lastDraw >= 50) { lastDraw = now; drawStatus(); }
        fflush(stdout);
        delayMs(2);
    }
}
