/*
 * Timed FFT of 10 s of /sd/TRACK001.wav (44.1 kHz stereo 16-bit) on the Feather ESP32-S3. The card is only read.
 *   SD read -> mono, half-band filter, drop by 2 (22050 Hz) -> per 512 samples: Hann, 2048-point real FFT (the classifier's
 *   int32 FFT from stm32-fft/melspec.c), power per bin, averaged over the clip.
 * Commands over USB serial: 'g' = run once and print timings; 's' = print the averaged spectrum; 'd' = send the raw
 * clip bytes (binary) so the PC can check the result (tools/fft_track.py).
 * Live mode: "m <start seconds> <file>\n" streams a file from the card at real speed and sends one binary packet per FFT
 * (43 per second) until the file ends or 'x' arrives (tools/live_fft.py). Packets that do not fit in the USB buffer are
 * dropped and counted, so a slow or absent PC never delays the FFTs.
 */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "driver/gpio.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_attr.h"
#include "esp_cpu.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "sdmmc_cmd.h"
#include "melspec.c"                     /* for its static FFT and twiddle functions */
#include "halfband.h"

#define PIN_SCK  36
#define PIN_MOSI 35
#define PIN_MISO 37
#define PIN_CS   5
#define SPI_KHZ  10000
#define TRACK    "/sd/TRACK001.wav"
#define CLIP_S   10
#define IN_HZ    44100
#define IN_LEN   (CLIP_S * IN_HZ)        /* stereo frames */
#define OUT_LEN  (IN_LEN / 2)
#define LEAD     31                      /* extra input frames on each side for the 63-tap filter */
#define NFRAMES  (1 + OUT_LEN / MS_HOP)
#define CHUNK    16384

static uint8_t raw[4 + CHUNK] __attribute__((aligned(4)));
static int32_t mono[62 + CHUNK / 4 + 2];
static int16_t win[NFFT];
static int32_t fbuf[NFFT];
static float   spec[M + 1];              /* sum over frames of |X|^2 (samples in +-32768 units) */
static uint32_t c_read, c_conv, c_win, c_fft, c_pow;
static uint32_t crc;
static int fill, nframes, want_crc, data_off, data_len, start;
static int64_t sumsq;
static int in_len = IN_LEN, out_len = OUT_LEN, frames_wanted = NFRAMES;

/* live mode */
static bool live, stop;
static int64_t live_t0, wait_us, win_t0, win_wait;
static uint32_t dropped, late_frames, load_permille;
typedef struct __attribute__((packed)) {
    char     magic[4];                   /* "FFT1" */
    uint32_t frame, pos_ms, dropped, late_frames;
    int32_t  slack_us;                   /* time to spare before this frame was due (negative = late) */
    uint16_t fft_us, load_permille;      /* one FFT; share of the last second not spent waiting */
    uint8_t  level[M + 1];               /* amplitude, 0.5 dB steps, 0 = -120 dBFS or below */
    uint8_t  sum;                        /* of all bytes before it */
} packet_t;
static packet_t pkt = { .magic = "FFT1" };
#define PREBUFFER_US 200000              /* the first frame is due this long after the start */

static uint32_t cyc(void) { return esp_cpu_get_cycle_count(); }

static void add_power(uint32_t k, int32_t xr, int32_t xi, float g)
{
    float a = (float)xr, b = (float)xi;
    spec[k] += (a * a + b * b) * g;
}

static void live_send(uint32_t fft_cycles)
{
    int64_t now = esp_timer_get_time(), due = live_t0 + PREBUFFER_US + (int64_t)(nframes - 1) * MS_HOP * 1000000 / 22050;
    int64_t slack = due - now;
    if (slack < 0) late_frames++;
    if (slack >= 1000) {
        vTaskDelay(slack / 1000);
        wait_us += esp_timer_get_time() - now;
    }
    now = esp_timer_get_time();
    if (now - win_t0 >= 1000000) {
        load_permille = 1000 - (uint32_t)(1000 * (wait_us - win_wait) / (now - win_t0));
        win_t0 = now; win_wait = wait_us;
    }
    /* amplitude of a sine = 4 |X| / N for a Hann window */
    const float k = 16.0f / ((float)NFFT * NFFT * 32768.0f * 32768.0f);
    for (int i = 0; i <= M; i++) {
        float db = 10.0f * log10f(spec[i] * k + 1e-13f), v = 2 * (db + 120) + 0.5f;
        pkt.level[i] = v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v;
        spec[i] = 0;
    }
    pkt.frame = nframes - 1;
    pkt.pos_ms = (uint32_t)((int64_t)start * 1000 / IN_HZ + (int64_t)(nframes - 1) * MS_HOP * 1000 / 22050);
    pkt.dropped = dropped; pkt.late_frames = late_frames;
    pkt.slack_us = (int32_t)slack; pkt.fft_us = fft_cycles / 240; pkt.load_permille = load_permille;
    uint8_t sum = 0;
    for (size_t i = 0; i < sizeof pkt - 1; i++) sum += ((uint8_t *)&pkt)[i];
    pkt.sum = sum;
    if (usb_serial_jtag_write_bytes(&pkt, sizeof pkt, 0) != sizeof pkt) dropped++;
    uint8_t cmd;
    if (usb_serial_jtag_read_bytes(&cmd, 1, 0) == 1 && cmd == 'x') stop = true;
}

static void frame(void)
{
    if (live && stop) return;
    uint32_t t = cyc(), n;
    uint32_t peak = 0;
    for (uint32_t i = 0; i < NFFT; i++) {
        int32_t v = (int32_t)win[i] * hann_half_q15[i <= M ? i : NFFT - i];
        fbuf[i] = v;
        peak |= (uint32_t)(v < 0 ? -v : v);
    }
    n = cyc(); c_win += n - t; t = n;
    nframes++;
    if (!peak) { if (live) live_send(0); return; }
    int e = (31 - __builtin_clz(peak)) - (FRAME_PEAK_BITS - 1);
    fft_c32(fbuf, e);
    n = cyc(); c_fft += n - t;
    uint32_t this_fft = n - t;
    t = n;
    /* 2X[k] from the half-size complex FFT, as in melspec_frame. g undoes the factor 2, 2^-e and the Q15 window. */
    float g = ldexpf(1.0f, 2 * e - 2 - 30);
    for (uint32_t k = 0; k <= M / 2; k++) {
        uint32_t k2 = (M - k) & (M - 1);
        int32_t zr = fbuf[2 * k], zi = fbuf[2 * k + 1], cr = fbuf[2 * k2], ci = fbuf[2 * k2 + 1];
        int32_t A = zr + cr, B = zi - ci, C = zi + ci, D = cr - zr, c, s;
        twiddle(k, &c, &s);
        int32_t u = hi2((int64_t)c * C + (int64_t)s * D), v = hi2((int64_t)c * D - (int64_t)s * C);
        add_power(k, A + u, B + v, g);
        if (k != M / 2) add_power(M - k, A - u, v - B, g);
    }
    c_pow += cyc() - t;
    if (live) live_send(this_fft);
}

static void push(const int16_t *x, int n)
{
    while (n) {
        int m = NFFT - fill < n ? NFFT - fill : n;
        memcpy(win + fill, x, m * 2);
        fill += m; x += m; n -= m;
        if (fill == NFFT) {
            frame();
            memmove(win, win + MS_HOP, (NFFT - MS_HOP) * 2);
            fill = NFFT - MS_HOP;
        }
    }
}

/* Read the clip (with LEAD frames around it) in 512-byte-aligned chunks. Returns 0 on success. */
static int run(int fd)
{
    static int16_t out[CHUNK / 8 + 2];
    int64_t first = data_off + 4LL * (start - LEAD), left = 4LL * (in_len + 2 * LEAD);
    int skip = first % 512, carry = 0, mlen = 0, produced = 0;
    c_read = c_conv = c_win = c_fft = c_pow = 0;
    nframes = 0; sumsq = 0; crc = 0;
    memset(spec, 0, sizeof spec);
    memset(win, 0, sizeof win);
    fill = NFFT / 2;                                        /* centered frames: zeros before the clip */
    if (lseek(fd, first - skip, SEEK_SET) < 0) return -1;
    while (left > 0 && !stop) {
        uint32_t t = cyc();
        int got = read(fd, raw + 4, live ? 4096 : CHUNK);   /* live: one FFT hop per read, so reads are spread out */
        c_read += cyc() - t;
        if (got <= skip) return -2;
        uint32_t f0 = c_win + c_fft + c_pow;
        t = cyc();
        uint8_t *p = raw + 4 + skip - carry;
        if (carry) memmove(p, raw, carry);                  /* tail of the previous chunk was saved at raw[0] */
        int n = got - skip + carry;
        skip = 0;
        if (n > left) n = (int)left;
        int nf = n / 4;
        for (int i = 0; i < nf; i++) {
            int16_t lr[2];
            memcpy(lr, p + 4 * i, 4);
            mono[mlen++] = lr[0] + lr[1];
        }
        left -= 4LL * nf;
        carry = n - 4 * nf;
        uint8_t tail[4];
        memcpy(tail, p + 4 * nf, carry);
        memcpy(raw, tail, carry);
        int pos = 0, no = 0;
        for (; pos + 63 <= mlen && produced + no < out_len; pos += 2) {
            const int32_t *x = mono + pos + 31;
            int32_t a = x[0] * 8192;
            for (int j = 0; j < 16; j++) a += hb[j] * (x[-(2 * j + 1)] + x[2 * j + 1]);
            a = (a + (1 << 14)) >> 15;                       /* Q14 and L+R -> mean */
            out[no++] = a > 32767 ? 32767 : a < -32768 ? -32768 : a;
        }
        memmove(mono, mono + pos, (mlen - pos) * sizeof mono[0]);
        mlen -= pos;
        produced += no;
        if (want_crc) {
            crc = esp_rom_crc32_le(crc, (const uint8_t *)out, no * 2);
            for (int i = 0; i < no; i++) sumsq += out[i] * out[i];
        }
        push(out, no);
        c_conv += cyc() - t - (c_win + c_fft + c_pow - f0);
    }
    static const int16_t zeros[MS_HOP];
    while (nframes < frames_wanted && !stop) push(zeros, MS_HOP - (fill - (NFFT - MS_HOP)));
    return produced == out_len && nframes == frames_wanted ? 0 : -3;
}

static void set_len(int frames44)           /* clip length in input frames (even) */
{
    in_len = frames44; out_len = frames44 / 2; frames_wanted = 1 + out_len / MS_HOP;
}

static int parse_wav(int fd)
{
    uint8_t h[24];
    uint32_t rate = 0, ch = 0, bits = 0;
    if (read(fd, h, 12) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4)) return -1;
    for (int pos = 12; lseek(fd, pos, SEEK_SET) >= 0 && read(fd, h, 8) == 8; ) {
        uint32_t len;
        memcpy(&len, h + 4, 4);
        if (!memcmp(h, "data", 4)) { data_off = pos + 8; data_len = len; break; }
        if (!memcmp(h, "fmt ", 4) && read(fd, h + 8, 16) == 16) {
            ch = h[10]; memcpy(&rate, h + 12, 4); bits = h[22];
        }
        pos += 8 + len + (len & 1);
    }
    printf("WAV rate=%u ch=%u bits=%u data_off=%d seconds=%.2f\n", (unsigned)rate, (unsigned)ch, (unsigned)bits, data_off,
           data_len / 4.0 / IN_HZ);
    return rate == IN_HZ && ch == 2 && bits == 16 && data_off && data_len >= 4 * (IN_LEN + 4 * LEAD) ? 0 : -2;
}

static void run_live(void)
{
    char ln[128], name[100], path[110];
    int n = 0;
    double at = 0;
    while (n < (int)sizeof ln - 1) {
        if (usb_serial_jtag_read_bytes(ln + n, 1, pdMS_TO_TICKS(1000)) != 1 || ln[n] == '\n') break;
        n++;
    }
    ln[n] = 0;
    if (sscanf(ln, " %lf %99[^\n]", &at, name) != 2) { printf("ERROR bad command\n"); return; }
    snprintf(path, sizeof path, "/sd/%s", name);
    int fd = open(path, O_RDONLY), saved = start;
    if (fd < 0) { printf("ERROR cannot open %s\n", path); return; }
    if (parse_wav(fd)) { printf("ERROR %s is not a long enough 44.1 kHz stereo 16-bit WAV\n", name); close(fd); return; }
    int total = data_len / 4;
    start = (int)lround(at * IN_HZ);
    if (start < LEAD) start = LEAD;
    if (start > total - IN_HZ - LEAD) { printf("ERROR start is past the end\n"); start = saved; close(fd); return; }
    set_len((total - LEAD - start) & ~1);
    printf("LIVE %s from %.2f s\n", name, start / (double)IN_HZ);
    fflush(stdout);
    want_crc = 0; dropped = late_frames = load_permille = 0;
    wait_us = win_wait = 0;
    live_t0 = win_t0 = esp_timer_get_time();
    live = true; stop = false;
    int r = run(fd);
    bool stopped = stop;
    live = stop = false;
    close(fd);
    set_len(IN_LEN);
    start = saved;
    printf("\nLIVEEND rc=%d frames=%d late=%u dropped=%u\n", stopped ? 1 : r, nframes, (unsigned)late_frames, (unsigned)dropped);
}

/* Of 12 evenly spaced clip positions, the one whose quietest of 5 short samples is loudest (so: no silent stretches). */
static void pick_start(int fd)
{
    int span = data_len / 4 - IN_LEN - 4 * LEAD;
    double best = -1;
    for (int c = 0; c < 12; c++) {
        int s = 2 * LEAD + (int)((int64_t)(span - 2 * LEAD) * c / 11);
        double low = 1e18;
        for (int j = 0; j < 5; j++) {
            int64_t sq = 0;
            lseek(fd, data_off + 4LL * (s + (IN_LEN - CHUNK / 4) / 4 * j), SEEK_SET);
            int n = read(fd, raw + 4, CHUNK) / 2;
            int16_t v;
            for (int i = 0; i < n; i++) { memcpy(&v, raw + 4 + 2 * i, 2); sq += v * v; }
            double r = sqrt((double)sq / (n ? n : 1));
            if (r < low) low = r;
        }
        if (low > best) { best = low; start = s; }
    }
    printf("CLIP start=%.3f s (frame %d), quietest sample RMS %.4f of full scale\n", start / (double)IN_HZ, start, best / 32768);
}

static void dump(int fd)
{
    int64_t left = 4LL * (IN_LEN + 2 * LEAD);
    lseek(fd, data_off + 4LL * (start - LEAD), SEEK_SET);
    printf("DUMP %d\n", (int)left);
    fflush(stdout);
    fsync(fileno(stdout));
    while (left > 0) {
        int n = read(fd, raw + 4, left < CHUNK ? left : CHUNK);
        if (n <= 0) return;
        for (int o = 0; o < n; ) {
            int w = usb_serial_jtag_write_bytes(raw + 4 + o, n - o < 512 ? n - o : 512, portMAX_DELAY);
            if (w > 0) o += w;
        }
        left -= n;
    }
}

void app_main(void)
{
    usb_serial_jtag_driver_config_t uc = { .tx_buffer_size = 16384, .rx_buffer_size = 256 };
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&uc));
    usb_serial_jtag_vfs_use_driver();
    spi_bus_config_t bus = { .mosi_io_num = PIN_MOSI, .miso_io_num = PIN_MISO, .sclk_io_num = PIN_SCK,
                             .quadwp_io_num = -1, .quadhd_io_num = -1, .max_transfer_sz = CHUNK };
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
        printf("SD FAIL %s\n", esp_err_to_name(e));
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
    int fd = open(TRACK, O_RDONLY), ok = 0;
    for (uint8_t cmd; ; ) {
        if (usb_serial_jtag_read_bytes(&cmd, 1, portMAX_DELAY) != 1) continue;
        if (cmd == 'm') { run_live(); ok = 0; fflush(stdout); continue; }      /* ok = 0: the header globals changed */
        if (cmd != 'g' && cmd != 'v' && cmd != 's' && cmd != 'd') continue;
        if (fd < 0) { printf("ERROR cannot open %s\n", TRACK); continue; }
        if (!ok) {
            lseek(fd, 0, SEEK_SET);
            if (parse_wav(fd)) { printf("ERROR not a long enough 44.1 kHz stereo 16-bit WAV\n"); continue; }
            pick_start(fd);
            ok = 1;
        }
        if (cmd == 'g' || cmd == 'v') {                      /* 'v': also checksum the converted audio (slower) */
            want_crc = cmd == 'v';
            int64_t t0 = esp_timer_get_time();
            int r = run(fd);
            int64_t us = esp_timer_get_time() - t0;
            printf("RUN rc=%d frames=%d total_us=%lld read_us=%.0f conv_us=%.0f window_us=%.0f fft_us=%.0f power_us=%.0f\n", r,
                   nframes, (long long)us, c_read / 240.0, c_conv / 240.0, c_win / 240.0, c_fft / 240.0, c_pow / 240.0);
            if (want_crc) printf("PCM crc=%08x rms=%.4f\n", (unsigned)crc, sqrt((double)sumsq / OUT_LEN) / 32768);
        } else if (cmd == 's') {
            printf("SPEC");
            for (int k = 0; k <= M; k++) printf(" %.7g", (double)spec[k]);
            printf("\n");
        } else if (cmd == 'd') {
            dump(fd);
        }
        fflush(stdout);
    }
}
