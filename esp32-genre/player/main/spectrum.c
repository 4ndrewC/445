/*
 * The song as it plays: 44.1 kHz stereo -> L+R -> 63-tap half-band low-pass, keep every 2nd sample (22050 Hz mono) ->
 * Hann window -> 2048-point FFT every 512 samples (43 per second) -> power per bin.
 * Same steps and code as ffttrack (checked against numpy there): the half-band taps are ffttrack/main/halfband.h and the
 * FFT is the classifier's int32 FFT in stm32-fft/melspec.c.
 */
#include <string.h>
#include <math.h>
#include "esp_cpu.h"
#include "melspec.c"                     /* for its static FFT and twiddle functions */
#include "halfband.h"
#include "spectrum.h"

static int32_t mono[64 + SP_MAX_IN];
static int mlen, fill;
static int16_t win[NFFT];
static int32_t fbuf[NFFT];
static float power[M + 1];

void sp_reset(void)
{
    memset(mono, 0, 31 * sizeof mono[0]);           /* the filter is centred: 31 zeros before the first input sample */
    mlen = 31;
    memset(win, 0, sizeof win);
    fill = NFFT / 2;
}

static void frame(sp_frame_fn fn)
{
    uint32_t t = esp_cpu_get_cycle_count(), peak = 0;
    for (uint32_t i = 0; i < NFFT; i++) {
        int32_t v = (int32_t)win[i] * hann_half_q15[i <= M ? i : NFFT - i];
        fbuf[i] = v;
        peak |= (uint32_t)(v < 0 ? -v : v);
    }
    if (!peak) { fn(NULL, win, 0); return; }
    int e = (31 - __builtin_clz(peak)) - (FRAME_PEAK_BITS - 1);
    fft_c32(fbuf, e);
    /* 2X[k] from the half-size complex FFT, as in melspec_frame. g undoes the factor 2, 2^-e and the Q15 window. */
    float g = ldexpf(1.0f, 2 * e - 2 - 30);
    for (uint32_t k = 0; k <= M / 2; k++) {
        uint32_t k2 = (M - k) & (M - 1);
        int32_t zr = fbuf[2 * k], zi = fbuf[2 * k + 1], cr = fbuf[2 * k2], ci = fbuf[2 * k2 + 1];
        int32_t A = zr + cr, B = zi - ci, C = zi + ci, D = cr - zr, c, s;
        twiddle(k, &c, &s);
        int32_t u = hi2((int64_t)c * C + (int64_t)s * D), v = hi2((int64_t)c * D - (int64_t)s * C);
        float a = (float)(A + u), b = (float)(B + v);
        power[k] = (a * a + b * b) * g;
        if (k != M / 2) { a = (float)(A - u); b = (float)(v - B); power[M - k] = (a * a + b * b) * g; }
    }
    fn(power, win, esp_cpu_get_cycle_count() - t);
}

void sp_feed(const int16_t *lr, int frames, sp_frame_fn fn, sp_mono_fn mono_fn)
{
    int16_t out[SP_MAX_IN / 2 + 1];
    int pos = 0, no = 0;
    for (int i = 0; i < frames; i++) mono[mlen++] = lr[2 * i] + lr[2 * i + 1];
    for (; pos + 63 <= mlen; pos += 2) {
        const int32_t *x = mono + pos + 31;
        int32_t a = x[0] * 8192;
        for (int j = 0; j < 16; j++) a += hb[j] * (x[-(2 * j + 1)] + x[2 * j + 1]);
        a = (a + (1 << 14)) >> 15;                   /* Q14 and L+R -> mean */
        out[no++] = a > 32767 ? 32767 : a < -32768 ? -32768 : a;
    }
    memmove(mono, mono + pos, (mlen - pos) * sizeof mono[0]);
    mlen -= pos;
    if (mono_fn && no) mono_fn(out, no);
    if (!fn) return;
    for (int i = 0; i < no; ) {
        int m = NFFT - fill < no - i ? NFFT - fill : no - i;
        memcpy(win + fill, out + i, m * 2);
        fill += m; i += m;
        if (fill == NFFT) {
            frame(fn);
            memmove(win, win + MS_HOP, (NFFT - MS_HOP) * 2);
            fill = NFFT - MS_HOP;
        }
    }
}
