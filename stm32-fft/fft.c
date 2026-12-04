#include "fft.h"

uint32_t fft_isqrt32(uint32_t x)
{
    uint32_t res = 0, bit = 1u << 30;
    while (bit > x) bit >>= 2;
    while (bit) {
        if (x >= res + bit) { x -= res + bit; res = (res >> 1) + bit; }
        else                { res >>= 1; }
        bit >>= 2;
    }
    return res;
}

static void bit_reverse(int16_t *re, int16_t *im, uint32_t n)
{
    for (uint32_t i = 0, j = 0; i < n; i++) {
        if (i < j) {
            int16_t t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
        uint32_t bit = n >> 1;               /* j = bit-reversed(i + 1) */
        while (j & bit) { j ^= bit; bit >>= 1; }
        j |= bit;
    }
}

void fft_q15(int16_t *re, int16_t *im, uint32_t n)
{
    bit_reverse(re, im, n);

    for (uint32_t len = 2; len <= n; len <<= 1) {
        uint32_t half = len >> 1;
        uint32_t step = TABLE_N / len;       /* twiddle index stride in the table */

        for (uint32_t j = 0; j < half; j++) {
            uint32_t k = j * step;
            /* W = exp(-j*2*pi*j/len) = cos - j*sin */
            int32_t wr =  sine_q15[(k + TABLE_N / 4) & (TABLE_N - 1)];
            int32_t wi = -sine_q15[k];

            for (uint32_t a = j; a < n; a += len) {
                uint32_t b = a + half;
                int32_t tr = (re[b] * wr - im[b] * wi + (1 << 14)) >> 15;
                int32_t ti = (re[b] * wi + im[b] * wr + (1 << 14)) >> 15;
                int32_t ar = re[a], ai = im[a];
                re[a] = (int16_t)((ar + tr) >> 1);
                im[a] = (int16_t)((ai + ti) >> 1);
                re[b] = (int16_t)((ar - tr) >> 1);
                im[b] = (int16_t)((ai - ti) >> 1);
            }
        }
    }
}

void fft_hann_q15(int16_t *x, uint32_t n)
{
    uint32_t step = TABLE_N / n;   /* periodic Hann of length TABLE_N, every step-th point */
    for (uint32_t i = 0; i < n; i++)
        x[i] = (int16_t)((x[i] * (int32_t)hann_q15[i * step] + (1 << 14)) >> 15);
}

void fft_mag_q15(const int16_t *re, const int16_t *im, uint16_t *mag, uint32_t nbins)
{
    for (uint32_t k = 0; k < nbins; k++) {
        int32_t r = re[k], i = im[k];
        mag[k] = (uint16_t)fft_isqrt32((uint32_t)(r * r + i * i));
    }
}
