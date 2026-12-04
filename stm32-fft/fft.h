/* Fixed-point (Q15) radix-2 FFT. Portable C: no hardware access, so the same
 * code runs on the STM32 and in the host test (tools/host_test.py). */
#ifndef FFT_H
#define FFT_H
#include <stdint.h>
#include "tables.h"

#define FFT_MAX_N TABLE_N

/* In-place forward FFT of n complex Q15 samples (n a power of two, 2..FFT_MAX_N).
 * Each of the log2(n) stages divides by 2 to prevent overflow, so the
 * output is X[k] / n. A real sine of amplitude A on an exact bin gives
 * |X[k]| = A/2 (rectangular window). */
void fft_q15(int16_t *re, int16_t *im, uint32_t n);

/* x[i] = x[i] * hann(i) for a length-n periodic Hann window (Q15) */
void fft_hann_q15(int16_t *x, uint32_t n);

/* Integer square root (floor) */
uint32_t fft_isqrt32(uint32_t x);

/* mag[k] = |X[k]| for k = 0 .. nbins-1 */
void fft_mag_q15(const int16_t *re, const int16_t *im, uint16_t *mag, uint32_t nbins);

#endif
