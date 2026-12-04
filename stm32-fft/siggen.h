/* Simulated input signal: a sum of sine tones plus uniform noise, generated
 * sample by sample, as if read from an ADC at SIG_FS_HZ. Portable C. */
#ifndef SIGGEN_H
#define SIGGEN_H
#include <stdint.h>

#define SIG_FS_HZ 1024          /* simulated sample rate. Bin width = FS / FFT_N */

typedef struct {
    uint32_t phase;             /* 32-bit phase accumulator (2^32 = one cycle) */
    uint32_t step;              /* phase increment per sample */
    int16_t  amp;               /* amplitude, Q15 */
} sig_tone_t;

typedef struct {
    sig_tone_t *tones;
    int         ntones;
    int16_t     noise_amp;      /* peak noise amplitude, Q15 */
    uint32_t    rng;            /* xorshift32 state, must be non-zero */
} siggen_t;

/* Set tone frequency in units of 1/16 Hz (0 .. FS/2). */
void sig_tone_set_freq(sig_tone_t *t, uint32_t freq_x16);

/* Generate n samples (Q15). Phases carry over between calls, so
 * consecutive calls produce one continuous signal. */
void sig_generate(siggen_t *s, int16_t *out, int n);

#endif
