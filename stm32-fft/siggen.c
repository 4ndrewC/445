#include "siggen.h"
#include "tables.h"

/* With FS = 1024 Hz, one cycle per sample is 2^32 / 1024 = 2^22 phase units,
 * so a frequency in 1/16 Hz maps to (freq_x16 << 18). No division needed. */
#if SIG_FS_HZ != 1024
#error "sig_tone_set_freq assumes SIG_FS_HZ == 1024"
#endif

void sig_tone_set_freq(sig_tone_t *t, uint32_t freq_x16)
{
    t->step = freq_x16 << 18;
}

/* Sine lookup with linear interpolation (error < 1e-4 of full scale). */
static int32_t sine_interp(uint32_t phase)
{
    uint32_t idx  = phase >> (32 - TABLE_LOG2N);
    uint32_t frac = (phase >> (32 - TABLE_LOG2N - 16)) & 0xFFFF;
    int32_t s0 = sine_q15[idx];
    int32_t s1 = sine_q15[(idx + 1) & (TABLE_N - 1)];
    return s0 + (((s1 - s0) * (int32_t)frac) >> 16);
}

static int32_t noise_q15(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return (int16_t)(x >> 16);          /* uniform in [-1, 1) Q15 */
}

void sig_generate(siggen_t *s, int16_t *out, int n)
{
    for (int i = 0; i < n; i++) {
        int32_t acc = 0;
        for (int t = 0; t < s->ntones; t++) {
            sig_tone_t *tone = &s->tones[t];
            acc += (sine_interp(tone->phase) * tone->amp) >> 15;
            tone->phase += tone->step;
        }
        acc += (noise_q15(&s->rng) * s->noise_amp) >> 15;
        if (acc >  32767) acc =  32767;
        if (acc < -32768) acc = -32768;
        out[i] = (int16_t)acc;
    }
}
