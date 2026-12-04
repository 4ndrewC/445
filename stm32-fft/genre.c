#include "genre.h"

static int32_t fft_buf[MS_NFFT];       /* FFT scratch; also the CNN's scratch between frames */
#ifdef GENRE_ONE_PASS
/* Chips with RAM to spare (ESP32): keep the whole spectrogram (66 KB), so each frame's FFT runs once. */
static int32_t db_all[MS_FRAMES][MS_NMELS];
#else
static int32_t db[MS_NMELS];
#endif
static int16_t rel_prev[MS_NMELS];     /* even frame of the 2x2 input pool, dB relative to the peak */

static uint32_t no_clock(void) { return 0; }

static inline int32_t rel_db(int32_t v, int32_t peak)
{
    if (v == MS_DB_EMPTY) return MS_FLOOR_Q8;
    v -= peak;
    return v < MS_FLOOR_Q8 ? MS_FLOOR_Q8 : v;
}

/* 2^(x / 65536) for x <= 0, Q16 */
static uint32_t exp2_neg_q16(int32_t x)
{
    int32_t n = -((x - 65535) / 65536);                /* floor, x = -n + f with f in [0, 1) */
    if (n >= 31) return 0;
    uint32_t f = (uint32_t)(x + n * 65536);            /* Q16 fraction */
    uint32_t i = f >> 10, fr = f & 1023;
    uint32_t v = exp2_tab[i] + (uint32_t)(((uint64_t)(exp2_tab[i + 1] - exp2_tab[i]) * fr) >> 10);
    return v >> n;
}

void genre_run(const audio_src_t *src, uint32_t (*cycles)(void), genre_result_t *r, int8_t *input_dump)
{
    if (!cycles) cycles = no_clock;
    audio_src_t a = *src;
    if (a.len > MS_WIN_SAMPLES) a.len = MS_WIN_SAMPLES;   /* lac clips are made exactly 3 s long */

    /* pass 1: the clip's loudest mel value (power_to_db uses ref = max) */
    uint32_t c0 = cycles();
    int32_t peak = MS_DB_EMPTY;
    for (int t = 0; t < MS_FRAMES; t++) {
#ifdef GENRE_ONE_PASS
        int32_t *db = db_all[t];
#endif
        melspec_frame(&a, t, fft_buf, db);
        for (int m = 0; m < MS_NMELS; m++) if (db[m] > peak) peak = db[m];
    }
    uint32_t c1 = cycles();
    r->cyc_pass1 = c1 - c0;

    /* pass 2: recompute the frames (or reread them, GENRE_ONE_PASS), floor at -80 dB, 2x2 average pool, standardize + quantize, stream
     * each pooled column into the CNN */
    uint32_t c_cnn = 0;
    int32_t in_sum = 0;
    cnn_reset();
    for (int t = 0; t < MS_FRAMES; t++) {
#ifdef GENRE_ONE_PASS
        const int32_t *db = db_all[t];
#else
        melspec_frame(&a, t, fft_buf, db);
#endif
        if (!(t & 1)) {
            for (int m = 0; m < MS_NMELS; m++) rel_prev[m] = (int16_t)rel_db(db[m], peak);
            continue;
        }
        int8_t col[CNN_F0];
        for (int f = 0; f < CNN_F0; f++) {
            int32_t s4 = rel_prev[2 * f] + rel_prev[2 * f + 1]
                       + rel_db(db[2 * f], peak) + rel_db(db[2 * f + 1], peak);
            int64_t q = ((int64_t)(s4 - IN_OFF) * IN_MUL + ((int64_t)1 << (IN_SHIFT - 1))) >> IN_SHIFT;
            col[f] = (int8_t)(q < -127 ? -127 : q > 127 ? 127 : q);
            in_sum += col[f];
            if (input_dump) input_dump[(t / 2) * CNN_F0 + f] = col[f];
        }
        uint32_t cc = cycles();
        cnn_push(col, (uint8_t *)fft_buf);
        c_cnn += cycles() - cc;
    }
    uint32_t cc = cycles();
    cnn_finish((uint8_t *)fft_buf, r->logits_q16);
    c_cnn += cycles() - cc;
    r->cyc_pass2_front = cycles() - c1 - c_cnn;
    r->cyc_cnn = c_cnn;
    r->input_sum = in_sum;

    /* softmax (Q15) and top genre */
    int top = 0;
    for (int g = 1; g < GENRE_N; g++) if (r->logits_q16[g] > r->logits_q16[top]) top = g;
    r->top = top;
    uint32_t e[GENRE_N], sum = 0;
    for (int g = 0; g < GENRE_N; g++) {
        int64_t x = ((int64_t)(r->logits_q16[g] - r->logits_q16[top]) * 94548) >> 16;  /* * log2(e) */
        e[g] = exp2_neg_q16(x < INT32_MIN / 2 ? INT32_MIN / 2 : (int32_t)x);
        sum += e[g];
    }
    for (int g = 0; g < GENRE_N; g++) r->prob_q15[g] = (uint16_t)(((uint64_t)e[g] << 15) / sum);

    /* EQ: probability-weighted blend of the presets, clipped to +-6 dB */
    for (int b = 0; b < EQ_BANDS; b++) {
        int32_t acc = 0;
        for (int g = 0; g < GENRE_N; g++) acc += (int32_t)r->prob_q15[g] * eq_presets_db[g][b];
        acc = (acc + (1 << 6)) >> 7;                    /* Q15 -> Q8 */
        r->eq_db_q8[b] = (int16_t)(acc > 6 * 256 ? 6 * 256 : acc < -6 * 256 ? -6 * 256 : acc);
    }
}
