#include "melspec.h"

#define NFFT  MS_NFFT
#define M     (NFFT / 2)             /* complex FFT size */
#define FRAME_PEAK_BITS 18           /* each frame is scaled so its largest sample is in [2^17, 2^18) */
#define POWER_SHIFT 14               /* |X|^2 >> 14 before the mel weights; Parseval keeps sums < 2^62 */

static inline int32_t sample(const audio_src_t *s, int32_t n)
{
    if (n < 0 || (uint32_t)n >= s->len) return 0;    /* centered frames are zero padded at the ends */
    return s->pcm ? s->pcm[n] : ulaw_dec[s->ulaw[n]];
}

/* cos and sin of 2*pi*i/NFFT (Q31) from the quarter-wave table */
static inline void twiddle(uint32_t i, int32_t *c, int32_t *s)
{
    i &= NFFT - 1;
    uint32_t r = i & (NFFT / 4 - 1);
    int32_t a = sin_quarter_q31[r], b = sin_quarter_q31[NFFT / 4 - r];
    switch (i / (NFFT / 4)) {
    case 0:  *s =  a; *c =  b; break;
    case 1:  *s =  b; *c = -a; break;
    case 2:  *s = -a; *c = -b; break;
    default: *s = -b; *c =  a; break;
    }
}

/* 2 * round(x / 2^32): the high word of an SMULL/SMLAL accumulator, so no 64-bit shifts are needed.
 * With Q31 twiddles this is (a*w) >> 31 to within one LSB. */
static inline int32_t hi2(int64_t x) { return (int32_t)((x + 0x80000000LL) >> 32) * 2; }

/* x >> e with rounding (e > 0) or x << -e */
static inline int32_t scale(int32_t v, int e) { return e > 0 ? (v + (1 << (e - 1))) >> e : v << -e; }

/* In-place radix-2 complex FFT of M points, interleaved re/im int32, no scaling. The input is first scaled
 * by 2^-e (block floating point, done inside the first stage); inputs below 2^18 grow to at most 2^28.5. */
static void fft_c32(int32_t *x, int e)
{
    for (uint32_t i = 0, j = 0; i < M; i++) {
        if (i < j) {
            int32_t t = x[2 * i]; x[2 * i] = x[2 * j]; x[2 * j] = t;
            t = x[2 * i + 1]; x[2 * i + 1] = x[2 * j + 1]; x[2 * j + 1] = t;
        }
        uint32_t bit = M >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j |= bit;
    }
    /* stage 1 (W = 1) with the input scaling */
    for (uint32_t a = 0; a < M; a += 2) {
        int32_t ar = scale(x[2 * a], e), ai = scale(x[2 * a + 1], e);
        int32_t br = scale(x[2 * a + 2], e), bi = scale(x[2 * a + 3], e);
        x[2 * a] = ar + br; x[2 * a + 1] = ai + bi; x[2 * a + 2] = ar - br; x[2 * a + 3] = ai - bi;
    }
    /* stage 2 (W = 1 and -j) */
    for (uint32_t a = 0; a < M; a += 4) {
        int32_t *p = x + 2 * a;
        int32_t ar = p[0], ai = p[1], br = p[4], bi = p[5];
        p[0] = ar + br; p[1] = ai + bi; p[4] = ar - br; p[5] = ai - bi;
        ar = p[2]; ai = p[3]; br = p[7]; bi = -p[6];           /* (-j) * b */
        p[2] = ar + br; p[3] = ai + bi; p[6] = ar - br; p[7] = ai - bi;
    }
    for (uint32_t len = 8; len <= M; len <<= 1) {
        uint32_t half = len >> 1, step = NFFT / len;
        for (uint32_t j = 0; j < half; j++) {
            int32_t wr, ws;
            twiddle(j * step, &wr, &ws);              /* W = cos - j sin */
            for (uint32_t a = j; a < M; a += len) {
                uint32_t b = a + half;
                int32_t br = x[2 * b], bi = x[2 * b + 1];
                int32_t tr = hi2((int64_t)br * wr + (int64_t)bi * ws);
                int32_t ti = hi2((int64_t)bi * wr - (int64_t)br * ws);
                int32_t ar = x[2 * a], ai = x[2 * a + 1];
                x[2 * a] = ar + tr; x[2 * a + 1] = ai + ti;
                x[2 * b] = ar - tr; x[2 * b + 1] = ai - ti;
            }
        }
    }
}

static inline int clz64(uint64_t x)
{
    uint32_t hi = (uint32_t)(x >> 32);
    return hi ? __builtin_clz(hi) : 32 + __builtin_clz((uint32_t)x);
}

/* log2(x) in Q16, x > 0 */
static int32_t log2_q16(uint64_t x)
{
    int msb = 63 - clz64(x);
    uint32_t m = msb >= 31 ? (uint32_t)(x >> (msb - 31)) : (uint32_t)(x << (31 - msb)); /* [2^31, 2^32) */
    uint32_t idx = (m >> 25) & 63, fr = (m >> 9) & 0xFFFF;
    int32_t a = log2_tab[idx], b = log2_tab[idx + 1];
    return (msb << 16) + a + (int32_t)(((int64_t)(b - a) * fr) >> 16);
}

static uint64_t mel_acc[MS_NMELS];

static inline void add_bin(uint32_t k, int32_t xr, int32_t xi)
{
    uint64_t p = ((uint64_t)((int64_t)xr * xr) + (uint64_t)((int64_t)xi * xi)) >> POWER_SHIFT;
    uint32_t lo = mel_lo[k];
    if (lo != 255) {
        mel_acc[lo] += p * (uint32_t)mel_w_lo[k];
        uint32_t w = mel_w_hi[k];
        if (w) mel_acc[lo + 1] += p * w;
    }
}

#ifdef MS_PROFILE   /* cycle counts per stage, summed over frames (board debug builds only) */
uint32_t (*ms_prof_clock)(void);
uint32_t ms_prof[6];
#define PROF(i) do { uint32_t _n = ms_prof_clock(); ms_prof[i] += _n - _pt; _pt = _n; } while (0)
#else
#define PROF(i) do { } while (0)
#endif

void melspec_frame(const audio_src_t *src, int t, int32_t *buf, int32_t db_q8[MS_NMELS])
{
    /* 1. samples of the frame (centered: t*HOP - N/2 .. + N), then the Hann window. buf viewed as M
     *    interleaved complex values is z[n] = x[2n] + j x[2n+1]. */
#ifdef MS_PROFILE
    uint32_t _pt = ms_prof_clock();
#endif
    int32_t start = t * MS_HOP - NFFT / 2;
    if (src->pcm || src->ulaw) {
        for (uint32_t i = 0; i < NFFT; i++) buf[i] = sample(src, start + (int32_t)i);
    } else {   /* compressed: the frame is exactly 4 whole blocks, since start is a multiple of the hop */
        _Static_assert(MS_HOP == LAC_BLOCK && NFFT == 4 * LAC_BLOCK, "frame must be 4 codec blocks");
        for (int j = 0; j < 4; j++) {
            int32_t blk = start / LAC_BLOCK + j;
            if (blk >= 0 && (uint32_t)blk < src->lac->nblocks) lac_decode_block(src->lac, (uint32_t)blk, buf + j * LAC_BLOCK);
            else for (int i = 0; i < LAC_BLOCK; i++) buf[j * LAC_BLOCK + i] = 0;
        }
    }
    PROF(0);
    uint32_t peak = 0;                     /* OR of |v|: only its top bit position is needed */
    for (uint32_t i = 0; i <= M; i++) {
        int32_t v = buf[i] * (int32_t)hann_half_q15[i];                      /* |v| < 2^30 */
        buf[i] = v;
        peak |= (uint32_t)(v < 0 ? -v : v);
    }
    for (uint32_t i = M + 1; i < NFFT; i++) {
        int32_t v = buf[i] * (int32_t)hann_half_q15[NFFT - i];
        buf[i] = v;
        peak |= (uint32_t)(v < 0 ? -v : v);
    }
    if (peak == 0) {
        for (int m = 0; m < MS_NMELS; m++) db_q8[m] = MS_DB_EMPTY;
        return;
    }
    /* 2. block floating point: the FFT scales the frame so its peak is in [2^17, 2^18); the true power is
     *    then the computed power times 2^(2e) */
    int e = (31 - __builtin_clz(peak)) - (FRAME_PEAK_BITS - 1);
    PROF(1);

    /* 3. FFT */
    fft_c32(buf, e);
    PROF(2);

    /* 4. split into the real-input spectrum X[k], k = 0..M (times 2), power, mel bands */
    for (int m = 0; m < MS_NMELS; m++) mel_acc[m] = 0;
    /* X[k] and X[M-k] come from the same Z[k], Z[M-k] and the same twiddle (W^(M-k) = -conj(W^k)),
     * so each iteration produces two bins. All values fit int32: |2X| <= 2^30. */
    for (uint32_t k = 0; k <= M / 2; k++) {
        uint32_t k2 = (M - k) & (M - 1);
        int32_t zr = buf[2 * k], zi = buf[2 * k + 1], cr = buf[2 * k2], ci = buf[2 * k2 + 1];
        int32_t A = zr + cr, B = zi - ci, C = zi + ci, D = cr - zr;     /* 2*Fe = A + jB, 2*Fo = C + jD */
        int32_t c, s;
        twiddle(k, &c, &s);
        int32_t u = hi2((int64_t)c * C + (int64_t)s * D);              /* Re, Im of W * 2*Fo */
        int32_t v = hi2((int64_t)c * D - (int64_t)s * C);
        add_bin(k, A + u, B + v);                                        /* 2*X[k]   */
        if (k != M / 2) add_bin(M - k, A - u, v - B);                    /* 2*X[M-k] */
    }

    PROF(3);
    /* 5. 10*log10, undoing the block scaling: true power ~ acc * 2^(2e) */
    for (int m = 0; m < MS_NMELS; m++) {
        if (!mel_acc[m]) { db_q8[m] = MS_DB_EMPTY; continue; }
        int64_t l = (int64_t)log2_q16(mel_acc[m]) + ((int64_t)(2 * e) << 16);
        db_q8[m] = (int32_t)((l * MS_DB_MUL) >> 32);
    }
    PROF(4);
}
