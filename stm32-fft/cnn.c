#include "cnn.h"

#define F0 CNN_F0
#define F1 (F0 / 2)
#define F2 (F1 / 2)
#define F3 (F2 / 2)
#define F4 (F3 / 2)

/* Requantize an accumulator to the next layer's uint8 activation; the clamp at 0 is the ReLU. */
static inline uint8_t rq(int32_t acc, const qlayer_t *L, int o)
{
    int64_t v = ((int64_t)acc * L->m[o] + L->b[o] + ((int64_t)1 << (L->shift - 1))) >> L->shift;
    return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v;
}

static inline uint8_t max8(uint8_t a, uint8_t b) { return a > b ? a : b; }

/* ---- pipeline state. Columns are stored with one zero row above and below each channel (F + 2 values),
 * so the 3x3 kernels need no bounds checks; a missing neighbour column (time padding) is a zero column. */
#define P(F) ((F) + 2)

static int8_t  s0_ring[3][P(F0)];                     /* input columns of conv0 */
static uint8_t s0_pend[CNN_C1 * F1];                  /* even time step of the 2x2 max pool */
static int     s0_n;

typedef struct {
    uint8_t *ring, *pend;
    int n, cin, cout, f;
    const qlayer_t *dw, *pw;
} block_t;

static uint8_t b1_ring[3 * CNN_C1 * P(F1)], b1_pend[CNN_C2 * F2];
static uint8_t b2_ring[3 * CNN_C2 * P(F2)], b2_pend[CNN_C3 * F3];
static uint8_t b3_ring[3 * CNN_C3 * P(F3)], b3_pend[CNN_C4 * F4];
static block_t blk[3] = {
    { b1_ring, b1_pend, 0, CNN_C1, CNN_C2, F1, &L_dw1, &L_pw1 },
    { b2_ring, b2_pend, 0, CNN_C2, CNN_C3, F2, &L_dw2, &L_pw2 },
    { b3_ring, b3_pend, 0, CNN_C3, CNN_C4, F3, &L_dw3, &L_pw3 },
};
static const uint8_t zero_col[CNN_C3 * P(F3) > CNN_C1 * P(F1) ? CNN_C3 * P(F3) : CNN_C1 * P(F1)];
static int32_t head_sum[CNN_C4];
static uint8_t head_max[CNN_C4];
static uint8_t *scr;

_Static_assert(CNN_C1 * F0 <= CNN_SCRATCH, "scratch too small for conv0");
_Static_assert((CNN_C1 + CNN_C2) * F1 <= CNN_SCRATCH, "scratch too small for block 1");
_Static_assert(CNN_C1 % 4 == 0 && CNN_C2 % 4 == 0 && CNN_C3 % 4 == 0, "pointwise loop is unrolled by 4");
_Static_assert(CNN_C2 * P(F2) <= (int)sizeof(zero_col) && P(F0) <= (int)sizeof(zero_col), "zero column too small");

static void block_push(int k, const uint8_t *col);

static void emit(int k, const uint8_t *col)
{
    if (k < 3) { block_push(k, col); return; }
    for (int c = 0; c < CNN_C4; c++)                  /* head: global mean + max over (freq, time) */
        for (int f = 0; f < F4; f++) {
            uint8_t v = col[c * F4 + f];
            head_sum[c] += v;
            head_max[c] = max8(head_max[c], v);
        }
}

/* 2x2 max pool over (freq pairs, time pairs); a trailing odd time step is dropped (floor), as in torch. */
static void pool_out(const uint8_t *cur, int C, int F, uint8_t *pend, int s, int next)
{
    int Fh = F / 2;
    for (int c = 0; c < C; c++)
        for (int i = 0; i < Fh; i++) {
            uint8_t v = max8(cur[c * F + 2 * i], cur[c * F + 2 * i + 1]);
            pend[c * Fh + i] = (s & 1) ? max8(pend[c * Fh + i], v) : v;
        }
    if (s & 1) emit(next, pend);
}

/* 3x3 kernel at one output row: x0/x1/x2 = padded columns t-1, t, t+1, already offset to row f - 1. */
#define K3(x0, x1, x2, f) \
    (w0 * x0[f] + w3 * x0[f + 1] + w6 * x0[f + 2] + \
     w1 * x1[f] + w4 * x1[f + 1] + w7 * x1[f + 2] + \
     w2 * x2[f] + w5 * x2[f + 1] + w8 * x2[f + 2])
#define LOAD_W9(w) \
    int32_t w0 = (w)[0], w1 = (w)[1], w2 = (w)[2], w3 = (w)[3], w4 = (w)[4], w5 = (w)[5], \
            w6 = (w)[6], w7 = (w)[7], w8 = (w)[8]      /* w[i*3 + j]: i along freq, j along time */

/* conv0: 3x3, 1 -> C1 channels. p/c/n = padded columns s-1, s, s+1. */
static void conv0_step(int s, const int8_t *p, const int8_t *c, const int8_t *n)
{
    uint8_t *out = scr;
    for (int o = 0; o < CNN_C1; o++) {
        LOAD_W9(L_conv0.w + o * 9);
        for (int f = 0; f < F0; f++) out[o * F0 + f] = rq(K3(p, c, n, f), &L_conv0, o);
    }
    pool_out(out, CNN_C1, F0, s0_pend, s, 0);
}

/* depthwise 3x3 + ReLU, pointwise 1x1 + ReLU, 2x2 max pool */
static void block_step(int k, int s, const uint8_t *p, const uint8_t *c, const uint8_t *n)
{
    block_t *b = &blk[k];
    const int F = b->f, Ci = b->cin, Co = b->cout, PF = P(F);
    uint8_t *d = scr, *q = scr + Ci * F;              /* d is [f][ch] so the pointwise reads it in order */
    for (int ch = 0; ch < Ci; ch++) {
        LOAD_W9(b->dw->w + ch * 9);
        const uint8_t *x0 = p + ch * PF, *x1 = c + ch * PF, *x2 = n + ch * PF;
        for (int f = 0; f < F; f++) d[f * Ci + ch] = rq(K3(x0, x1, x2, f), b->dw, ch);
    }
    for (int f = 0; f < F; f++) {
        const uint8_t *x = d + f * Ci;
        for (int o = 0; o < Co; o++) {
            const int8_t *w = b->pw->w + o * Ci;
            int32_t acc = 0;
            for (int ch = 0; ch < Ci; ch += 4)
                acc += w[ch] * x[ch] + w[ch + 1] * x[ch + 1] + w[ch + 2] * x[ch + 2] + w[ch + 3] * x[ch + 3];
            q[o * F + f] = rq(acc, b->pw, o);
        }
    }
    pool_out(q, Co, F, b->pend, s, k + 1);
}

static void block_push(int k, const uint8_t *col)
{
    block_t *b = &blk[k];
    const int F = b->f, PF = P(F), sz = b->cin * PF;
    int t = b->n++;
    uint8_t *dst = b->ring + (t % 3) * sz;
    for (int ch = 0; ch < b->cin; ch++) {             /* copy with a zero row above and below */
        uint8_t *r = dst + ch * PF;
        r[0] = 0; r[F + 1] = 0;
        for (int f = 0; f < F; f++) r[f + 1] = col[ch * F + f];
    }
    if (t >= 1)
        block_step(k, t - 1, t >= 2 ? b->ring + ((t - 2) % 3) * sz : zero_col, b->ring + ((t - 1) % 3) * sz, dst);
}

static void block_flush(int k)
{
    block_t *b = &blk[k];
    int sz = b->cin * P(b->f), t = b->n;
    if (t >= 1)
        block_step(k, t - 1, t >= 2 ? b->ring + ((t - 2) % 3) * sz : zero_col, b->ring + ((t - 1) % 3) * sz,
                   zero_col);
    if (k < 2) block_flush(k + 1);
}

void cnn_reset(void)
{
    s0_n = 0;
    for (int k = 0; k < 3; k++) blk[k].n = 0;
    for (int c = 0; c < CNN_C4; c++) { head_sum[c] = 0; head_max[c] = 0; }
}

void cnn_push(const int8_t col[CNN_F0], uint8_t *scratch)
{
    scr = scratch;
    int t = s0_n++;
    int8_t *r = s0_ring[t % 3];
    r[0] = 0; r[F0 + 1] = 0;
    for (int f = 0; f < F0; f++) r[f + 1] = col[f];
    if (t >= 1)
        conv0_step(t - 1, t >= 2 ? s0_ring[(t - 2) % 3] : (const int8_t *)zero_col, s0_ring[(t - 1) % 3], r);
}

void cnn_finish(uint8_t *scratch, int32_t logits_q16[GENRE_N])
{
    scr = scratch;
    int t = s0_n;
    if (t >= 1)
        conv0_step(t - 1, t >= 2 ? s0_ring[(t - 2) % 3] : (const int8_t *)zero_col, s0_ring[(t - 1) % 3],
                   (const int8_t *)zero_col);
    block_flush(0);

    /* head: quantize mean / max with the pooled-feature scale, then the linear layer */
    uint8_t feat[2 * CNN_C4];
    for (int c = 0; c < CNN_C4; c++) {
        int64_t m = ((int64_t)head_sum[c] * HEAD_MEAN_MUL + (1LL << (HEAD_SHIFT - 1))) >> HEAD_SHIFT;
        int64_t x = ((int64_t)head_max[c] * HEAD_MAX_MUL + (1LL << (HEAD_SHIFT - 1))) >> HEAD_SHIFT;
        feat[c] = m > 255 ? 255 : (uint8_t)m;
        feat[CNN_C4 + c] = x > 255 ? 255 : (uint8_t)x;
    }
    for (int o = 0; o < GENRE_N; o++) {
        const int8_t *w = L_fc.w + o * 2 * CNN_C4;
        int32_t acc = 0;
        for (int i = 0; i < 2 * CNN_C4; i++) acc += w[i] * feat[i];
        int sh = L_fc.shift - 16;
        logits_q16[o] = (int32_t)(((int64_t)acc * L_fc.m[o] + L_fc.b[o] + ((int64_t)1 << (sh - 1))) >> sh);
    }
}
