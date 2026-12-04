#include "lac.h"

/* 32 bits of the stream starting at bit `pos`, MSB first (the top 25 bits are always valid).
 * One unaligned load + byte reverse (Cortex-M3 allows unaligned LDR). */
static inline uint32_t peek(const uint8_t *s, uint32_t pos)
{
    uint32_t w;
    __builtin_memcpy(&w, s + (pos >> 3), 4);
    return __builtin_bswap32(w) << (pos & 7);
}

/* One Rice code (zigzag-decoded) at bit position *pos, parameter k. */
static inline int32_t rice(const uint8_t *s, uint32_t *pos, int k)
{
    uint32_t p = *pos, w = peek(s, p), q = 0;
    while (!(w >> 8)) {                           /* first 24 bits all zero: long unary run */
        q += 24; p += 24; w = peek(s, p);
    }
    int z = __builtin_clz(w | 0x80u);             /* < 24 here */
    uint32_t u;
    if (z + 1 + k <= 25) {                        /* quotient end and remainder both in this word */
        u = ((q + (uint32_t)z) << k) | (k ? (w << (z + 1)) >> (32 - k) : 0);
        p += (uint32_t)(z + 1 + k);
    } else {
        p += (uint32_t)z + 1;
        u = ((q + (uint32_t)z) << k) | (peek(s, p) >> (32 - k));
        p += (uint32_t)k;
    }
    *pos = p;
    return (int32_t)(u >> 1) ^ -(int32_t)(u & 1);
}

static inline uint32_t bits(const uint8_t *s, uint32_t *pos, int n)  /* n = 1..24 */
{
    uint32_t v = peek(s, *pos) >> (32 - n);
    *pos += (uint32_t)n;
    return v;
}

/* order-specific loops, so the predictor isn't re-selected per sample */
#define DECODE_LOOP(PRED) for (; i < end; i++) { int32_t r = rice(s, &pos, k); out[i] = (PRED) + r; }

void lac_decode_block(const lac_t *c, uint32_t blk, int32_t *out)
{
    const uint8_t *s = c->bits;
    uint32_t start = blk * LAC_BLOCK;
    uint32_t n = c->len - start < LAC_BLOCK ? c->len - start : LAC_BLOCK;
    uint32_t pos = c->block_pos[blk];
    uint32_t order = bits(s, &pos, 2), i = 0;
    for (; i < order; i++) out[i] = (int32_t)(bits(s, &pos, 16) << 16) >> 16;
    for (uint32_t part = 0; part < 4; part++) {
        uint32_t end = (part + 1) * (LAC_BLOCK / 4);
        if (end > n) end = n;
        if (i >= end) continue;
        int k = (int)bits(s, &pos, 5);
        switch (order) {
        case 0:  DECODE_LOOP(0); break;
        case 1:  DECODE_LOOP(out[i - 1]); break;
        case 2:  DECODE_LOOP(2 * out[i - 1] - out[i - 2]); break;
        default: DECODE_LOOP(3 * (out[i - 1] - out[i - 2]) + out[i - 3]); break;
        }
    }
    if (c->shift) for (uint32_t j = 0; j < n; j++) out[j] <<= c->shift;
    for (uint32_t j = n; j < LAC_BLOCK; j++) out[j] = 0;
}
