/* Tiny lossless audio codec (FLAC-like): blocks of 512 samples, fixed polynomial predictor of order 0..3,
 * residuals Rice-coded in 4 partitions per block. The encoder is tools/clip_genre.py. Blocks decode
 * independently (bit offset table), so any 512-sample block can be fetched directly. Portable C.
 *
 * Block layout (MSB-first bit stream): order (2 bits), `order` warm-up samples (16 bits, two's
 * complement), then 4 partitions of 128 samples (the first one minus the warm-up samples):
 * Rice parameter k (5 bits) followed by zigzag(residual) Rice codes (unary quotient as 0s then a 1,
 * then k bits). Decoded samples are shifted left by `shift` (bits dropped by the encoder to fit flash). */
#ifndef LAC_H
#define LAC_H
#include <stdint.h>

#define LAC_BLOCK 512

typedef struct {
    const uint8_t  *bits;        /* stream, padded with 4 zero bytes */
    const uint32_t *block_pos;   /* bit offset of each block */
    uint32_t        nblocks;
    uint32_t        len;         /* samples */
    uint8_t         shift;
} lac_t;

/* Decode block b into out[0..LAC_BLOCK) (samples past the end of the clip are 0). */
void lac_decode_block(const lac_t *c, uint32_t b, int32_t *out);

#endif
