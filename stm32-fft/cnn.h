/* Integer inference for the tiny genre CNN (ds16-32-64-64), streamed one time column at a time.
 *
 * Every layer is a 3x3 (or 1x1) convolution followed by 2x2 max pooling, so a layer only needs the last
 * three input columns. Columns are pushed in time order as the front end produces them, and each layer
 * passes its pooled output columns on to the next. Persistent RAM is ~6.6 KB instead of the ~70 KB a
 * layer-by-layer run would need. Portable C. */
#ifndef CNN_H
#define CNN_H
#include <stdint.h>
#include "genre_model.h"

#define CNN_F0        64        /* input rows: 128 mels / 2 */
#define CNN_T0        65        /* input columns: 130 frames / 2 */
#define CNN_SCRATCH   1536      /* bytes of scratch per push; can share memory with the FFT buffer */

void cnn_reset(void);
/* Push the next input column (CNN_F0 int8 values, mel rows from low to high). */
void cnn_push(const int8_t col[CNN_F0], uint8_t *scratch);
/* After CNN_T0 pushes: flush the pipeline and compute the logits (Q16). */
void cnn_finish(uint8_t *scratch, int32_t logits_q16[GENRE_N]);

#endif
