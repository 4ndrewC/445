/* Audio (3 s, 22050 Hz) -> log-mel front end -> CNN -> genre probabilities -> blended EQ curve.
 * Portable C, shared by the board (main_genre.c) and the host test (tools/host_genre_test.py). */
#ifndef GENRE_H
#define GENRE_H
#include <stdint.h>
#include "melspec.h"
#include "cnn.h"

typedef struct {
    int32_t  logits_q16[GENRE_N];
    uint16_t prob_q15[GENRE_N];        /* softmax, sums to ~32768 */
    int      top;                      /* index into genre_names */
    int16_t  eq_db_q8[EQ_BANDS];       /* probability-weighted EQ preset blend, 1/256 dB */
    int32_t  input_sum;                /* sum of the int8 model input, to compare runs */
    uint32_t cyc_pass1, cyc_pass2_front, cyc_cnn;   /* if a cycle counter was given */
} genre_result_t;

/* Classify the first MS_WIN_SAMPLES samples of src. cycles: optional cycle counter (NULL on the PC).
 * input_dump: optional CNN_F0 * CNN_T0 int8 buffer receiving the model input ([t][f]). */
void genre_run(const audio_src_t *src, uint32_t (*cycles)(void), genre_result_t *r, int8_t *input_dump);

#endif
