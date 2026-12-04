/* Genre classifier on the song as it plays (classify.c). */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#include "genre.h"

typedef struct {
    genre_result_t r;          /* logits, probabilities, top genre, EQ blend (genre.c); not set if silent */
    uint32_t window;           /* windows since the last cls_reset */
    uint32_t start;            /* song position of the window's first sample, 22050 Hz samples */
    int      silent;           /* every frame empty (all-zero audio): not classified */
    int      dumped;           /* this window's samples were sent with the dump function */
    uint32_t front_us;         /* computing its 130 log-mel frames (spread over the 3 s) */
    uint32_t model_us;         /* genre_run on the stored frames: normalization, CNN, softmax, EQ */
} cls_window_t;

typedef void (*cls_result_fn)(const cls_window_t *w);
typedef void (*cls_dump_fn)(const int16_t *x, int n);

void cls_reset(uint32_t song_pos);                          /* new stream; its first sample is at this song position */
void cls_push(const int16_t *x, int n, cls_result_fn fn);   /* 22050 Hz mono samples in order */
void cls_dump_next(cls_dump_fn fn);                         /* send the samples of the next window that starts */

#ifdef __cplusplus
}
#endif
