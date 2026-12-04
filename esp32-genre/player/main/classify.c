/*
 * Streaming genre classifier: consecutive 3 s windows (66,150 samples at 22050 Hz) of the song as it plays.
 *
 * Each window is classified exactly as the PC pipeline classifies a 3 s clip (stm32-fft/genre.c): 130 centred frames, with
 * zeros wherever a frame reaches past the window's ends. The frames are computed as soon as their samples have arrived (the
 * FFT and mel code is stm32-fft/melspec.c, unchanged) and kept (66.5 KB). When the window is complete, genre.c runs on them:
 * it is compiled with melspec_frame renamed to cls_stored_frame (main/CMakeLists.txt), which hands it the stored frames
 * instead of recomputing them from audio. So the classifier code is the shared, unchanged genre.c, and the result
 * equals genre_run() on the window's samples (checked with tools/player_model_check.py).
 */
#include <string.h>
#include "esp_timer.h"
#include "classify.h"

#define RING 4096                               /* last samples; a frame needs the 2048 before its last one */
static int16_t ring[RING];
static int32_t store[MS_FRAMES][MS_NMELS];      /* this window's log-mel frames */
static int32_t scratch[MS_NFFT];
static int16_t frame_in[MS_NFFT];
static uint32_t n, s0, song0, windows;          /* samples received, window start (both since reset), song position of 0 */
static int t;                                   /* next frame of the window */
static int64_t front_us;
static volatile cls_dump_fn dump_req;
static cls_dump_fn dump_fn;                     /* set while the current window is being sent */
static int dumping;

void cls_stored_frame(const audio_src_t *src, int tt, int32_t *buf, int32_t db_q8[MS_NMELS])
{
    (void)src; (void)buf;
    memcpy(db_q8, store[tt], sizeof store[tt]);
}

void cls_reset(uint32_t song_pos)
{
    n = s0 = windows = 0; t = 0; song0 = song_pos; front_us = 0; dumping = 0;
}

void cls_dump_next(cls_dump_fn fn) { dump_req = fn; }

/* the stream has reached the sample frame tt needs last (frames are centred: window position 512 tt + 1023) */
static inline uint32_t need(int tt)
{
    uint32_t e = (uint32_t)tt * MS_HOP + MS_NFFT / 2;
    return s0 + (e < MS_WIN_SAMPLES ? e : MS_WIN_SAMPLES);
}

static void compute_frame(int tt)
{
    int64_t a = esp_timer_get_time();
    int32_t start = tt * MS_HOP - MS_NFFT / 2;                   /* in the window */
    for (int i = 0; i < MS_NFFT; i++) {
        int32_t k = start + i;
        frame_in[i] = (k >= 0 && k < MS_WIN_SAMPLES) ? ring[(s0 + (uint32_t)k) & (RING - 1)] : 0;
    }
    audio_src_t src = { .pcm = frame_in, .ulaw = NULL, .len = MS_NFFT, .lac = NULL };
    melspec_frame(&src, 2, scratch, store[tt]);                  /* frame 2 of this source covers exactly frame_in[0..2047] */
    front_us += esp_timer_get_time() - a;
}

static void finish_window(cls_result_fn fn)
{
    cls_window_t w;
    memset(&w, 0, sizeof w);
    w.silent = 1;
    for (int tt = 0; tt < MS_FRAMES && w.silent; tt++)
        for (int m = 0; m < MS_NMELS; m++) if (store[tt][m] != MS_DB_EMPTY) { w.silent = 0; break; }
    int64_t a = esp_timer_get_time();
    if (!w.silent) {
        audio_src_t src = { .pcm = frame_in, .ulaw = NULL, .len = MS_WIN_SAMPLES, .lac = NULL };   /* not read */
        genre_run(&src, NULL, &w.r, NULL);
    }
    w.model_us = (uint32_t)(esp_timer_get_time() - a);
    w.front_us = (uint32_t)front_us;
    w.window = windows++;
    w.start = song0 + s0;
    w.dumped = dumping;
    front_us = 0;
    dumping = 0;
    s0 += MS_WIN_SAMPLES;
    t = 0;
    if (fn) fn(&w);
}

void cls_push(const int16_t *x, int count, cls_result_fn fn)
{
    int16_t out[300];
    int no = 0;
    for (int i = 0; i < count; i++) {
        if (n == s0 && t == 0 && dump_req) { dump_fn = dump_req; dump_req = NULL; dumping = 1; }   /* a window starts */
        ring[n & (RING - 1)] = x[i];
        if (dumping) {
            out[no++] = x[i];
            if (no == (int)(sizeof out / sizeof out[0])) { dump_fn(out, no); no = 0; }
        }
        n++;
        while (t < MS_FRAMES && n >= need(t)) compute_frame(t++);
        if (t == MS_FRAMES) {
            if (no) { dump_fn(out, no); no = 0; }
            finish_window(fn);
        }
    }
    if (no) dump_fn(out, no);
}
