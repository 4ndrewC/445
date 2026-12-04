/* FFT of the song as it plays (spectrum.c). */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define SP_NFFT   2048
#define SP_BINS   1025                   /* 0 .. 11025 Hz in steps of 10.77 Hz */
#define SP_MAX_IN 512                    /* most stereo frames per sp_feed call */
/* power[k] = |X[k]|^2 in (+-32768 sample units)^2 for a Hann window, or NULL for an all-zero frame; win = the 2048 input samples */
typedef void (*sp_frame_fn)(const float *power, const int16_t *win, uint32_t fft_cycles);
/* the 22050 Hz mono samples themselves (for the genre classifier), at most SP_MAX_IN / 2 + 1 per call */
typedef void (*sp_mono_fn)(const int16_t *x, int n);
void sp_reset(void);                     /* start of a new stream: zeros before it, so frame t is centred on output sample 512 t */
/* fn = NULL: no FFT, only the conversion (mono_fn may be NULL too) */
void sp_feed(const int16_t *lr, int frames, sp_frame_fn fn, sp_mono_fn mono_fn);
#ifdef __cplusplus
}
#endif
