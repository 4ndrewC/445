/* Fixed-point log-mel spectrogram, matching the features the genre model was trained on:
 *   librosa.feature.melspectrogram(sr=22050, n_fft=2048, hop=512, n_mels=128, fmin=20, fmax=11025,
 *   centered frames, zero padding) -> power_to_db(ref=max, top_db=80)
 * Portable C (no hardware access): the same code runs on the STM32 and in tools/host_genre_test.py.
 *
 * Each frame: Hann window -> scale to a fixed peak (block floating point, so quiet frames keep full
 * precision) -> 2048-point real FFT done as a 1024-point complex int32 FFT -> |X|^2 -> mel bands ->
 * 10*log10 in 1/256 dB. Absolute offsets don't matter: the model sees dB relative to the clip's peak. */
#ifndef MELSPEC_H
#define MELSPEC_H
#include <stdint.h>
#include "genre_tables.h"
#include "lac.h"

#define MS_WIN_SAMPLES  66150                         /* 3 s at 22050 Hz: one model input */
#define MS_FRAMES       (1 + MS_WIN_SAMPLES / MS_HOP) /* 130 */
#define MS_DB_EMPTY     INT32_MIN                     /* band with zero energy */
#define MS_FLOOR_Q8     (-80 * 256)                   /* top_db = 80 */

/* Audio source at 22050 Hz: 16-bit PCM, 8-bit mu-law (G.711), or compressed (lac.h). */
typedef struct {
    const int16_t *pcm;      /* first non-NULL one of pcm / ulaw / lac is used */
    const uint8_t *ulaw;
    uint32_t       len;      /* samples (pcm / ulaw) */
    const lac_t   *lac;
} audio_src_t;

/* Mel band energies of frame t (centered at sample t * MS_HOP), in 1/256 dB plus an arbitrary
 * constant, or MS_DB_EMPTY. buf: scratch of MS_NFFT int32 (8 KB). */
void melspec_frame(const audio_src_t *src, int t, int32_t *buf, int32_t db_q8[MS_NMELS]);

#endif
