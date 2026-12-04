/*
 * FFT demo for NUCLEO-F103RB. Two builds:
 *   make        -> simulated signal, one 256-point FFT per frame
 *   make audio  -> a 0.25 s clip from a WAV file (audio_clip.c, made by
 *                  tools/wav_to_c.py). The clip is split into overlapping
 *                  segments of AUDIO_FFT_N points (default 512, set with
 *                  make audio AUDIO_N=...). Each segment is windowed and
 *                  FFT'd, and the power spectra are averaged (Welch's method).
 *                  With AUDIO_N >= clip length there is one zero-padded FFT.
 *
 * Simulated signal (fs = 1024 Hz):
 *     100 Hz  amplitude 0.40     (exactly on bin 25)
 *     260 Hz  amplitude 0.20     (exactly on bin 65)
 *     sweep   amplitude 0.10     (moves 1.75 Hz per frame, 20..490 Hz, usually between bins)
 *     uniform noise, peak 0.05
 *
 * Every frame (at most every 250 ms):
 *   1. Load input (generate / copy a segment of the clip)
 *   2. Hann window (blue button B1 toggles Hann / rectangular)
 *   3. Q15 FFT, accumulate |X|^2 per bin (repeat 1-3 per segment)
 *   4. Amplitude = sqrt(mean power), peaks with parabolic interpolation
 *   5. Print results on USART2 (ST-LINK virtual COM port, 115200 8N1)
 *
 * Output lines (parsed by tools/view_spectrum.py):
 *   FRAME <n> win=<hann|rect> fs=<Hz> n=<FFT size> nseg=<segments> [sweep=<Hz>]
 *   TIME load=<cyc> window=<cyc> fft=<cyc, one FFT> fft_total=<cyc, all segments>
 *        mag=<cyc> peaks=<cyc> fft_us=<us, one FFT> dsp_us=<us, everything>
 *        print_us=<us, UART output of the previous frame>      (cycle counts summed over segments)
 *   PEAK <Hz> <amplitude>            (up to 4, strongest first)
 *   SPEC <a0>,<a1>,...               (FFT_N/2 bin amplitudes, Q15, window-corrected)
 */
#include "board.h"
#include "fft.h"
#include "siggen.h"

#ifdef AUDIO_CLIP
#include "audio_clip.h"
#ifndef AUDIO_FFT_N
#define AUDIO_FFT_N    512
#endif
#define FFT_N          AUDIO_FFT_N
#define FS_HZ          AUDIO_FS_HZ
#if AUDIO_LEN > FFT_N
/* ~50 % overlap, first segment at the start, last one ending exactly at the end of the clip */
#define NSEG           ((AUDIO_LEN - FFT_N + FFT_N / 2 - 1) / (FFT_N / 2) + 1)
#else
#define NSEG           1                               /* whole clip, zero-padded */
#endif
#else
#define FFT_N          256
#define FS_HZ          SIG_FS_HZ
#define NSEG           1
#endif
_Static_assert(FFT_N <= FFT_MAX_N, "FFT_N larger than the tables (tools/gen_tables.py)");

#define NBINS          (FFT_N / 2)
#define MAX_PEAKS      4
#define PEAK_MIN_Q15   983                             /* ignore peaks below 0.03 */
#define FRAME_MS       250

#define SWEEP_START_X16  (20 * 16)
#define SWEEP_END_X16    (490 * 16)
#define SWEEP_STEP_X16   28                            /* 1.75 Hz per frame */

static int16_t  re[FFT_N], im[FFT_N];
static uint32_t spec[NBINS];      /* mean |X|^2 over segments, then amplitude (Q15) */

#ifndef AUDIO_CLIP
static sig_tone_t tones[3];
static siggen_t sg = { tones, 3, 1638 /* 0.05 */, 0x12345678 };
static uint32_t sweep_x16 = SWEEP_START_X16;
#endif

/* Fill re[] with segment `seg` of the input and clear im[]. */
static void load_segment(int seg)
{
#ifdef AUDIO_CLIP
    uint32_t start = (NSEG > 1) ? (uint32_t)seg * (AUDIO_LEN - FFT_N) / (NSEG - 1) : 0;
    for (uint32_t i = 0; i < FFT_N; i++) {
        uint32_t idx = start + i;
        re[i] = (idx < AUDIO_LEN) ? audio_clip[idx] : 0;
        im[i] = 0;
    }
#else
    (void)seg;
    sig_tone_set_freq(&tones[2], sweep_x16);
    sig_generate(&sg, re, FFT_N);
    for (int i = 0; i < FFT_N; i++) im[i] = 0;
#endif
}

typedef struct { int32_t freq_x10; int32_t amp; } peak_t;

/* Local maxima above threshold, strongest first. Frequency refined by fitting
 * a parabola through the peak bin and its two neighbours. */
static int find_peaks(peak_t *out)
{
    int n = 0;
    for (int k = 1; k < NBINS - 1; k++) {
        int32_t a = (int32_t)spec[k - 1], b = (int32_t)spec[k], c = (int32_t)spec[k + 1];
        if (b <= a || b < c || b < PEAK_MIN_Q15) continue;

        int32_t den = a - 2 * b + c;                       /* <= 0 at a maximum */
        int32_t delta_milli = den ? (500 * (a - c)) / den : 0;   /* -500 .. 500 */
        /* Hz x10 = (k + delta) * FS / N * 10 */
        int32_t f_x10 = (int32_t)(((int64_t)(k * 1000 + delta_milli) * FS_HZ) / (FFT_N * 100));
        peak_t p = { f_x10, b };

        int i = (n < MAX_PEAKS) ? n++ : MAX_PEAKS;         /* insertion sort by amp */
        if (i == MAX_PEAKS && p.amp <= out[MAX_PEAKS - 1].amp) continue;
        if (i == MAX_PEAKS) i = MAX_PEAKS - 1;
        while (i > 0 && out[i - 1].amp < p.amp) { out[i] = out[i - 1]; i--; }
        out[i] = p;
    }
    return n;
}

static void print_banner(void)
{
#ifdef AUDIO_CLIP
    uart_puts("\nFFT demo (audio clip, ");
    uart_putu(AUDIO_LEN);
    uart_puts(" samples from ");
    uart_putfix(AUDIO_START_MS, 3);
    uart_puts(" s): N=");
#else
    uart_puts("\nFFT demo (simulated signal): N=");
#endif
    uart_putu(FFT_N);
    uart_puts(" segments=");
    uart_putu(NSEG);
    uart_puts(" fs=");
    uart_putu(FS_HZ);
    uart_puts("Hz bin=");
    uart_putfix((int32_t)((FS_HZ * 1000LL) / FFT_N), 3);
    uart_puts("Hz sysclk=");
    uart_putu(SYSCLK_HZ / 1000000);
    uart_puts("MHz. Press B1 to toggle window.\n");
}

int main(void)
{
    board_init();

#ifndef AUDIO_CLIP
    sig_tone_set_freq(&tones[0], 100 * 16); tones[0].amp = 13107;   /* 0.40 */
    sig_tone_set_freq(&tones[1], 260 * 16); tones[1].amp = 6554;    /* 0.20 */
    tones[2].amp = 3277;                                            /* 0.10 */
#endif

    print_banner();

    int use_hann = 1, prev_btn = 0;
    uint32_t print_cycles = 0;                  /* UART output time of the previous frame */
    for (uint32_t frame = 0; ; frame++) {
        uint32_t t_start = millis();

        int btn = button_pressed();
        if (btn && !prev_btn) use_hann = !use_hann;
        prev_btn = btn;

        uint32_t c_load = 0, c_win = 0, c_fft = 0, c_mag = 0, c;
        uint32_t c_begin = DWT_CYCCNT;

        for (int k = 0; k < NBINS; k++) spec[k] = 0;

        for (int seg = 0; seg < NSEG; seg++) {
            c = DWT_CYCCNT;
            load_segment(seg);
            c_load += DWT_CYCCNT - c;

            c = DWT_CYCCNT;
            if (use_hann) fft_hann_q15(re, FFT_N);
            c_win += DWT_CYCCNT - c;

            c = DWT_CYCCNT;
            fft_q15(re, im, FFT_N);
            c_fft += DWT_CYCCNT - c;

            c = DWT_CYCCNT;
            /* |X|^2 <= 2^30, so dividing before summing keeps the mean below 2^30 */
            for (int k = 0; k < NBINS; k++) {
                int32_t r = re[k], i = im[k];
                spec[k] += ((uint32_t)(r * r) + (uint32_t)(i * i)) / NSEG;
            }
            c_mag += DWT_CYCCNT - c;
        }

        /* Amplitude = sqrt(mean power). The x2 (rect) / x4 (Hann) undoes the
         * 1/N scaling's factor of 2 for a real sine and Hann's gain of 0.5. */
        c = DWT_CYCCNT;
        int shift = use_hann ? 2 : 1;
        for (int k = 0; k < NBINS; k++) spec[k] = fft_isqrt32(spec[k]) << shift;
        c_mag += DWT_CYCCNT - c;

        c = DWT_CYCCNT;
        peak_t peaks[MAX_PEAKS];
        int npeaks = find_peaks(peaks);
        uint32_t c_end = DWT_CYCCNT;

        uart_puts("FRAME ");      uart_putu(frame);
        uart_puts(use_hann ? " win=hann" : " win=rect");
        uart_puts(" fs=");        uart_putu(FS_HZ);
        uart_puts(" n=");         uart_putu(FFT_N);
        uart_puts(" nseg=");      uart_putu(NSEG);
#ifndef AUDIO_CLIP
        uart_puts(" sweep=");     uart_putfix((int32_t)sweep_x16 * 625, 4);
#endif
        uart_puts("\nTIME load="); uart_putu(c_load);
        uart_puts(" window=");    uart_putu(c_win);
        uart_puts(" fft=");       uart_putu(c_fft / NSEG);
        uart_puts(" fft_total="); uart_putu(c_fft);
        uart_puts(" mag=");       uart_putu(c_mag);
        uart_puts(" peaks=");     uart_putu(c_end - c);
        uart_puts(" fft_us=");    uart_putu(c_fft / NSEG / (SYSCLK_HZ / 1000000));
        uart_puts(" dsp_us=");    uart_putu((c_end - c_begin) / (SYSCLK_HZ / 1000000));
        uart_puts(" print_us=");  uart_putu(print_cycles / (SYSCLK_HZ / 1000000));
        uart_puts("\n");
        for (int i = 0; i < npeaks; i++) {
            uart_puts("PEAK ");
            uart_putfix(peaks[i].freq_x10, 1);
            uart_putc(' ');
            uart_putfix(((int32_t)peaks[i].amp * 1000 + 16384) >> 15, 3);
            uart_puts("\n");
        }
        uart_puts("SPEC ");
        for (int k = 0; k < NBINS; k++) {
            if (k) uart_putc(',');
            uart_putu(spec[k]);
        }
        uart_puts("\n");
        print_cycles = DWT_CYCCNT - c_end;

#ifndef AUDIO_CLIP
        sweep_x16 += SWEEP_STEP_X16;
        if (sweep_x16 > SWEEP_END_X16) sweep_x16 = SWEEP_START_X16;
#endif

        led_toggle();
        while (millis() - t_start < FRAME_MS) { }
    }
}
