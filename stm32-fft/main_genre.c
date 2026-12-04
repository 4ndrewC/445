/*
 * Genre classifier on the NUCLEO-F103RB: FFT front end + CNN, both on the board.
 *   make genre / make flash-genre      (clip: make genre-clip WAV=... [START=sec])
 *
 * The 3 s clip (22050 Hz, losslessly compressed in flash, genre_clip.c) goes through:
 *   pass 1: 130 frames of Hann window -> 2048-point real FFT (int32) -> 128 mel bands -> dB; keep the peak
 *   pass 2: the same frames again -> dB relative to the peak, floored at -80 -> 2x2 average pool ->
 *           standardize, int8 -> streamed into the CNN column by column (cnn.c)
 *   then:   logits -> softmax -> top genre -> probability-weighted EQ preset blend
 * Everything is integer math (no FPU on the Cortex-M3).
 *
 * Output on USART2 (ST-LINK virtual COM port, 115200 8N1), repeated every ~5 s:
 *   GENRE run=<n> clip="<name>" label=<true genre>
 *   TIME pass1_ms=<FFT front end, peak pass> front_ms=<front end, 2nd pass> cnn_ms=<CNN> total_ms=<all>
 *   MEM ram_static=<bytes of .data+.bss> stack_peak=<bytes of stack used so far> ram_total=<bytes>
 *   INPUT sum=<sum of the int8 model input> (compare with the host test)
 *   PROB <genre> <probability> ...          (all 10)
 *   TOP <genre> <probability>
 *   EQ <band Hz>:<gain dB> ...
 */
#include "board.h"
#include "genre.h"
#include "genre_clip.h"

static uint32_t cycles(void) { return DWT_CYCCNT; }

/* Stack high-water mark: fill the free RAM between .bss and the stack with a pattern at startup, then
 * see how much of it got overwritten. */
extern uint32_t _ebss, _estack;
static void stack_paint(void)
{
    uint32_t *sp;
    __asm__ volatile ("mov %0, sp" : "=r"(sp));
    for (uint32_t *p = &_ebss; p < sp - 16; p++) *p = 0xA5A5A5A5u;
}
static uint32_t stack_used(void)
{
    uint32_t *p = &_ebss;
    while (p < &_estack && *p == 0xA5A5A5A5u) p++;
    return (uint32_t)((uint8_t *)&_estack - (uint8_t *)p);
}
#ifdef MS_PROFILE
extern uint32_t (*ms_prof_clock)(void);
extern uint32_t ms_prof[6];
#endif

static void put_ms(const char *label, uint32_t cyc)
{
    uart_puts(label);
    uart_putfix((int32_t)(cyc / (SYSCLK_HZ / 10000)), 1);     /* 0.1 ms resolution */
}

int main(void)
{
    board_init();
    stack_paint();
    uart_puts("\nGenre classifier: FFT + CNN on STM32F103 (");
    uart_putu(SYSCLK_HZ / 1000000);
    uart_puts(" MHz). Clip: " CLIP_NAME ", " );
    uart_putu(CLIP_BITS);
    uart_puts("-bit\n");

    static genre_result_t r;
#ifdef MS_PROFILE
    ms_prof_clock = cycles;
#endif
    audio_src_t src = { 0, 0, 0, &genre_clip };
    for (uint32_t run = 0; ; run++) {
        uint32_t t_start = millis();
        uint32_t c0 = DWT_CYCCNT;
        genre_run(&src, cycles, &r, 0);
        uint32_t total = DWT_CYCCNT - c0;

        uart_puts("GENRE run=");      uart_putu(run);
        uart_puts(" clip=\"" CLIP_NAME "\" label=" CLIP_LABEL "\n");
        put_ms("TIME pass1_ms=", r.cyc_pass1);
        put_ms(" front_ms=", r.cyc_pass2_front);
        put_ms(" cnn_ms=", r.cyc_cnn);
        put_ms(" total_ms=", total);
#ifdef MS_PROFILE
        static const char *const st[5] = { " decode=", " window=", " fft=", " power_mel=", " log=" };
        uart_puts("\nPROFILE (ms per pass, both passes summed /2)");
        for (int i = 0; i < 5; i++) { put_ms(st[i], ms_prof[i] / 2); ms_prof[i] = 0; }
#endif
        uart_puts("\nMEM ram_static=");
        uart_putu((uint32_t)((uint8_t *)&_ebss - (uint8_t *)0x20000000));
        uart_puts(" stack_peak=");     uart_putu(stack_used());
        uart_puts(" ram_total=");      uart_putu((uint32_t)((uint8_t *)&_estack - (uint8_t *)0x20000000));
        uart_puts("\nINPUT sum=");    uart_puti(r.input_sum);
        uart_puts("\nPROB");
        for (int g = 0; g < GENRE_N; g++) {
            uart_putc(' '); uart_puts(genre_names[g]); uart_putc(' ');
            uart_putfix(((int32_t)r.prob_q15[g] * 1000 + 16384) >> 15, 3);
        }
        uart_puts("\nTOP ");          uart_puts(genre_names[r.top]); uart_putc(' ');
        uart_putfix(((int32_t)r.prob_q15[r.top] * 1000 + 16384) >> 15, 3);
        uart_puts("\nEQ");
        for (int b = 0; b < EQ_BANDS; b++) {
            uart_putc(' '); uart_putu(eq_bands_hz[b]); uart_putc(':');
            uart_putfix((r.eq_db_q8[b] * 100 + (r.eq_db_q8[b] >= 0 ? 128 : -128)) / 256, 2);
        }
        uart_puts("\n");
        led_toggle();
        while (millis() - t_start < 5000) { }
    }
}
