/*
 * Genre classifier on the ESP32 / ESP32-S3: the STM32 pipeline (../../stm32-fft), one FFT pass per frame.
 *   3 s clip (22050 Hz, lossless codec, in flash) -> 130 x 2048-point FFT -> 128 mel bands -> dB -> int8 CNN
 *   -> genre probabilities -> EQ curve. All integer math, so the result must equal the PC build bit for bit.
 *
 * Serial output (115200 8N1) every 5 s, same lines as the STM32 (stm32-fft/main_genre.c), plus:
 *   CHIP <target> <MHz>     WALL us=<esp_timer time of genre_run>     LOGITS <10 values, Q16>   PROBQ15 <10 values>
 */
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "sdkconfig.h"
#include "genre.h"
#include "genre_clip.h"

#define MHZ CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ

extern int _data_start, _data_end, _bss_start, _bss_end;      /* linker script: static internal RAM */

static uint32_t cycles(void) { return esp_cpu_get_cycle_count(); }
static double ms(uint32_t cyc) { return cyc / (MHZ * 1000.0); }

void app_main(void)
{
    static genre_result_t r;
    const audio_src_t src = { 0, 0, 0, &genre_clip };
    unsigned ram_static = (unsigned)((char *)&_data_end - (char *)&_data_start)
                        + (unsigned)((char *)&_bss_end - (char *)&_bss_start);

    for (uint32_t run = 0; ; run++) {
        int64_t t0 = esp_timer_get_time();
        uint32_t c0 = cycles();
        genre_run(&src, cycles, &r, 0);
        uint32_t total = cycles() - c0;
        int64_t wall = esp_timer_get_time() - t0;

        printf("\nGENRE run=%" PRIu32 " clip=\"%s\" label=%s\n", run, CLIP_NAME, CLIP_LABEL);
        printf("CHIP %s %d\n", CONFIG_IDF_TARGET, MHZ);
        printf("TIME pass1_ms=%.2f front_ms=%.2f cnn_ms=%.2f total_ms=%.2f\n",
               ms(r.cyc_pass1), ms(r.cyc_pass2_front), ms(r.cyc_cnn), ms(total));
        printf("WALL us=%lld\n", (long long)wall);
        printf("MEM ram_static=%u stack_peak=%u heap_free=%u\n", ram_static,
               (unsigned)(CONFIG_ESP_MAIN_TASK_STACK_SIZE - uxTaskGetStackHighWaterMark(NULL)),
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        printf("INPUT sum=%" PRId32 "\nLOGITS", r.input_sum);
        for (int g = 0; g < GENRE_N; g++) printf(" %" PRId32, r.logits_q16[g]);
        printf("\nPROBQ15");
        for (int g = 0; g < GENRE_N; g++) printf(" %u", r.prob_q15[g]);
        printf("\nPROB");
        for (int g = 0; g < GENRE_N; g++) printf(" %s %.3f", genre_names[g], r.prob_q15[g] / 32768.0);
        printf("\nTOP %s %.3f\nEQ", genre_names[r.top], r.prob_q15[r.top] / 32768.0);
        for (int b = 0; b < EQ_BANDS; b++) printf(" %u:%.2f", eq_bands_hz[b], r.eq_db_q8[b] / 256.0);
        printf("\n");
        fflush(stdout);
        vTaskDelay(pdMS_TO_TICKS(5000));
    }
}
