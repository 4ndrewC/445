/* NUCLEO-F103RB hardware: clocks, LED, button, UART, cycle counter. */
#ifndef BOARD_H
#define BOARD_H
#include <stdint.h>

#define SYSCLK_HZ 64000000UL   /* HSI/2 * 16 via PLL (no crystal needed) */
#define PCLK1_HZ  32000000UL   /* APB1 max is 36 MHz, so SYSCLK / 2 */

#define REG(addr) (*(volatile uint32_t *)(addr))
#define DWT_CYCCNT REG(0xE0001004)

void board_init(void);          /* clocks, GPIO, USART2, SysTick, DWT */
uint32_t millis(void);
void led_toggle(void);
int  button_pressed(void);      /* B1, 1 while held */

void uart_putc(char c);
void uart_puts(const char *s);
void uart_putu(uint32_t v);
void uart_puti(int32_t v);
void uart_putfix(int32_t v, int decimals);   /* prints v / 10^decimals */

#endif
