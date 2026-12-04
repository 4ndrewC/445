/*
 * Test program for NUCLEO-F103RB (MB1136 C-05)
 *  - Blinks green LED LD2 (PA5)
 *  - Hold blue button B1 (PC13) to blink faster
 *  - Prints a counter over USART2 (PA2/PA3) -> ST-LINK virtual COM port, 115200 8N1
 * Runs on the default 8 MHz internal oscillator (HSI). No HAL or CMSIS needed.
 */
#include <stdint.h>

#define REG(addr) (*(volatile uint32_t *)(addr))

/* RCC */
#define RCC_APB2ENR   REG(0x40021018)
#define RCC_APB1ENR   REG(0x4002101C)
/* GPIO */
#define GPIOA_CRL     REG(0x40010800)
#define GPIOA_BSRR    REG(0x40010810)
#define GPIOC_IDR     REG(0x40011008)
/* USART2 */
#define USART2_SR     REG(0x40004400)
#define USART2_DR     REG(0x40004404)
#define USART2_BRR    REG(0x40004408)
#define USART2_CR1    REG(0x4000440C)
/* SysTick */
#define SYST_CSR      REG(0xE000E010)
#define SYST_RVR      REG(0xE000E014)
#define SYST_CVR      REG(0xE000E018)

#define F_CPU 8000000UL

static volatile uint32_t ms_ticks;

void SysTick_Handler(void) { ms_ticks++; }

static void delay_ms(uint32_t ms)
{
    uint32_t start = ms_ticks;
    while ((ms_ticks - start) < ms) { }
}

static void uart_putc(char c)
{
    while (!(USART2_SR & (1u << 7))) { }   /* wait for TXE */
    USART2_DR = (uint32_t)c;
}

static void uart_puts(const char *s)
{
    while (*s) {
        if (*s == '\n') uart_putc('\r');
        uart_putc(*s++);
    }
}

static void uart_putu(uint32_t v)
{
    char buf[11];
    int i = 10;
    buf[i] = '\0';
    do { buf[--i] = (char)('0' + v % 10); v /= 10; } while (v);
    uart_puts(&buf[i]);
}

int main(void)
{
    /* Clocks: GPIOA (bit 2), GPIOC (bit 4), USART2 (APB1 bit 17) */
    RCC_APB2ENR |= (1u << 2) | (1u << 4);
    RCC_APB1ENR |= (1u << 17);

    /* PA5 = push-pull output 2 MHz (0x2), PA2 = alt-function push-pull (0xA) */
    GPIOA_CRL = (GPIOA_CRL & ~((0xFu << 20) | (0xFu << 8)))
              | (0x2u << 20) | (0xAu << 8);
    /* PC13 stays at reset default: floating input (board has an external pull-up) */

    /* USART2: 115200 baud at 8 MHz APB1, TX only */
    USART2_BRR = F_CPU / 115200;
    USART2_CR1 = (1u << 13) | (1u << 3);   /* UE | TE */

    /* SysTick: 1 ms interrupt */
    SYST_RVR = F_CPU / 1000 - 1;
    SYST_CVR = 0;
    SYST_CSR = 0x7;                         /* CLKSOURCE | TICKINT | ENABLE */

    uart_puts("\nHello from NUCLEO-F103RB!\n");

    uint32_t count = 0;
    for (;;) {
        int pressed = !(GPIOC_IDR & (1u << 13));  /* B1 is active low */
        uint32_t period = pressed ? 100 : 500;

        GPIOA_BSRR = (1u << 5);         /* LED on  */
        delay_ms(period);
        GPIOA_BSRR = (1u << (5 + 16));  /* LED off */
        delay_ms(period);

        uart_puts("blink ");
        uart_putu(count++);
        uart_puts(pressed ? " (button held)\n" : "\n");
    }
}
