#include "board.h"

#define RCC_CR       REG(0x40021000)
#define RCC_CFGR     REG(0x40021004)
#define RCC_APB2ENR  REG(0x40021018)
#define RCC_APB1ENR  REG(0x4002101C)
#define FLASH_ACR    REG(0x40022000)
#define GPIOA_CRL    REG(0x40010800)
#define GPIOA_ODR    REG(0x4001080C)
#define GPIOC_IDR    REG(0x40011008)
#define USART2_SR    REG(0x40004400)
#define USART2_DR    REG(0x40004404)
#define USART2_BRR   REG(0x40004408)
#define USART2_CR1   REG(0x4000440C)
#define SYST_CSR     REG(0xE000E010)
#define SYST_RVR     REG(0xE000E014)
#define SYST_CVR     REG(0xE000E018)
#define DEMCR        REG(0xE000EDFC)
#define DWT_CTRL     REG(0xE0001000)

static volatile uint32_t ms_ticks;
void SysTick_Handler(void) { ms_ticks++; }
uint32_t millis(void) { return ms_ticks; }

static void clock_init(void)
{
    FLASH_ACR = (1u << 4) | 2u;                 /* prefetch on, 2 wait states (48-72 MHz) */
    RCC_CFGR = (0xEu << 18)                     /* PLLMUL x16, PLLSRC = HSI/2 (bit16 = 0) */
             | (0x4u << 8);                     /* APB1 = HCLK/2 */
    RCC_CR |= (1u << 24);                       /* PLLON */
    while (!(RCC_CR & (1u << 25))) { }          /* wait PLLRDY */
    RCC_CFGR |= 0x2u;                           /* SW = PLL */
    while ((RCC_CFGR & (0x3u << 2)) != (0x2u << 2)) { }
}

void board_init(void)
{
    clock_init();

    RCC_APB2ENR |= (1u << 2) | (1u << 4);       /* GPIOA, GPIOC */
    RCC_APB1ENR |= (1u << 17);                  /* USART2 */

    /* PA5 LED: push-pull out 2 MHz. PA2 USART2_TX: AF push-pull. PC13 button: input (reset default) */
    GPIOA_CRL = (GPIOA_CRL & ~((0xFu << 20) | (0xFu << 8))) | (0x2u << 20) | (0xAu << 8);

    USART2_BRR = (PCLK1_HZ + 115200 / 2) / 115200;
    USART2_CR1 = (1u << 13) | (1u << 3);        /* UE | TE */

    SYST_RVR = SYSCLK_HZ / 1000 - 1;
    SYST_CVR = 0;
    SYST_CSR = 0x7;

    DEMCR |= (1u << 24);                        /* TRCENA: enable DWT */
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1u;                             /* CYCCNTENA */
}

void led_toggle(void)    { GPIOA_ODR ^= (1u << 5); }
int  button_pressed(void) { return !(GPIOC_IDR & (1u << 13)); }

void uart_putc(char c)
{
    while (!(USART2_SR & (1u << 7))) { }
    USART2_DR = (uint32_t)c;
}

void uart_puts(const char *s)
{
    while (*s) {
        if (*s == '\n') uart_putc('\r');
        uart_putc(*s++);
    }
}

void uart_putu(uint32_t v)
{
    char buf[11];
    int i = 10;
    buf[i] = '\0';
    do { buf[--i] = (char)('0' + v % 10); v /= 10; } while (v);
    uart_puts(&buf[i]);
}

void uart_puti(int32_t v)
{
    if (v < 0) { uart_putc('-'); uart_putu((uint32_t)(-v)); }
    else uart_putu((uint32_t)v);
}

void uart_putfix(int32_t v, int decimals)
{
    uint32_t div = 1;
    for (int i = 0; i < decimals; i++) div *= 10;
    if (v < 0) { uart_putc('-'); v = -v; }
    uart_putu((uint32_t)v / div);
    if (decimals) {
        uart_putc('.');
        uint32_t frac = (uint32_t)v % div;
        for (uint32_t d = div / 10; d; d /= 10) { uart_putc((char)('0' + frac / d)); frac %= d; }
    }
}
