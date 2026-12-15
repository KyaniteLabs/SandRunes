#include "bm.h"

#define COM1_BASE 0x3F8u

static uint32_t g_com1_present = 1u;

void bm_uart_set_base(uint64_t phys_base) {
    (void)phys_base;
}

uint64_t bm_uart_get_base(void) {
    return (uint64_t)COM1_BASE;
}

static inline void outb(uint16_t port, uint8_t val) {
    __asm__ __volatile__("outb %0, %1" : : "a"(val), "Nd"(port));
}

#ifdef BM_CI
static inline void outl(uint16_t port, uint32_t val) {
    __asm__ __volatile__("outl %0, %1" : : "a"(val), "Nd"(port));
}
#endif

static inline uint8_t inb(uint16_t port) {
    uint8_t val = 0;
    __asm__ __volatile__("inb %1, %0" : "=a"(val) : "Nd"(port));
    return val;
}

void bm_uart_init(void) {
#ifdef BM_TARGET_STEAMDECK
    /* Probe 16550A scratch register so real Steam Deck hardware without ISA COM1 never stalls */
    outb(COM1_BASE + 7u, 0xA5u);
    if (inb(COM1_BASE + 7u) != 0xA5u) {
        g_com1_present = 0u;
        return;
    }
#endif
    g_com1_present = 1u;
    outb(COM1_BASE + 1u, 0x00u); /* disable interrupts */
    outb(COM1_BASE + 3u, 0x80u); /* DLAB on */
    outb(COM1_BASE + 0u, 0x01u); /* 115200 baud divisor lo */
    outb(COM1_BASE + 1u, 0x00u); /* divisor hi */
    outb(COM1_BASE + 3u, 0x03u); /* 8N1 */
    outb(COM1_BASE + 2u, 0xC7u); /* FIFO enable, clear, 14B */
    outb(COM1_BASE + 4u, 0x0Bu); /* RTS/DSR */
}

void bm_uart_putc(char c) {
    if (!g_com1_present) {
        return;
    }
    for (uint32_t spin = 0; spin < 100000u; ++spin) {
        if ((inb(COM1_BASE + 5u) & 0x20u) != 0u) {
            break;
        }
    }
    outb(COM1_BASE, (uint8_t)c);
}

void bm_uart_write(const char * s, size_t n) {
    if (!s) return;
    for (size_t i = 0; i < n; ++i) {
        bm_uart_putc(s[i]);
    }
}

void bm_uart_puts(const char * s) {
    if (!s) return;
    for (size_t i = 0; s[i] != '\0'; ++i) {
        bm_uart_putc(s[i]);
    }
}

void bm_uart_put_u64(uint64_t v) {
    char buf[24];
    size_t n = 0;
    do {
        buf[n++] = (char)('0' + (v % 10ull));
        v /= 10ull;
    } while (v > 0ull);
    while (n > 0) {
        bm_uart_putc(buf[--n]);
    }
}

void bm_uart_put_hex(uint64_t v) {
    static const char hex[] = "0123456789abcdef";
    bm_uart_puts("0x");
    int started = 0;
    for (int shift = 60; shift >= 0; shift -= 4) {
        uint8_t d = (uint8_t)((v >> shift) & 0xfu);
        if (d != 0u || started || shift == 0) {
            bm_uart_putc(hex[d]);
            started = 1;
        }
    }
}

void bm_uart_put_hex32(uint32_t v) {
    static const char hex[] = "0123456789abcdef";
    for (int shift = 28; shift >= 0; shift -= 4) {
        bm_uart_putc(hex[(v >> shift) & 0xfu]);
    }
}

#ifdef BM_CI
_Noreturn void bm_ci_exit(uint32_t code) {
    outl(0xF4u, code);
    bm_halt_forever();
}
#endif

_Noreturn void bm_halt_forever(void) {
    for (;;) {
        __asm__ __volatile__("cli; hlt");
    }
}
