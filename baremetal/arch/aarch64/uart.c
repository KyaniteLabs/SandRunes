#include "bm.h"

/* QEMU virt PL011 UART MMIO base */
#define PL011_BASE 0x09000000ull
#define PL011_DR   0x00u
#define PL011_FR   0x18u
#define PL011_CR   0x30u
#define PL011_FR_TXFF (1u << 5)

static inline volatile uint32_t * pl011_reg(uint32_t off) {
    return (volatile uint32_t *)(uintptr_t)(PL011_BASE + (uint64_t)off);
}

void bm_uart_init(void) {
    /* Ensure UARTEN | TXE enabled on PL011 (AAVMF already initializes baud/LCR) */
    uint32_t cr = *pl011_reg(PL011_CR);
    if ((cr & 0x0101u) != 0x0101u) {
        *pl011_reg(PL011_CR) = cr | 0x0301u;
    }
}

void bm_uart_putc(char c) {
    for (uint32_t spin = 0u; spin < 100000u; ++spin) {
        if ((*pl011_reg(PL011_FR) & PL011_FR_TXFF) == 0u) {
            break;
        }
    }
    *pl011_reg(PL011_DR) = (uint32_t)(uint8_t)c;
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
    /* Flush UART and issue PSCI SYSTEM_OFF (0x84000008) via HVC (EL1) or SMC (EL2) */
    (void)code;
    __asm__ __volatile__("dsb sy" ::: "memory");
    uint64_t cur_el = 0ull;
    __asm__ __volatile__("mrs %0, CurrentEL" : "=r"(cur_el));
    cur_el = (cur_el >> 2) & 3ull;
    register uint64_t x0 __asm__("x0") = 0x84000008ull;
    if (cur_el == 2ull) {
        __asm__ __volatile__("smc #0" : "+r"(x0) :: "x1", "x2", "x3", "memory");
    } else {
        __asm__ __volatile__("hvc #0" : "+r"(x0) :: "x1", "x2", "x3", "memory");
    }
    bm_halt_forever();
}
#endif

_Noreturn void bm_halt_forever(void) {
    for (;;) {
        __asm__ __volatile__("msr daifset, #0xf; wfi" ::: "memory");
    }
}
