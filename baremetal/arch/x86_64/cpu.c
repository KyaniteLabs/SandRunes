#include "bm.h"

struct __attribute__((packed)) bm_desc_ptr {
    uint16_t limit;
    uint64_t base;
};

struct __attribute__((packed)) bm_idt_gate {
    uint16_t offset_lo;
    uint16_t selector;
    uint8_t ist;
    uint8_t type_attr;
    uint16_t offset_mid;
    uint32_t offset_hi;
    uint32_t zero;
};

struct bm_sys_tables {
    uint64_t gdt[8];
    struct bm_desc_ptr gdtr;
    uint8_t pad0[6];
    struct bm_desc_ptr idtr;
    uint8_t pad1[6];
    uint8_t tss[104];
    struct bm_idt_gate idt[32];
};

_Static_assert(offsetof(struct bm_boot, stack_top) == 160, "boot.stack_top offset");
_Static_assert(offsetof(struct bm_boot, gdt_tss_idt_phys) == 192, "boot.gdt_tss_idt_phys offset");
_Static_assert(offsetof(struct bm_boot, cr3_phys) == 200, "boot.cr3_phys offset");
_Static_assert(offsetof(struct bm_sys_tables, gdtr) == 64, "sys_tables.gdtr offset");
_Static_assert(offsetof(struct bm_sys_tables, idtr) == 80, "sys_tables.idtr offset");
_Static_assert(sizeof(struct bm_idt_gate) == 16, "idt_gate size");

extern const uint64_t bm_isr_table[32];

static inline void cpuid_count(uint32_t leaf, uint32_t subleaf, uint32_t * a, uint32_t * b, uint32_t * c, uint32_t * d) {
    __asm__ __volatile__("cpuid"
        : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d)
        : "a"(leaf), "c"(subleaf));
}

static inline uint64_t read_cr0(void) {
    uint64_t v = 0;
    __asm__ __volatile__("mov %%cr0, %0" : "=r"(v));
    return v;
}

static inline void write_cr0(uint64_t v) {
    __asm__ __volatile__("mov %0, %%cr0" : : "r"(v) : "memory");
}

static inline uint64_t read_cr3(void) {
    uint64_t v = 0;
    __asm__ __volatile__("mov %%cr3, %0" : "=r"(v));
    return v;
}

static inline uint64_t read_cr4(void) {
    uint64_t v = 0;
    __asm__ __volatile__("mov %%cr4, %0" : "=r"(v));
    return v;
}

static inline void write_cr4(uint64_t v) {
    __asm__ __volatile__("mov %0, %%cr4" : : "r"(v) : "memory");
}

static inline uint64_t read_msr(uint32_t msr) {
    uint32_t lo = 0, hi = 0;
    __asm__ __volatile__("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline void write_msr(uint32_t msr, uint64_t v) {
    uint32_t lo = (uint32_t)(v & 0xffffffffu);
    uint32_t hi = (uint32_t)(v >> 32);
    __asm__ __volatile__("wrmsr" : : "c"(msr), "a"(lo), "d"(hi) : "memory");
}

static inline void write_cr3(uint64_t v) {
    __asm__ __volatile__("mov %0, %%cr3" : : "r"(v) : "memory");
}

uint64_t bm_read_cycles(void) {
    uint32_t lo = 0u, hi = 0u;
    __asm__ __volatile__("lfence; rdtsc" : "=a"(lo), "=d"(hi) :: "memory");
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

/* Architectural PAT setup: PA0=WB(6), PA1=WT(4), PA2=UC-(7), PA3=UC(0), PA4=WC(1) */
#define BM_PAT_TARGET 0x0007040100070406ull

int bm_cpu_init_pat(uint64_t * out_pat) {
    uint32_t a1 = 0u, b1 = 0u, c1 = 0u, d1 = 0u;
    cpuid_count(1u, 0u, &a1, &b1, &c1, &d1);
    if ((d1 & (1u << 16)) == 0u) {
        return BM_ERR_MMU;
    }

    uint64_t cr0_orig = read_cr0();
    uint64_t cr0_cd = (cr0_orig | (1ull << 30)) & ~(1ull << 29);
    write_cr0(cr0_cd);
    __asm__ __volatile__("wbinvd" ::: "memory");
    write_cr3(read_cr3());

    write_msr(0x00000277u, BM_PAT_TARGET);

    __asm__ __volatile__("wbinvd" ::: "memory");
    write_cr3(read_cr3());
    write_cr0(cr0_orig);

    uint64_t rb = read_msr(0x00000277u);
    if (out_pat) {
        *out_pat = rb;
    }
    if (rb != BM_PAT_TARGET) {
        return BM_ERR_MMU;
    }
    /* Verify WB=0, UC=3, WC=4 on readback */
    if (((rb >> 0) & 0xFFu) != 0x06u ||
        ((rb >> 24) & 0xFFu) != 0x00u ||
        ((rb >> 32) & 0xFFu) != 0x01u) {
        return BM_ERR_MMU;
    }
    return BM_OK;
}

static inline uint64_t xgetbv0(void) {
    uint32_t lo = 0, hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0u));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline void xsetbv0(uint64_t v) {
    uint32_t lo = (uint32_t)(v & 0xffffffffu);
    uint32_t hi = (uint32_t)(v >> 32);
    __asm__ __volatile__("xsetbv" : : "c"(0u), "a"(lo), "d"(hi));
}

void bm_setup_sys_tables_at(uint64_t tbl_phys, uint64_t ist_top) {
    struct bm_sys_tables * tbl = (struct bm_sys_tables *)(uintptr_t)tbl_phys;
    bm_memset(tbl, 0, sizeof(*tbl));

    /* 0x00: null, 0x08: 64-bit code, 0x10: 64-bit data, 0x18..0x20: 16-byte TSS */
    tbl->gdt[0] = 0ull;
    tbl->gdt[1] = 0x00AF9A000000FFFFull; /* 64-bit code RX */
    tbl->gdt[2] = 0x00CF92000000FFFFull; /* 64-bit data RW */

    uint64_t tss_base = (uint64_t)(uintptr_t)tbl->tss;
    uint64_t tss_limit = sizeof(tbl->tss) - 1u;
    tbl->gdt[3] = (tss_limit & 0xFFFFull)
                | ((tss_base & 0xFFFFFFull) << 16)
                | (0x89ull << 40) /* Present, 64-bit TSS (Available) */
                | (((tss_limit >> 16) & 0xFull) << 48)
                | (((tss_base >> 24) & 0xFFull) << 56);
    tbl->gdt[4] = (tss_base >> 32) & 0xFFFFFFFFull;

    /* IST1 at TSS offset 36 */
    uint64_t ist1 = ist_top;
    bm_memcpy(tbl->tss + 36, &ist1, sizeof(ist1));
    uint16_t iopb = (uint16_t)sizeof(tbl->tss);
    bm_memcpy(tbl->tss + 102, &iopb, sizeof(iopb));

    for (uint32_t v = 0; v < 32u; ++v) {
        uint64_t addr = bm_isr_table[v];
        tbl->idt[v].offset_lo = (uint16_t)(addr & 0xFFFFull);
        tbl->idt[v].selector = 0x08u;
        tbl->idt[v].ist = (v == 8u) ? 1u : 0u; /* Double-fault IST1 */
        tbl->idt[v].type_attr = 0x8Eu;          /* Present, DPL=0, 64-bit Interrupt Gate */
        tbl->idt[v].offset_mid = (uint16_t)((addr >> 16) & 0xFFFFull);
        tbl->idt[v].offset_hi = (uint32_t)((addr >> 32) & 0xFFFFFFFFull);
        tbl->idt[v].zero = 0u;
    }

    tbl->gdtr.limit = (uint16_t)(sizeof(tbl->gdt) - 1u);
    tbl->gdtr.base = (uint64_t)(uintptr_t)tbl->gdt;
    tbl->idtr.limit = (uint16_t)(sizeof(tbl->idt) - 1u);
    tbl->idtr.base = (uint64_t)(uintptr_t)tbl->idt;
}

void bm_setup_sys_tables(struct bm_boot * b) {
    bm_setup_sys_tables_at(b->gdt_tss_idt_phys, b->ist_top);
}

uint32_t bm_cpu_init_simd(void) {
    /* Initialize CR0/CR4 for SSE */
    uint64_t cr0 = read_cr0();
    cr0 &= ~(1ull << 2); /* clear EM */
    cr0 &= ~(1ull << 3); /* clear TS */
    cr0 |= (1ull << 1);  /* set MP */
    cr0 |= (1ull << 5);  /* set NE */
    write_cr0(cr0);

    uint64_t cr4 = read_cr4();
    cr4 |= (1ull << 9);  /* OSFXSR */
    cr4 |= (1ull << 10); /* OSXMMEXCPT */
    write_cr4(cr4);

    uint32_t mxcsr = 0x1F80u;
    __asm__ __volatile__("ldmxcsr %0" : : "m"(mxcsr));

    uint32_t max_leaf = 0, ebx = 0, ecx1 = 0, edx1 = 0;
    cpuid_count(0u, 0u, &max_leaf, &ebx, &ecx1, &edx1);
    if (max_leaf < 1u) {
        return 0u;
    }

    uint32_t eax1 = 0;
    cpuid_count(1u, 0u, &eax1, &ebx, &ecx1, &edx1);
    uint32_t feats = 0u;
    if ((edx1 & (1u << 26)) != 0u) {
        feats |= BM_CPU_SSE2;
    } else {
        return 0u;
    }

    const int has_xsave = (ecx1 & (1u << 26)) != 0u;
    const int has_avx   = (ecx1 & (1u << 28)) != 0u;
    const int has_fma   = (ecx1 & (1u << 12)) != 0u;
    const int has_f16c  = (ecx1 & (1u << 29)) != 0u;
    int has_avx2 = 0;
    if (max_leaf >= 7u) {
        uint32_t a7 = 0, b7 = 0, c7 = 0, d7 = 0;
        cpuid_count(7u, 0u, &a7, &b7, &c7, &d7);
        has_avx2 = (b7 & (1u << 5)) != 0u;
    }

    if (has_xsave && has_avx && has_fma && has_avx2 && max_leaf >= 0xDu) {
        uint32_t ad = 0, bd = 0, cd = 0, dd = 0;
        cpuid_count(0xDu, 0u, &ad, &bd, &cd, &dd);
        if ((ad & 0x6u) == 0x6u) {
            cr4 = read_cr4();
            cr4 |= (1ull << 18); /* OSXSAVE */
            write_cr4(cr4);
            uint64_t xcr0 = xgetbv0();
            xcr0 |= 0x7ull; /* x87 | XMM | YMM */
            xsetbv0(xcr0);
            uint64_t rb = xgetbv0();
            if ((rb & 0x6u) == 0x6u) {
                feats |= BM_CPU_AVX2 | BM_CPU_FMA;
                if (has_f16c) {
                    feats |= BM_CPU_F16C;
                }
            }
        }
    }
    return feats;
}

static int sw_walk_check(uint64_t cr3_phys, uint64_t addr, int * out_present, int * out_rw, int * out_nx, int * out_ps2m) {
    const uint64_t * pml4 = (const uint64_t *)(uintptr_t)(cr3_phys & ~0xFFFull);
    uint64_t i4 = (addr >> 39) & 0x1FFull;
    uint64_t i3 = (addr >> 30) & 0x1FFull;
    uint64_t i2 = (addr >> 21) & 0x1FFull;
    uint64_t i1 = (addr >> 12) & 0x1FFull;

    *out_present = 0;
    *out_rw = 0;
    *out_nx = 0;
    *out_ps2m = 0;

    uint64_t e4 = pml4[i4];
    if ((e4 & 1ull) == 0ull) return 1;
    const uint64_t * pdpt = (const uint64_t *)(uintptr_t)(e4 & 0x000FFFFFFFFFF000ull);
    uint64_t e3 = pdpt[i3];
    if ((e3 & 1ull) == 0ull) return 1;
    if ((e3 & (1ull << 7)) != 0ull) return 0; /* unexpected 1 GiB leaf */

    const uint64_t * pd = (const uint64_t *)(uintptr_t)(e3 & 0x000FFFFFFFFFF000ull);
    uint64_t e2 = pd[i2];
    if ((e2 & 1ull) == 0ull) return 1;
    if ((e2 & (1ull << 7)) != 0ull) {
        *out_present = 1;
        *out_rw = ((e2 & (1ull << 1)) != 0ull) && ((e4 & (1ull << 1)) != 0ull) && ((e3 & (1ull << 1)) != 0ull);
        *out_nx = ((e2 >> 63) & 1ull) != 0ull;
        *out_ps2m = 1;
        return 1;
    }

    const uint64_t * pt = (const uint64_t *)(uintptr_t)(e2 & 0x000FFFFFFFFFF000ull);
    uint64_t e1 = pt[i1];
    if ((e1 & 1ull) == 0ull) return 1;
    *out_present = 1;
    *out_rw = ((e1 & (1ull << 1)) != 0ull) && ((e2 & (1ull << 1)) != 0ull) &&
              ((e3 & (1ull << 1)) != 0ull) && ((e4 & (1ull << 1)) != 0ull);
    *out_nx = ((e1 >> 63) & 1ull) != 0ull;
    *out_ps2m = 0;
    return 1;
}

int bm_cpu_verify_priv_and_state(const struct bm_boot * b) {
    if (!b || b->map_ok != 1u) return BM_ERR_MMU;

    uint16_t cs = 0;
    __asm__ __volatile__("mov %%cs, %0" : "=r"(cs));
    if ((cs & 3u) != 0u) return BM_ERR_MMU;

    if ((read_cr3() & ~0xFFFull) != (b->cr3_phys & ~0xFFFull)) return BM_ERR_MMU;

    uint64_t cr0 = read_cr0();
    if ((cr0 & (1ull << 16)) == 0ull || (cr0 & (1ull << 31)) == 0ull) return BM_ERR_MMU;

    uint64_t efer = read_msr(0xC0000080u);
    if ((efer & (1ull << 10)) == 0ull || (efer & (1ull << 11)) == 0ull) return BM_ERR_MMU;

    int pres = 0, rw = 0, nx = 0, ps2m = 0;
    /* Page 0 must be absent */
    if (!sw_walk_check(b->cr3_phys, 0ull, &pres, &rw, &nx, &ps2m) || pres != 0) return BM_ERR_MMU;
    /* Guards must be absent */
    if (!sw_walk_check(b->cr3_phys, b->stack_guard_phys, &pres, &rw, &nx, &ps2m) || pres != 0) return BM_ERR_MMU;
    if (!sw_walk_check(b->cr3_phys, b->ist_guard_phys, &pres, &rw, &nx, &ps2m) || pres != 0) return BM_ERR_MMU;
    /* Text must be R-X */
    if (!sw_walk_check(b->cr3_phys, b->text_start, &pres, &rw, &nx, &ps2m) || !pres || rw || nx) return BM_ERR_MMU;
    /* Rodata (if non-empty) must be RO-NX */
    if (b->rodata_end > b->rodata_start) {
        if (!sw_walk_check(b->cr3_phys, b->rodata_start, &pres, &rw, &nx, &ps2m) || !pres || rw || !nx) return BM_ERR_MMU;
    }
    /* Stack must be RW-NX */
    if (!sw_walk_check(b->cr3_phys, b->stack_base_phys, &pres, &rw, &nx, &ps2m) || !pres || !rw || !nx) return BM_ERR_MMU;
    /* Large leaf test must span a real 2 MiB leaf */
    if (!sw_walk_check(b->cr3_phys, b->large_leaf_test_phys, &pres, &rw, &nx, &ps2m) || !pres || !rw || !nx || !ps2m) return BM_ERR_MMU;

    if (b->smp_enabled) {
        /* Trampoline must be strict W^X (R-X, not writable) */
        if (!sw_walk_check(b->cr3_phys, b->trampoline_phys, &pres, &rw, &nx, &ps2m) || !pres || rw || nx) return BM_ERR_MMU;
        /* LAPIC MMIO must be RW-NX */
        if (!sw_walk_check(b->cr3_phys, b->madt.lapic_phys, &pres, &rw, &nx, &ps2m) || !pres || !rw || !nx) return BM_ERR_MMU;
        for (uint32_t i = 0; i < b->n_ap_mem && i < BM_MAX_CPUS; ++i) {
            if (!sw_walk_check(b->cr3_phys, b->ap_mem[i].stack_guard_phys, &pres, &rw, &nx, &ps2m) || pres != 0) return BM_ERR_MMU;
            if (!sw_walk_check(b->cr3_phys, b->ap_mem[i].ist_guard_phys, &pres, &rw, &nx, &ps2m) || pres != 0) return BM_ERR_MMU;
        }
    }

    return BM_OK;
}

_Noreturn void bm_trap(struct bm_trap_frame * f) {
    uint64_t cr2 = 0;
    __asm__ __volatile__("mov %%cr2, %0" : "=r"(cr2));
    bm_uart_puts("BM1 TRAP vec=");
    bm_uart_put_u64(f ? f->vector : 0ull);
    bm_uart_puts(" err=");
    bm_uart_put_hex(f ? f->err_code : 0ull);
    bm_uart_puts(" rip=");
    bm_uart_put_hex(f ? f->rip : 0ull);
    bm_uart_puts(" cr2=");
    bm_uart_put_hex(cr2);
    bm_uart_putc('\n');
#ifdef BM_CI
    bm_ci_exit(0x22u);
#else
    bm_halt_forever();
#endif
}
