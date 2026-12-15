#include "efi.h"

/* AArch64 4 KiB granule 4-level page table descriptors */
#define A64_DESC_VALID   (1ull << 0)
#define A64_DESC_TABLE   (1ull << 1)
#define A64_DESC_PAGE    (3ull << 0)
#define A64_DESC_BLOCK   (1ull << 0)
#define A64_AF           (1ull << 10)
#define A64_SH_ISH       (3ull << 8)
#define A64_AP_RW        (0ull << 6)
#define A64_AP_RO        (2ull << 6)
#define A64_AP_EL2_RW    (1ull << 6)
#define A64_AP_EL2_RO    (3ull << 6)
#define A64_AP_RO_BIT    (2ull << 6)
#define A64_AP_EL2_RES1  (1ull << 6)
#define A64_PXN          (1ull << 53)
#define A64_UXN          (1ull << 54)
#define A64_EL2_XN       (1ull << 54)
#define A64_ATTR_IDX(i)  (((uint64_t)(i) & 7ull) << 2)
#define A64_ADDR_MASK    0x0000FFFFFFFFF000ull
#define A64_HCR_E2H      (1ull << 34)

/* MAIR_EL1/EL2: Attr0=Normal WB (0xFF), Attr1=Device-nGnRnE (0x00), Attr2=Normal NC (0x44) */
#define A64_MAIR_VALUE   0x00000000004400FFull
#define A64_PL011_PAGE   0x09000000ull

_Static_assert(offsetof(struct bm_boot, stack_top) == 160, "boot.stack_top offset");
_Static_assert(offsetof(struct bm_boot, cr3_phys) == 200, "boot.cr3_phys offset");
_Static_assert(offsetof(struct bm_trap_frame, vector) == 120, "trap_frame.vector offset");
_Static_assert(offsetof(struct bm_trap_frame, err_code) == 128, "trap_frame.err_code offset");
_Static_assert(offsetof(struct bm_trap_frame, rip) == 136, "trap_frame.rip offset");
_Static_assert(offsetof(struct bm_trap_frame, far) == 144, "trap_frame.far offset");

static uint64_t a64_uart_page(const struct bm_boot * b) {
    if (b && b->arm64.uart_phys != 0ull && (b->arm64.uart_phys & (BM_PAGE_SIZE - 1ull)) == 0ull) {
        return b->arm64.uart_phys;
    }
    return A64_PL011_PAGE;
}

static void a64_clean_pt_pool(uint64_t base_phys, size_t pages) {
    uintptr_t start = (uintptr_t)base_phys;
    uintptr_t end = start + pages * BM_PAGE_SIZE;
    for (uintptr_t p = start; p < end; p += 64u) {
        __asm__ __volatile__("dc cvac, %0" : : "r"(p) : "memory");
    }
    __asm__ __volatile__("dsb sy" ::: "memory");
}

static inline uint64_t read_current_el(void) {
    uint64_t el = 0ull;
    __asm__ __volatile__("mrs %0, CurrentEL" : "=r"(el));
    return (el >> 2) & 3ull;
}

static inline uint64_t read_hcr_el2(void) {
    uint64_t v = 0ull;
    __asm__ __volatile__("mrs %0, hcr_el2" : "=r"(v));
    return v;
}

static inline int a64_is_el2_vhe(uint64_t el) {
    return (el == 2ull) && ((read_hcr_el2() & A64_HCR_E2H) != 0ull);
}

static int a64_pa_range_info(uint32_t * out_pa_bits, uint64_t * out_ps_enc) {
    uint64_t mmfr0 = 0ull;
    __asm__ __volatile__("mrs %0, id_aa64mmfr0_el1" : "=r"(mmfr0));
    const uint64_t parange = mmfr0 & 0xFull;
    static const uint32_t pa_table[8] = { 32u, 36u, 40u, 42u, 44u, 48u, 52u, 56u };
    if (parange >= 8ull) {
        return 0;
    }
    const uint32_t hw_bits = pa_table[parange];
    /* 4-level 4 KiB granule (non-LPA2) supports at most 48-bit PA */
    *out_pa_bits = (hw_bits > 48u) ? 48u : hw_bits;
    *out_ps_enc = (parange > 5ull) ? 5ull : parange;
    return 1;
}

uint64_t bm_read_cycles(void) {
    uint64_t v = 0ull;
    __asm__ __volatile__("isb; mrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

void bm_setup_sys_tables(struct bm_boot * b) {
    /* ARM64 installs VBAR_ELx in arch/aarch64/entry.S */
    (void)b;
}

int bm_cpu_init_pat(uint64_t * out_pat) {
    if (out_pat) {
        *out_pat = A64_MAIR_VALUE;
    }
    return BM_OK;
}

uint32_t bm_cpu_init_simd(void) {
    uint64_t el = read_current_el();
    if (el == 1ull) {
        uint64_t cpacr = 0ull;
        __asm__ __volatile__("mrs %0, cpacr_el1" : "=r"(cpacr));
        cpacr |= (3ull << 20); /* FPEN = 0b11: do not trap FP/ASIMD */
        __asm__ __volatile__("msr cpacr_el1, %0; isb" : : "r"(cpacr) : "memory");
    } else if (el == 2ull) {
        uint64_t cptr = 0ull;
        __asm__ __volatile__("mrs %0, cptr_el2" : "=r"(cptr));
        if (a64_is_el2_vhe(el)) {
            cptr |= (3ull << 20); /* E2H=1: FPEN = 0b11 (CPACR_EL1 layout) */
        } else {
            cptr &= ~(1ull << 10); /* E2H=0: clear TFP */
        }
        __asm__ __volatile__("msr cptr_el2, %0; isb" : : "r"(cptr) : "memory");
    }

    /* Initialize FPCR to IEEE-754 round-to-nearest-even */
    uint64_t fpcr = 0ull;
    __asm__ __volatile__("msr fpcr, %0; isb" : : "r"(fpcr) : "memory");

    uint32_t feats = BM_CPU_NEON;
    uint64_t isar0 = 0ull;
    uint64_t isar1 = 0ull;
    __asm__ __volatile__("mrs %0, id_aa64isar0_el1" : "=r"(isar0));
    __asm__ __volatile__("mrs %0, id_aa64isar1_el1" : "=r"(isar1));
    if (((isar0 >> 44) & 0xFull) >= 1ull) {
        feats |= BM_CPU_DOTPROD;
    }
    if (((isar1 >> 52) & 0xFull) >= 1ull) {
        feats |= BM_CPU_I8MM;
    }
    return feats;
}

struct a64_pt_pool {
    uint8_t * base;
    size_t total;
    size_t used;
};

static uint64_t * a64_alloc_table(struct a64_pt_pool * pool) {
    if (pool->used >= pool->total) {
        return NULL;
    }
    uint64_t * p = (uint64_t *)(pool->base + pool->used * BM_PAGE_SIZE);
    ++pool->used;
    bm_memset(p, 0, BM_PAGE_SIZE);
    return p;
}

static uint64_t * a64_get_or_alloc(struct a64_pt_pool * pool, uint64_t * entry) {
    if ((*entry & A64_DESC_VALID) == 0ull) {
        uint64_t * child = a64_alloc_table(pool);
        if (!child) return NULL;
        *entry = ((uint64_t)(uintptr_t)child & A64_ADDR_MASK) | A64_DESC_VALID | A64_DESC_TABLE;
        return child;
    }
    if ((*entry & A64_DESC_TABLE) == 0ull) {
        return NULL; /* conflict with block */
    }
    return (uint64_t *)(uintptr_t)(*entry & A64_ADDR_MASK);
}

static int a64_map_2m(struct a64_pt_pool * pool, uint64_t * l0, uint64_t addr, uint64_t attrs) {
    uint64_t i0 = (addr >> 39) & 0x1FFull;
    uint64_t i1 = (addr >> 30) & 0x1FFull;
    uint64_t i2 = (addr >> 21) & 0x1FFull;
    uint64_t * l1 = a64_get_or_alloc(pool, &l0[i0]);
    if (!l1) return 0;
    uint64_t * l2 = a64_get_or_alloc(pool, &l1[i1]);
    if (!l2) return 0;
    if ((l2[i2] & A64_DESC_VALID) != 0ull) return 0;
    l2[i2] = (addr & ~0x1FFFFFull) | A64_DESC_BLOCK | A64_AF | A64_SH_ISH | attrs;
    return 1;
}

static int a64_map_4k(struct a64_pt_pool * pool, uint64_t * l0, uint64_t addr, uint64_t attrs) {
    uint64_t i0 = (addr >> 39) & 0x1FFull;
    uint64_t i1 = (addr >> 30) & 0x1FFull;
    uint64_t i2 = (addr >> 21) & 0x1FFull;
    uint64_t i3 = (addr >> 12) & 0x1FFull;
    uint64_t * l1 = a64_get_or_alloc(pool, &l0[i0]);
    if (!l1) return 0;
    uint64_t * l2 = a64_get_or_alloc(pool, &l1[i1]);
    if (!l2) return 0;
    uint64_t * l3 = a64_get_or_alloc(pool, &l2[i2]);
    if (!l3) return 0;
    if ((l3[i3] & A64_DESC_VALID) != 0ull) return 0;
    l3[i3] = (addr & ~0xFFFull) | A64_DESC_PAGE | A64_AF | A64_SH_ISH | attrs;
    return 1;
}

static uint64_t a64_align_down(uint64_t v, uint64_t a) { return v & ~(a - 1ull); }
static uint64_t a64_align_up(uint64_t v, uint64_t a) {
    uint64_t t = 0ull;
    if (!bm_checked_add_u64(v, a - 1ull, &t)) return 0ull;
    return t & ~(a - 1ull);
}

static int a64_is_wb_ram(uint32_t t) {
    return t == EfiLoaderCode ||
           t == EfiLoaderData ||
           t == EfiBootServicesCode ||
           t == EfiBootServicesData ||
           t == EfiConventionalMemory ||
           t == EfiACPIReclaimMemory;
}

static int a64_range_contains(uint64_t addr, uint64_t s, uint64_t e) {
    return s < e && addr >= s && addr < e;
}

static int a64_ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
    return a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1;
}

static int a64_in_wb_ram(const struct bm_boot * b, uint64_t addr, uint64_t size) {
    const uint8_t * base = (const uint8_t *)(uintptr_t)b->memmap.map_phys;
    uint64_t stride = b->memmap.desc_size;
    uint64_t count = b->memmap.map_size / stride;
    uint64_t end = 0ull;
    if (!bm_checked_add_u64(addr, size, &end)) return 0;
    for (uint64_t i = 0; i < count; ++i) {
        const EFI_MEMORY_DESCRIPTOR * d = (const EFI_MEMORY_DESCRIPTOR *)(base + i * stride);
        if (!a64_is_wb_ram(d->Type)) continue;
        uint64_t bytes = 0ull, d_end = 0ull;
        if (!bm_checked_mul_u64(d->NumberOfPages, BM_PAGE_SIZE, &bytes) ||
            !bm_checked_add_u64(d->PhysicalStart, bytes, &d_end)) {
            continue;
        }
        if (addr >= d->PhysicalStart && end <= d_end) return 1;
    }
    return 0;
}

static int a64_has_non_wb(const struct bm_boot * b, uint64_t w0, uint64_t w1) {
    const uint8_t * base = (const uint8_t *)(uintptr_t)b->memmap.map_phys;
    uint64_t stride = b->memmap.desc_size;
    uint64_t count = b->memmap.map_size / stride;
    for (uint64_t i = 0; i < count; ++i) {
        const EFI_MEMORY_DESCRIPTOR * d = (const EFI_MEMORY_DESCRIPTOR *)(base + i * stride);
        if (a64_is_wb_ram(d->Type)) continue;
        uint64_t bytes = 0ull, d_end = 0ull;
        if (!bm_checked_mul_u64(d->NumberOfPages, BM_PAGE_SIZE, &bytes) ||
            !bm_checked_add_u64(d->PhysicalStart, bytes, &d_end)) {
            continue;
        }
        if (a64_ranges_overlap(w0, w1, d->PhysicalStart, d_end)) return 1;
    }
    return 0;
}

enum a64_pg_cls {
    A64_PG_ABSENT = 0,
    A64_PG_WB_RX,
    A64_PG_WB_RO_NX,
    A64_PG_WB_RW_NX,
    A64_PG_FB_NC,
    A64_PG_DEV_RW_NX
};

static enum a64_pg_cls a64_classify_page(const struct bm_boot * b, uint64_t page) {
    if (page == 0ull || page == b->stack_guard_phys || page == b->ist_guard_phys) {
        return A64_PG_ABSENT;
    }
    if (b->smp_enabled) {
        for (uint32_t i = 0; i < b->n_ap_mem && i < BM_MAX_CPUS; ++i) {
            if (page == b->ap_mem[i].stack_guard_phys || page == b->ap_mem[i].ist_guard_phys) {
                return A64_PG_ABSENT;
            }
        }
    }
    if (page == a64_uart_page(b)) {
        return A64_PG_DEV_RW_NX;
    }
    uint64_t fb_start = a64_align_down(b->gop.fb_phys, BM_PAGE_SIZE);
    uint64_t fb_end   = a64_align_up(b->gop.fb_phys + b->gop.fb_size, BM_PAGE_SIZE);
    if (a64_range_contains(page, fb_start, fb_end)) {
        return A64_PG_FB_NC;
    }
    for (uint32_t i = 0; i < b->num_sections; ++i) {
        if (a64_range_contains(page, b->sections[i].start, b->sections[i].end)) {
            if (b->sections[i].perm == BM_SEC_RX) return A64_PG_WB_RX;
            if (b->sections[i].perm == BM_SEC_RW_NX) return A64_PG_WB_RW_NX;
            return A64_PG_WB_RO_NX;
        }
    }
    uint64_t model_end = a64_align_up(b->model_phys + b->model_size, BM_PAGE_SIZE);
    if (a64_range_contains(page, b->model_phys, model_end)) return A64_PG_WB_RO_NX;
    uint64_t run_end = a64_align_up(b->run_phys + b->run_size, BM_PAGE_SIZE);
    if (a64_range_contains(page, b->run_phys, run_end)) return A64_PG_WB_RO_NX;
    if (a64_range_contains(page, b->image_base, b->image_base + BM_PAGE_SIZE)) return A64_PG_WB_RO_NX;
    if (a64_range_contains(page, b->image_base, b->image_base + b->image_size)) return A64_PG_WB_RW_NX;
    if (a64_in_wb_ram(b, page, BM_PAGE_SIZE)) return A64_PG_WB_RW_NX;
    return A64_PG_ABSENT;
}

static int a64_window_2m_wb(const struct bm_boot * b, uint64_t w0, uint64_t max_pa) {
    uint64_t w1 = w0 + BM_LARGE_PAGE_SIZE;
    if (w0 == 0ull || w1 > max_pa) return 0;
    if (!a64_in_wb_ram(b, w0, BM_LARGE_PAGE_SIZE)) return 0;
    if (a64_has_non_wb(b, w0, w1)) return 0;
    uint64_t fb_start = a64_align_down(b->gop.fb_phys, BM_PAGE_SIZE);
    uint64_t fb_end   = a64_align_up(b->gop.fb_phys + b->gop.fb_size, BM_PAGE_SIZE);
    uint64_t model_end = a64_align_up(b->model_phys + b->model_size, BM_PAGE_SIZE);
    uint64_t run_end   = a64_align_up(b->run_phys + b->run_size, BM_PAGE_SIZE);
    const uint64_t uart_page = a64_uart_page(b);
    if (a64_ranges_overlap(w0, w1, uart_page, uart_page + BM_PAGE_SIZE)) return 0;
    if (a64_ranges_overlap(w0, w1, b->image_base, b->image_base + b->image_size)) return 0;
    if (a64_ranges_overlap(w0, w1, b->model_phys, model_end)) return 0;
    if (a64_ranges_overlap(w0, w1, b->run_phys, run_end)) return 0;
    if (a64_ranges_overlap(w0, w1, b->stack_guard_phys, b->stack_guard_phys + BM_PAGE_SIZE)) return 0;
    if (a64_ranges_overlap(w0, w1, b->ist_guard_phys, b->ist_guard_phys + BM_PAGE_SIZE)) return 0;
    if (b->smp_enabled) {
        for (uint32_t i = 0; i < b->n_ap_mem && i < BM_MAX_CPUS; ++i) {
            if (a64_ranges_overlap(w0, w1, b->ap_mem[i].stack_guard_phys, b->ap_mem[i].stack_guard_phys + BM_PAGE_SIZE)) return 0;
            if (a64_ranges_overlap(w0, w1, b->ap_mem[i].ist_guard_phys, b->ap_mem[i].ist_guard_phys + BM_PAGE_SIZE)) return 0;
        }
    }
    if (a64_ranges_overlap(w0, w1, fb_start, fb_end)) return 0;
    return 1;
}

static int a64_walk(uint64_t ttbr0, uint64_t addr, int el2_non_vhe, int * pres, int * ro, int * nx, int * is2m) {
    const uint64_t * l0 = (const uint64_t *)(uintptr_t)(ttbr0 & A64_ADDR_MASK);
    *pres = 0; *ro = 0; *nx = 0; *is2m = 0;
    uint64_t e0 = l0[(addr >> 39) & 0x1FFull];
    if ((e0 & A64_DESC_VALID) == 0ull || (e0 & A64_DESC_TABLE) == 0ull) return 1;
    const uint64_t * l1 = (const uint64_t *)(uintptr_t)(e0 & A64_ADDR_MASK);
    uint64_t e1 = l1[(addr >> 30) & 0x1FFull];
    if ((e1 & A64_DESC_VALID) == 0ull || (e1 & A64_DESC_TABLE) == 0ull) return 1;
    const uint64_t * l2 = (const uint64_t *)(uintptr_t)(e1 & A64_ADDR_MASK);
    uint64_t e2 = l2[(addr >> 21) & 0x1FFull];
    if ((e2 & A64_DESC_VALID) == 0ull) return 1;
    if ((e2 & A64_DESC_TABLE) == 0ull) {
        if (el2_non_vhe && (e2 & A64_AP_EL2_RES1) == 0ull) return 0;
        *pres = 1;
        *ro = ((e2 & A64_AP_RO_BIT) != 0ull);
        *nx = el2_non_vhe ? ((e2 & A64_EL2_XN) != 0ull) : ((e2 & A64_PXN) != 0ull);
        *is2m = 1;
        return 1;
    }
    const uint64_t * l3 = (const uint64_t *)(uintptr_t)(e2 & A64_ADDR_MASK);
    uint64_t e3 = l3[(addr >> 12) & 0x1FFull];
    if ((e3 & A64_DESC_VALID) == 0ull) return 1;
    if (el2_non_vhe && (e3 & A64_AP_EL2_RES1) == 0ull) return 0;
    *pres = 1;
    *ro = ((e3 & A64_AP_RO_BIT) != 0ull);
    *nx = el2_non_vhe ? ((e3 & A64_EL2_XN) != 0ull) : ((e3 & A64_PXN) != 0ull);
    *is2m = 0;
    return 1;
}

int bm_paging_build_and_verify(struct bm_boot * b) {
    if (!b || !b->pt_phys || b->pt_pages < 16u || !b->memmap.map_phys || b->memmap.desc_size < 40u) {
        return BM_ERR_MMU;
    }
    const uint64_t el = read_current_el();
    if (el != 1ull && el != 2ull) {
        return BM_ERR_MMU;
    }
    const int e2h = a64_is_el2_vhe(el);
    const int el2_non_vhe = (el == 2ull) && !e2h;

    uint32_t pa_bits = 0u;
    uint64_t ps_enc = 0ull;
    if (!a64_pa_range_info(&pa_bits, &ps_enc)) {
        return BM_ERR_MMU;
    }
    const uint64_t max_pa = 1ull << pa_bits;

    b->pat_msr = A64_MAIR_VALUE;
    b->pat_wb_idx = 0u;
    b->pat_uc_idx = 1u;
    b->pat_wc_idx = 2u;

    if (b->large_leaf_test_size < BM_LARGE_PAGE_SIZE ||
        (b->large_leaf_test_phys & (BM_LARGE_PAGE_SIZE - 1ull)) != 0ull) {
        return BM_ERR_MMU;
    }

    struct a64_pt_pool pool = { (uint8_t *)(uintptr_t)b->pt_phys, (size_t)b->pt_pages, 0u };
    uint64_t * l0 = a64_alloc_table(&pool);
    if (!l0) return BM_ERR_OOM;

    uint64_t fb_end = 0ull;
    if (!bm_checked_add_u64(b->gop.fb_phys, b->gop.fb_size, &fb_end) || fb_end > max_pa) {
        return BM_ERR_MMU;
    }
    const uint64_t uart_page = a64_uart_page(b);
    uint64_t highest = fb_end;
    if (uart_page + BM_PAGE_SIZE > max_pa) {
        return BM_ERR_MMU;
    }
    if (uart_page + BM_PAGE_SIZE > highest) {
        highest = uart_page + BM_PAGE_SIZE;
    }

    const uint8_t * mb = (const uint8_t *)(uintptr_t)b->memmap.map_phys;
    uint64_t stride = b->memmap.desc_size;
    uint64_t count = b->memmap.map_size / stride;
    for (uint64_t i = 0; i < count; ++i) {
        const EFI_MEMORY_DESCRIPTOR * d = (const EFI_MEMORY_DESCRIPTOR *)(mb + i * stride);
        if (!a64_is_wb_ram(d->Type)) continue;
        uint64_t bytes = 0ull, d_end = 0ull;
        if (!bm_checked_mul_u64(d->NumberOfPages, BM_PAGE_SIZE, &bytes) ||
            !bm_checked_add_u64(d->PhysicalStart, bytes, &d_end)) {
            return BM_ERR_MMU;
        }
        if (d_end > max_pa) {
            return BM_ERR_MMU;
        }
        if (d_end > highest) highest = d_end;
    }

    if (highest > max_pa) {
        return BM_ERR_MMU;
    }
    uint64_t end_2m = a64_align_up(highest, BM_LARGE_PAGE_SIZE);
    if (end_2m == 0ull || end_2m > max_pa) {
        return BM_ERR_MMU;
    }
    uint64_t fb_start = a64_align_down(b->gop.fb_phys, BM_PAGE_SIZE);
    uint64_t fb_aend  = a64_align_up(fb_end, BM_PAGE_SIZE);

    /*
     * Stage 1 attribute encoding depends on translation regime:
     * - EL2 non-VHE (E2H==0): single-EL regime where bit 54 is XN (bit 53 RES0)
     *   and AP[1]=1 (RES1): RW=(1<<6), RO=(3<<6).
     * - EL1 or EL2 VHE (E2H==1): two-EL regime where bit 53 is PXN, bit 54 is UXN,
     *   RW=(0<<6), RO=(2<<6).
     */
    const uint64_t ap_rw   = el2_non_vhe ? A64_AP_EL2_RW : A64_AP_RW;
    const uint64_t ap_ro   = el2_non_vhe ? A64_AP_EL2_RO : A64_AP_RO;
    const uint64_t rx_xn   = el2_non_vhe ? 0ull          : A64_UXN;
    const uint64_t nx_bits = el2_non_vhe ? A64_EL2_XN    : (A64_PXN | A64_UXN);

    for (uint64_t w0 = 0ull; w0 < end_2m; w0 += BM_LARGE_PAGE_SIZE) {
        uint64_t w1 = w0 + BM_LARGE_PAGE_SIZE;
        int has_fb = a64_ranges_overlap(w0, w1, fb_start, fb_aend);
        int has_uart = a64_ranges_overlap(w0, w1, uart_page, uart_page + BM_PAGE_SIZE);
        int has_wb = 0;
        for (uint64_t i = 0; i < count; ++i) {
            const EFI_MEMORY_DESCRIPTOR * d = (const EFI_MEMORY_DESCRIPTOR *)(mb + i * stride);
            if (!a64_is_wb_ram(d->Type)) continue;
            uint64_t d_end = d->PhysicalStart + d->NumberOfPages * BM_PAGE_SIZE;
            if (a64_ranges_overlap(w0, w1, d->PhysicalStart, d_end)) {
                has_wb = 1;
                break;
            }
        }
        if (!has_fb && !has_wb && !has_uart) continue;

        if (a64_window_2m_wb(b, w0, max_pa)) {
            uint64_t attrs = A64_ATTR_IDX(0) | ap_rw | nx_bits;
            if (!a64_map_2m(&pool, l0, w0, attrs)) return BM_ERR_MMU;
        } else {
            for (uint64_t p = w0; p < w1; p += BM_PAGE_SIZE) {
                enum a64_pg_cls cls = a64_classify_page(b, p);
                if (cls == A64_PG_ABSENT) continue;
                uint64_t attrs = 0ull;
                switch (cls) {
                    case A64_PG_WB_RX:     attrs = A64_ATTR_IDX(0) | ap_ro | rx_xn;   break;
                    case A64_PG_WB_RO_NX:  attrs = A64_ATTR_IDX(0) | ap_ro | nx_bits; break;
                    case A64_PG_WB_RW_NX:  attrs = A64_ATTR_IDX(0) | ap_rw | nx_bits; break;
                    case A64_PG_FB_NC:     attrs = A64_ATTR_IDX(2) | ap_rw | nx_bits; break;
                    case A64_PG_DEV_RW_NX: attrs = A64_ATTR_IDX(1) | ap_rw | nx_bits; break;
                    default: continue;
                }
                if (!a64_map_4k(&pool, l0, p, attrs)) return BM_ERR_MMU;
            }
        }
    }

    b->cr3_phys = (uint64_t)(uintptr_t)l0;
    b->pt_pages_used = (uint64_t)pool.used;

    /* Software page walk BEFORE installing TTBR0 */
    int pres = 0, ro = 0, nx = 0, is2m = 0;
    const uint64_t must_ok[] = {
        (uint64_t)(uintptr_t)b,
        b->text_start,
        b->model_phys,
        b->run_phys,
        b->arena_phys,
        b->stack_base_phys,
        b->stack_top - 8ull,
        b->cr3_phys,
        b->large_leaf_test_phys,
        b->gop.fb_phys,
        uart_page
    };
    for (size_t i = 0; i < sizeof(must_ok) / sizeof(must_ok[0]); ++i) {
        if (!a64_walk(b->cr3_phys, must_ok[i], el2_non_vhe, &pres, &ro, &nx, &is2m) || !pres) {
            return BM_ERR_MMU;
        }
    }
    if (!a64_walk(b->cr3_phys, 0ull, el2_non_vhe, &pres, &ro, &nx, &is2m) || pres) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->stack_guard_phys, el2_non_vhe, &pres, &ro, &nx, &is2m) || pres) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->ist_guard_phys, el2_non_vhe, &pres, &ro, &nx, &is2m) || pres) return BM_ERR_MMU;
    if (b->smp_enabled) {
        for (uint32_t i = 0; i < b->n_ap_mem && i < BM_MAX_CPUS; ++i) {
            if (!a64_walk(b->cr3_phys, b->ap_mem[i].stack_guard_phys, el2_non_vhe, &pres, &ro, &nx, &is2m) || pres) return BM_ERR_MMU;
            if (!a64_walk(b->cr3_phys, b->ap_mem[i].stack_base_phys, el2_non_vhe, &pres, &ro, &nx, &is2m) || !pres || ro || !nx) return BM_ERR_MMU;
            if (!a64_walk(b->cr3_phys, b->ap_mem[i].stack_top - 8ull, el2_non_vhe, &pres, &ro, &nx, &is2m) || !pres || ro || !nx) return BM_ERR_MMU;
        }
    }
    if (!a64_walk(b->cr3_phys, b->text_start, el2_non_vhe, &pres, &ro, &nx, &is2m) || !pres || !ro || nx) return BM_ERR_MMU;
    if (b->rodata_end > b->rodata_start) {
        if (!a64_walk(b->cr3_phys, b->rodata_start, el2_non_vhe, &pres, &ro, &nx, &is2m) || !pres || !ro || !nx) return BM_ERR_MMU;
    }
    if (!a64_walk(b->cr3_phys, b->stack_base_phys, el2_non_vhe, &pres, &ro, &nx, &is2m) || !pres || ro || !nx) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->large_leaf_test_phys, el2_non_vhe, &pres, &ro, &nx, &is2m) || !pres || ro || !nx || !is2m) return BM_ERR_MMU;

    /* Clean page tables to PoC so secondary cores waking via PSCI CPU_ON see them immediately */
    a64_clean_pt_pool(b->pt_phys, pool.used);

    /* Install owned MAIR, TCR (T0SZ=16 -> 48-bit VA, 4K granule, ISH WB), TTBR0 */
    if (el == 1ull) {
        uint64_t tcr = (16ull << 0)     /* T0SZ = 16 (48-bit VA) */
                     | (1ull << 8)      /* IRGN0 = WB WA */
                     | (1ull << 10)     /* ORGN0 = WB WA */
                     | (3ull << 12)     /* SH0 = ISH */
                     | (0ull << 14)     /* TG0 = 4 KiB */
                     | (1ull << 23)     /* EPD1 = 1 (disable TTBR1) */
                     | (ps_enc << 32);  /* IPS = min(PARange, 48-bit) */
        uint64_t mair = A64_MAIR_VALUE;
        uint64_t ttbr0 = b->cr3_phys;
        __asm__ __volatile__(
            "dsb ishst\n"
            "msr mair_el1, %0\n"
            "msr tcr_el1, %1\n"
            "msr ttbr0_el1, %2\n"
            "isb\n"
            "tlbi vmalle1\n"
            "dsb ish\n"
            "isb\n"
            :
            : "r"(mair), "r"(tcr), "r"(ttbr0)
            : "memory");
    } else {
        uint64_t tcr = 0ull;
        if (e2h) {
            /* EL2 VHE (E2H=1) uses TCR_EL1 layout: EPD1 at bit 23, IPS at bits [34:32] */
            tcr = (16ull << 0)
                | (1ull << 8)
                | (1ull << 10)
                | (3ull << 12)
                | (0ull << 14)
                | (1ull << 23)
                | (ps_enc << 32);
        } else {
            /* EL2 non-VHE (E2H=0): PS at bits [18:16], bits 23 and 31 RES1 */
            tcr = (16ull << 0)
                | (1ull << 8)
                | (1ull << 10)
                | (3ull << 12)
                | (0ull << 14)
                | (ps_enc << 16)
                | (1ull << 23)
                | (1ull << 31);
        }
        uint64_t mair = A64_MAIR_VALUE;
        uint64_t ttbr0 = b->cr3_phys;
        __asm__ __volatile__(
            "dsb ishst\n"
            "msr mair_el2, %0\n"
            "msr tcr_el2, %1\n"
            "msr ttbr0_el2, %2\n"
            "isb\n"
            "tlbi alle2\n"
            "dsb ish\n"
            "isb\n"
            :
            : "r"(mair), "r"(tcr), "r"(ttbr0)
            : "memory");
    }

    b->map_ok = 1u;
    return BM_OK;
}

int bm_cpu_verify_priv_and_state(const struct bm_boot * b) {
    if (!b || b->map_ok != 1u) return BM_ERR_MMU;
    uint64_t el = read_current_el();
    if (el != 1ull && el != 2ull) return BM_ERR_MMU;
    const int el2_non_vhe = (el == 2ull) && !a64_is_el2_vhe(el);

    uint64_t ttbr0 = 0ull, sctlr = 0ull;
    if (el == 1ull) {
        __asm__ __volatile__("mrs %0, ttbr0_el1" : "=r"(ttbr0));
        __asm__ __volatile__("mrs %0, sctlr_el1" : "=r"(sctlr));
    } else {
        __asm__ __volatile__("mrs %0, ttbr0_el2" : "=r"(ttbr0));
        __asm__ __volatile__("mrs %0, sctlr_el2" : "=r"(sctlr));
    }
    if ((sctlr & 1ull) == 0ull) return BM_ERR_MMU;
    if ((ttbr0 & A64_ADDR_MASK) != (b->cr3_phys & A64_ADDR_MASK)) return BM_ERR_MMU;

    int pres = 0, ro = 0, nx = 0, is2m = 0;
    if (!a64_walk(b->cr3_phys, 0ull, el2_non_vhe, &pres, &ro, &nx, &is2m) || pres) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->stack_guard_phys, el2_non_vhe, &pres, &ro, &nx, &is2m) || pres) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->ist_guard_phys, el2_non_vhe, &pres, &ro, &nx, &is2m) || pres) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->text_start, el2_non_vhe, &pres, &ro, &nx, &is2m) || !pres || !ro || nx) return BM_ERR_MMU;
    if (b->rodata_end > b->rodata_start) {
        if (!a64_walk(b->cr3_phys, b->rodata_start, el2_non_vhe, &pres, &ro, &nx, &is2m) || !pres || !ro || !nx) return BM_ERR_MMU;
    }
    if (!a64_walk(b->cr3_phys, b->stack_base_phys, el2_non_vhe, &pres, &ro, &nx, &is2m) || !pres || ro || !nx) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->large_leaf_test_phys, el2_non_vhe, &pres, &ro, &nx, &is2m) || !pres || ro || !nx || !is2m) return BM_ERR_MMU;
    if (b->smp_enabled) {
        for (uint32_t i = 0; i < b->n_ap_mem && i < BM_MAX_CPUS; ++i) {
            if (!a64_walk(b->cr3_phys, b->ap_mem[i].stack_guard_phys, el2_non_vhe, &pres, &ro, &nx, &is2m) || pres) return BM_ERR_MMU;
        }
    }
    return BM_OK;
}

int bm_paging_map_mmio_uc(struct bm_boot * b, uint64_t phys, uint64_t size) {
    (void)b;
    (void)phys;
    (void)size;
    return BM_ERR_MMU;
}

_Noreturn void bm_trap(struct bm_trap_frame * f) {
    bm_uart_puts("BM1 TRAP vec=");
    bm_uart_put_u64(f ? f->vector : 0ull);
    bm_uart_puts(" err=");
    bm_uart_put_hex(f ? f->err_code : 0ull);
    bm_uart_puts(" rip=");
    bm_uart_put_hex(f ? f->rip : 0ull);
    bm_uart_puts(" cr2=");
    bm_uart_put_hex(f ? f->far : 0ull);
    bm_uart_putc('\n');
#ifdef BM_CI
    bm_ci_exit(0x22u);
#else
    bm_halt_forever();
#endif
}
