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
#define A64_PXN          (1ull << 53)
#define A64_UXN          (1ull << 54)
#define A64_ATTR_IDX(i)  (((uint64_t)(i) & 7ull) << 2)
#define A64_ADDR_MASK    0x0000FFFFFFFFF000ull

/* MAIR_EL1: Attr0=Normal WB (0xFF), Attr1=Device-nGnRnE (0x00), Attr2=Normal NC (0x44) */
#define A64_MAIR_VALUE   0x00000000004400FFull
#define A64_PL011_PAGE   0x09000000ull

_Static_assert(offsetof(struct bm_boot, stack_top) == 160, "boot.stack_top offset");
_Static_assert(offsetof(struct bm_boot, cr3_phys) == 200, "boot.cr3_phys offset");

static uint64_t g_arm_rows_done = 0ull;

static inline uint64_t read_current_el(void) {
    uint64_t el = 0ull;
    __asm__ __volatile__("mrs %0, CurrentEL" : "=r"(el));
    return (el >> 2) & 3ull;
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
        cptr &= ~(1ull << 10); /* clear TFP */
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
    if (page == A64_PL011_PAGE) {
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

static int a64_window_2m_wb(const struct bm_boot * b, uint64_t w0) {
    uint64_t w1 = w0 + BM_LARGE_PAGE_SIZE;
    if (w0 == 0ull) return 0;
    if (!a64_in_wb_ram(b, w0, BM_LARGE_PAGE_SIZE)) return 0;
    if (a64_has_non_wb(b, w0, w1)) return 0;
    uint64_t fb_start = a64_align_down(b->gop.fb_phys, BM_PAGE_SIZE);
    uint64_t fb_end   = a64_align_up(b->gop.fb_phys + b->gop.fb_size, BM_PAGE_SIZE);
    uint64_t model_end = a64_align_up(b->model_phys + b->model_size, BM_PAGE_SIZE);
    uint64_t run_end   = a64_align_up(b->run_phys + b->run_size, BM_PAGE_SIZE);
    if (a64_ranges_overlap(w0, w1, A64_PL011_PAGE, A64_PL011_PAGE + BM_PAGE_SIZE)) return 0;
    if (a64_ranges_overlap(w0, w1, b->image_base, b->image_base + b->image_size)) return 0;
    if (a64_ranges_overlap(w0, w1, b->model_phys, model_end)) return 0;
    if (a64_ranges_overlap(w0, w1, b->run_phys, run_end)) return 0;
    if (a64_ranges_overlap(w0, w1, b->stack_guard_phys, b->stack_guard_phys + BM_PAGE_SIZE)) return 0;
    if (a64_ranges_overlap(w0, w1, b->ist_guard_phys, b->ist_guard_phys + BM_PAGE_SIZE)) return 0;
    if (a64_ranges_overlap(w0, w1, fb_start, fb_end)) return 0;
    return 1;
}

static int a64_walk(uint64_t ttbr0, uint64_t addr, int * pres, int * ro, int * pxn, int * is2m) {
    const uint64_t * l0 = (const uint64_t *)(uintptr_t)(ttbr0 & A64_ADDR_MASK);
    *pres = 0; *ro = 0; *pxn = 0; *is2m = 0;
    uint64_t e0 = l0[(addr >> 39) & 0x1FFull];
    if ((e0 & A64_DESC_VALID) == 0ull || (e0 & A64_DESC_TABLE) == 0ull) return 1;
    const uint64_t * l1 = (const uint64_t *)(uintptr_t)(e0 & A64_ADDR_MASK);
    uint64_t e1 = l1[(addr >> 30) & 0x1FFull];
    if ((e1 & A64_DESC_VALID) == 0ull || (e1 & A64_DESC_TABLE) == 0ull) return 1;
    const uint64_t * l2 = (const uint64_t *)(uintptr_t)(e1 & A64_ADDR_MASK);
    uint64_t e2 = l2[(addr >> 21) & 0x1FFull];
    if ((e2 & A64_DESC_VALID) == 0ull) return 1;
    if ((e2 & A64_DESC_TABLE) == 0ull) {
        *pres = 1;
        *ro = ((e2 & A64_AP_RO) != 0ull);
        *pxn = ((e2 & A64_PXN) != 0ull);
        *is2m = 1;
        return 1;
    }
    const uint64_t * l3 = (const uint64_t *)(uintptr_t)(e2 & A64_ADDR_MASK);
    uint64_t e3 = l3[(addr >> 12) & 0x1FFull];
    if ((e3 & A64_DESC_VALID) == 0ull) return 1;
    *pres = 1;
    *ro = ((e3 & A64_AP_RO) != 0ull);
    *pxn = ((e3 & A64_PXN) != 0ull);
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

    b->pat_msr = A64_MAIR_VALUE;
    b->pat_wb_idx = 0u;
    b->pat_uc_idx = 1u;
    b->pat_wc_idx = 2u;

    struct a64_pt_pool pool = { (uint8_t *)(uintptr_t)b->pt_phys, (size_t)b->pt_pages, 0u };
    uint64_t * l0 = a64_alloc_table(&pool);
    if (!l0) return BM_ERR_OOM;

    uint64_t fb_end = 0ull;
    if (!bm_checked_add_u64(b->gop.fb_phys, b->gop.fb_size, &fb_end)) {
        return BM_ERR_MMU;
    }
    uint64_t highest = fb_end;
    if (A64_PL011_PAGE + BM_PAGE_SIZE > highest) {
        highest = A64_PL011_PAGE + BM_PAGE_SIZE;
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
        if (d_end > highest) highest = d_end;
    }

    uint64_t end_2m = a64_align_up(highest, BM_LARGE_PAGE_SIZE);
    uint64_t fb_start = a64_align_down(b->gop.fb_phys, BM_PAGE_SIZE);
    uint64_t fb_aend  = a64_align_up(fb_end, BM_PAGE_SIZE);

    for (uint64_t w0 = 0ull; w0 < end_2m; w0 += BM_LARGE_PAGE_SIZE) {
        uint64_t w1 = w0 + BM_LARGE_PAGE_SIZE;
        int has_fb = a64_ranges_overlap(w0, w1, fb_start, fb_aend);
        int has_uart = a64_ranges_overlap(w0, w1, A64_PL011_PAGE, A64_PL011_PAGE + BM_PAGE_SIZE);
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

        if (a64_window_2m_wb(b, w0)) {
            uint64_t attrs = A64_ATTR_IDX(0) | A64_AP_RW | A64_PXN | A64_UXN;
            if (!a64_map_2m(&pool, l0, w0, attrs)) return BM_ERR_MMU;
        } else {
            for (uint64_t p = w0; p < w1; p += BM_PAGE_SIZE) {
                enum a64_pg_cls cls = a64_classify_page(b, p);
                if (cls == A64_PG_ABSENT) continue;
                uint64_t attrs = 0ull;
                switch (cls) {
                    case A64_PG_WB_RX:     attrs = A64_ATTR_IDX(0) | A64_AP_RO | A64_UXN; break;
                    case A64_PG_WB_RO_NX:  attrs = A64_ATTR_IDX(0) | A64_AP_RO | A64_PXN | A64_UXN; break;
                    case A64_PG_WB_RW_NX:  attrs = A64_ATTR_IDX(0) | A64_AP_RW | A64_PXN | A64_UXN; break;
                    case A64_PG_FB_NC:     attrs = A64_ATTR_IDX(2) | A64_AP_RW | A64_PXN | A64_UXN; break;
                    case A64_PG_DEV_RW_NX: attrs = A64_ATTR_IDX(1) | A64_AP_RW | A64_PXN | A64_UXN; break;
                    default: continue;
                }
                if (!a64_map_4k(&pool, l0, p, attrs)) return BM_ERR_MMU;
            }
        }
    }

    b->cr3_phys = (uint64_t)(uintptr_t)l0;

    /* Software page walk BEFORE installing TTBR0 */
    int pres = 0, ro = 0, pxn = 0, is2m = 0;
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
        A64_PL011_PAGE
    };
    for (size_t i = 0; i < sizeof(must_ok) / sizeof(must_ok[0]); ++i) {
        if (!a64_walk(b->cr3_phys, must_ok[i], &pres, &ro, &pxn, &is2m) || !pres) {
            return BM_ERR_MMU;
        }
    }
    if (!a64_walk(b->cr3_phys, 0ull, &pres, &ro, &pxn, &is2m) || pres) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->stack_guard_phys, &pres, &ro, &pxn, &is2m) || pres) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->large_leaf_test_phys, &pres, &ro, &pxn, &is2m) || !pres || !is2m) return BM_ERR_MMU;

    /* Install owned MAIR, TCR (T0SZ=16 -> 48-bit VA, 4K granule, ISH WB), TTBR0 */
    if (el == 1ull) {
        uint64_t tcr = (16ull << 0)     /* T0SZ = 16 (48-bit VA) */
                     | (1ull << 8)      /* IRGN0 = WB WA */
                     | (1ull << 10)     /* ORGN0 = WB WA */
                     | (3ull << 12)     /* SH0 = ISH */
                     | (0ull << 14)     /* TG0 = 4 KiB */
                     | (1ull << 23)     /* EPD1 = 1 (disable TTBR1) */
                     | (5ull << 32);    /* IPS = 48-bit PA */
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
        uint64_t tcr = (16ull << 0)
                     | (1ull << 8)
                     | (1ull << 10)
                     | (3ull << 12)
                     | (0ull << 14)
                     | (5ull << 16)     /* PS = 48-bit PA at EL2 */
                     | (1ull << 23)
                     | (1ull << 31);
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

    int pres = 0, ro = 0, pxn = 0, is2m = 0;
    if (!a64_walk(b->cr3_phys, 0ull, &pres, &ro, &pxn, &is2m) || pres) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->stack_guard_phys, &pres, &ro, &pxn, &is2m) || pres) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->text_start, &pres, &ro, &pxn, &is2m) || !pres || !ro || pxn) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->stack_base_phys, &pres, &ro, &pxn, &is2m) || !pres || ro || !pxn) return BM_ERR_MMU;
    if (!a64_walk(b->cr3_phys, b->large_leaf_test_phys, &pres, &ro, &pxn, &is2m) || !pres || !is2m) return BM_ERR_MMU;
    return BM_OK;
}

_Noreturn void bm_trap(struct bm_trap_frame * f) {
    bm_uart_puts("BM1 TRAP vec=");
    bm_uart_put_u64(f ? f->vector : 0ull);
    bm_uart_puts(" err=");
    bm_uart_put_hex(f ? f->err_code : 0ull);
    bm_uart_puts(" rip=");
    bm_uart_put_hex(f ? f->rip : 0ull);
    bm_uart_puts(" cr2=0x0\n");
#ifdef BM_CI
    bm_ci_exit(0x22u);
#else
    bm_halt_forever();
#endif
}

/* Single-core SMP interface on ARM64 (secondary PSCI CPUs deferred to future phase) */
uint32_t bm_smp_init(const struct bm_boot * b) {
    (void)b;
    g_arm_rows_done = 0ull;
    return 1u;
}

uint32_t bm_smp_num_cores(void) { return 1u; }
uint32_t bm_smp_pat_ok(void) { return 1u; }

uint64_t bm_smp_worker_rows(uint32_t worker_idx) {
    return (worker_idx == 0u) ? g_arm_rows_done : 0ull;
}

void bm_smp_reset_stats(void) {
    g_arm_rows_done = 0ull;
}

void bm_smp_parallel_for(uint32_t lo, uint32_t hi, bm_smp_fn fn, void * ctx) {
    if (!fn || lo >= hi) return;
    fn(ctx, lo, hi, 0u);
    g_arm_rows_done += (uint64_t)(hi - lo);
}
