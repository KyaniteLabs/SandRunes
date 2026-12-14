#include "efi.h"

#define PTE_P   (1ull << 0)
#define PTE_RW  (1ull << 1)
#define PTE_PS  (1ull << 7)
#define PTE_NX  (1ull << 63)

#define MSR_IA32_PAT          0x00000277u
#define MSR_IA32_MTRR_DEFTYPE 0x000002FFu

static inline uint64_t rdmsr_u64(uint32_t msr) {
    uint32_t lo = 0, hi = 0;
    __asm__ __volatile__("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline void cpuid_u32(uint32_t leaf, uint32_t * a, uint32_t * b, uint32_t * c, uint32_t * d) {
    __asm__ __volatile__("cpuid"
        : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d)
        : "a"(leaf), "c"(0u));
}

static inline uint64_t pat_bits_4k(uint32_t idx) {
    uint64_t bits = 0;
    if (idx & 1u) bits |= (1ull << 3);  /* PWT */
    if (idx & 2u) bits |= (1ull << 4);  /* PCD */
    if (idx & 4u) bits |= (1ull << 7);  /* PAT for 4K PTE */
    return bits;
}

static inline uint64_t pat_bits_2m(uint32_t idx) {
    uint64_t bits = 0;
    if (idx & 1u) bits |= (1ull << 3);  /* PWT */
    if (idx & 2u) bits |= (1ull << 4);  /* PCD */
    if (idx & 4u) bits |= (1ull << 12); /* PAT for 2M PDE */
    return bits;
}

static int select_pat_indices(struct bm_boot * b) {
    uint64_t pat = rdmsr_u64(MSR_IA32_PAT);
    b->pat_msr = pat;
    int wb = -1, uc = -1, wc = -1;
    for (int i = 0; i < 8; ++i) {
        uint8_t t = (uint8_t)((pat >> (i * 8)) & 0xFFu);
        if (t == 0x06u && wb < 0) wb = i;
        if (t == 0x00u && uc < 0) uc = i;
        if (t == 0x01u && wc < 0) wc = i;
    }
    if (wb < 0 || uc < 0) {
        return 0;
    }
    /* Select WC only if IA32_PAT already exposes WC and MTRRs are enabled/compatible */
    uint64_t mtrr_def = rdmsr_u64(MSR_IA32_MTRR_DEFTYPE);
    int mtrr_enabled = (mtrr_def & (1ull << 11)) != 0ull;
    b->pat_wb_idx = (uint32_t)wb;
    b->pat_uc_idx = (uint32_t)uc;
    b->pat_wc_idx = (wc >= 0 && mtrr_enabled) ? (uint32_t)wc : (uint32_t)uc;
    return 1;
}

struct pt_pool {
    uint8_t * base;
    size_t pages_total;
    size_t pages_used;
};

static uint64_t * alloc_pt_page(struct pt_pool * pool) {
    if (pool->pages_used >= pool->pages_total) {
        return NULL;
    }
    uint64_t * p = (uint64_t *)(pool->base + pool->pages_used * BM_PAGE_SIZE);
    ++pool->pages_used;
    bm_memset(p, 0, BM_PAGE_SIZE);
    return p;
}

static uint64_t * get_or_alloc_child(struct pt_pool * pool, uint64_t * entry) {
    if ((*entry & PTE_P) == 0ull) {
        uint64_t * child = alloc_pt_page(pool);
        if (!child) return NULL;
        *entry = (uint64_t)(uintptr_t)child | PTE_P | PTE_RW;
        return child;
    }
    if ((*entry & PTE_PS) != 0ull) {
        return NULL; /* conflict with existing 2 MiB leaf */
    }
    return (uint64_t *)(uintptr_t)(*entry & 0x000FFFFFFFFFF000ull);
}

static int map_2m(struct pt_pool * pool, uint64_t * pml4, uint64_t addr, uint64_t flags, uint32_t pat_idx) {
    uint64_t i4 = (addr >> 39) & 0x1FFull;
    uint64_t i3 = (addr >> 30) & 0x1FFull;
    uint64_t i2 = (addr >> 21) & 0x1FFull;

    uint64_t * pdpt = get_or_alloc_child(pool, &pml4[i4]);
    if (!pdpt) return 0;
    uint64_t * pd = get_or_alloc_child(pool, &pdpt[i3]);
    if (!pd) return 0;
    if ((pd[i2] & PTE_P) != 0ull) {
        return 0; /* already mapped / aliasing forbidden */
    }
    pd[i2] = (addr & ~0x1FFFFFull) | PTE_P | PTE_PS | flags | pat_bits_2m(pat_idx);
    return 1;
}

static int map_4k(struct pt_pool * pool, uint64_t * pml4, uint64_t addr, uint64_t flags, uint32_t pat_idx) {
    uint64_t i4 = (addr >> 39) & 0x1FFull;
    uint64_t i3 = (addr >> 30) & 0x1FFull;
    uint64_t i2 = (addr >> 21) & 0x1FFull;
    uint64_t i1 = (addr >> 12) & 0x1FFull;

    uint64_t * pdpt = get_or_alloc_child(pool, &pml4[i4]);
    if (!pdpt) return 0;
    uint64_t * pd = get_or_alloc_child(pool, &pdpt[i3]);
    if (!pd) return 0;
    uint64_t * pt = get_or_alloc_child(pool, &pd[i2]);
    if (!pt) return 0;
    if ((pt[i1] & PTE_P) != 0ull) {
        return 0; /* already mapped / aliasing forbidden */
    }
    pt[i1] = (addr & ~0xFFFull) | PTE_P | flags | pat_bits_4k(pat_idx);
    return 1;
}

static int is_wb_ram_type(uint32_t t) {
    return t == EfiLoaderCode ||
           t == EfiLoaderData ||
           t == EfiBootServicesCode ||
           t == EfiBootServicesData ||
           t == EfiConventionalMemory ||
           t == EfiACPIReclaimMemory;
}

enum page_class {
    PG_ABSENT = 0,
    PG_WB_RX,
    PG_WB_RO_NX,
    PG_WB_RW_NX,
    PG_FB_RW_NX
};

static int range_contains(uint64_t addr, uint64_t start, uint64_t end) {
    return start < end && addr >= start && addr < end;
}

static int ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
    return a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1;
}

static uint64_t align_down_u64(uint64_t v, uint64_t a) {
    return v & ~(a - 1ull);
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    uint64_t t = 0;
    if (!bm_checked_add_u64(v, a - 1ull, &t)) return 0;
    return t & ~(a - 1ull);
}

static int addr_in_wb_ram(const struct bm_boot * b, uint64_t addr, uint64_t size) {
    const uint8_t * base = (const uint8_t *)(uintptr_t)b->memmap.map_phys;
    uint64_t stride = b->memmap.desc_size;
    uint64_t count = b->memmap.map_size / stride;
    uint64_t end = 0;
    if (!bm_checked_add_u64(addr, size, &end)) return 0;

    for (uint64_t i = 0; i < count; ++i) {
        const EFI_MEMORY_DESCRIPTOR * d = (const EFI_MEMORY_DESCRIPTOR *)(base + i * stride);
        if (!is_wb_ram_type(d->Type)) continue;
        uint64_t d_bytes = 0;
        uint64_t d_end = 0;
        if (!bm_checked_mul_u64(d->NumberOfPages, BM_PAGE_SIZE, &d_bytes) ||
            !bm_checked_add_u64(d->PhysicalStart, d_bytes, &d_end)) {
            continue;
        }
        if (addr >= d->PhysicalStart && end <= d_end) {
            return 1;
        }
    }
    return 0;
}

static int window_has_non_wb_desc(const struct bm_boot * b, uint64_t w0, uint64_t w1) {
    const uint8_t * base = (const uint8_t *)(uintptr_t)b->memmap.map_phys;
    uint64_t stride = b->memmap.desc_size;
    uint64_t count = b->memmap.map_size / stride;
    for (uint64_t i = 0; i < count; ++i) {
        const EFI_MEMORY_DESCRIPTOR * d = (const EFI_MEMORY_DESCRIPTOR *)(base + i * stride);
        if (is_wb_ram_type(d->Type)) continue;
        uint64_t d_bytes = 0, d_end = 0;
        if (!bm_checked_mul_u64(d->NumberOfPages, BM_PAGE_SIZE, &d_bytes) ||
            !bm_checked_add_u64(d->PhysicalStart, d_bytes, &d_end)) {
            continue;
        }
        if (ranges_overlap(w0, w1, d->PhysicalStart, d_end)) {
            return 1;
        }
    }
    return 0;
}

static enum page_class classify_page(const struct bm_boot * b, uint64_t page) {
    if (page == 0ull) return PG_ABSENT;
    if (page == b->stack_guard_phys || page == b->ist_guard_phys) return PG_ABSENT;

    uint64_t fb_start = align_down_u64(b->gop.fb_phys, BM_PAGE_SIZE);
    uint64_t fb_end   = align_up_u64(b->gop.fb_phys + b->gop.fb_size, BM_PAGE_SIZE);
    if (range_contains(page, fb_start, fb_end)) return PG_FB_RW_NX;

    for (uint32_t i = 0; i < b->num_sections; ++i) {
        if (range_contains(page, b->sections[i].start, b->sections[i].end)) {
            if (b->sections[i].perm == BM_SEC_RX) return PG_WB_RX;
            if (b->sections[i].perm == BM_SEC_RW_NX) return PG_WB_RW_NX;
            return PG_WB_RO_NX;
        }
    }

    uint64_t model_end = align_up_u64(b->model_phys + b->model_size, BM_PAGE_SIZE);
    if (range_contains(page, b->model_phys, model_end)) return PG_WB_RO_NX;

    uint64_t run_end = align_up_u64(b->run_phys + b->run_size, BM_PAGE_SIZE);
    if (range_contains(page, b->run_phys, run_end)) return PG_WB_RO_NX;

    /* PE header page */
    if (range_contains(page, b->image_base, b->image_base + BM_PAGE_SIZE)) return PG_WB_RO_NX;
    if (range_contains(page, b->image_base, b->image_base + b->image_size)) return PG_WB_RW_NX;

    if (addr_in_wb_ram(b, page, BM_PAGE_SIZE)) return PG_WB_RW_NX;
    return PG_ABSENT;
}

static int window_is_homogeneous_2m_wb(const struct bm_boot * b, uint64_t w0, uint64_t max_phys) {
    uint64_t w1 = w0 + BM_LARGE_PAGE_SIZE;
    if (w0 == 0ull || w1 > max_phys) return 0;
    if (!addr_in_wb_ram(b, w0, BM_LARGE_PAGE_SIZE)) return 0;
    if (window_has_non_wb_desc(b, w0, w1)) return 0;

    uint64_t fb_start = align_down_u64(b->gop.fb_phys, BM_PAGE_SIZE);
    uint64_t fb_end   = align_up_u64(b->gop.fb_phys + b->gop.fb_size, BM_PAGE_SIZE);
    uint64_t model_end = align_up_u64(b->model_phys + b->model_size, BM_PAGE_SIZE);
    uint64_t run_end   = align_up_u64(b->run_phys + b->run_size, BM_PAGE_SIZE);

    if (ranges_overlap(w0, w1, b->image_base, b->image_base + b->image_size)) return 0;
    if (ranges_overlap(w0, w1, b->model_phys, model_end)) return 0;
    if (ranges_overlap(w0, w1, b->run_phys, run_end)) return 0;
    if (ranges_overlap(w0, w1, b->stack_guard_phys, b->stack_guard_phys + BM_PAGE_SIZE)) return 0;
    if (ranges_overlap(w0, w1, b->ist_guard_phys, b->ist_guard_phys + BM_PAGE_SIZE)) return 0;
    if (ranges_overlap(w0, w1, fb_start, fb_end)) return 0;
    return 1;
}

static int sw_walk_present(uint64_t cr3_phys, uint64_t addr) {
    const uint64_t * pml4 = (const uint64_t *)(uintptr_t)(cr3_phys & ~0xFFFull);
    uint64_t e4 = pml4[(addr >> 39) & 0x1FFull];
    if ((e4 & PTE_P) == 0ull) return 0;
    const uint64_t * pdpt = (const uint64_t *)(uintptr_t)(e4 & 0x000FFFFFFFFFF000ull);
    uint64_t e3 = pdpt[(addr >> 30) & 0x1FFull];
    if ((e3 & PTE_P) == 0ull) return 0;
    const uint64_t * pd = (const uint64_t *)(uintptr_t)(e3 & 0x000FFFFFFFFFF000ull);
    uint64_t e2 = pd[(addr >> 21) & 0x1FFull];
    if ((e2 & PTE_P) == 0ull) return 0;
    if ((e2 & PTE_PS) != 0ull) return 1;
    const uint64_t * pt = (const uint64_t *)(uintptr_t)(e2 & 0x000FFFFFFFFFF000ull);
    uint64_t e1 = pt[(addr >> 12) & 0x1FFull];
    return (e1 & PTE_P) != 0ull;
}

int bm_paging_build_and_verify(struct bm_boot * b) {
    if (!b || !b->pt_phys || b->pt_pages < 16u || !b->memmap.map_phys || b->memmap.desc_size < 40u) {
        return BM_ERR_MMU;
    }

    if (!select_pat_indices(b)) {
        return BM_ERR_MMU;
    }

    uint32_t max_ext = 0, eb = 0, ec = 0, ed = 0;
    cpuid_u32(0x80000000u, &max_ext, &eb, &ec, &ed);
    uint32_t phys_bits = 36u;
    if (max_ext >= 0x80000008u) {
        uint32_t eax8 = 0;
        cpuid_u32(0x80000008u, &eax8, &eb, &ec, &ed);
        phys_bits = eax8 & 0xFFu;
        if (phys_bits < 32u || phys_bits > 52u) phys_bits = 36u;
    }
    const uint64_t max_phys = (phys_bits >= 52u) ? (1ull << 52) : (1ull << phys_bits);

    /* Validate transition & allocation ranges against physical address width and overlap */
    uint64_t fb_end = 0;
    if (!bm_checked_add_u64(b->gop.fb_phys, b->gop.fb_size, &fb_end) || fb_end > max_phys) {
        return BM_ERR_MMU;
    }
    if (b->large_leaf_test_size < BM_LARGE_PAGE_SIZE ||
        (b->large_leaf_test_phys & (BM_LARGE_PAGE_SIZE - 1ull)) != 0ull) {
        return BM_ERR_MMU;
    }

    struct pt_pool pool = {
        (uint8_t *)(uintptr_t)b->pt_phys,
        (size_t)b->pt_pages,
        0u
    };
    uint64_t * pml4 = alloc_pt_page(&pool);
    if (!pml4) return BM_ERR_OOM;

    /* Find highest 2 MiB window covering all WB RAM and GOP FB */
    uint64_t highest = fb_end;
    const uint8_t * mb = (const uint8_t *)(uintptr_t)b->memmap.map_phys;
    uint64_t stride = b->memmap.desc_size;
    uint64_t count = b->memmap.map_size / stride;
    for (uint64_t i = 0; i < count; ++i) {
        const EFI_MEMORY_DESCRIPTOR * d = (const EFI_MEMORY_DESCRIPTOR *)(mb + i * stride);
        if (!is_wb_ram_type(d->Type)) continue;
        uint64_t d_bytes = 0, d_end = 0;
        if (!bm_checked_mul_u64(d->NumberOfPages, BM_PAGE_SIZE, &d_bytes) ||
            !bm_checked_add_u64(d->PhysicalStart, d_bytes, &d_end)) {
            return BM_ERR_MMU;
        }
        if (d_end > max_phys) return BM_ERR_MMU;
        if (d_end > highest) highest = d_end;
    }

    uint64_t end_2m = align_up_u64(highest, BM_LARGE_PAGE_SIZE);
    for (uint64_t w0 = 0; w0 < end_2m; w0 += BM_LARGE_PAGE_SIZE) {
        /* Quick skip if window overlaps neither WB RAM nor FB */
        uint64_t w1 = w0 + BM_LARGE_PAGE_SIZE;
        uint64_t fb_start = align_down_u64(b->gop.fb_phys, BM_PAGE_SIZE);
        uint64_t fb_aend  = align_up_u64(fb_end, BM_PAGE_SIZE);
        int has_fb = ranges_overlap(w0, w1, fb_start, fb_aend);
        int has_wb = 0;
        for (uint64_t i = 0; i < count; ++i) {
            const EFI_MEMORY_DESCRIPTOR * d = (const EFI_MEMORY_DESCRIPTOR *)(mb + i * stride);
            if (!is_wb_ram_type(d->Type)) continue;
            uint64_t d_end = d->PhysicalStart + d->NumberOfPages * BM_PAGE_SIZE;
            if (ranges_overlap(w0, w1, d->PhysicalStart, d_end)) {
                has_wb = 1;
                break;
            }
        }
        if (!has_fb && !has_wb) continue;

        if (window_is_homogeneous_2m_wb(b, w0, max_phys)) {
            if (!map_2m(&pool, pml4, w0, PTE_RW | PTE_NX, b->pat_wb_idx)) {
                return BM_ERR_MMU;
            }
        } else {
            for (uint64_t p = w0; p < w1; p += BM_PAGE_SIZE) {
                enum page_class cls = classify_page(b, p);
                if (cls == PG_ABSENT) continue;
                uint64_t flags = 0;
                uint32_t pat_idx = b->pat_wb_idx;
                switch (cls) {
                    case PG_WB_RX:    flags = 0ull;           pat_idx = b->pat_wb_idx; break;
                    case PG_WB_RO_NX: flags = PTE_NX;         pat_idx = b->pat_wb_idx; break;
                    case PG_WB_RW_NX: flags = PTE_RW | PTE_NX; pat_idx = b->pat_wb_idx; break;
                    case PG_FB_RW_NX: flags = PTE_RW | PTE_NX; pat_idx = b->pat_wc_idx; break;
                    default: continue;
                }
                if (!map_4k(&pool, pml4, p, flags, pat_idx)) {
                    return BM_ERR_MMU;
                }
            }
        }
    }

    b->cr3_phys = (uint64_t)(uintptr_t)pml4;

    /* Software page walk verification over all transition addresses BEFORE switching */
    const uint64_t must_present[] = {
        (uint64_t)(uintptr_t)b,
        b->text_start,
        b->data_start < b->data_end ? b->data_start : b->image_base,
        b->model_phys,
        b->run_phys,
        b->arena_phys,
        b->stack_base_phys,
        b->stack_top - 8ull,
        b->ist_base_phys,
        b->ist_top - 8ull,
        b->gdt_tss_idt_phys,
        b->cr3_phys,
        b->large_leaf_test_phys,
        b->gop.fb_phys
    };
    for (size_t i = 0; i < sizeof(must_present) / sizeof(must_present[0]); ++i) {
        if (!sw_walk_present(b->cr3_phys, must_present[i])) {
            return BM_ERR_MMU;
        }
    }
    if (sw_walk_present(b->cr3_phys, 0ull) ||
        sw_walk_present(b->cr3_phys, b->stack_guard_phys) ||
        sw_walk_present(b->cr3_phys, b->ist_guard_phys)) {
        return BM_ERR_MMU;
    }

    b->map_ok = 1u;
    return BM_OK;
}
