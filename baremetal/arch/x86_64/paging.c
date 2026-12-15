#include "efi.h"
#include "../gpu/gpu.h"

#define PTE_P   (1ull << 0)
#define PTE_RW  (1ull << 1)
#define PTE_PS  (1ull << 7)
#define PTE_NX  (1ull << 63)

#define PTE_PAT_4K_MASK ((1ull << 3) | (1ull << 4) | (1ull << 7))
#define PTE_PAT_2M_MASK ((1ull << 3) | (1ull << 4) | (1ull << 12))
#define PTE_ADDR_4K_MASK 0x000FFFFFFFFFF000ull
#define PTE_ADDR_2M_MASK 0x000FFFFFFFE00000ull

#define MSR_IA32_MTRRCAP      0x000000FEu
#define MSR_IA32_MTRR_BASE0   0x00000200u
#define MSR_IA32_MTRR_MASK0   0x00000201u
#define MSR_IA32_PAT          0x00000277u
#define MSR_IA32_MTRR_DEFTYPE 0x000002FFu

#define MTRR_TYPE_UC 0x00u
#define MTRR_TYPE_WC 0x01u

#ifndef BM_HOSTED_TEST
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

static inline void invlpg_addr(uint64_t addr) {
    __asm__ __volatile__("invlpg (%0)" : : "r"(addr) : "memory");
}
#else
static inline void invlpg_addr(uint64_t addr) {
    (void)addr;
}
#endif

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

static uint64_t align_down_u64(uint64_t v, uint64_t a) {
    return v & ~(a - 1ull);
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    uint64_t t = 0;
    if (!bm_checked_add_u64(v, a - 1ull, &t)) return 0;
    return t & ~(a - 1ull);
}

#ifndef BM_HOSTED_TEST
static int fb_mtrr_permits_wc(uint64_t fb_phys, uint64_t fb_size, uint64_t max_phys) {
    if (fb_size == 0ull || fb_phys < 0x100000ull || max_phys <= BM_PAGE_SIZE) {
        return 0;
    }
    uint64_t fb_end_raw = 0;
    if (!bm_checked_add_u64(fb_phys, fb_size, &fb_end_raw) || fb_end_raw > max_phys) {
        return 0;
    }
    uint64_t fb_start = align_down_u64(fb_phys, BM_PAGE_SIZE);
    uint64_t fb_end   = align_up_u64(fb_end_raw, BM_PAGE_SIZE);
    if (fb_end <= fb_start || ((fb_end - fb_start) / BM_PAGE_SIZE) > 65536ull) {
        return 0;
    }

    uint32_t eax1 = 0, ebx1 = 0, ecx1 = 0, edx1 = 0;
    cpuid_u32(1u, &eax1, &ebx1, &ecx1, &edx1);
    if ((edx1 & (1u << 12)) == 0u) {
        return 0; /* MTRRs unsupported */
    }

    uint64_t cap = rdmsr_u64(MSR_IA32_MTRRCAP);
    uint32_t vcnt = (uint32_t)(cap & 0xFFu);
    int wc_cap = (cap & (1ull << 10)) != 0ull;
    if (!wc_cap || vcnt == 0u) {
        return 0;
    }
    if (vcnt > 64u) {
        vcnt = 64u;
    }

    uint64_t def = rdmsr_u64(MSR_IA32_MTRR_DEFTYPE);
    int mtrr_enabled = (def & (1ull << 11)) != 0ull;
    uint8_t def_type = (uint8_t)(def & 0xFFu);
    if (!mtrr_enabled) {
        return 0;
    }

    const uint64_t addr_mask = (max_phys - 1ull) & ~0xFFFull;
    uint8_t  m_type[64];
    uint64_t m_base[64];
    uint64_t m_mask[64];
    uint32_t n_valid = 0u;

    for (uint32_t i = 0; i < vcnt; ++i) {
        uint64_t base = rdmsr_u64(MSR_IA32_MTRR_BASE0 + 2u * i);
        uint64_t mask = rdmsr_u64(MSR_IA32_MTRR_MASK0 + 2u * i);
        if ((mask & (1ull << 11)) == 0ull) {
            continue;
        }
        uint64_t pm = mask & addr_mask;
        uint64_t pb = base & addr_mask;
        if (pm == 0ull) {
            return 0;
        }
        m_type[n_valid] = (uint8_t)(base & 0xFFu);
        m_base[n_valid] = pb;
        m_mask[n_valid] = pm;
        ++n_valid;
    }

    for (uint64_t p = fb_start; p < fb_end; p += BM_PAGE_SIZE) {
        int matched = 0;
        int saw_wc = 0;
        int saw_uc = 0;
        int saw_other = 0;
        for (uint32_t i = 0; i < n_valid; ++i) {
            if ((p & m_mask[i]) == (m_base[i] & m_mask[i])) {
                matched = 1;
                if (m_type[i] == MTRR_TYPE_WC) {
                    saw_wc = 1;
                } else if (m_type[i] == MTRR_TYPE_UC) {
                    saw_uc = 1;
                } else {
                    saw_other = 1;
                }
            }
        }
        if (saw_uc || saw_other) {
            return 0;
        }
        if (!matched) {
            if (def_type != MTRR_TYPE_WC) {
                return 0;
            }
        } else if (!saw_wc) {
            return 0;
        }
    }
    return 1;
}

static int select_pat_indices(struct bm_boot * b, uint64_t max_phys) {
    uint64_t pat = 0ull;
    if (bm_cpu_init_pat(&pat) != BM_OK) {
        pat = rdmsr_u64(MSR_IA32_PAT);
    }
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
    /* Select WC only if IA32_PAT exposes WC and effective MTRRs explicitly permit WC without UC/uncached aliasing */
    b->pat_wb_idx = (uint32_t)wb;
    b->pat_uc_idx = (uint32_t)uc;
    b->pat_wc_idx = (wc >= 0 && fb_mtrr_permits_wc(b->gop.fb_phys, b->gop.fb_size, max_phys))
                  ? (uint32_t)wc
                  : (uint32_t)uc;
    return 1;
}
#endif

struct pt_pool {
    uint8_t * base;
    size_t pages_total;
    size_t pages_used;
    uint64_t * used_out;
};

static uint64_t * alloc_pt_page(struct pt_pool * pool) {
    if (pool->pages_used >= pool->pages_total) {
        return NULL;
    }
    uint64_t * p = (uint64_t *)(pool->base + pool->pages_used * BM_PAGE_SIZE);
    ++pool->pages_used;
    if (pool->used_out) {
        *pool->used_out = (uint64_t)pool->pages_used;
    }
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
    return (uint64_t *)(uintptr_t)(*entry & PTE_ADDR_4K_MASK);
}

static int split_2m_leaf(struct pt_pool * pool, uint64_t * pde_ptr) {
    const uint64_t old_e2 = *pde_ptr;
    if ((old_e2 & (PTE_P | PTE_PS)) != (PTE_P | PTE_PS)) {
        return 0;
    }
    uint64_t * pt = alloc_pt_page(pool);
    if (!pt) {
        return 0;
    }
    const uint64_t base_2m = old_e2 & PTE_ADDR_2M_MASK;
    uint64_t keep_flags = old_e2 & (PTE_P | PTE_RW | PTE_NX | (1ull << 3) | (1ull << 4));
    if ((old_e2 & (1ull << 12)) != 0ull) {
        keep_flags |= (1ull << 7); /* translate 2 MiB PAT bit (12) -> 4 KiB PAT bit (7) */
    }
    for (uint64_t k = 0ull; k < 512ull; ++k) {
        pt[k] = (base_2m + (k << 12)) | keep_flags;
    }
    *pde_ptr = (uint64_t)(uintptr_t)pt | PTE_P | PTE_RW;
    return 1;
}

#ifndef BM_HOSTED_TEST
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
#endif

static int is_wb_ram_type(uint32_t t) {
    return t == EfiLoaderCode ||
           t == EfiLoaderData ||
           t == EfiBootServicesCode ||
           t == EfiBootServicesData ||
           t == EfiConventionalMemory ||
           t == EfiACPIReclaimMemory;
}

#ifndef BM_HOSTED_TEST
enum page_class {
    PG_ABSENT = 0,
    PG_WB_RX,
    PG_WB_RO_NX,
    PG_WB_RW_NX,
    PG_FB_RW_NX,
    PG_MMIO_UC_RW_NX
};

static int range_contains(uint64_t addr, uint64_t start, uint64_t end) {
    return start < end && addr >= start && addr < end;
}
#endif

static int ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
    return a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1;
}

static int window_overlaps_wb_ram(const struct bm_boot * b, uint64_t w0, uint64_t w1) {
    if (!b || !b->memmap.map_phys || b->memmap.desc_size < 40u) {
        return 0;
    }
    const uint8_t * base = (const uint8_t *)(uintptr_t)b->memmap.map_phys;
    uint64_t stride = b->memmap.desc_size;
    uint64_t count = b->memmap.map_size / stride;
    for (uint64_t i = 0; i < count; ++i) {
        const EFI_MEMORY_DESCRIPTOR * d = (const EFI_MEMORY_DESCRIPTOR *)(base + i * stride);
        if (!is_wb_ram_type(d->Type)) continue;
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

static int sw_walk_is_uc_rw_nx(uint64_t cr3_phys, uint64_t addr, uint32_t uc_idx) {
    const uint64_t * pml4 = (const uint64_t *)(uintptr_t)(cr3_phys & ~0xFFFull);
    uint64_t e4 = pml4[(addr >> 39) & 0x1FFull];
    if ((e4 & (PTE_P | PTE_RW)) != (PTE_P | PTE_RW)) return 0;
    const uint64_t * pdpt = (const uint64_t *)(uintptr_t)(e4 & PTE_ADDR_4K_MASK);
    uint64_t e3 = pdpt[(addr >> 30) & 0x1FFull];
    if ((e3 & (PTE_P | PTE_RW)) != (PTE_P | PTE_RW)) return 0;
    const uint64_t * pd = (const uint64_t *)(uintptr_t)(e3 & PTE_ADDR_4K_MASK);
    uint64_t e2 = pd[(addr >> 21) & 0x1FFull];
    if ((e2 & PTE_P) == 0ull) return 0;
    if ((e2 & PTE_PS) != 0ull) {
        if ((e2 & PTE_ADDR_2M_MASK) != (addr & ~0x1FFFFFull)) return 0;
        if ((e2 & (PTE_P | PTE_RW | PTE_NX)) != (PTE_P | PTE_RW | PTE_NX)) return 0;
        return (e2 & PTE_PAT_2M_MASK) == pat_bits_2m(uc_idx);
    }
    if ((e2 & PTE_RW) == 0ull) return 0;
    const uint64_t * pt = (const uint64_t *)(uintptr_t)(e2 & PTE_ADDR_4K_MASK);
    uint64_t e1 = pt[(addr >> 12) & 0x1FFull];
    if ((e1 & PTE_ADDR_4K_MASK) != (addr & ~0xFFFull)) return 0;
    if ((e1 & (PTE_P | PTE_RW | PTE_NX)) != (PTE_P | PTE_RW | PTE_NX)) return 0;
    return (e1 & PTE_PAT_4K_MASK) == pat_bits_4k(uc_idx);
}

#ifndef BM_HOSTED_TEST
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

    if (b->smp_enabled) {
        for (uint32_t i = 0; i < b->n_ap_mem && i < BM_MAX_CPUS; ++i) {
            if (page == b->ap_mem[i].stack_guard_phys || page == b->ap_mem[i].ist_guard_phys) {
                return PG_ABSENT;
            }
        }
        if (b->madt.lapic_phys != 0ull && page == align_down_u64(b->madt.lapic_phys, BM_PAGE_SIZE)) {
            return PG_MMIO_UC_RW_NX;
        }
        if (b->trampoline_phys != 0ull && page == align_down_u64(b->trampoline_phys, BM_PAGE_SIZE)) {
            return PG_WB_RX;
        }
    }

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

static int ecam_window(
    const struct bm_boot * b,
    uint64_t max_phys,
    uint64_t * out_start,
    uint64_t * out_end,
    uint8_t * out_mapped_end_bus)
{
    *out_start = 0ull;
    *out_end = 0ull;
    if (out_mapped_end_bus) {
        *out_mapped_end_bus = 0u;
    }
    if (!b || !b->mcfg.mcfg_found || b->mcfg.n_entries == 0u) {
        return 0;
    }
    return bm_pci_ecam_window(
        &b->mcfg.entries[0],
        BM_PCI_ECAM_MAX_BUS,
        max_phys,
        out_start,
        out_end,
        out_mapped_end_bus);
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
    uint64_t ecam_s = 0ull, ecam_e = 0ull;
    if (ecam_window(b, max_phys, &ecam_s, &ecam_e, NULL) && ranges_overlap(w0, w1, ecam_s, ecam_e)) {
        return 0;
    }
    if (b->smp_enabled) {
        if (b->trampoline_phys != 0ull &&
            ranges_overlap(w0, w1, b->trampoline_phys, b->trampoline_phys + BM_PAGE_SIZE)) {
            return 0;
        }
        if (b->madt.lapic_phys != 0ull) {
            uint64_t lp = align_down_u64(b->madt.lapic_phys, BM_PAGE_SIZE);
            if (ranges_overlap(w0, w1, lp, lp + BM_PAGE_SIZE)) return 0;
        }
        for (uint32_t i = 0; i < b->n_ap_mem && i < BM_MAX_CPUS; ++i) {
            if (ranges_overlap(w0, w1, b->ap_mem[i].stack_guard_phys, b->ap_mem[i].stack_guard_phys + BM_PAGE_SIZE)) return 0;
            if (ranges_overlap(w0, w1, b->ap_mem[i].ist_guard_phys, b->ap_mem[i].ist_guard_phys + BM_PAGE_SIZE)) return 0;
        }
    }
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

    if (!select_pat_indices(b, max_phys)) {
        return BM_ERR_MMU;
    }

    /* Validate transition & allocation ranges against physical address width and overlap */
    uint64_t fb_end = 0;
    if (!bm_checked_add_u64(b->gop.fb_phys, b->gop.fb_size, &fb_end) || fb_end > max_phys) {
        return BM_ERR_MMU;
    }
    if (b->large_leaf_test_size < BM_LARGE_PAGE_SIZE ||
        (b->large_leaf_test_phys & (BM_LARGE_PAGE_SIZE - 1ull)) != 0ull) {
        return BM_ERR_MMU;
    }

    b->mcfg.ecam_mapped = 0u;
    b->mcfg.ecam_mapped_start_bus = 0u;
    b->mcfg.ecam_mapped_end_bus = 0u;

    struct pt_pool pool = {
        (uint8_t *)(uintptr_t)b->pt_phys,
        (size_t)b->pt_pages,
        0u,
        &b->pt_pages_used
    };
    b->pt_pages_used = 0ull;
    uint64_t * pml4 = alloc_pt_page(&pool);
    if (!pml4) return BM_ERR_OOM;

    /* Find highest 2 MiB window covering all WB RAM, GOP FB, and LAPIC MMIO */
    uint64_t highest = fb_end;
    uint64_t lapic_page = (b->smp_enabled && b->madt.lapic_phys != 0ull)
        ? align_down_u64(b->madt.lapic_phys, BM_PAGE_SIZE)
        : 0ull;
    if (lapic_page != 0ull) {
        uint64_t lapic_end = 0ull;
        if (!bm_checked_add_u64(lapic_page, BM_PAGE_SIZE, &lapic_end) || lapic_end > max_phys) {
            return BM_ERR_MMU;
        }
        if (lapic_end > highest) highest = lapic_end;
    }
    uint64_t ecam_start = 0ull, ecam_end = 0ull;
    uint8_t ecam_mapped_end_bus = 0u;
    const int has_ecam = ecam_window(b, max_phys, &ecam_start, &ecam_end, &ecam_mapped_end_bus);
    if (has_ecam && ecam_end > highest) {
        highest = ecam_end;
    }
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
        int has_ecam_win = has_ecam && ranges_overlap(w0, w1, ecam_start, ecam_end);
        int has_mmio = (lapic_page != 0ull) && ranges_overlap(w0, w1, lapic_page, lapic_page + BM_PAGE_SIZE);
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
        if (!has_fb && !has_wb && !has_mmio && !has_ecam_win) continue;

        if (has_ecam_win && !has_fb && !has_wb && !has_mmio &&
            w0 >= ecam_start && w1 <= ecam_end) {
            /* Map pure PCIe ECAM 2 MiB slice strictly Uncacheable (UC) RW-NX */
            if (!map_2m(&pool, pml4, w0, PTE_RW | PTE_NX, b->pat_uc_idx)) {
                return BM_ERR_MMU;
            }
        } else if (window_is_homogeneous_2m_wb(b, w0, max_phys)) {
            if (!map_2m(&pool, pml4, w0, PTE_RW | PTE_NX, b->pat_wb_idx)) {
                return BM_ERR_MMU;
            }
        } else {
            for (uint64_t p = w0; p < w1; p += BM_PAGE_SIZE) {
                enum page_class cls = classify_page(b, p);
                if (cls == PG_ABSENT && has_ecam && range_contains(p, ecam_start, ecam_end)) {
                    cls = PG_MMIO_UC_RW_NX;
                }
                if (cls == PG_ABSENT) continue;
                uint64_t flags = 0;
                uint32_t pat_idx = b->pat_wb_idx;
                switch (cls) {
                    case PG_WB_RX:         flags = 0ull;            pat_idx = b->pat_wb_idx; break;
                    case PG_WB_RO_NX:      flags = PTE_NX;          pat_idx = b->pat_wb_idx; break;
                    case PG_WB_RW_NX:      flags = PTE_RW | PTE_NX; pat_idx = b->pat_wb_idx; break;
                    case PG_FB_RW_NX:      flags = PTE_RW | PTE_NX; pat_idx = b->pat_wc_idx; break;
                    case PG_MMIO_UC_RW_NX: flags = PTE_RW | PTE_NX; pat_idx = b->pat_uc_idx; break;
                    default: continue;
                }
                if (!map_4k(&pool, pml4, p, flags, pat_idx)) {
                    return BM_ERR_MMU;
                }
            }
        }
    }

    b->cr3_phys = (uint64_t)(uintptr_t)pml4;
    b->pt_pages_used = (uint64_t)pool.pages_used;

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

    if (b->smp_enabled) {
        if (!sw_walk_present(b->cr3_phys, b->trampoline_phys) ||
            !sw_walk_present(b->cr3_phys, b->madt.lapic_phys)) {
            return BM_ERR_MMU;
        }
        for (uint32_t i = 0; i < b->n_ap_mem && i < BM_MAX_CPUS; ++i) {
            if (!sw_walk_present(b->cr3_phys, b->ap_mem[i].stack_base_phys) ||
                !sw_walk_present(b->cr3_phys, b->ap_mem[i].stack_top - 8ull) ||
                !sw_walk_present(b->cr3_phys, b->ap_mem[i].ist_base_phys) ||
                !sw_walk_present(b->cr3_phys, b->ap_mem[i].ist_top - 8ull) ||
                !sw_walk_present(b->cr3_phys, b->ap_mem[i].sys_tables_phys)) {
                return BM_ERR_MMU;
            }
            if (sw_walk_present(b->cr3_phys, b->ap_mem[i].stack_guard_phys) ||
                sw_walk_present(b->cr3_phys, b->ap_mem[i].ist_guard_phys)) {
                return BM_ERR_MMU;
            }
        }
    }

    if (has_ecam) {
        int ecam_all_uc = 1;
        for (uint64_t p = ecam_start; p < ecam_end; p += BM_PAGE_SIZE) {
            if (!sw_walk_is_uc_rw_nx(b->cr3_phys, p, b->pat_uc_idx)) {
                ecam_all_uc = 0;
                break;
            }
        }
        if (ecam_all_uc) {
            b->mcfg.ecam_mapped = 1u;
            b->mcfg.ecam_mapped_start_bus = b->mcfg.entries[0].start_bus;
            b->mcfg.ecam_mapped_end_bus = ecam_mapped_end_bus;
        }
    }

    b->map_ok = 1u;
    return BM_OK;
}
#endif

int bm_paging_map_mmio_uc(struct bm_boot * b, uint64_t phys, uint64_t size) {
    if (!b || !b->map_ok || !b->cr3_phys || !b->pt_phys || size == 0ull) {
        return BM_ERR_MMU;
    }
    uint64_t start = align_down_u64(phys, BM_PAGE_SIZE);
    uint64_t raw_end = 0ull;
    if (!bm_checked_add_u64(phys, size, &raw_end)) {
        return BM_ERR_MMU;
    }
    uint64_t end = align_up_u64(raw_end, BM_PAGE_SIZE);
    if (start == 0ull || end <= start || (end - start) > (64ull * 1024ull * 1024ull)) {
        return BM_ERR_MMU;
    }
    if (window_overlaps_wb_ram(b, start, end)) {
        return BM_ERR_MMU; /* Refuse to alias WB RAM as UC MMIO */
    }
    if (b->gop.fb_phys != 0ull && b->gop.fb_size != 0ull) {
        uint64_t fb_s = align_down_u64(b->gop.fb_phys, BM_PAGE_SIZE);
        uint64_t fb_raw_e = 0ull;
        if (bm_checked_add_u64(b->gop.fb_phys, b->gop.fb_size, &fb_raw_e)) {
            uint64_t fb_e = align_up_u64(fb_raw_e, BM_PAGE_SIZE);
            if (fb_e > fb_s && ranges_overlap(start, end, fb_s, fb_e)) {
                return BM_ERR_MMU; /* Refuse to re-attribute active GOP framebuffer */
            }
        }
    }

    struct pt_pool pool = {
        (uint8_t *)(uintptr_t)b->pt_phys,
        (size_t)b->pt_pages,
        (size_t)b->pt_pages_used,
        &b->pt_pages_used
    };
    uint64_t * pml4 = (uint64_t *)(uintptr_t)(b->cr3_phys & ~0xFFFull);

    uint64_t p = start;
    while (p < end) {
        const uint64_t i4 = (p >> 39) & 0x1FFull;
        const uint64_t i3 = (p >> 30) & 0x1FFull;
        const uint64_t i2 = (p >> 21) & 0x1FFull;
        const uint64_t i1 = (p >> 12) & 0x1FFull;

        uint64_t * pdpt = get_or_alloc_child(&pool, &pml4[i4]);
        if (!pdpt) return BM_ERR_MMU;
        uint64_t * pd = get_or_alloc_child(&pool, &pdpt[i3]);
        if (!pd) return BM_ERR_MMU;

        /* Fast path: map an entirely empty 2 MiB slot as a single UC/RW/NX 2 MiB leaf */
        if ((p & (BM_LARGE_PAGE_SIZE - 1ull)) == 0ull &&
            (end - p) >= BM_LARGE_PAGE_SIZE &&
            (pd[i2] & PTE_P) == 0ull) {
            pd[i2] = (p & PTE_ADDR_2M_MASK) | PTE_P | PTE_PS | PTE_RW | PTE_NX | pat_bits_2m(b->pat_uc_idx);
            invlpg_addr(p);
            p += BM_LARGE_PAGE_SIZE;
            continue;
        }

        /* Handle an existing 2 MiB leaf covering p: keep if already identity UC/RW/NX, else split cleanly */
        if ((pd[i2] & (PTE_P | PTE_PS)) == (PTE_P | PTE_PS)) {
            if (sw_walk_is_uc_rw_nx(b->cr3_phys, p, b->pat_uc_idx)) {
                p += BM_PAGE_SIZE;
                continue;
            }
            if ((pd[i2] & PTE_ADDR_2M_MASK) != (p & PTE_ADDR_2M_MASK)) {
                return BM_ERR_MMU; /* Refuse non-identity alias */
            }
            if (!split_2m_leaf(&pool, &pd[i2])) {
                return BM_ERR_MMU;
            }
            invlpg_addr(p & PTE_ADDR_2M_MASK);
        }

        uint64_t * pt = get_or_alloc_child(&pool, &pd[i2]);
        if (!pt) return BM_ERR_MMU;

        if ((pt[i1] & PTE_P) != 0ull) {
            if ((pt[i1] & PTE_ADDR_4K_MASK) != p) {
                return BM_ERR_MMU; /* Refuse non-identity alias */
            }
            if (!sw_walk_is_uc_rw_nx(b->cr3_phys, p, b->pat_uc_idx)) {
                pt[i1] = p | PTE_P | PTE_RW | PTE_NX | pat_bits_4k(b->pat_uc_idx);
                invlpg_addr(p);
            }
        } else {
            pt[i1] = p | PTE_P | PTE_RW | PTE_NX | pat_bits_4k(b->pat_uc_idx);
            invlpg_addr(p);
        }
        p += BM_PAGE_SIZE;
    }

    for (uint64_t vp = start; vp < end; vp += BM_PAGE_SIZE) {
        if (!sw_walk_is_uc_rw_nx(b->cr3_phys, vp, b->pat_uc_idx)) {
            return BM_ERR_MMU;
        }
    }
    return BM_OK;
}

#ifdef BM_HOSTED_TEST
int bm_paging_test_is_uc_rw_nx(uint64_t cr3_phys, uint64_t addr, uint32_t uc_idx) {
    return sw_walk_is_uc_rw_nx(cr3_phys, addr, uc_idx);
}
#endif
