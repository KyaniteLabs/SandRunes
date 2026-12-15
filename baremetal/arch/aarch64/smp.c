#include "bm.h"

#define A64_MAIR_EXPECTED   0x00000000004400FFull
#define A64_MPIDR_AFF_MASK  0x000000FF00FFFFFFull
#define A64_ADDR_MASK       0x0000FFFFFFFFF000ull

extern void bm_arm64_ap_trampoline(void);
extern int64_t bm_psci_cpu_on_hvc(uint64_t mpidr, uint64_t entry_phys, uint64_t ctx_id);
extern int64_t bm_psci_cpu_on_smc(uint64_t mpidr, uint64_t entry_phys, uint64_t ctx_id);

struct __attribute__((aligned(64))) bm_arm64_ap_launch {
    uint64_t ttbr0;
    uint64_t tcr;
    uint64_t mair;
    uint64_t sctlr;
    uint64_t stack_top;
    uint64_t hcr_el2;
    uint64_t mpidr;
    uint32_t worker_idx;
    uint32_t el;
};

struct __attribute__((aligned(64))) bm_arm64_worker {
    uint32_t online;
    uint32_t admitted;
    uint32_t pat_ok;
    uint32_t simd_ok;
    uint64_t done_gen;
    uint64_t rows_done;
    uint64_t mpidr;
    uint32_t worker_idx;
    uint32_t pad0;
    uint8_t  pad1[16];
};

struct __attribute__((aligned(64))) bm_arm64_job {
    uint64_t gen;
    bm_smp_fn fn;
    void * ctx;
    uint32_t lo;
    uint32_t hi;
    uint32_t n_workers;
    uint32_t pad0;
    uint8_t  pad1[24];
};

_Static_assert(offsetof(struct bm_arm64_ap_launch, ttbr0) == 0, "ap_launch.ttbr0");
_Static_assert(offsetof(struct bm_arm64_ap_launch, tcr) == 8, "ap_launch.tcr");
_Static_assert(offsetof(struct bm_arm64_ap_launch, mair) == 16, "ap_launch.mair");
_Static_assert(offsetof(struct bm_arm64_ap_launch, sctlr) == 24, "ap_launch.sctlr");
_Static_assert(offsetof(struct bm_arm64_ap_launch, stack_top) == 32, "ap_launch.stack_top");
_Static_assert(offsetof(struct bm_arm64_ap_launch, hcr_el2) == 40, "ap_launch.hcr_el2");
_Static_assert(sizeof(struct bm_arm64_ap_launch) == 64, "bm_arm64_ap_launch cache line");
_Static_assert(sizeof(struct bm_arm64_worker) == 64, "bm_arm64_worker cache line");
_Static_assert(sizeof(struct bm_arm64_job) == 64, "bm_arm64_job cache line");

static struct bm_arm64_ap_launch g_arm_launches[BM_MAX_CPUS];
static struct bm_arm64_worker g_arm_workers[BM_MAX_CPUS];
static struct bm_arm64_job g_arm_job;
static uint32_t g_arm_n_online = 1u;
static uint32_t g_arm_all_pat_ok = 1u;

static inline uint64_t a64_read_el(void) {
    uint64_t v = 0ull;
    __asm__ __volatile__("mrs %0, CurrentEL" : "=r"(v));
    return (v >> 2) & 3ull;
}

static inline uint64_t a64_read_mpidr(void) {
    uint64_t v = 0ull;
    __asm__ __volatile__("mrs %0, mpidr_el1" : "=r"(v));
    return v & A64_MPIDR_AFF_MASK;
}

static inline uint64_t a64_read_cntfrq(void) {
    uint64_t v = 0ull;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline void a64_yield(void) {
    __asm__ __volatile__("yield" ::: "memory");
}

static void a64_dcache_clean_range(const void * ptr, size_t len) {
    uintptr_t start = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = (uintptr_t)ptr + len;
    for (uintptr_t p = start; p < end; p += 64u) {
        __asm__ __volatile__("dc cvac, %0" : : "r"(p) : "memory");
    }
    __asm__ __volatile__("dsb sy" ::: "memory");
}

static void a64_delay_us(uint32_t us) {
    uint64_t freq = a64_read_cntfrq();
    if (freq == 0ull) {
        freq = 62500000ull; /* QEMU virt default 62.5 MHz */
    }
    uint64_t ticks = (freq * (uint64_t)us) / 1000000ull;
    if (ticks < 1ull) ticks = 1ull;
    uint64_t start = bm_read_cycles();
    while ((bm_read_cycles() - start) < ticks) {
        a64_yield();
    }
}

_Noreturn void bm_arm64_ap_main(struct bm_arm64_ap_launch * launch) {
    if (!launch || launch->worker_idx == 0u || launch->worker_idx >= BM_MAX_CPUS) {
        bm_halt_forever();
    }

    const uint64_t el = a64_read_el();
    uint64_t mair = 0ull, ttbr0 = 0ull, sctlr = 0ull;
    if (el == 1ull) {
        __asm__ __volatile__("mrs %0, mair_el1" : "=r"(mair));
        __asm__ __volatile__("mrs %0, ttbr0_el1" : "=r"(ttbr0));
        __asm__ __volatile__("mrs %0, sctlr_el1" : "=r"(sctlr));
    } else if (el == 2ull) {
        __asm__ __volatile__("mrs %0, mair_el2" : "=r"(mair));
        __asm__ __volatile__("mrs %0, ttbr0_el2" : "=r"(ttbr0));
        __asm__ __volatile__("mrs %0, sctlr_el2" : "=r"(sctlr));
    }

    uint32_t feats = bm_cpu_init_simd();
    struct bm_arm64_worker * w = &g_arm_workers[launch->worker_idx];
    w->pat_ok = (mair == A64_MAIR_EXPECTED &&
                 (sctlr & 1ull) != 0ull &&
                 (ttbr0 & A64_ADDR_MASK) == (launch->ttbr0 & A64_ADDR_MASK)) ? 1u : 0u;
    w->simd_ok = ((feats & BM_CPU_NEON) != 0u) ? 1u : 0u;

    if (!w->pat_ok || !w->simd_ok) {
        bm_halt_forever();
    }

    __atomic_store_n(&w->online, 1u, __ATOMIC_RELEASE);

    uint32_t adm = 0u;
    while ((adm = __atomic_load_n(&w->admitted, __ATOMIC_ACQUIRE)) == 0u) {
        a64_yield();
    }
    if (adm != 1u) {
        bm_halt_forever();
    }

    uint64_t local_gen = 0ull;
    const uint32_t widx = launch->worker_idx;
    for (;;) {
        uint64_t cur_gen = 0ull;
        while ((cur_gen = __atomic_load_n(&g_arm_job.gen, __ATOMIC_ACQUIRE)) == local_gen) {
            a64_yield();
        }
        local_gen = cur_gen;

        uint32_t w_lo = 0u;
        uint32_t w_hi = 0u;
        bm_smp_partition(g_arm_job.lo, g_arm_job.hi, widx, g_arm_job.n_workers, &w_lo, &w_hi);
        if (w_lo < w_hi && g_arm_job.fn) {
            g_arm_job.fn(g_arm_job.ctx, w_lo, w_hi, widx);
            w->rows_done += (uint64_t)(w_hi - w_lo);
        }
        __atomic_store_n(&w->done_gen, local_gen, __ATOMIC_RELEASE);
    }
}

uint32_t bm_smp_init(const struct bm_boot * b) {
    bm_memset(g_arm_workers, 0, sizeof(g_arm_workers));
    bm_memset(&g_arm_job, 0, sizeof(g_arm_job));
    g_arm_n_online = 1u;
    g_arm_all_pat_ok = 1u;

    const uint64_t bsp_mpidr = a64_read_mpidr();
    g_arm_workers[0].online = 1u;
    g_arm_workers[0].admitted = 1u;
    g_arm_workers[0].pat_ok = 1u;
    g_arm_workers[0].simd_ok = 1u;
    g_arm_workers[0].mpidr = bsp_mpidr;
    g_arm_workers[0].worker_idx = 0u;

    if (!b || !b->smp_enabled || b->arm64.n_cpus <= 1u || b->n_ap_mem == 0u ||
        b->arm64.psci_conduit == BM_PSCI_CONDUIT_NONE) {
        return 1u;
    }

    const uint64_t el = a64_read_el();
    if (el != 1ull && el != 2ull) {
        return 1u;
    }

    uint64_t bsp_ttbr0 = 0ull, bsp_tcr = 0ull, bsp_mair = 0ull, bsp_sctlr = 0ull, bsp_hcr = 0ull;
    if (el == 1ull) {
        __asm__ __volatile__("mrs %0, ttbr0_el1" : "=r"(bsp_ttbr0));
        __asm__ __volatile__("mrs %0, tcr_el1" : "=r"(bsp_tcr));
        __asm__ __volatile__("mrs %0, mair_el1" : "=r"(bsp_mair));
        __asm__ __volatile__("mrs %0, sctlr_el1" : "=r"(bsp_sctlr));
    } else {
        __asm__ __volatile__("mrs %0, ttbr0_el2" : "=r"(bsp_ttbr0));
        __asm__ __volatile__("mrs %0, tcr_el2" : "=r"(bsp_tcr));
        __asm__ __volatile__("mrs %0, mair_el2" : "=r"(bsp_mair));
        __asm__ __volatile__("mrs %0, sctlr_el2" : "=r"(bsp_sctlr));
        __asm__ __volatile__("mrs %0, hcr_el2" : "=r"(bsp_hcr));
    }

    /* At EL2 always use SMC (HVC at EL2 traps to self); at EL1 follow ACPI FADT/FDT method or default HVC */
    const int use_smc = (el == 2ull) || (b->arm64.psci_conduit == BM_PSCI_CONDUIT_SMC);
    const uint64_t entry_phys = (uint64_t)(uintptr_t)bm_arm64_ap_trampoline;

    uint32_t ap_mem_idx = 0u;
    for (uint32_t i = 0; i < b->arm64.n_cpus && g_arm_n_online < BM_MAX_CPUS; ++i) {
        const uint64_t target_mpidr = b->arm64.mpidrs[i] & A64_MPIDR_AFF_MASK;
        if (target_mpidr == bsp_mpidr) {
            continue;
        }
        if (ap_mem_idx >= b->n_ap_mem) {
            break;
        }

        const uint32_t widx = g_arm_n_online;
        const struct bm_ap_mem * am = &b->ap_mem[ap_mem_idx++];

        struct bm_arm64_ap_launch * lch = &g_arm_launches[widx];
        lch->ttbr0 = bsp_ttbr0;
        lch->tcr = bsp_tcr;
        lch->mair = bsp_mair;
        lch->sctlr = bsp_sctlr;
        lch->stack_top = am->stack_top;
        lch->hcr_el2 = bsp_hcr;
        lch->mpidr = target_mpidr;
        lch->worker_idx = widx;
        lch->el = (uint32_t)el;

        g_arm_workers[widx].mpidr = target_mpidr;
        g_arm_workers[widx].worker_idx = widx;
        __atomic_store_n(&g_arm_workers[widx].online, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_arm_workers[widx].admitted, 0u, __ATOMIC_RELEASE);

        /* Clean launch descriptor to PoC because waking AP reads it with MMU/cache off */
        a64_dcache_clean_range(lch, sizeof(*lch));

        const int64_t psci_rc = use_smc
            ? bm_psci_cpu_on_smc(target_mpidr, entry_phys, (uint64_t)(uintptr_t)lch)
            : bm_psci_cpu_on_hvc(target_mpidr, entry_phys, (uint64_t)(uintptr_t)lch);

        if (psci_rc != 0) {
            __atomic_store_n(&g_arm_workers[widx].admitted, 2u, __ATOMIC_RELEASE);
            continue;
        }

        int ready = 0;
        for (uint32_t t = 0; t < 2000u; ++t) {
            if (__atomic_load_n(&g_arm_workers[widx].online, __ATOMIC_ACQUIRE) != 0u) {
                ready = 1;
                break;
            }
            a64_delay_us(500u);
        }

        if (ready && g_arm_workers[widx].pat_ok && g_arm_workers[widx].simd_ok) {
            __atomic_store_n(&g_arm_workers[widx].admitted, 1u, __ATOMIC_RELEASE);
            ++g_arm_n_online;
        } else {
            /* Permanently reject late-waking AP and stop allocating further slots */
            __atomic_store_n(&g_arm_workers[widx].admitted, 2u, __ATOMIC_RELEASE);
            break;
        }
    }

    for (uint32_t w = 0u; w < g_arm_n_online; ++w) {
        if (!g_arm_workers[w].pat_ok) {
            g_arm_all_pat_ok = 0u;
        }
    }
    return g_arm_n_online;
}

uint32_t bm_smp_num_cores(void) {
    return g_arm_n_online;
}

uint32_t bm_smp_pat_ok(void) {
    return g_arm_all_pat_ok;
}

uint64_t bm_smp_worker_rows(uint32_t worker_idx) {
    if (worker_idx >= BM_MAX_CPUS) {
        return 0ull;
    }
    return g_arm_workers[worker_idx].rows_done;
}

void bm_smp_reset_stats(void) {
    for (uint32_t i = 0u; i < BM_MAX_CPUS; ++i) {
        g_arm_workers[i].rows_done = 0ull;
    }
}

void bm_smp_parallel_for(uint32_t lo, uint32_t hi, bm_smp_fn fn, void * ctx) {
    if (!fn || lo >= hi) {
        return;
    }
    const uint32_t n = g_arm_n_online;
    if (n <= 1u || (hi - lo) < 2u) {
        fn(ctx, lo, hi, 0u);
        g_arm_workers[0].rows_done += (uint64_t)(hi - lo);
        return;
    }

    g_arm_job.fn = fn;
    g_arm_job.ctx = ctx;
    g_arm_job.lo = lo;
    g_arm_job.hi = hi;
    g_arm_job.n_workers = n;

    const uint64_t next_gen = g_arm_job.gen + 1ull;
    __atomic_store_n(&g_arm_job.gen, next_gen, __ATOMIC_RELEASE);

    uint32_t bsp_lo = 0u;
    uint32_t bsp_hi = 0u;
    bm_smp_partition(lo, hi, 0u, n, &bsp_lo, &bsp_hi);
    if (bsp_lo < bsp_hi) {
        fn(ctx, bsp_lo, bsp_hi, 0u);
        g_arm_workers[0].rows_done += (uint64_t)(bsp_hi - bsp_lo);
    }

    for (uint32_t w = 1u; w < n; ++w) {
        uint64_t spins = 0ull;
        while (__atomic_load_n(&g_arm_workers[w].done_gen, __ATOMIC_ACQUIRE) != next_gen) {
            a64_yield();
            if (++spins > 2000000000ull) {
                bm_uart_puts("BM1 ERROR stage=smp_barrier code=BM_ERR_SMP\n");
#ifdef BM_CI
                bm_ci_exit(0x21u);
#endif
                bm_halt_forever();
            }
        }
    }
}
