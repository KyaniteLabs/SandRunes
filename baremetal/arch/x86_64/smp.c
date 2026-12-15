#include "bm.h"

#define MSR_IA32_APIC_BASE 0x0000001Bu
#define LAPIC_REG_ID       0x020u
#define LAPIC_REG_SVR      0x0F0u
#define LAPIC_REG_ICR_LO   0x300u
#define LAPIC_REG_ICR_HI   0x310u

extern const uint8_t bm_ap_trampoline_start[];
extern const uint8_t bm_ap_trampoline_pm32[];
extern const uint8_t bm_ap_trampoline_lm64[];
extern const uint8_t bm_ap_trampoline_end[];

void bm_ap_load_sys_tables(uint64_t tbl_phys);
void bm_setup_sys_tables_at(uint64_t tbl_phys, uint64_t ist_top);

struct bm_ap_handoff {
    uint64_t stack_top;
    uint64_t launch_ptr;
};

struct bm_ap_launch {
    uint64_t sys_tables_phys;
    uint32_t worker_idx;
    uint32_t required_simd;
    uint32_t apic_id;
    uint32_t pad;
};

struct __attribute__((aligned(64))) bm_smp_worker {
    uint32_t online;
    uint32_t admitted;
    uint32_t pat_ok;
    uint32_t simd_ok;
    uint64_t done_gen;
    uint64_t rows_done;
    uint32_t apic_id;
    uint32_t worker_idx;
    uint8_t  pad[24];
};

struct __attribute__((aligned(64))) bm_smp_job {
    uint64_t gen;
    bm_smp_fn fn;
    void * ctx;
    uint32_t lo;
    uint32_t hi;
    uint32_t n_workers;
    uint32_t pad0;
    uint8_t  pad1[24];
};

_Static_assert(sizeof(struct bm_smp_worker) == 64, "bm_smp_worker cache line");
_Static_assert(sizeof(struct bm_smp_job) == 64, "bm_smp_job cache line");

static struct bm_ap_handoff g_ap_handoff;
static struct bm_ap_launch g_ap_launches[BM_MAX_CPUS];
static struct bm_smp_worker g_workers[BM_MAX_CPUS];
static struct bm_smp_job g_job;
static uint32_t g_n_online = 1u;
static uint32_t g_all_pat_ok = 1u;

static inline uint8_t inb_port(uint16_t port) {
    uint8_t v = 0u;
    __asm__ __volatile__("inb %1, %0" : "=a"(v) : "Nd"(port));
    return v;
}

static inline void outb_port(uint16_t port, uint8_t v) {
    __asm__ __volatile__("outb %0, %1" : : "a"(v), "Nd"(port));
}

static inline uint64_t rdmsr_apic(uint32_t msr) {
    uint32_t lo = 0u, hi = 0u;
    __asm__ __volatile__("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline void cpu_pause(void) {
    __asm__ __volatile__("pause" ::: "memory");
}

static inline uint32_t lapic_read(volatile uint32_t * lapic, uint32_t reg_off) {
    return lapic[reg_off / 4u];
}

static inline void lapic_write(volatile uint32_t * lapic, uint32_t reg_off, uint32_t val) {
    lapic[reg_off / 4u] = val;
    (void)lapic[LAPIC_REG_ID / 4u]; /* flush posted write */
}

static void pit_delay_us(uint32_t us) {
    while (us > 0u) {
        uint32_t chunk = (us > 20000u) ? 20000u : us;
        us -= chunk;
        uint32_t ticks = (uint32_t)(((uint64_t)chunk * 1193182ull + 999999ull) / 1000000ull);
        if (ticks < 1u) ticks = 1u;
        if (ticks > 65535u) ticks = 65535u;

        uint8_t ctrl = inb_port(0x61u);
        ctrl = (uint8_t)((ctrl & ~0x02u) | 0x01u); /* gate high, speaker disabled */
        outb_port(0x61u, ctrl);

        outb_port(0x43u, 0xB0u); /* PIT ch2, lobyte/hibyte, mode 0 */
        outb_port(0x42u, (uint8_t)(ticks & 0xFFu));
        outb_port(0x42u, (uint8_t)((ticks >> 8) & 0xFFu));

        for (uint32_t spin = 0u; spin < 20000000u; ++spin) {
            if ((inb_port(0x61u) & 0x20u) != 0u) {
                break;
            }
            cpu_pause();
        }
    }
}

static void lapic_wait_icr_idle(volatile uint32_t * lapic) {
    for (uint32_t spin = 0u; spin < 1000000u; ++spin) {
        if ((lapic_read(lapic, LAPIC_REG_ICR_LO) & (1u << 12)) == 0u) {
            return;
        }
        cpu_pause();
    }
}

_Noreturn void bm_ap_entry64(struct bm_ap_launch * launch) {
    if (!launch || launch->worker_idx == 0u || launch->worker_idx >= BM_MAX_CPUS) {
        bm_halt_forever();
    }

    bm_ap_load_sys_tables(launch->sys_tables_phys);

    uint64_t ap_pat = 0ull;
    int pat_rc = bm_cpu_init_pat(&ap_pat);
    uint32_t ap_feats = bm_cpu_init_simd();

    struct bm_smp_worker * w = &g_workers[launch->worker_idx];
    w->pat_ok = (pat_rc == BM_OK) ? 1u : 0u;
    w->simd_ok = ((ap_feats & launch->required_simd) == launch->required_simd) ? 1u : 0u;

    if (!w->pat_ok || !w->simd_ok) {
        bm_halt_forever();
    }

    __atomic_store_n(&w->online, 1u, __ATOMIC_RELEASE);

    /* Wait for explicit admission decision; late or rejected AP stays parked */
    uint32_t adm = 0u;
    while ((adm = __atomic_load_n(&w->admitted, __ATOMIC_ACQUIRE)) == 0u) {
        cpu_pause();
    }
    if (adm != 1u) {
        bm_halt_forever();
    }

    uint64_t local_gen = 0ull;
    const uint32_t widx = launch->worker_idx;
    for (;;) {
        uint64_t cur_gen = 0ull;
        while ((cur_gen = __atomic_load_n(&g_job.gen, __ATOMIC_ACQUIRE)) == local_gen) {
            cpu_pause();
        }
        local_gen = cur_gen;

        uint32_t w_lo = 0u;
        uint32_t w_hi = 0u;
        bm_smp_partition(g_job.lo, g_job.hi, widx, g_job.n_workers, &w_lo, &w_hi);
        if (w_lo < w_hi && g_job.fn) {
            g_job.fn(g_job.ctx, w_lo, w_hi, widx);
            w->rows_done += (uint64_t)(w_hi - w_lo);
        }
        __atomic_store_n(&w->done_gen, local_gen, __ATOMIC_RELEASE);
    }
}

int bm_smp_prepare_trampoline(const struct bm_boot * b) {
    if (!b || !b->smp_enabled) {
        return BM_ERR_SMP;
    }
    if (b->trampoline_phys == 0ull || b->trampoline_phys >= 0x100000ull ||
        (b->trampoline_phys & 0xFFFull) != 0ull) {
        return BM_ERR_SMP;
    }
    if (b->cr3_phys == 0ull || b->cr3_phys >= 0x100000000ull ||
        (b->cr3_phys & 0xFFFull) != 0ull) {
        return BM_ERR_SMP;
    }
    const size_t code_len = (size_t)(bm_ap_trampoline_end - bm_ap_trampoline_start);
    const size_t pm32_off = (size_t)(bm_ap_trampoline_pm32 - bm_ap_trampoline_start);
    const size_t lm64_off = (size_t)(bm_ap_trampoline_lm64 - bm_ap_trampoline_start);
    if (code_len == 0u || code_len > 0x200u || pm32_off >= code_len || lm64_off >= code_len) {
        return BM_ERR_SMP;
    }

    uint8_t * page = (uint8_t *)(uintptr_t)b->trampoline_phys;
    bm_memset(page, 0, BM_PAGE_SIZE);
    bm_memcpy(page, bm_ap_trampoline_start, code_len);

    uint32_t cr3_32 = (uint32_t)b->cr3_phys;
    uint32_t base32 = (uint32_t)b->trampoline_phys;
    uint64_t entry64 = (uint64_t)(uintptr_t)bm_ap_entry64;
    uint64_t handoff_addr = (uint64_t)(uintptr_t)&g_ap_handoff;

    bm_memcpy(page + 0x200u, &cr3_32, 4u);
    bm_memcpy(page + 0x204u, &base32, 4u);
    bm_memcpy(page + 0x208u, &entry64, 8u);
    bm_memcpy(page + 0x218u, &handoff_addr, 8u);

    /* Temporary GDT at 0x220: null, 32-bit code (0x08), 64-bit code (0x10), data (0x18) */
    uint64_t tmp_gdt[4] = {
        0x0000000000000000ull,
        0x00CF9A000000FFFFull,
        0x00AF9A000000FFFFull,
        0x00CF92000000FFFFull
    };
    bm_memcpy(page + 0x220u, tmp_gdt, sizeof(tmp_gdt));

    /* 6-byte GDTR at 0x240 */
    uint16_t gdtr_lim = (uint16_t)(sizeof(tmp_gdt) - 1u);
    uint32_t gdtr_base = base32 + 0x220u;
    bm_memcpy(page + 0x240u, &gdtr_lim, 2u);
    bm_memcpy(page + 0x242u, &gdtr_base, 4u);

    /* 6-byte far ptr to pm32 at 0x248 */
    uint32_t pm32_addr = base32 + (uint32_t)pm32_off;
    uint16_t pm32_sel = 0x08u;
    bm_memcpy(page + 0x248u, &pm32_addr, 4u);
    bm_memcpy(page + 0x24Cu, &pm32_sel, 2u);

    /* 6-byte far ptr to lm64 at 0x250 */
    uint32_t lm64_addr = base32 + (uint32_t)lm64_off;
    uint16_t lm64_sel = 0x10u;
    bm_memcpy(page + 0x250u, &lm64_addr, 4u);
    bm_memcpy(page + 0x254u, &lm64_sel, 2u);

    /* Prepare per-AP GDT/TSS/IDT tables in RW RAM before CR3 switch */
    for (uint32_t i = 0; i < b->n_ap_mem && i < BM_MAX_CPUS; ++i) {
        bm_setup_sys_tables_at(b->ap_mem[i].sys_tables_phys, b->ap_mem[i].ist_top);
    }
    return BM_OK;
}

uint32_t bm_smp_init(const struct bm_boot * b) {
    bm_memset(g_workers, 0, sizeof(g_workers));
    bm_memset(&g_job, 0, sizeof(g_job));
    g_n_online = 1u;
    g_all_pat_ok = 1u;

    g_workers[0].online = 1u;
    g_workers[0].admitted = 1u;
    g_workers[0].pat_ok = 1u;
    g_workers[0].simd_ok = 1u;
    g_workers[0].worker_idx = 0u;

    if (!b || !b->smp_enabled || !b->madt.madt_found || b->madt.n_cpus <= 1u ||
        b->trampoline_phys == 0ull || b->trampoline_phys >= 0x100000ull ||
        (b->trampoline_phys & 0xFFFull) != 0ull ||
        b->madt.lapic_phys == 0ull || (b->madt.lapic_phys & 0xFFFull) != 0ull ||
        b->n_ap_mem == 0u) {
        return 1u;
    }

    /* Check IA32_APIC_BASE MSR: refuse x2APIC cleanly (fall back to 1 core) */
    uint64_t apic_base_msr = rdmsr_apic(MSR_IA32_APIC_BASE);
    if ((apic_base_msr & (1ull << 11)) == 0ull || (apic_base_msr & (1ull << 10)) != 0ull) {
        return 1u;
    }

    volatile uint32_t * lapic = (volatile uint32_t *)(uintptr_t)b->madt.lapic_phys;
    /* Enable BSP LAPIC via Spurious Interrupt Vector Register */
    lapic_write(lapic, LAPIC_REG_SVR, lapic_read(lapic, LAPIC_REG_SVR) | 0x1FFu);

    const uint32_t bsp_apic_id = (lapic_read(lapic, LAPIC_REG_ID) >> 24) & 0xFFu;
    g_workers[0].apic_id = bsp_apic_id;

    const uint32_t sipi_vec = (uint32_t)((b->trampoline_phys >> 12) & 0xFFu);
    const uint32_t req_simd = b->cpu_features & (BM_CPU_SSE2 | BM_CPU_AVX2 | BM_CPU_FMA);

    uint32_t ap_mem_idx = 0u;
    for (uint32_t i = 0; i < b->madt.n_cpus && g_n_online < BM_MAX_CPUS; ++i) {
        const uint32_t apic_id = b->madt.apic_ids[i];
        if (apic_id == bsp_apic_id) {
            continue;
        }
        if (ap_mem_idx >= b->n_ap_mem) {
            break;
        }

        const uint32_t widx = g_n_online;
        const struct bm_ap_mem * am = &b->ap_mem[ap_mem_idx++];

        struct bm_ap_launch * lch = &g_ap_launches[widx];
        lch->sys_tables_phys = am->sys_tables_phys;
        lch->worker_idx = widx;
        lch->required_simd = req_simd;
        lch->apic_id = apic_id;
        lch->pad = 0u;

        g_workers[widx].apic_id = apic_id;
        g_workers[widx].worker_idx = widx;
        __atomic_store_n(&g_workers[widx].online, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_workers[widx].admitted, 0u, __ATOMIC_RELEASE);

        g_ap_handoff.stack_top = am->stack_top;
        g_ap_handoff.launch_ptr = (uint64_t)(uintptr_t)lch;
        __asm__ __volatile__("mfence" ::: "memory");

        /* Send INIT IPI (assert) */
        lapic_wait_icr_idle(lapic);
        lapic_write(lapic, LAPIC_REG_ICR_HI, apic_id << 24);
        lapic_write(lapic, LAPIC_REG_ICR_LO, 0x00004500u);
        lapic_wait_icr_idle(lapic);
        pit_delay_us(10000u); /* 10 ms architectural INIT delay */

        /* Send SIPI #1 */
        lapic_wait_icr_idle(lapic);
        lapic_write(lapic, LAPIC_REG_ICR_HI, apic_id << 24);
        lapic_write(lapic, LAPIC_REG_ICR_LO, 0x00004600u | sipi_vec);
        lapic_wait_icr_idle(lapic);

        int ready = 0;
        for (uint32_t t = 0; t < 20u; ++t) {
            if (__atomic_load_n(&g_workers[widx].online, __ATOMIC_ACQUIRE) != 0u) {
                ready = 1;
                break;
            }
            pit_delay_us(200u);
        }

        if (!ready) {
            /* Send SIPI #2 */
            lapic_wait_icr_idle(lapic);
            lapic_write(lapic, LAPIC_REG_ICR_HI, apic_id << 24);
            lapic_write(lapic, LAPIC_REG_ICR_LO, 0x00004600u | sipi_vec);
            lapic_wait_icr_idle(lapic);

            for (uint32_t t = 0; t < 100u; ++t) {
                if (__atomic_load_n(&g_workers[widx].online, __ATOMIC_ACQUIRE) != 0u) {
                    ready = 1;
                    break;
                }
                pit_delay_us(500u);
            }
        }

        if (ready && g_workers[widx].pat_ok && g_workers[widx].simd_ok) {
            __atomic_store_n(&g_workers[widx].admitted, 1u, __ATOMIC_RELEASE);
            ++g_n_online;
        } else {
            /* Reject permanently and halt further AP bring-up so g_ap_handoff,
             * g_ap_launches[widx], g_workers[widx].admitted=2, and ap_mem are never
             * overwritten or reused while a late-waking AP could still enter. */
            __atomic_store_n(&g_workers[widx].admitted, 2u, __ATOMIC_RELEASE);
            break;
        }
    }

    for (uint32_t w = 0; w < g_n_online; ++w) {
        if (!g_workers[w].pat_ok) {
            g_all_pat_ok = 0u;
        }
    }
    return g_n_online;
}

uint32_t bm_smp_num_cores(void) {
    return g_n_online;
}

uint32_t bm_smp_pat_ok(void) {
    return g_all_pat_ok;
}

uint64_t bm_smp_worker_rows(uint32_t worker_idx) {
    if (worker_idx >= BM_MAX_CPUS) {
        return 0ull;
    }
    return g_workers[worker_idx].rows_done;
}

void bm_smp_reset_stats(void) {
    for (uint32_t i = 0; i < BM_MAX_CPUS; ++i) {
        g_workers[i].rows_done = 0ull;
    }
}

void bm_smp_parallel_for(uint32_t lo, uint32_t hi, bm_smp_fn fn, void * ctx) {
    if (!fn || lo >= hi) {
        return;
    }
    const uint32_t n = g_n_online;
    if (n <= 1u || (hi - lo) < 2u) {
        fn(ctx, lo, hi, 0u);
        g_workers[0].rows_done += (uint64_t)(hi - lo);
        return;
    }

    g_job.fn = fn;
    g_job.ctx = ctx;
    g_job.lo = lo;
    g_job.hi = hi;
    g_job.n_workers = n;

    const uint64_t next_gen = g_job.gen + 1ull;
    __atomic_store_n(&g_job.gen, next_gen, __ATOMIC_RELEASE);

    /* BSP executes worker 0's disjoint slice concurrently */
    uint32_t bsp_lo = 0u;
    uint32_t bsp_hi = 0u;
    bm_smp_partition(lo, hi, 0u, n, &bsp_lo, &bsp_hi);
    if (bsp_lo < bsp_hi) {
        fn(ctx, bsp_lo, bsp_hi, 0u);
        g_workers[0].rows_done += (uint64_t)(bsp_hi - bsp_lo);
    }

    /* Wait for all admitted APs with bounded timeout; never reassign rows */
    for (uint32_t w = 1u; w < n; ++w) {
        uint64_t spins = 0ull;
        while (__atomic_load_n(&g_workers[w].done_gen, __ATOMIC_ACQUIRE) != next_gen) {
            cpu_pause();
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
