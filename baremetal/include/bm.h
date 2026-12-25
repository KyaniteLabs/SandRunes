#ifndef SANDRUNE_BM_H
#define SANDRUNE_BM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BM_BOOT_MAGIC 0x424d5631u
#define BM_BOOT_VERSION 1u

#define BM_PAGE_SIZE 4096ull
#define BM_LARGE_PAGE_SIZE (2ull * 1024ull * 1024ull)

enum bm_err {
    BM_OK = 0,
    BM_ERR_ARG = -1,
    BM_ERR_IO = -2,
    BM_ERR_TRUNCATED = -3,
    BM_ERR_HASH = -4,
    BM_ERR_GGUF = -5,
    BM_ERR_SHAPE = -6,
    BM_ERR_TYPE = -7,
    BM_ERR_CTX = -8,
    BM_ERR_OOM = -9,
    BM_ERR_GOP = -10,
    BM_ERR_EBS = -11,
    BM_ERR_MMU = -12,
    BM_ERR_SERIAL = -13,
    BM_ERR_SMP = -14,
    BM_ERR_PCI = -15,
    BM_ERR_GPU = -16
};

enum bm_pix_fmt {
    BM_PIX_RGBX = 0,
    BM_PIX_BGRX = 1
};

enum bm_cpu_feat {
    BM_CPU_SSE2    = 1u << 0,
    BM_CPU_AVX2    = 1u << 1,
    BM_CPU_FMA     = 1u << 2,
    BM_CPU_F16C    = 1u << 3,
    BM_CPU_NEON    = 1u << 4,
    BM_CPU_DOTPROD = 1u << 5,
    BM_CPU_I8MM    = 1u << 6
};

#define BM_MAX_CPUS 16u

struct bm_madt_info {
    uint64_t lapic_phys;
    uint32_t n_cpus;
    uint32_t madt_found;
    uint8_t  apic_ids[BM_MAX_CPUS];
};

#define BM_UART_SRC_DEFAULT 0u
#define BM_UART_SRC_SPCR    1u
#define BM_UART_SRC_FDT     2u

#define BM_PSCI_CONDUIT_AUTO 0u
#define BM_PSCI_CONDUIT_HVC  1u
#define BM_PSCI_CONDUIT_SMC  2u
#define BM_PSCI_CONDUIT_NONE 3u

#define BM_TOPO_SRC_NONE 0u
#define BM_TOPO_SRC_ACPI 1u
#define BM_TOPO_SRC_FDT  2u

struct bm_arm64_topo {
    uint64_t uart_phys;
    uint64_t mpidrs[BM_MAX_CPUS];
    uint32_t n_cpus;
    uint32_t uart_src;
    uint32_t psci_conduit;
    uint32_t topo_src;
};

#define BM_MAX_MCFG_ENTRIES 4u

struct bm_mcfg_entry {
    uint64_t base_addr;
    uint16_t segment;
    uint8_t  start_bus;
    uint8_t  end_bus;
    uint32_t reserved;
};

struct bm_mcfg_info {
    uint32_t mcfg_found;
    uint32_t n_entries;
    uint32_t ecam_mapped;
    uint8_t  ecam_mapped_start_bus;
    uint8_t  ecam_mapped_end_bus;
    uint16_t ecam_pad;
    struct bm_mcfg_entry entries[BM_MAX_MCFG_ENTRIES];
};

enum bm_fw_load_status {
    BM_FW_MISSING  = 0,
    BM_FW_LOADED   = 1,
    BM_FW_EMPTY    = 2,
    BM_FW_OVERSIZE = 3,
    BM_FW_OOM      = 4,
    BM_FW_IO_ERR   = 5
};

struct bm_ap_mem {
    uint64_t stack_guard_phys;
    uint64_t stack_base_phys;
    uint64_t stack_top;
    uint64_t ist_guard_phys;
    uint64_t ist_base_phys;
    uint64_t ist_top;
    uint64_t sys_tables_phys;
    uint32_t apic_id;
    uint32_t pad;
};

struct bm_span {
    const uint8_t * data;
    size_t size;
};

struct bm_arena {
    uint8_t * base;
    size_t size;
    size_t used;
};

struct bm_gop_info {
    uint64_t fb_phys;
    uint64_t fb_size;
    uint32_t width;
    uint32_t height;
    uint32_t pixels_per_scanline;
    uint32_t pixel_format;
};

struct bm_mem_map_info {
    uint64_t map_phys;
    uint64_t map_size;
    uint64_t desc_size;
    uint32_t desc_version;
    uint32_t map_key;
};

#define BM_MAX_PE_SECTIONS 16u
#define BM_SEC_RX    1u
#define BM_SEC_RO_NX 2u
#define BM_SEC_RW_NX 3u

struct bm_pe_section {
    uint64_t start;
    uint64_t end;
    uint32_t perm;
    uint32_t pad;
};

struct bm_boot {
    uint32_t magic;
    uint32_t version;
    uint64_t image_base;
    uint64_t image_size;
    uint64_t text_start;
    uint64_t text_end;
    uint64_t rodata_start;
    uint64_t rodata_end;
    uint64_t data_start;
    uint64_t data_end;
    const void * reloc_self;
    uint64_t model_phys;
    uint64_t model_size;
    uint64_t run_phys;
    uint64_t run_size;
    uint64_t arena_phys;
    uint64_t arena_size;
    uint64_t pt_phys;
    uint64_t pt_pages;
    uint64_t stack_guard_phys;
    uint64_t stack_base_phys;
    uint64_t stack_top;
    uint64_t ist_guard_phys;
    uint64_t ist_base_phys;
    uint64_t ist_top;
    uint64_t gdt_tss_idt_phys;
    uint64_t cr3_phys;
    uint64_t large_leaf_test_phys;
    uint64_t large_leaf_test_size;
    struct bm_gop_info gop;
    struct bm_mem_map_info memmap;
    uint32_t cpu_features;
    uint32_t pat_wb_idx;
    uint32_t pat_uc_idx;
    uint32_t pat_wc_idx;
    uint64_t pat_msr;
    uint8_t model_sha256[32];
    uint32_t ebs_retries;
    uint32_t map_ok;
    uint32_t ci_mode;
    uint32_t num_sections;
    struct bm_pe_section sections[BM_MAX_PE_SECTIONS];
    uint64_t rsdp_phys;
    uint64_t trampoline_phys;
    struct bm_madt_info madt;
    uint32_t n_ap_mem;
    uint32_t smp_enabled;
    struct bm_ap_mem ap_mem[BM_MAX_CPUS];
    uint64_t fdt_phys;
    uint64_t pt_pages_used;
    struct bm_arm64_topo arm64;
    struct bm_mcfg_info mcfg;
    uint64_t gpu_fw_phys;
    uint64_t gpu_fw_size;
    uint8_t  gpu_fw_sha256[32];
    uint32_t gpu_fw_present;
    uint32_t gpu_fw_status;
    uint32_t target_steamdeck;
    uint32_t boot_pad;
};

_Static_assert(sizeof(struct bm_gop_info) == 32, "bm_gop_info layout");
_Static_assert(sizeof(struct bm_mem_map_info) == 32, "bm_mem_map_info layout");
_Static_assert((sizeof(struct bm_boot) % 8u) == 0u, "bm_boot alignment");
_Static_assert(sizeof(struct bm_madt_info) == 32, "bm_madt_info layout");
_Static_assert(sizeof(struct bm_ap_mem) == 64, "bm_ap_mem layout");
_Static_assert(sizeof(struct bm_arm64_topo) == 152, "bm_arm64_topo layout");
_Static_assert(sizeof(struct bm_mcfg_entry) == 16, "bm_mcfg_entry layout");
_Static_assert(sizeof(struct bm_mcfg_info) == 80, "bm_mcfg_info layout");

struct bm_trap_frame {
    uint64_t rax;
    uint64_t rbx;
    uint64_t rcx;
    uint64_t rdx;
    uint64_t rsi;
    uint64_t rdi;
    uint64_t rbp;
    uint64_t r8;
    uint64_t r9;
    uint64_t r10;
    uint64_t r11;
    uint64_t r12;
    uint64_t r13;
    uint64_t r14;
    uint64_t r15;
    uint64_t vector;
    uint64_t err_code;
    uint64_t rip;
    union {
        uint64_t cs;
        uint64_t far;
    };
    uint64_t rflags;
    uint64_t rsp;
    uint64_t ss;
};

static inline uint16_t bm_read_le16(const uint8_t * p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t bm_read_le32(const uint8_t * p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t bm_read_le64(const uint8_t * p) {
    return (uint64_t)bm_read_le32(p) | ((uint64_t)bm_read_le32(p + 4u) << 32);
}

static inline uint32_t bm_read_be32(const uint8_t * p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline uint64_t bm_read_be64(const uint8_t * p) {
    return ((uint64_t)bm_read_be32(p) << 32) | (uint64_t)bm_read_be32(p + 4u);
}

static inline uint8_t bm_acpi_sum(const uint8_t * p, size_t n) {
    uint8_t s = 0u;
    for (size_t i = 0; i < n; ++i) {
        s = (uint8_t)(s + p[i]);
    }
    return s;
}

static inline uint32_t bm_crc32_update(uint32_t crc, const uint8_t * data, size_t n) {
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xedb88320u & mask);
        }
    }
    return ~crc;
}

/* Memory & overflow helpers */
void * bm_memcpy(void * dst, const void * src, size_t n);
void * bm_memmove(void * dst, const void * src, size_t n);
void * bm_memset(void * dst, int val, size_t n);
int bm_memcmp(const void * a, const void * b, size_t n);
size_t bm_strlen(const char * s);
int bm_streq(const char * a, const char * b);
int bm_checked_add_u64(uint64_t a, uint64_t b, uint64_t * out);
int bm_checked_mul_u64(uint64_t a, uint64_t b, uint64_t * out);
int bm_checked_add_sz(size_t a, size_t b, size_t * out);
int bm_checked_mul_sz(size_t a, size_t b, size_t * out);
void * bm_arena_alloc(struct bm_arena * a, size_t bytes, size_t align);
const char * bm_err_name(int err);

/* SHA-256 */
void bm_sha256(const uint8_t * data, size_t len, uint8_t out[32]);

/* Bounded freestanding math */
float bm_sqrtf(float x);
float bm_expf(float x);
float bm_logf(float x);
void bm_sincosf(float x, float * out_s, float * out_c);

/* Architecture / UART / CPU / Paging */
void bm_uart_set_base(uint64_t phys_base);
uint64_t bm_uart_get_base(void);
void bm_uart_init(void);
void bm_uart_putc(char c);
void bm_uart_write(const char * s, size_t n);
void bm_uart_puts(const char * s);
void bm_uart_put_u64(uint64_t v);
void bm_uart_put_hex(uint64_t v);
void bm_uart_put_hex32(uint32_t v);
#ifdef BM_CI
_Noreturn void bm_ci_exit(uint32_t code);
#endif
_Noreturn void bm_halt_forever(void);

uint32_t bm_cpu_init_simd(void);
int bm_cpu_init_pat(uint64_t * out_pat);
int bm_cpu_verify_priv_and_state(const struct bm_boot * b);
int bm_paging_build_and_verify(struct bm_boot * b);
int bm_paging_map_mmio_uc(struct bm_boot * b, uint64_t phys, uint64_t size);
uint64_t bm_read_cycles(void);

/* ACPI MADT + SMP multi-core execution */
typedef void (*bm_smp_fn)(void * ctx, uint32_t lo, uint32_t hi, uint32_t worker_idx);

void bm_smp_partition(
    uint32_t lo,
    uint32_t hi,
    uint32_t worker_idx,
    uint32_t n_workers,
    uint32_t * out_lo,
    uint32_t * out_hi);

int bm_acpi_parse_madt(const uint8_t * madt, size_t len, struct bm_madt_info * out);
int bm_acpi_discover_madt(uint64_t rsdp_phys, struct bm_madt_info * out);

/* ARM64 ACPI MADT GICC + SPCR + FADT PSCI + FDT topology & UART discovery */
int bm_acpi_parse_madt_gicc(const uint8_t * madt, size_t len, uint64_t out_mpidrs[BM_MAX_CPUS], uint32_t * out_n_cpus);
int bm_acpi_parse_spcr(const uint8_t * spcr, size_t len, uint64_t * out_uart_phys);
int bm_acpi_parse_fadt_psci(const uint8_t * fadt, size_t len, uint32_t * out_conduit);
int bm_fdt_parse_topology(const uint8_t * fdt, size_t max_len, struct bm_arm64_topo * out);
int bm_arm64_discover_topology(uint64_t rsdp_phys, uint64_t fdt_phys, struct bm_arm64_topo * out);

/* x86-64 ACPI MCFG + PCIe ECAM */
int bm_acpi_parse_mcfg(const uint8_t * mcfg, size_t len, struct bm_mcfg_info * out);
int bm_acpi_discover_mcfg(uint64_t rsdp_phys, struct bm_mcfg_info * out);

uint32_t bm_smp_init(const struct bm_boot * b);
uint32_t bm_smp_num_cores(void);
uint32_t bm_smp_pat_ok(void);
uint64_t bm_smp_worker_rows(uint32_t worker_idx);
void bm_smp_reset_stats(void);
void bm_smp_parallel_for(uint32_t lo, uint32_t hi, bm_smp_fn fn, void * ctx);

_Noreturn void bm_enter(struct bm_boot * b);
_Noreturn void bm_trap(struct bm_trap_frame * f);
_Noreturn void bm_main(struct bm_boot * b);

/* Linear framebuffer console */
struct bm_console {
    volatile uint32_t * fb;
    uint32_t width;
    uint32_t height;
    uint32_t ppsl;
    uint32_t pixel_format;
    uint64_t fb_size;
    uint32_t cols;
    uint32_t rows;
    uint32_t cx;
    uint32_t cy;
    uint32_t fg;
    uint32_t bg;
};

int bm_console_init(struct bm_console * con, const struct bm_gop_info * gop);
void bm_console_clear(struct bm_console * con);
void bm_console_putc(struct bm_console * con, char c);
void bm_console_puts(struct bm_console * con, const char * s);
uint32_t bm_console_region_digest(const struct bm_console * con, uint32_t x, uint32_t y, uint32_t w, uint32_t h);
void bm_console_render_digest_test(struct bm_console * con);

#ifdef __cplusplus
}
#endif

#endif
