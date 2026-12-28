#include "bm.h"
#include "efi.h"
#include "model.h"
#include "../gpu/gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int bm_paging_test_is_uc_rw_nx(uint64_t cr3_phys, uint64_t addr, uint32_t uc_idx);
extern void bm_pci_test_set_drop_cmd_write(int drop);

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); return 0; } } while (0)
#define ALEN(a) (sizeof(a) / sizeof((a)[0]))

static void wr16(uint8_t * p, uint16_t v) { memcpy(p, &v, 2); }
static void wr32(uint8_t * p, uint32_t v) { memcpy(p, &v, 4); }
static void wr64(uint8_t * p, uint64_t v) { memcpy(p, &v, 8); }
static void wr_be32(uint8_t * p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static void set_boot_fw(struct bm_boot * b, const uint8_t * fw, size_t fw_len) {
    b->gpu_fw_present = 1u;
    b->gpu_fw_status = BM_FW_LOADED;
    b->gpu_fw_phys = (uint64_t)(uintptr_t)fw;
    b->gpu_fw_size = fw_len;
    bm_sha256(fw, fw_len, b->gpu_fw_sha256);
}

static void init_acpi(uint8_t * tbl, const char sig[4], uint32_t len) {
    memset(tbl, 0, len);
    memcpy(tbl, sig, 4u);
    wr32(tbl + 4u, len);
}

static uint8_t fix_csum(uint8_t * tbl, size_t len) {
    tbl[9] = 0u;
    tbl[9] = (uint8_t)(0u - bm_acpi_sum(tbl, len));
    return tbl[9];
}

static int read_file_alloc(const char * path, uint8_t ** out_buf, size_t * out_len) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        return 0;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return 0;
    }
    long sz = ftell(f);
    rewind(f);
    uint8_t * buf = (sz >= 0) ? (uint8_t *)malloc((size_t)sz + 1u) : NULL;
    if (!buf || (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz)) {
        free(buf);
        fclose(f);
        return 0;
    }
    fclose(f);
    *out_buf = buf;
    *out_len = (size_t)sz;
    return 1;
}

static void write_srfw(uint8_t * dst, uint32_t ver, uint16_t ven, uint16_t did, uint32_t psz) {
    wr32(dst, BM_GPU_FW_MAGIC);
    wr32(dst + 4, ver);
    wr16(dst + 8, ven);
    wr16(dst + 10, did);
    wr32(dst + 12, psz);
    bm_sha256(dst + BM_GPU_FW_HDR_SIZE, psz, dst + 16);
}

static void make_ucode(uint8_t * buf, size_t len, uint32_t uver) {
    memset(buf, 0xA5, len);
    wr32(buf, (uint32_t)len);
    wr32(buf + 4, 64u);
    wr16(buf + 8, 2u);
    wr16(buf + 10, 0u);
    wr16(buf + 12, 10u);
    wr16(buf + 14, 3u);
    wr32(buf + 16, uver);
    wr32(buf + 20, (uint32_t)(len - 64u));
    wr32(buf + 24, 64u);
    wr32(buf + 28, 0u);
}

static void init_ecam_vg(uint8_t * bus, uint32_t dev, uint16_t cmd, uint16_t sts, uint32_t b0, uint32_t b2, uint32_t b5) {
    memset(bus, 0xFF, 1u << 20);
    uint8_t * d = bus + ((size_t)dev << 15);
    memset(d, 0, 256u);
    wr32(d, ((uint32_t)BM_PCI_DEV_VANGOGH << 16) | BM_PCI_VENDOR_AMD);
    wr16(d + 4, cmd);
    wr16(d + 6, sts);
    wr32(d + 8, 0x03u << 24);
    wr32(d + 0x10, b0);
    wr32(d + 0x14, 0u);
    wr32(d + 0x18, b2);
    wr32(d + 0x1C, 0u);
    wr32(d + 0x24, b5);
}

static void init_boot(struct bm_boot * b, uint8_t * pt, size_t npt, uint8_t * ecam, uint8_t bus, uint64_t fb) {
    memset(b, 0, sizeof(*b));
    b->map_ok = 1u;
    b->pat_uc_idx = 3u;
    b->pt_phys = (uint64_t)(uintptr_t)pt;
    b->pt_pages = npt;
    b->cr3_phys = (uint64_t)(uintptr_t)pt;
    b->pt_pages_used = 1ull;
    b->mcfg.mcfg_found = 1u;
    b->mcfg.ecam_mapped = 1u;
    b->mcfg.ecam_mapped_start_bus = bus;
    b->mcfg.ecam_mapped_end_bus = bus;
    b->mcfg.n_entries = 1u;
    b->mcfg.entries[0] = (struct bm_mcfg_entry){ (uint64_t)(uintptr_t)ecam - ((uint64_t)bus << 20), 0u, bus, bus, 0u };
    b->gop.fb_phys = fb;
    b->gop.fb_size = 1280ull * 800ull * 4ull;
}

static int pop_dw(bm_gpu_ring_t * r, uint32_t * out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (bm_gpu_ring_pop(r, &out[i]) != BM_OK) {
            return 0;
        }
    }
    return 1;
}

static int test_sha256_kat(void) {
    static const struct { const char * msg; uint8_t exp[32]; } kat[] = {
        { "", { 0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24,
                0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55 } },
        { "abc", { 0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
                   0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad } },
    };
    uint8_t digest[32];
    for (size_t i = 0; i < ALEN(kat); ++i) {
        bm_sha256((const uint8_t *)kat[i].msg, strlen(kat[i].msg), digest);
        CHECK(memcmp(digest, kat[i].exp, 32) == 0, "sha256 kat[%zu]", i);
    }
    return 1;
}

static int test_math_accuracy(void) {
    for (int i = -2000; i <= 2000; ++i) {
        float x = (float)i * 0.02f;
        float e_ref = expf(x);
        if (!isfinite(e_ref)) {
            continue;
        }
        float rel = fabsf(bm_expf(x) - e_ref) / (fabsf(e_ref) + 1e-30f);
        CHECK(rel <= 1e-5f, "expf(%g) rel=%g", x, rel);
        float s_bm = 0.0f, c_bm = 0.0f;
        bm_sincosf(x * 3.1f, &s_bm, &c_bm);
        CHECK(fabsf(s_bm - sinf(x * 3.1f)) <= 1e-5f && fabsf(c_bm - cosf(x * 3.1f)) <= 1e-5f, "sincosf(%g)", x * 3.1f);
    }
    for (int i = 1; i <= 1000; ++i) {
        float x = (float)i * 0.137f;
        float sq_ref = sqrtf(x);
        float lg_ref = logf(x);
        CHECK(fabsf(bm_sqrtf(x) - sq_ref) <= 1e-6f * sq_ref, "sqrtf(%g)", x);
        CHECK(fabsf(bm_logf(x) - lg_ref) <= 1e-5f * (fabsf(lg_ref) + 1.0f), "logf(%g)", x);
    }
    return 1;
}

static int test_quant_kernels(void) {
    const uint32_t k = 128u, kk = 512u;
    float a_f32[128], b_f32[128], deq_q8[128], xk_f32[512], deq_q4k[512], deq_q6k[512];
    uint16_t a_f16[128];
    struct bm_block_q4_0 w_q4[4];
    struct bm_block_q8_0 w_q8[4], x_q8[4];
    struct bm_block_q8_K x_q8k[2];
    struct bm_block_q4_K w_q4k[2];
    struct bm_block_q6_K w_q6k[2];

    for (uint32_t i = 0; i < k; ++i) {
        a_f32[i] = sinf((float)i * 0.37f) * 2.5f;
        b_f32[i] = cosf((float)i * 0.23f) * 1.7f;
        a_f16[i] = bm_f32_to_fp16(a_f32[i]);
    }
    bm_quantize_row_q8_0(a_f32, w_q8, k);
    bm_quantize_row_q8_0(b_f32, x_q8, k);
    for (uint32_t ib = 0; ib < 4u; ++ib) {
        w_q4[ib].d = bm_f32_to_fp16(0.125f * (float)(ib + 1u));
        for (uint32_t j = 0; j < 16u; ++j) {
            w_q4[ib].qs[j] = (uint8_t)(((ib * 3u + j) & 0xfu) | (((ib * 5u + j + 7u) & 0xfu) << 4));
        }
    }
    const struct { const char * n; float s, a, tol; } dots[] = {
        { "f32",  bm_dot_f32_scalar(a_f32, b_f32, k),     bm_dot_f32_avx2(a_f32, b_f32, k),     1e-4f },
        { "f16",  bm_dot_f16_scalar(a_f16, b_f32, k),     bm_dot_f16_avx2(a_f16, b_f32, k),     1e-4f },
        { "q4_0", bm_dot_q4_0_q8_0_scalar(w_q4, x_q8, k), bm_dot_q4_0_q8_0_avx2(w_q4, x_q8, k), 1e-4f },
        { "q8_0", bm_dot_q8_0_q8_0_scalar(w_q8, x_q8, k), bm_dot_q8_0_q8_0_avx2(w_q8, x_q8, k), 1e-4f },
    };
    for (size_t i = 0; i < ALEN(dots); ++i) {
        CHECK(fabsf(dots[i].s - dots[i].a) <= dots[i].tol, "%s s=%g a=%g", dots[i].n, dots[i].s, dots[i].a);
    }
    bm_dequant_q8_0(w_q8, deq_q8, k);
    for (uint32_t i = 0; i < k; ++i) {
        CHECK(isfinite(deq_q8[i]) && fabsf(deq_q8[i] - a_f32[i]) <= 0.05f, "q8_0 dequant[%u]", i);
    }
    for (uint32_t i = 0; i < kk; ++i) {
        xk_f32[i] = sinf((float)i * 0.19f) * 3.1f + cosf((float)i * 0.07f);
    }
    bm_quantize_row_q8_K(xk_f32, x_q8k, kk);
    for (uint32_t ib = 0; ib < 2u; ++ib) {
        w_q4k[ib].d = bm_f32_to_fp16(0.0625f * (float)(ib + 1u));
        w_q4k[ib].dmin = bm_f32_to_fp16(0.03125f * (float)(ib + 1u));
        w_q6k[ib].d = bm_f32_to_fp16(0.05f * (float)(ib + 1u));
        for (uint32_t j = 0; j < BM_K_SCALE_SIZE; ++j) {
            w_q4k[ib].scales[j] = (uint8_t)((ib * 17u + j * 11u + 5u) & 0xFFu);
        }
        for (uint32_t j = 0; j < 128u; ++j) {
            w_q4k[ib].qs[j] = (uint8_t)(((ib * 7u + j * 3u) & 0x0Fu) | (((ib * 5u + j * 9u + 1u) & 0x0Fu) << 4));
            w_q6k[ib].ql[j] = (uint8_t)((ib * 13u + j * 5u + 3u) & 0xFFu);
        }
        for (uint32_t j = 0; j < 64u; ++j) {
            w_q6k[ib].qh[j] = (uint8_t)((ib * 29u + j * 7u + 1u) & 0xFFu);
        }
        for (uint32_t j = 0; j < 16u; ++j) {
            w_q6k[ib].scales[j] = (int8_t)(((int32_t)(ib * 11u + j * 9u) % 61) - 30);
        }
    }
    bm_dequant_q4_K(w_q4k, deq_q4k, kk);
    bm_dequant_q6_K(w_q6k, deq_q6k, kk);
    const struct { const char * n; float s, a, ref; } kdots[] = {
        { "q4_K", bm_dot_q4_K_q8_K_scalar(w_q4k, x_q8k, kk), bm_dot_q4_K_q8_K_avx2(w_q4k, x_q8k, kk), bm_dot_f32_scalar(deq_q4k, xk_f32, kk) },
        { "q6_K", bm_dot_q6_K_q8_K_scalar(w_q6k, x_q8k, kk), bm_dot_q6_K_q8_K_avx2(w_q6k, x_q8k, kk), bm_dot_f32_scalar(deq_q6k, xk_f32, kk) },
    };
    for (size_t i = 0; i < ALEN(kdots); ++i) {
        CHECK(fabsf(kdots[i].s - kdots[i].a) <= 1e-3f &&
              fabsf(kdots[i].s - kdots[i].ref) / (fabsf(kdots[i].ref) + 1.0f) <= 2e-2f,
              "%s s=%g a=%g ref=%g", kdots[i].n, kdots[i].s, kdots[i].a, kdots[i].ref);
    }

    struct bm_block_q6_K wc[16];
    struct bm_block_q8_K xc[16];
    memset(wc, 0, sizeof(wc));
    memset(xc, 0, sizeof(xc));
    for (uint32_t ib = 0; ib < 16u; ++ib) {
        xc[ib].d = 1.0f / 127.0f;
        memset(xc[ib].qs, 127, sizeof(xc[ib].qs));
        memset(wc[ib].qh, 0xAA, sizeof(wc[ib].qh));
        wc[ib].d = bm_f32_to_fp16(1.0f);
        for (uint32_t j = 0; j < 16u; ++j) {
            xc[ib].bsums[j] = (int16_t)(16 * 127);
            wc[ib].scales[j] = 120;
        }
    }
    CHECK(bm_dot_q6_K_q8_K_scalar(wc, xc, 16u * BM_QK_K) == 0.0f &&
          bm_dot_q6_K_q8_K_avx2(wc, xc, 16u * BM_QK_K) == 0.0f, "q6_K 16-block zero cancel");
    wc[0].ql[0] = 0x01u;
    float r_s = bm_dot_q6_K_q8_K_scalar(wc, xc, 16u * BM_QK_K);
    float r_a = bm_dot_q6_K_q8_K_avx2(wc, xc, 16u * BM_QK_K);
    CHECK(fabsf(r_s - 120.0f) <= 1e-4f && fabsf(r_a - r_s) <= 1e-6f, "q6_K residual s=%g a=%g", r_s, r_a);
    return 1;
}

static int test_q8_tie_breaking(void) {
    float x[32] = { 0.5f, -0.5f, 2.5f, -2.5f, 1.5f, -1.5f, 127.0f };
    static const int8_t exp[7] = { 0, 0, 2, -2, 2, -2, 127 };
    struct bm_block_q8_0 y[1];
    bm_quantize_row_q8_0(x, y, 32u);
    CHECK(y[0].d == bm_f32_to_fp16(1.0f) && memcmp(y[0].qs, exp, 7) == 0, "q8 tie-break");
    return 1;
}

static int test_smp_partition(void) {
    static const uint32_t nw_list[] = { 1u, 2u, 3u, 4u, 7u, 16u };
    static const uint32_t ranges[][2] = { { 0, 1 }, { 0, 3 }, { 0, 64 }, { 0, 172 }, { 5, 517 }, { 10, 10 } };
    for (size_t wi = 0; wi < ALEN(nw_list); ++wi) {
        for (size_t ri = 0; ri < ALEN(ranges); ++ri) {
            uint32_t lo = ranges[ri][0], hi = ranges[ri][1], cur = lo, seen = 0u;
            for (uint32_t w = 0; w < nw_list[wi]; ++w) {
                uint32_t wlo = 0u, whi = 0u;
                bm_smp_partition(lo, hi, w, nw_list[wi], &wlo, &whi);
                CHECK(wlo <= whi && wlo == cur && whi <= hi, "smp_partition [%u,%u)", lo, hi);
                seen += whi - wlo;
                cur = whi;
            }
            CHECK(cur == hi && seen == hi - lo, "smp_partition coverage [%u,%u)", lo, hi);
        }
    }
    return 1;
}

static int test_acpi_madt_parser(void) {
    static const uint8_t lapics[5][8] = {
        { 0, 8, 0, 0, 1, 0, 0, 0 }, { 0, 8, 1, 2, 1, 0, 0, 0 }, { 0, 8, 2, 2, 1, 0, 0, 0 },
        { 0, 8, 3, 4, 0, 0, 0, 0 }, { 0, 8, 4, 6, 2, 0, 0, 0 },
    };
    uint8_t madt[256] = { 0 }, tmp[256];
    memcpy(madt, "APIC", 4);
    wr32(madt + 36, 0xFEE00000u);
    memcpy(madt + 44, lapics, sizeof(lapics));
    madt[84] = 5u;
    madt[85] = 12u;
    wr64(madt + 88, 0xFEE01000ull);
    const uint32_t tlen = 96u;
    wr32(madt + 4, tlen);
    fix_csum(madt, tlen);

    struct bm_madt_info info;
    CHECK(bm_acpi_parse_madt(madt, tlen, &info) == BM_OK && info.madt_found &&
          info.lapic_phys == 0xFEE01000ull && info.n_cpus == 3u &&
          info.apic_ids[0] == 0u && info.apic_ids[1] == 2u && info.apic_ids[2] == 6u, "valid MADT");

    CHECK(bm_acpi_parse_madt(madt, 32u, &info) != BM_OK && bm_acpi_parse_madt(madt, tlen - 4u, &info) != BM_OK, "trunc MADT");
    const struct {
        uint32_t len;
        size_t off;
        uint32_t val;
        int is_u64;
        uint64_t val64;
        int recsum;
        const char * msg;
    } madt_negs[] = {
        { tlen, 9u,  0xFFu,       0, 0ull,            0, "bad csum MADT" },
        { tlen, 0u,  'X',         0, 0ull,            1, "bad sig MADT" },
        { tlen, 88u, 0u,          1, 0xFEE01004ull,   1, "unaligned override MADT" },
        { 84u,  36u, 0xFEE00100u, 0, 0ull,            1, "unaligned base MADT" },
        { tlen, 45u, 0u,          0, 0ull,            1, "zero len MADT entry" },
    };
    for (size_t i = 0; i < ALEN(madt_negs); ++i) {
        memcpy(tmp, madt, madt_negs[i].len);
        wr32(tmp + 4u, madt_negs[i].len);
        if (madt_negs[i].is_u64) {
            wr64(tmp + madt_negs[i].off, madt_negs[i].val64);
        } else if (madt_negs[i].off == 9u) {
            tmp[9] ^= 0xFFu;
        } else if (madt_negs[i].off == 36u) {
            wr32(tmp + 36u, madt_negs[i].val);
        } else {
            tmp[madt_negs[i].off] = (uint8_t)madt_negs[i].val;
        }
        if (madt_negs[i].recsum) {
            fix_csum(tmp, madt_negs[i].len);
        }
        CHECK(bm_acpi_parse_madt(tmp, madt_negs[i].len, &info) != BM_OK, "%s", madt_negs[i].msg);
    }
    return 1;
}

static void init_mcfg(uint8_t mcfg[60], uint64_t base, uint8_t sb, uint8_t eb) {
    memset(mcfg, 0, 60u);
    memcpy(mcfg, "MCFG", 4);
    wr32(mcfg + 4, 60u);
    wr64(mcfg + 44, base);
    mcfg[54] = sb;
    mcfg[55] = eb;
    fix_csum(mcfg, 60u);
}

static int test_acpi_mcfg_and_pci_bars(void) {
    uint8_t mcfg[60];
    struct bm_mcfg_info info;
    const uint64_t ecam = 0xB0000000ull, nz = 0xE0000000ull;
    init_mcfg(mcfg, ecam, 0u, 255u);
    CHECK(bm_acpi_parse_mcfg(mcfg, 60u, &info) == BM_OK && info.mcfg_found && info.n_entries == 1u &&
          info.entries[0].base_addr == ecam && info.entries[0].start_bus == 0u && info.entries[0].end_bus == 255u, "valid MCFG");
    mcfg[9] ^= 0xFFu;
    CHECK(bm_acpi_parse_mcfg(mcfg, 60u, &info) != BM_OK, "bad MCFG csum");
    init_mcfg(mcfg, 0xB0001000ull, 0u, 255u);
    CHECK(bm_acpi_parse_mcfg(mcfg, 60u, &info) != BM_OK, "unaligned MCFG");
    init_mcfg(mcfg, ecam, 10u, 5u);
    CHECK(bm_acpi_parse_mcfg(mcfg, 60u, &info) != BM_OK, "inverted MCFG bus");
    init_mcfg(mcfg, ecam, 0u, 255u);
    CHECK(bm_acpi_parse_mcfg(mcfg, 50u, &info) != BM_OK, "trunc MCFG");

    const struct { uint32_t lo, hi, mlo, mhi; int ok; uint64_t base, sz; uint32_t i64, io, pr; } bars[] = {
        { 0x0000000Cu, 1u, 0xF000000Cu, 0xFFFFFFFFu, 1, 0x100000000ull, 256ull << 20, 1, 0, 1 },
        { 0xFE400000u, 0u, 0xFFF80000u, 0u,          1, 0xFE400000ull,  512ull << 10, 0, 0, 0 },
        { 0x0000C001u, 0u, 0xFFFFFF01u, 0u,          1, 0xC000ull,      256ull,       0, 1, 0 },
        { 0xFE400000u, 0u, 0xFFFFFFFFu, 0u,          0, 0ull,           0ull,         0, 0, 0 },
    };
    for (size_t i = 0; i < ALEN(bars); ++i) {
        struct bm_pci_bar bar;
        CHECK((bm_pci_decode_bar(bars[i].lo, bars[i].hi, bars[i].mlo, bars[i].mhi, &bar) == BM_OK) == bars[i].ok, "BAR[%zu]", i);
        CHECK(!bars[i].ok || (bar.valid && bar.base == bars[i].base && bar.size == bars[i].sz &&
              bar.is_64bit == bars[i].i64 && bar.is_io == bars[i].io && bar.prefetchable == bars[i].pr), "BAR val[%zu]", i);
    }

    const struct { uint16_t v, d; uint8_t c, s, exp; } cls[] = {
        { 0x1002u, 0x163Fu, 3u, 0u, BM_GPU_AMD_VANGOGH }, { 0x1002u, 0x73FFu, 3u, 0u, BM_GPU_AMD_RDNA },
        { 0x10DEu, 0x1F08u, 3u, 0u, BM_GPU_NVIDIA },      { 0x1234u, 0x1111u, 3u, 0u, BM_GPU_NONE },
        { 0x1002u, 0x163Fu, 4u, 3u, BM_GPU_NONE },
    };
    for (size_t i = 0; i < ALEN(cls); ++i) {
        CHECK(bm_pci_classify_gpu(cls[i].v, cls[i].d, cls[i].c, cls[i].s) == cls[i].exp, "gpu cls[%zu]", i);
    }

    init_mcfg(mcfg, nz, 0x40u, 0x4Fu);
    uint64_t ws = 0, we = 0;
    uint8_t mend = 0;
    CHECK(bm_acpi_parse_mcfg(mcfg, 60u, &info) == BM_OK &&
          bm_pci_ecam_window(&info.entries[0], BM_PCI_ECAM_MAX_BUS, 1ull << 36, &ws, &we, &mend) &&
          ws == nz + 0x04000000ull && we == nz + 0x05000000ull && mend == 0x4Fu &&
          bm_pci_ecam_phys(&info.entries[0], 0x40u, 0u, 0u, 0u) == nz + 0x04000000ull &&
          !bm_pci_ecam_window(&info.entries[0], BM_PCI_ECAM_MAX_BUS, nz + 0x04500000ull, &ws, &we, &mend), "nonzero ECAM");

    const uint64_t b1g[6] = { 0x80000000ull, 0, 0, 0, 0, 0x90000000ull };
    const uint64_t bot[6] = { 0xA0000000ull, 0, 0, 0, 0, 0xB0000000ull };
    const uint8_t io0[6] = { 0 }, io1[6] = { 1 };
    const struct { uint8_t c; uint16_t cmd; const uint64_t * b; const uint8_t * io; uint64_t fb, sz; int exp; } gops[] = {
        { BM_PCI_CLASS_DISPLAY, 2, b1g, io0, 0xB0000000ull, 4ull << 20, 1 },
        { BM_PCI_CLASS_DISPLAY, 0, b1g, io0, 0xB0000000ull, 4ull << 20, 0 },
        { 0x06u, 2, b1g, io0, 0x80000000ull, 1280ull * 800ull * 4ull, 1 },
        { 0x06u, 2, bot, io0, 0x80000000ull, 1280ull * 800ull * 4ull, 0 },
        { 0x06u, 2, b1g, io1, 0x80000000ull, 4096ull, 0 },
    };
    for (size_t i = 0; i < ALEN(gops); ++i) {
        CHECK(bm_pci_func_owns_gop(gops[i].c, gops[i].cmd, gops[i].b, gops[i].io, gops[i].fb, gops[i].sz) == gops[i].exp, "GOP[%zu]", i);
    }
    return 1;
}

static int test_pci_ecam_gop_and_paging_uc(void) {
    struct bm_boot b;
    struct bm_pci_scan_result scan;
    memset(&b, 0, sizeof(b));
    b.mcfg.mcfg_found = 1u;
    b.mcfg.n_entries = 1u;
    b.mcfg.entries[0].base_addr = 0xDEAD00000000ull;
    CHECK(bm_pci_scan_ecam(&b, &scan) == BM_ERR_PCI && !scan.scan_ok, "unmapped ECAM");

    uint8_t * ecam = (uint8_t *)aligned_alloc(1u << 20, 1u << 20);
    CHECK(ecam != NULL, "ecam alloc");
    init_ecam_vg(ecam, 1u, 0x0003u, 0xF800u, 0x8000000Cu, 0u, 0x90000000u);
    uint8_t * dev1 = ecam + ((size_t)1u << 15);
    init_boot(&b, NULL, 0u, ecam, 0x40u, 0xB0000000ull);

    int ok = bm_pci_scan_ecam(&b, &scan) == BM_OK && scan.scan_ok && scan.n_devices == 1u && scan.n_gpus == 1u &&
             bm_read_le16(dev1 + 4) == 0x0003u && bm_read_le16(dev1 + 6) == 0xF800u &&
             bm_read_le32(dev1 + 0x24) == 0x90000000u && scan.devices[0].bars[5].base == 0x90000000ull &&
             scan.devices[0].bars[5].size == 0ull;

    uint8_t arena_mem[4096], bad_fw[BM_GPU_FW_HDR_SIZE + 16u];
    const struct { uint32_t st; const char * r; } fws[] = {
        { BM_FW_MISSING, "no_fw" }, { BM_FW_EMPTY, "fw_empty" }, { BM_FW_OVERSIZE, "fw_oversize" },
        { BM_FW_OOM, "fw_oom" }, { BM_FW_IO_ERR, "fw_io_err" },
    };
    for (size_t i = 0; ok && i < ALEN(fws); ++i) {
        b.gpu_fw_present = 0u;
        b.gpu_fw_status = fws[i].st;
        struct bm_arena arena = { arena_mem, sizeof(arena_mem), 0u };
        struct bm_gpu_state gs;
        (void)bm_gpu_probe_and_init(&b, &arena, &gs);
        ok = !gs.gpu_ready && !(bm_read_le16(dev1 + 4) & 4u) && gs.fallback_reason && strcmp(gs.fallback_reason, fws[i].r) == 0;
    }
    memset(bad_fw, 0xAA, sizeof(bad_fw));
    set_boot_fw(&b, bad_fw, sizeof(bad_fw));
    {
        struct bm_arena arena = { arena_mem, sizeof(arena_mem), 0u };
        struct bm_gpu_state gs;
        (void)bm_gpu_probe_and_init(&b, &arena, &gs);
        ok = ok && !gs.gpu_ready && !(bm_read_le16(dev1 + 4) & 4u) && gs.fallback_reason && !strcmp(gs.fallback_reason, "fw_invalid");
    }
    bm_pci_test_set_drop_cmd_write(1);
    int rc_drop = bm_pci_enable_mmio_busmaster(&b, &scan.devices[0]);
    bm_pci_test_set_drop_cmd_write(0);
    int rc_en = bm_pci_enable_mmio_busmaster(&b, &scan.devices[0]);
    ok = ok && rc_drop != BM_OK && rc_en == BM_OK && (bm_read_le16(dev1 + 4) & 6u) == 6u && bm_read_le16(dev1 + 6) == 0xF800u;
    free(ecam);
    CHECK(ok, "ECAM/GOP/FW/Command checks failed");

    uint8_t * pt = (uint8_t *)aligned_alloc(BM_PAGE_SIZE, 32u * BM_PAGE_SIZE);
    CHECK(pt != NULL, "pt_pool alloc");
    memset(pt, 0, 32u * BM_PAGE_SIZE);
    EFI_MEMORY_DESCRIPTOR wb = { EfiConventionalMemory, 0u, 0x10000000ull, 0ull, 64ull, 0ull };
    struct bm_boot pb = { 0 };
    pb.map_ok = 1u;
    pb.pat_uc_idx = 3u;
    pb.pt_pages = 32u;
    pb.pt_pages_used = 1ull;
    pb.pt_phys = pb.cr3_phys = (uint64_t)(uintptr_t)pt;
    pb.memmap = (struct bm_mem_map_info){ (uint64_t)(uintptr_t)&wb, sizeof(wb), sizeof(wb), 1u, 0u };
    pb.gop.fb_phys = 0x80000000ull;
    pb.gop.fb_size = 0x100000ull;

    ok = bm_paging_map_mmio_uc(&pb, 0xE0000000ull, BM_PAGE_SIZE) == BM_OK &&
         bm_paging_map_mmio_uc(&pb, 0xE0000000ull, BM_LARGE_PAGE_SIZE) == BM_OK &&
         bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE0000000ull, 3u) &&
         bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE0001000ull, 3u) &&
         bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE01FF000ull, 3u);
    if (ok) {
        uint64_t * pml4 = (uint64_t *)(uintptr_t)pb.cr3_phys;
        uint64_t * pdpt = (uint64_t *)(uintptr_t)(pml4[(0xE1000000ull >> 39) & 0x1FFull] & 0x000FFFFFFFFFF000ull);
        uint64_t * pd = (uint64_t *)(uintptr_t)(pdpt[(0xE1000000ull >> 30) & 0x1FFull] & 0x000FFFFFFFFFF000ull);
        pd[(0xE1000000ull >> 21) & 0x1FFull] = 0xE1000000ull | 3ull | (1ull << 7) | (1ull << 63);
        ok = bm_paging_map_mmio_uc(&pb, 0xE1000000ull, 4ull * BM_PAGE_SIZE) == BM_OK &&
             bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE1000000ull, 3u) &&
             bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE1003000ull, 3u) &&
             !bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE1004000ull, 3u);
    }
    uint64_t used0 = pb.pt_pages_used;
    pb.pt_pages = used0 + 1ull;
    ok = ok && bm_paging_map_mmio_uc(&pb, 0x10001000ull, 0x4000ull) != BM_OK &&
         bm_paging_map_mmio_uc(&pb, 0x80010000ull, 0x4000ull) != BM_OK &&
         bm_paging_map_mmio_uc(&pb, 0x0000008000000000ull, BM_PAGE_SIZE) != BM_OK &&
         pb.pt_pages_used == used0 + 1ull;
    free(pt);
    CHECK(ok, "paging UC/RW/NX/split/OOM failed");
    return 1;
}

static int test_gpu_ring_and_fw_verify(void) {
    volatile uint32_t rbuf[8];
    volatile uint64_t fmem = 0ull;
    bm_gpu_ring_t ring;
    CHECK(bm_gpu_ring_init(&ring, rbuf, 6u, &fmem) != BM_OK && bm_gpu_ring_init(&ring, rbuf, 8u, &fmem) == BM_OK, "ring init");
    for (uint32_t c = 0; c < 4u; ++c) {
        for (uint32_t i = 0; i < 8u; ++i) {
            CHECK(bm_gpu_ring_push(&ring, c * 100u + i) == BM_OK, "ring push");
        }
        CHECK(bm_gpu_ring_space(&ring) == 0u && bm_gpu_ring_push(&ring, 0xDEADu) == BM_ERR_OOM, "ring full");
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t got = 0u;
            CHECK(bm_gpu_ring_pop(&ring, &got) == BM_OK && got == c * 100u + i, "ring pop");
        }
        uint32_t dummy = 0u;
        CHECK(bm_gpu_ring_pending(&ring) == 0u && bm_gpu_ring_pop(&ring, &dummy) == BM_ERR_IO, "ring empty");
    }
    uint64_t f1 = 0, f2 = 0;
    CHECK(bm_gpu_ring_submit_fence(&ring, &f1) == BM_OK && f1 == 1u &&
          bm_gpu_ring_submit_fence(&ring, &f2) == BM_OK && f2 == 2u && !bm_gpu_ring_poll_fence(&ring, f1), "fences");
    bm_gpu_ring_signal_fence(&ring, 1ull);
    CHECK(bm_gpu_ring_poll_fence(&ring, f1) == 1 && bm_gpu_ring_poll_fence(&ring, f2) == 0, "fence 1");
    bm_gpu_ring_signal_fence(&ring, 2ull);
    CHECK(bm_gpu_ring_poll_fence(&ring, f2) == 1, "fence 2");

    uint8_t fw[BM_GPU_FW_HDR_SIZE + 64u] = { 0 }, wsha[32];
    for (size_t i = 0; i < 64u; ++i) {
        fw[BM_GPU_FW_HDR_SIZE + i] = (uint8_t)(i * 7u + 3u);
    }
    write_srfw(fw, BM_GPU_FW_VERSION, BM_PCI_VENDOR_AMD, BM_PCI_DEV_VANGOGH, 64u);
    bm_sha256(fw, sizeof(fw), wsha);
    struct bm_gpu_fw_header hdr;
    const uint8_t * pl = NULL;
    CHECK(bm_gpu_fw_verify(fw, sizeof(fw), BM_PCI_VENDOR_AMD, BM_PCI_DEV_VANGOGH, wsha, &hdr, &pl) == BM_OK &&
          hdr.payload_size == 64u && pl == fw + BM_GPU_FW_HDR_SIZE, "valid FW");
    CHECK(bm_gpu_fw_verify(fw, sizeof(fw), BM_PCI_VENDOR_NVIDIA, 0u, wsha, &hdr, &pl) == BM_ERR_GPU &&
          bm_gpu_fw_verify(fw, sizeof(fw) - 1u, BM_PCI_VENDOR_AMD, BM_PCI_DEV_VANGOGH, NULL, &hdr, &pl) == BM_ERR_TRUNCATED, "FW neg");
    fw[BM_GPU_FW_HDR_SIZE + 10] ^= 1u;
    CHECK(bm_gpu_fw_verify(fw, sizeof(fw), BM_PCI_VENDOR_AMD, BM_PCI_DEV_VANGOGH, NULL, &hdr, &pl) == BM_ERR_HASH, "FW tamper");
    return 1;
}

static int test_rdna2_pm4_mqd_and_probe(void) {
    const struct { uint32_t g, e; } hdrs[] = {
        { BM_PM4_TYPE3(BM_PM4_OP_NOP, 0x3FFFu), 0xFFFF1002u },
        { BM_PM4_TYPE3(BM_PM4_OP_DISPATCH_DIRECT, 3u), 0xC0031502u },
        { BM_PM4_TYPE3(BM_PM4_OP_SET_SH_REG, 2u), 0xC0027602u },
        { BM_PM4_TYPE3(BM_PM4_OP_ACQUIRE_MEM, 6u), 0xC0065802u },
        { BM_PM4_TYPE3(BM_PM4_OP_RELEASE_MEM, 6u), 0xC0064902u },
    };
    for (size_t i = 0; i < ALEN(hdrs); ++i) {
        CHECK(hdrs[i].g == hdrs[i].e, "PM4 hdr[%zu]=0x%08x", i, hdrs[i].g);
    }

    volatile uint32_t rbuf[64];
    volatile uint64_t fmem = 0ull;
    bm_gpu_ring_t ring;
    uint32_t tmp[8], sh[2] = { 0x11223344u, 0x55667788u };
    const uint32_t init_f = BM_RDNA2_COMPUTE_SHADER_EN | BM_RDNA2_CS_W32_EN;
    CHECK(bm_gpu_ring_init(&ring, rbuf, 64u, &fmem) == BM_OK, "pm4 ring init");
    CHECK(bm_rdna2_emit_nop(&ring, 0u) == BM_ERR_ARG && bm_rdna2_emit_nop(&ring, 0x4001u) == BM_ERR_ARG &&
          bm_rdna2_emit_nop(&ring, 1u) == BM_OK && pop_dw(&ring, tmp, 1u) && tmp[0] == 0xFFFF1002u &&
          bm_rdna2_emit_nop(&ring, 4u) == BM_OK && pop_dw(&ring, tmp, 4u) &&
          tmp[0] == BM_PM4_TYPE3(BM_PM4_OP_NOP, 2u) && !tmp[1] && !tmp[2] && !tmp[3], "NOP");
    CHECK(bm_rdna2_emit_set_sh_reg(&ring, 0x2BFFu, sh, 1u) == BM_ERR_ARG &&
          bm_rdna2_emit_set_sh_reg(&ring, 0x3000u, sh, 1u) == BM_ERR_ARG &&
          bm_rdna2_emit_set_sh_reg(&ring, 0x2FFFu, sh, 2u) == BM_ERR_ARG &&
          bm_rdna2_emit_set_sh_reg(&ring, BM_RDNA2_REG_COMPUTE_PGM_LO, sh, 0u) == BM_ERR_ARG &&
          bm_rdna2_emit_set_sh_reg(&ring, BM_RDNA2_REG_COMPUTE_PGM_LO, NULL, 1u) == BM_ERR_ARG &&
          bm_rdna2_emit_set_sh_reg(&ring, BM_RDNA2_REG_COMPUTE_PGM_LO, sh, 2u) == BM_OK &&
          pop_dw(&ring, tmp, 4u) && tmp[0] == BM_PM4_TYPE3(BM_PM4_OP_SET_SH_REG, 2u) &&
          tmp[1] == 0x020Cu && tmp[2] == sh[0] && tmp[3] == sh[1], "SET_SH_REG");
    CHECK(bm_rdna2_emit_acquire_mem(&ring, 0x80000u) == BM_ERR_ARG &&
          bm_rdna2_emit_acquire_mem(&ring, BM_RDNA2_GCR_COMPUTE_SYNC) == BM_OK &&
          pop_dw(&ring, tmp, 8u) && tmp[0] == BM_PM4_TYPE3(BM_PM4_OP_ACQUIRE_MEM, 6u) &&
          tmp[2] == 0xFFFFFFFFu && tmp[3] == 0xFFu && tmp[6] == 0x0Au && tmp[7] == BM_RDNA2_GCR_COMPUTE_SYNC, "ACQ");
    CHECK(bm_rdna2_emit_dispatch_direct(&ring, 0, 1, 1, BM_RDNA2_COMPUTE_SHADER_EN) == BM_ERR_ARG &&
          bm_rdna2_emit_dispatch_direct(&ring, 1, 0, 1, BM_RDNA2_COMPUTE_SHADER_EN) == BM_ERR_ARG &&
          bm_rdna2_emit_dispatch_direct(&ring, 1, 1, 0, BM_RDNA2_COMPUTE_SHADER_EN) == BM_ERR_ARG &&
          bm_rdna2_emit_dispatch_direct(&ring, 4, 2, 1, BM_RDNA2_CS_W32_EN) == BM_ERR_ARG &&
          bm_rdna2_emit_dispatch_direct(&ring, 4, 2, 1, init_f) == BM_OK &&
          pop_dw(&ring, tmp, 5u) && tmp[0] == BM_PM4_TYPE3(BM_PM4_OP_DISPATCH_DIRECT, 3u) &&
          tmp[1] == 4u && tmp[2] == 2u && tmp[3] == 1u && tmp[4] == init_f, "DISP");
    const uint64_t fva = 0x123456780ull, fval = 0x1122334455667788ull;
    CHECK(bm_rdna2_emit_release_mem_fence(&ring, 0ull, 1ull) == BM_ERR_ARG &&
          bm_rdna2_emit_release_mem_fence(&ring, 0x10000004ull, 1ull) == BM_ERR_ARG &&
          bm_rdna2_emit_release_mem_fence(&ring, fva, fval) == BM_OK && ring.last_submitted == fval &&
          pop_dw(&ring, tmp, 8u) && tmp[0] == BM_PM4_TYPE3(BM_PM4_OP_RELEASE_MEM, 6u) &&
          (tmp[1] & 0x3Fu) == BM_RDNA2_EVENT_CACHE_FLUSH_AND_INV_TS &&
          ((tmp[1] >> 8) & 0xFu) == BM_RDNA2_RELEASE_MEM_EVENT_INDEX_EOP &&
          ((tmp[2] >> 29) & 7u) == BM_RDNA2_RELEASE_MEM_DATA_SEL_IMM64 &&
          tmp[3] == (uint32_t)fva && tmp[4] == (uint32_t)(fva >> 32) &&
          tmp[5] == (uint32_t)fval && tmp[6] == (uint32_t)(fval >> 32) && !tmp[7], "REL");

    static const uint32_t exp_scale[8] = {
        0x34020082u, 0xDC308000u, 0x02000001u, 0xBF8C0000u, 0x10040402u, 0xDC708000u, 0x00000201u, 0xBF810000u,
    };
    CHECK((((uintptr_t)bm_rdna2_shader_noop_fence | (uintptr_t)bm_rdna2_shader_f32_scale) & 0xFFu) == 0u &&
          bm_rdna2_shader_noop_fence[0] == 0xBF810000u && !memcmp(bm_rdna2_shader_f32_scale, exp_scale, 32), "shaders");

    struct bm_rdna2_dispatch_desc d = {
        .shader_gpu_va = 0x240001000ull, .rsrc1 = BM_RDNA2_RSRC1_MEM_ORDERED, .rsrc2 = BM_RDNA2_RSRC2_USER_SGPR(3u),
        .num_thread_x = 32u, .num_thread_y = 1u, .num_thread_z = 1u, .grid_x = 8u, .grid_y = 1u, .grid_z = 1u,
        .dispatch_initiator = init_f, .gcr_cntl = BM_RDNA2_GCR_COMPUTE_SYNC, .n_user_data = 3u,
        .user_data = { 0x80000000u, 1u, 0x40000000u }, .fence_gpu_va = 0x240002000ull, .fence_val = 42ull,
    };
    const uint32_t exp_dw = bm_rdna2_compute_dispatch_dwords(3u);
    CHECK(exp_dw == 42u && bm_rdna2_emit_nop(&ring, 64u - (exp_dw - 1u)) == BM_OK, "prefill");
    CHECK(bm_rdna2_emit_compute_dispatch(&ring, &d) == BM_ERR_OOM && bm_gpu_ring_pending(&ring) == 23u, "atomic oom");
    for (uint32_t i = 0; i < 23u; ++i) {
        CHECK(bm_gpu_ring_pop(&ring, &tmp[0]) == BM_OK, "drain");
    }
    d.shader_gpu_va += 4ull;
    CHECK(bm_rdna2_emit_compute_dispatch(&ring, &d) == BM_ERR_ARG, "unaligned shader");
    d.shader_gpu_va -= 4ull;
    d.num_thread_y = 64u;
    CHECK(bm_rdna2_emit_compute_dispatch(&ring, &d) == BM_ERR_ARG, "threads>1024");
    d.num_thread_y = 1u;
    uint32_t st[42];
    CHECK(bm_rdna2_emit_compute_dispatch(&ring, &d) == BM_OK && pop_dw(&ring, st, 42u) &&
          st[0] == BM_PM4_TYPE3(BM_PM4_OP_SET_SH_REG, 2u) && st[2] == (uint32_t)(d.shader_gpu_va >> 8) &&
          st[3] == (uint32_t)(d.shader_gpu_va >> 40) && st[6] == d.rsrc1 && st[7] == d.rsrc2 &&
          st[10] == d.rsrc3 && st[13] == 32u && st[18] == d.user_data[0] && st[20] == d.user_data[2] &&
          st[28] == d.gcr_cntl && st[30] == 8u && st[33] == init_f && st[37] == (uint32_t)d.fence_gpu_va &&
          st[39] == 42u && !st[40], "dispatch stream");

    CHECK(sizeof(struct bm_rdna2_mqd) == 2048u && _Alignof(struct bm_rdna2_mqd) == 256u, "MQD layout");
    struct bm_rdna2_mqd mqd;
    struct bm_rdna2_mqd_config cfg = {
        .mqd_gpu_va = 0x100100000ull, .ring_gpu_va = 0x100200000ull, .ring_size_bytes = 3072u,
        .rptr_report_gpu_va = 0x100300040ull, .wptr_poll_gpu_va = 0x100300080ull,
        .eop_gpu_va = 0x100400000ull, .eop_size_bytes = BM_RDNA2_EOP_SIZE,
        .doorbell_offset = 0x120u, .use_doorbell = 1u, .vmid = 2u, .unord_dispatch = 1u,
    };
    CHECK(bm_rdna2_mqd_init(&mqd, &cfg) == BM_ERR_ARG, "MQD 3072");
    cfg.ring_size_bytes = 128u;
    CHECK(bm_rdna2_mqd_init(&mqd, &cfg) == BM_ERR_ARG, "MQD 128");
    cfg.ring_size_bytes = 4096u;
    cfg.ring_gpu_va += 64ull;
    CHECK(bm_rdna2_mqd_init(&mqd, &cfg) == BM_ERR_ARG, "MQD ring align");
    cfg.ring_gpu_va -= 64ull;
    cfg.eop_gpu_va += 64ull;
    CHECK(bm_rdna2_mqd_init(&mqd, &cfg) == BM_ERR_ARG, "MQD eop align");
    cfg.eop_gpu_va -= 64ull;
    const uint32_t exp_pq = BM_RDNA2_PQ_CTRL_QUEUE_SIZE(9u) | BM_RDNA2_PQ_CTRL_RPTR_BLOCK_SIZE(9u) |
                            BM_RDNA2_PQ_CTRL_UNORD_DISPATCH | BM_RDNA2_PQ_CTRL_PRIV_STATE | BM_RDNA2_PQ_CTRL_KMD_QUEUE;
    CHECK(bm_rdna2_mqd_init(&mqd, &cfg) == BM_OK && mqd.header == BM_RDNA2_MQD_HEADER &&
          mqd.compute_static_thread_mgmt_se0 == 0xFFFFFFFFu && mqd.compute_static_thread_mgmt_se3 == 0xFFFFFFFFu &&
          mqd.cp_hqd_pq_base_lo == (uint32_t)(cfg.ring_gpu_va >> 8) &&
          mqd.cp_hqd_pq_rptr_report_addr_lo == 0x00300040u && mqd.cp_hqd_pq_wptr_poll_addr_lo == 0x00300080u &&
          mqd.cp_hqd_pq_doorbell_control == (BM_RDNA2_DOORBELL_CTRL_OFFSET(0x120u) | BM_RDNA2_DOORBELL_CTRL_EN) &&
          mqd.cp_hqd_pq_control == exp_pq && mqd.cp_hqd_ib_control == (3u << 20) &&
          mqd.cp_hqd_eop_control == 8u && mqd.cp_hqd_vmid == 2u && !mqd.cp_hqd_active &&
          bm_rdna2_is_rdna2_device(BM_PCI_VENDOR_AMD, 0x164Eu) &&
          !bm_rdna2_is_rdna2_device(BM_PCI_VENDOR_AMD, 0x67DFu), "MQD fields/IDs");

    struct bm_pci_device vg = { 0 };
    vg.vendor_id = BM_PCI_VENDOR_AMD;
    vg.device_id = BM_PCI_DEV_VANGOGH;
    vg.bars[0] = (struct bm_pci_bar){ .base = 0x100000000ull, .size = 256ull << 20, .is_64bit = 1, .prefetchable = 1, .valid = 1 };
    vg.bars[2] = (struct bm_pci_bar){ .base = 0x110000000ull, .size = 2ull << 20,   .is_64bit = 1, .prefetchable = 1, .valid = 1 };
    vg.bars[4] = (struct bm_pci_bar){ .base = 0xF000ull,      .size = 256ull,       .is_io = 1,    .valid = 1 };
    vg.bars[5] = (struct bm_pci_bar){ .base = 0xFE400000ull,  .size = 512ull << 10, .valid = 1 };
    struct bm_rdna2_apertures ap;
    CHECK(bm_rdna2_classify_bars(&vg, &ap) == BM_OK && ap.is_vangogh && ap.is_rdna2 &&
          ap.vram_valid && ap.doorbell_valid && ap.mmio_valid && ap.mmio_base == 0xFE400000ull, "VG BAR classify");
    vg.vendor_id = BM_PCI_VENDOR_NVIDIA;
    CHECK(bm_rdna2_classify_bars(&vg, &ap) == BM_ERR_PCI, "non-AMD BAR");
    vg.vendor_id = BM_PCI_VENDOR_AMD;
    vg.bars[5].valid = 0u;
    CHECK(bm_rdna2_classify_bars(&vg, &ap) == BM_ERR_PCI, "no BAR5");

    uint8_t * ecam = (uint8_t *)aligned_alloc(1u << 20, 1u << 20);
    uint8_t * pt = (uint8_t *)aligned_alloc(BM_PAGE_SIZE, 32u * BM_PAGE_SIZE);
    uint8_t * amem = (uint8_t *)aligned_alloc(BM_PAGE_SIZE, 16384u);
    CHECK(ecam && pt && amem, "probe alloc");
    memset(pt, 0, 32u * BM_PAGE_SIZE);
    memset(amem, 0, 16384u);
    init_ecam_vg(ecam, 2u, 3u, 0u, 0x8000000Cu, 0x9000000Cu, 0xFE400000u);
    struct bm_boot b;
    init_boot(&b, pt, 32u, ecam, 0u, 0x80000000ull);
    struct bm_gpu_state gs;
    struct bm_arena ar = { amem, 16384u, 0u };
    int ok = bm_gpu_probe_and_init(&b, &ar, &gs) == BM_OK && !gs.gpu_ready && !strcmp(gs.fallback_reason, "no_fw");
    uint8_t fw[BM_GPU_FW_HDR_SIZE + 64u] = { 0 };
    for (size_t i = 0; i < 64u; ++i) fw[BM_GPU_FW_HDR_SIZE + i] = (uint8_t)(0x50u + i);
    write_srfw(fw, BM_GPU_FW_VERSION, BM_PCI_VENDOR_AMD, BM_PCI_DEV_VANGOGH, 64u);
    set_boot_fw(&b, fw, sizeof(fw));
    fw[BM_GPU_FW_HDR_SIZE] ^= 0xFFu;
    ar.used = 0u;
    ok = ok && bm_gpu_probe_and_init(&b, &ar, &gs) == BM_OK && !strcmp(gs.fallback_reason, "fw_invalid");
    fw[BM_GPU_FW_HDR_SIZE] ^= 0xFFu;
    ar.used = 0u;
    ok = ok && bm_gpu_probe_and_init(&b, &ar, &gs) == BM_OK && gs.fw_verified && gs.mmio_mapped &&
         bm_paging_test_is_uc_rw_nx(b.cr3_phys, 0xFE400000ull, b.pat_uc_idx) &&
         gs.rdna2.mqd_ready && gs.rdna2.pm4_ring_ready && gs.rdna2.smoke_dwords == 37u &&
         !gs.gpu_ready && !strcmp(gs.fallback_reason, "rdna2_pm4_staged_psp_bringup_pending");
    struct bm_arena tiny = { amem, 512u, 0u };
    ok = ok && bm_gpu_probe_and_init(&b, &tiny, &gs) == BM_OK && !strcmp(gs.fallback_reason, "ring_oom");
    wr32(ecam + (2u << 15), (0x67DFu << 16) | BM_PCI_VENDOR_AMD);
    wr16(fw + 10, 0x67DFu);
    bm_sha256(fw, sizeof(fw), b.gpu_fw_sha256);
    ar.used = 0u;
    ok = ok && bm_gpu_probe_and_init(&b, &ar, &gs) == BM_OK && !gs.rdna2.apertures.is_rdna2 && !strcmp(gs.fallback_reason, "no_mmio_bar");
    free(ecam);
    free(pt);
    free(amem);
    CHECK(ok, "RDNA2 probe integration failed");
    return 1;
}

static size_t build_v2_bundle(uint8_t * out, size_t cap, int inc_mec1, size_t wrap_sz) {
    uint8_t toc[320], asd[384], rlc[384], mec[384];
    if (wrap_sz) {
        make_ucode(toc, wrap_sz, 0x01u);
        make_ucode(asd, wrap_sz + 64u, 0x21000119u);
    } else {
        memset(toc, 0x11, 128u);
        memset(asd, 0x22, 128u);
    }
    make_ucode(rlc, wrap_sz ? 384u : 192u, 0x105u);
    make_ucode(mec, wrap_sz ? 384u : 192u, 0x37u);
    const uint32_t ts[4] = { BM_PSP_FW_TYPE_PSP_TOC, BM_PSP_FW_TYPE_PSP_ASD, BM_PSP_FW_TYPE_RLC_G, BM_PSP_FW_TYPE_CP_MEC_ME1 };
    const uint8_t * ps[4] = { toc, asd, rlc, mec };
    const uint32_t sz[4] = {
        (uint32_t)(wrap_sz ? wrap_sz : 128u), (uint32_t)(wrap_sz ? wrap_sz + 64u : 128u),
        (uint32_t)(wrap_sz ? 384u : 192u), (uint32_t)(wrap_sz ? 384u : 192u)
    };
    const int keep[4] = { 1, 1, 1, inc_mec1 };
    uint32_t n = (uint32_t)(3 + (inc_mec1 != 0));
    uint32_t cur = (BM_RDNA2_FW_BUNDLE_HDR_SIZE + n * BM_RDNA2_FW_ENTRY_SIZE + 255u) & ~255u;
    size_t hdr_skip = wrap_sz ? 0u : BM_GPU_FW_HDR_SIZE;
    if (hdr_skip + cur + n * 512u > cap) {
        return 0u;
    }
    memset(out, 0, cap);
    uint8_t * p = out + hdr_skip;
    wr32(p, BM_RDNA2_FW_BUNDLE_MAGIC);
    wr32(p + 4, n);
    for (uint32_t i = 0, idx = 0; i < 4u; ++i) {
        if (!keep[i]) {
            continue;
        }
        uint8_t * ep = p + 16u + idx++ * 48u;
        wr32(ep, ts[i]);
        wr32(ep + 4, cur);
        wr32(ep + 8, sz[i]);
        memcpy(p + cur, ps[i], sz[i]);
        bm_sha256(p + cur, sz[i], ep + 16);
        cur = (cur + sz[i] + 255u) & ~255u;
    }
    if (!wrap_sz) {
        write_srfw(out, BM_GPU_FW_VERSION_V2, BM_PCI_VENDOR_AMD, BM_PCI_DEV_VANGOGH, cur);
    }
    return hdr_skip + cur;
}

static int test_rdna2_psp_v2_bundle_and_ring(void) {
    uint8_t ucode[192], fw[2560], inc[2560], wsha[32];
    uint32_t u_off = 0, u_sz = 0, u_ver = 0;
    make_ucode(ucode, 192u, 0x42u);
    CHECK(bm_rdna2_validate_amd_ucode_hdr(ucode, 192u, &u_off, &u_sz, &u_ver) == BM_OK &&
          u_off == 64u && u_sz == 128u && u_ver == 0x42u &&
          bm_rdna2_validate_amd_ucode_hdr(ucode, 16u, NULL, NULL, NULL) == BM_ERR_TRUNCATED, "ucode hdr");
    ucode[8] = ucode[9] = 0u;
    CHECK(bm_rdna2_validate_amd_ucode_hdr(ucode, 192u, NULL, NULL, NULL) == BM_ERR_GPU, "ucode maj=0");
    make_ucode(ucode, 192u, 0x42u);
    wr32(ucode + 20, 256u);
    CHECK(bm_rdna2_validate_amd_ucode_hdr(ucode, 192u, NULL, NULL, NULL) == BM_ERR_TRUNCATED, "ucode oob");

    const size_t fw_len = build_v2_bundle(fw, sizeof(fw), 1, 0u);
    const size_t inc_len = build_v2_bundle(inc, sizeof(inc), 0, 0u);
    CHECK(fw_len > 0u && inc_len > 0u, "build_v2_bundle");
    bm_sha256(fw, fw_len, wsha);
    struct bm_gpu_fw_header hdr, ihdr;
    struct bm_rdna2_fw_bundle bdl;
    const uint8_t * pl = NULL, * ipl = NULL;
    CHECK(bm_gpu_fw_verify(fw, fw_len, BM_PCI_VENDOR_AMD, BM_PCI_DEV_VANGOGH, wsha, &hdr, &pl) == BM_OK &&
          hdr.version == BM_GPU_FW_VERSION_V2 && bm_rdna2_psp_parse_bundle(pl, hdr.payload_size, &bdl) == BM_OK &&
          bdl.n_entries == 4u && bdl.has_toc && bdl.has_asd && bdl.has_rlc && bdl.has_mec1, "SRFW v2 parse");
    fw[BM_GPU_FW_HDR_SIZE + 256u] ^= 1u;
    CHECK(bm_rdna2_psp_parse_bundle(pl, hdr.payload_size, &bdl) == BM_ERR_HASH, "v2 tamper");
    fw[BM_GPU_FW_HDR_SIZE + 256u] ^= 1u;
    CHECK(bm_gpu_fw_verify(inc, inc_len, BM_PCI_VENDOR_AMD, BM_PCI_DEV_VANGOGH, NULL, &ihdr, &ipl) == BM_OK &&
          bm_rdna2_psp_parse_bundle(ipl, ihdr.payload_size, &bdl) == BM_ERR_GPU, "v2 missing MEC1");

    struct bm_psp_rb_frame frames[BM_PSP_RING_FRAMES];
    struct bm_psp_cmd_buf cmds[BM_PSP_MAX_STAGED_CMDS];
    volatile uint32_t fmem = 0u;
    struct bm_psp_ring ring;
    uint32_t staged = 99u;
    CHECK(bm_rdna2_psp_ring_init(&ring, frames, BM_PSP_RING_FRAMES, &fmem) == BM_OK &&
          bm_rdna2_psp_parse_bundle(pl, hdr.payload_size, &bdl) == BM_OK &&
          bm_rdna2_psp_stage_bringup(&ring, cmds, BM_PSP_MAX_STAGED_CMDS, &bdl, 0x01000010ull, BM_PSP_TMR_DEFAULT_BYTES, &staged) == BM_ERR_ARG &&
          bm_rdna2_psp_stage_bringup(&ring, cmds, 4u, &bdl, 0x01000000ull, BM_PSP_TMR_DEFAULT_BYTES, &staged) == BM_ERR_OOM &&
          bm_rdna2_psp_ring_pending(&ring) == 0u &&
          bm_rdna2_psp_stage_bringup(&ring, cmds, BM_PSP_MAX_STAGED_CMDS, &bdl, 0x02000000ull, BM_PSP_TMR_DEFAULT_BYTES, &staged) == BM_OK &&
          staged == 5u && cmds[0].cmd_id == BM_PSP_CMD_LOAD_TOC && cmds[1].cmd_id == BM_PSP_CMD_SETUP_TMR &&
          cmds[2].cmd_id == BM_PSP_CMD_LOAD_ASD && cmds[3].param2 == BM_PSP_FW_TYPE_RLC_G && cmds[4].param2 == BM_PSP_FW_TYPE_CP_MEC_ME1 &&
          frames[0].fence_value == 1u && frames[4].fence_value == 5u, "PSP staging");

    uint8_t * ecam = (uint8_t *)calloc(1u, 1u << 20);
    uint8_t * pt = (uint8_t *)aligned_alloc(4096u, 32u * 4096u);
    uint8_t * amem = (uint8_t *)aligned_alloc(4096u, 32768u);
    CHECK(ecam && pt && amem, "v2 probe alloc");
    memset(pt, 0, 32u * 4096u);
    memset(amem, 0, 32768u);
    init_ecam_vg(ecam, 2u, 2u, 0u, 0x8000000Cu, 0x9000000Cu, 0xFE400000u);
    struct bm_boot b;
    init_boot(&b, pt, 32u, ecam, 0u, 0x80000000ull);
    set_boot_fw(&b, fw, fw_len);
    struct bm_arena ar = { amem, 32768u, 0u };
    struct bm_gpu_state gs;
    int ok = bm_gpu_probe_and_init(&b, &ar, &gs) == BM_OK && gs.fw_verified && gs.rdna2.psp_bundle_verified &&
             gs.rdna2.psp_ring_ready && gs.rdna2.psp_components == 4u && gs.rdna2.psp_cmds_staged == 5u &&
             !gs.gpu_ready && !strcmp(gs.fallback_reason, "rdna2_psp_v2_staged_hw_fence_pending");
    free(ecam);
    free(pt);
    free(amem);
    CHECK(ok, "Van Gogh SRFW v2 probe");
    return 1;
}

struct mock_psp {
    struct bm_psp_ring * ring;
    struct bm_psp_cmd_buf * cmds;
    uint32_t bl_after, bl_r, ring_after, ring_r, ring_st, fail_i, fail_st, to_i, ctrl, db, wptrs[16];
};

static uint32_t mock_rd(void * v, uint32_t reg) {
    struct mock_psp * m = (struct mock_psp *)v;
    if (reg == BM_RDNA2_MM_MP0_SMN_C2PMSG_35) {
        return (m->bl_after && ++m->bl_r >= m->bl_after) ? BM_PSP_C2PMSG_READY_BIT : 0u;
    }
    if (reg == BM_RDNA2_MM_MP0_SMN_C2PMSG_64) {
        return (m->ring_after && ++m->ring_r >= m->ring_after)
            ? (BM_PSP_C2PMSG_READY_BIT | (m->ring_st & BM_PSP_C2PMSG_STATUS_MASK))
            : m->ctrl;
    }
    return 0u;
}

static void mock_wr(void * v, uint32_t reg, uint32_t val) {
    struct mock_psp * m = (struct mock_psp *)v;
    if (reg == BM_RDNA2_MM_MP0_SMN_C2PMSG_64) {
        m->ctrl = val;
    } else if (reg == BM_RDNA2_MM_MP0_SMN_C2PMSG_67 && val && m->db < 16u) {
        uint32_t i = m->db++;
        m->wptrs[i] = val;
        if (i != m->to_i) {
            if (i == m->fail_i && m->cmds) {
                m->cmds[i].resp_status = m->fail_st;
            }
            if (m->ring && m->ring->fence_mem) {
                *m->ring->fence_mem = i + 1u;
            }
        }
    }
}

static void mock_ud(void * v, uint32_t u) {
    (void)v;
    (void)u;
}

static int test_rdna2_psp_v2_wrapped_toc_asd_and_mmio_submit(void) {
    uint8_t payload[4096];
    const size_t plen = build_v2_bundle(payload, sizeof(payload), 1, 320u);
    struct bm_rdna2_fw_bundle bdl;
    CHECK(plen > 0u && bm_rdna2_psp_parse_bundle(payload, plen, &bdl) == BM_OK &&
          bdl.entries[0].ucode_offset == 64u && bdl.entries[0].ucode_size == 256u &&
          bdl.entries[0].ucode_version == 1u && bdl.entries[1].ucode_offset == 64u &&
          bdl.entries[1].ucode_size == 320u && bdl.entries[1].ucode_version == 0x21000119u, "wrapped TOC/ASD");

    struct bm_psp_rb_frame frames[BM_PSP_RING_FRAMES];
    struct bm_psp_cmd_buf * cmds = (struct bm_psp_cmd_buf *)aligned_alloc(64u, BM_PSP_MAX_STAGED_CMDS * sizeof(*cmds));
    CHECK(cmds != NULL, "cmds alloc");
    volatile uint32_t fmem = 0u;
    struct bm_psp_ring ring;
    uint32_t staged = 0u;
    int ok = bm_rdna2_psp_ring_init(&ring, frames, BM_PSP_RING_FRAMES, &fmem) == BM_OK &&
             bm_rdna2_psp_stage_bringup(&ring, cmds, BM_PSP_MAX_STAGED_CMDS, &bdl, 0x02000000ull, BM_PSP_TMR_DEFAULT_BYTES, &staged) == BM_OK &&
             staged == 5u && cmds[0].param2 == 256u && cmds[2].param2 == 320u &&
             (((uint64_t)cmds[0].param1 << 32) | cmds[0].param0) == (uint64_t)(uintptr_t)(bdl.entries[0].data_ptr + 64u) &&
             (((uint64_t)cmds[2].param1 << 32) | cmds[2].param0) == (uint64_t)(uintptr_t)(bdl.entries[1].data_ptr + 64u);

    const struct { uint32_t bl, rst, toi, fi, fst, eok, eto, edone, est; } cs[] = {
        { 2u, 0u, 99u, 99u, 0u, 1u, 0u, 5u, 0u }, { 0u, 0u, 99u, 99u, 0u, 0u, 1u, 0u, 0u },
        { 1u, 11u, 99u, 99u, 0u, 0u, 0u, 0u, 0u }, { 1u, 0u, 1u, 99u, 0u, 0u, 1u, 1u, 0u },
        { 1u, 0u, 99u, 2u, 0xDEADu, 0u, 0u, 2u, 0xDEADu },
    };
    for (size_t i = 0; ok && i < ALEN(cs); ++i) {
        ok = bm_rdna2_psp_ring_init(&ring, frames, BM_PSP_RING_FRAMES, &fmem) == BM_OK &&
             bm_rdna2_psp_stage_bringup(&ring, cmds, BM_PSP_MAX_STAGED_CMDS, &bdl, 0x02000000ull, BM_PSP_TMR_DEFAULT_BYTES, &staged) == BM_OK;
        struct mock_psp m = { &ring, cmds, cs[i].bl, 0, i ? 1u : 2u, 0, cs[i].rst, cs[i].fi, cs[i].fst, cs[i].toi, 0, 0, { 0 } };
        struct bm_rdna2_mmio_ops ops = { &m, mock_rd, mock_wr, mock_ud };
        struct bm_psp_mmio_result res;
        int rc = bm_rdna2_psp_mmio_submit_bringup(&ops, &ring, cmds, staged, i ? 4u : 8u, &res);
        ok = cs[i].eok
            ? (rc == BM_OK && res.cmds_completed == 5u && !res.timed_out && m.db == 5u && m.wptrs[4] == 40u)
            : (rc == BM_ERR_GPU && (!cs[i].eto || res.timed_out) && (!cs[i].est || (res.last_resp_status == cs[i].est && res.cmds_completed == cs[i].edone)));
    }
    free(cmds);
    CHECK(ok, "PSP MMIO submit");
    return 1;
}

struct fdt_w { uint8_t * s; size_t p; };
static void fdt_b(struct fdt_w * w, const char * n) {
    size_t l = strlen(n) + 1u;
    wr_be32(w->s + w->p, 1u);
    w->p += 4u;
    memcpy(w->s + w->p, n, l);
    w->p += (l + 3u) & ~(size_t)3u;
}
static void fdt_e(struct fdt_w * w) {
    wr_be32(w->s + w->p, 2u);
    w->p += 4u;
}
static void fdt_p(struct fdt_w * w, uint32_t noff, const void * v, uint32_t l) {
    wr_be32(w->s + w->p, 3u);
    wr_be32(w->s + w->p + 4, l);
    wr_be32(w->s + w->p + 8, noff);
    w->p += 12u;
    if (l) {
        memcpy(w->s + w->p, v, l);
    }
    w->p += ((size_t)l + 3u) & ~(size_t)3u;
}
static void fdt_u(struct fdt_w * w, uint32_t noff, uint32_t v) {
    uint8_t b[4];
    wr_be32(b, v);
    fdt_p(w, noff, b, 4u);
}
static uint32_t fdt_fin(uint8_t * fdt, struct fdt_w * w, const char * st, uint32_t sz_st) {
    wr_be32(w->s + w->p, 9u);
    w->p += 4u;
    uint32_t sz_s = (uint32_t)w->p, off_st = 40u + sz_s, tot = off_st + sz_st;
    memcpy(fdt + off_st, st, sz_st);
    const uint32_t hdr[6] = { 0xD00DFEEDu, tot, 40u, off_st, sz_st, sz_s };
    static const uint8_t hoffs[6] = { 0, 4, 8, 12, 32, 36 };
    for (int i = 0; i < 6; ++i) {
        wr_be32(fdt + hoffs[i], hdr[i]);
    }
    return tot;
}

struct fdt_op {
    uint8_t kind;
    uint32_t noff;
    const void * ptr;
    uint32_t len;
};

static uint32_t fdt_build(uint8_t * fdt, const struct fdt_op * ops, size_t n, const char * st, uint32_t sz_st) {
    struct fdt_w w = { fdt + 40u, 0u };
    for (size_t i = 0; i < n; ++i) {
        if (ops[i].kind == 1u) {
            fdt_b(&w, (const char *)ops[i].ptr);
        } else if (ops[i].kind == 2u) {
            fdt_e(&w);
        } else if (ops[i].kind == 3u) {
            fdt_p(&w, ops[i].noff, ops[i].ptr, ops[i].len);
        } else {
            fdt_u(&w, ops[i].noff, ops[i].len);
        }
    }
    return fdt_fin(fdt, &w, st, sz_st);
}

static int test_arm64_madt_gicc_spcr_fdt(void) {
    uint8_t madt[44u + 6u * 80u];
    uint8_t spcr[80];
    uint8_t fadt[276];
    init_acpi(madt, "APIC", sizeof(madt));
    const uint64_t mps[6] = { 0, 1, 1, 2, 3, 4 };
    const uint32_t fls[6] = { 1, 1, 1, 8, 1, 0 };
    for (int i = 0; i < 6; ++i) {
        uint8_t * e = madt + 44u + (size_t)i * 80u;
        e[0] = 11u;
        e[1] = 80u;
        wr32(e + 12, fls[i]);
        wr64(e + 68, mps[i]);
    }
    fix_csum(madt, sizeof(madt));
    uint64_t out_m[BM_MAX_CPUS];
    uint64_t pu = 0;
    uint32_t nc = 0;
    uint32_t conduit = 0;
    CHECK(bm_acpi_parse_madt_gicc(madt, sizeof(madt), out_m, &nc) == BM_OK && nc == 4u && out_m[3] == 3u, "GICC");
    madt[9] ^= 0xFFu;
    CHECK(bm_acpi_parse_madt_gicc(madt, sizeof(madt), out_m, &nc) != BM_OK, "GICC bad csum");

    init_acpi(spcr, "SPCR", 80u);
    spcr[36] = 3u;
    wr64(spcr + 44, 0x09040000ull);
    fix_csum(spcr, 80u);
    CHECK(bm_acpi_parse_spcr(spcr, 80u, &pu) == BM_OK && pu == 0x09040000ull, "SPCR");
    spcr[36] = 0u;
    fix_csum(spcr, 80u);
    CHECK(bm_acpi_parse_spcr(spcr, 80u, &pu) != BM_OK, "SPCR non-PL011");

    uint8_t fdt[1024] = { 0 };
    uint8_t fdt2[1536] = { 0 };
    uint8_t r2[8] = { 0 };
    uint8_t ranges[16] = { 0 };
    uint8_t ureg[8] = { 0 };
    static const char s1[] = "#address-cells\0device_type\0reg\0compatible\0method\0";
    wr_be32(r2 + 4, 0x09020000u);
    const struct fdt_op ops1[] = {
        { 1, 0, "", 0 }, { 4, 0, NULL, 2 },
        { 1, 0, "cpus", 0 }, { 4, 0, NULL, 1 },
        { 1, 0, "cpu@0", 0 }, { 3, 15, "cpu", 4 }, { 4, 27, NULL, 0 }, { 2, 0, NULL, 0 },
        { 1, 0, "cpu@1", 0 }, { 3, 15, "cpu", 4 }, { 4, 27, NULL, 1 }, { 2, 0, NULL, 0 },
        { 2, 0, NULL, 0 },
        { 1, 0, "psci", 0 }, { 3, 42, "smc", 4 }, { 2, 0, NULL, 0 },
        { 1, 0, "pl011@9020000", 0 }, { 3, 31, "arm,pl011", 10 }, { 3, 27, r2, 8 }, { 2, 0, NULL, 0 },
        { 2, 0, NULL, 0 },
    };
    uint32_t tot = fdt_build(fdt, ops1, ALEN(ops1), s1, sizeof(s1));
    struct bm_arm64_topo topo;
    CHECK(bm_fdt_parse_topology(fdt, tot, &topo) == BM_OK && topo.n_cpus == 2u &&
          topo.uart_phys == 0x09020000ull && topo.psci_conduit == BM_PSCI_CONDUIT_SMC &&
          bm_fdt_parse_topology(fdt, tot - 8u, &topo) != BM_OK, "FDT 1");

    init_acpi(fadt, "FACP", sizeof(fadt));
    fadt[8] = 6u;
    const struct { uint16_t a; uint32_t c; } fcs[] = {
        { 1, BM_PSCI_CONDUIT_SMC },
        { 3, BM_PSCI_CONDUIT_HVC },
        { 0, BM_PSCI_CONDUIT_NONE },
    };
    for (size_t i = 0; i < ALEN(fcs); ++i) {
        wr16(fadt + 129, fcs[i].a);
        fix_csum(fadt, sizeof(fadt));
        CHECK(bm_acpi_parse_fadt_psci(fadt, sizeof(fadt), &conduit) == BM_OK && conduit == fcs[i].c, "FADT[%zu]", i);
    }
    CHECK(bm_acpi_parse_fadt_psci(fadt, 128u, &conduit) != BM_OK, "FADT short");

    uint8_t madt2[44u + 2u * 80u];
    uint8_t xsdt[52];
    uint8_t rsdp[36] = { 0 };
    init_acpi(madt2, "APIC", sizeof(madt2));
    for (uint32_t i = 0; i < 2u; ++i) {
        uint8_t * e = madt2 + 44u + i * 80u;
        e[0] = 11u;
        e[1] = 80u;
        wr32(e + 12, 1u);
        wr64(e + 68, i);
    }
    fix_csum(madt2, sizeof(madt2));
    init_acpi(xsdt, "XSDT", 52u);
    wr64(xsdt + 36, (uint64_t)(uintptr_t)madt2);
    wr64(xsdt + 44, (uint64_t)(uintptr_t)fadt);
    fix_csum(xsdt, 52u);
    memcpy(rsdp, "RSD PTR ", 8);
    rsdp[15] = 2u;
    wr32(rsdp + 20, 36u);
    wr64(rsdp + 24, (uint64_t)(uintptr_t)xsdt);
    rsdp[8] = (uint8_t)(0u - bm_acpi_sum(rsdp, 20u));
    rsdp[32] = (uint8_t)(0u - bm_acpi_sum(rsdp, 36u));
    CHECK(bm_arm64_discover_topology((uint64_t)(uintptr_t)rsdp, 0ull, &topo) == BM_OK &&
          topo.n_cpus == 2u && topo.psci_conduit == BM_PSCI_CONDUIT_NONE, "2-CPU ACPI");

    static const char s2[] = "#address-cells\0#size-cells\0status\0compatible\0reg\0ranges\0device_type\0";
    wr_be32(ranges + 8, 0x40000000u);
    wr_be32(ranges + 12, 0x00100000u);
    wr_be32(r2 + 4, 0x09010000u);
    wr_be32(ureg, 0x00010000u);
    wr_be32(ureg + 4, 0x1000u);
    const struct fdt_op ops2[] = {
        { 1, 0, "", 0 }, { 4, 0, NULL, 2 }, { 4, 15, NULL, 2 },
        { 1, 0, "cpus", 0 }, { 4, 0, NULL, 1 },
        { 1, 0, "cpu@0", 0 }, { 3, 56, "cpu", 4 }, { 4, 45, NULL, 0 }, { 2, 0, NULL, 0 },
        { 1, 0, "cpu@9", 0 }, { 3, 56, "cpu", 4 }, { 3, 27, "disabled", 9 }, { 4, 45, NULL, 9 }, { 2, 0, NULL, 0 },
        { 2, 0, NULL, 0 },
        { 1, 0, "pl011@9010000", 0 }, { 3, 34, "arm,pl011", 10 }, { 3, 27, "disabled", 9 }, { 3, 45, r2, 8 }, { 2, 0, NULL, 0 },
        { 1, 0, "soc", 0 }, { 4, 0, NULL, 1 }, { 4, 15, NULL, 1 }, { 3, 49, ranges, 16 },
        { 1, 0, "uart@10000", 0 }, { 3, 34, "arm,pl011", 10 }, { 3, 27, "okay", 5 }, { 3, 45, ureg, 8 }, { 2, 0, NULL, 0 },
        { 2, 0, NULL, 0 }, { 2, 0, NULL, 0 },
    };
    uint32_t tot2 = fdt_build(fdt2, ops2, ALEN(ops2), s2, sizeof(s2));
    CHECK(bm_fdt_parse_topology(fdt2, tot2, &topo) == BM_OK && topo.n_cpus == 1u &&
          topo.mpidrs[0] == 0u && topo.uart_phys == 0x40010000ull && topo.uart_src == BM_UART_SRC_FDT, "FDT 2");
    return 1;
}

static int test_scratch_width_2048(void) {
    struct bm_model m = { .n_vocab = 512, .n_ctx_train = 64, .n_embd = 2048, .n_ff = 5632,
                          .n_head = 32, .n_head_kv = 8, .head_dim = 64, .n_rot = 64,
                          .n_layer = 1, .max_cols = 5632, .rope_freq_base = 10000.0f };
    size_t exact = bm_ctx_scratch_bytes(&m, 64u);
    uint8_t * buf = exact ? (uint8_t *)malloc(exact + 1u) : NULL;
    CHECK(buf != NULL, "scratch alloc");
    struct bm_arena a0 = { buf, exact, 0u }, a1 = { buf, exact + 1u, 1u };
    struct bm_ctx ctx;
    int ok = bm_ctx_init(&ctx, &m, 64u, 0u, &a0) == BM_OK && a0.used <= exact &&
             bm_ctx_init(&ctx, &m, 64u, 0u, &a1) == BM_OK && a1.used <= exact + 1u;
    free(buf);
    CHECK(ok, "scratch width 2048");
    return 1;
}

static int test_run_unaligned_vocab(void) {
    uint8_t sha[32];
    memset(sha, 0x3C, 32);
    const uint32_t nv = 5u;
    const size_t total = 60u + nv + (nv + 1u) * 4u + 5u;
    uint8_t * raw = (uint8_t *)calloc(1u, total + 1u);
    CHECK(raw != NULL, "run alloc");
    uint8_t * b = raw + 1u;
    const uint32_t rhdr[] = { BM_RUN_MAGIC, BM_RUN_VERSION };
    memcpy(b, rhdr, sizeof(rhdr));
    memcpy(b + 8, sha, 32);
    const uint32_t rmeta[] = { 16u, 1u, 2u, nv, 2u };
    memcpy(b + 40, rmeta, sizeof(rmeta));
    b[61] = 1u;
    for (uint32_t i = 0; i <= nv; ++i) {
        wr32(b + 60u + nv + i * 4u, i);
    }
    memcpy(b + 60u + nv + (nv + 1u) * 4u, "abcde", 5u);
    struct bm_run run;
    int ok = bm_run_parse((struct bm_span){ b, total }, sha, 64u, nv, &run) == BM_OK &&
             bm_read_le32(run.prompt_ids) == 2u && bm_read_le32(run.piece_offsets + 20u) == 5u;
    free(raw);
    CHECK(ok, "unaligned vocab");
    return 1;
}

static size_t skip_gguf_val(const uint8_t * d, size_t len, size_t pos, uint32_t vt) {
    if (vt <= 1u || vt == 7u) return (pos + 1u <= len) ? pos + 1u : 0u;
    if (vt == 2u || vt == 3u) return (pos + 2u <= len) ? pos + 2u : 0u;
    if (vt >= 4u && vt <= 6u) return (pos + 4u <= len) ? pos + 4u : 0u;
    if (vt >= 10u && vt <= 12u) return (pos + 8u <= len) ? pos + 8u : 0u;
    if (vt == 8u && pos + 8u <= len) {
        uint64_t sl = bm_read_le64(d + pos);
        pos += 8u;
        return (sl <= len - pos) ? pos + (size_t)sl : 0u;
    }
    if (vt == 9u && pos + 12u <= len) {
        uint32_t et = bm_read_le32(d + pos);
        uint64_t cnt = bm_read_le64(d + pos + 4);
        pos += 12u;
        for (uint64_t i = 0; i < cnt && pos; ++i) {
            pos = skip_gguf_val(d, len, pos, et);
        }
        return pos;
    }
    return 0u;
}

static int add_kv(const uint8_t * o, size_t ol, const char * k, uint32_t vt, const uint8_t * v, size_t vl, uint8_t ** ob, size_t * olen) {
    if (ol < 24u) {
        return 0;
    }
    uint64_t nt = bm_read_le64(o + 8), nkv = bm_read_le64(o + 16), kl = strlen(k);
    size_t pos = 24u;
    for (uint64_t i = 0; i < nkv; ++i) {
        pos = skip_gguf_val(o, ol, pos, 8u);
        if (!pos || pos + 4u > ol) return 0;
        pos = skip_gguf_val(o, ol, pos + 4u, bm_read_le32(o + pos));
        if (!pos) return 0;
    }
    size_t kv_end = pos;
    for (uint64_t i = 0; i < nt; ++i) {
        pos = skip_gguf_val(o, ol, pos, 8u);
        if (!pos || pos + 4u > ol) return 0;
        pos += 4u + (size_t)bm_read_le32(o + pos) * 8u + 12u;
        if (pos > ol) return 0;
    }
    size_t ti_end = pos, odo = (ti_end + 31u) & ~(size_t)31u, ndo = (ti_end + 12u + kl + vl + 31u) & ~(size_t)31u;
    if (odo > ol) return 0;
    uint8_t * nb = (uint8_t *)calloc(1u, ndo + (ol - odo));
    if (!nb) return 0;
    memcpy(nb, o, kv_end);
    wr64(nb + 16, nkv + 1ull);
    size_t w = kv_end;
    wr64(nb + w, kl);
    w += 8u;
    memcpy(nb + w, k, kl);
    w += kl;
    wr32(nb + w, vt);
    w += 4u;
    memcpy(nb + w, v, vl);
    w += vl;
    memcpy(nb + w, o + kv_end, ti_end - kv_end);
    memcpy(nb + ndo, o + odo, ol - odo);
    *ob = nb; *olen = ndo + (ol - odo);
    return 1;
}

static int test_console_clip_and_sentinel(void) {
    uint32_t * fb = (uint32_t *)calloc(176u * 32u, 4u);
    CHECK(fb != NULL, "fb alloc");
    struct bm_gop_info gop = { (uint64_t)(uintptr_t)fb, 176u * 32u * 4u, 160u, 32u, 176u, BM_PIX_BGRX };
    struct bm_console con;
    int ok = bm_console_init(&con, &gop) == BM_OK;
    fb[160] = 0x5A5A5A5Au;
    if (ok) bm_console_render_digest_test(&con);
    uint32_t c_b = (ok && fb[160] == 0x5A5A5A5Au) ? bm_console_region_digest(&con, 0, 0, 128, 16) : 0u;
    gop.pixel_format = BM_PIX_RGBX;
    ok = ok && bm_console_init(&con, &gop) == BM_OK;
    if (ok) bm_console_render_digest_test(&con);
    uint32_t c_r = ok ? bm_console_region_digest(&con, 0, 0, 128, 16) : 0u;
    free(fb);
    CHECK(c_b && c_b == c_r, "GOP digest %08x/%08x", c_r, c_b);
    return 1;
}

static int g_mock_calls = 0, g_mock_fail_until = 0;
static EFI_STATUS EFIAPI mock_get_map(uintptr_t * sz, EFI_MEMORY_DESCRIPTOR * map, uintptr_t * key, uintptr_t * ds, uint32_t * dv) {
    if (*sz < 96u) {
        *sz = 96u;
        return EFI_BUFFER_TOO_SMALL;
    }
    *sz = 96u; *ds = 48u; *dv = 1u; *key = (uintptr_t)(100 + g_mock_calls);
    if (map) memset(map, 0, 96u);
    return EFI_SUCCESS;
}
static EFI_STATUS EFIAPI mock_exit(EFI_HANDLE img, uintptr_t key) {
    (void)img;
    (void)key;
    return (++g_mock_calls <= g_mock_fail_until) ? EFI_INVALID_PARAMETER : EFI_SUCCESS;
}
static int test_ebs_stale_key_retry(void) {
    uint8_t buf[4096];
    struct bm_boot b = { 0 };
    g_mock_calls = 0;
    g_mock_fail_until = 2;
    CHECK(bm_exit_boot_with_ops(NULL, &b, buf, sizeof(buf), mock_get_map, mock_exit, 4) == EFI_SUCCESS && b.ebs_retries == 2u, "EBS retry");
    memset(&b, 0, sizeof(b));
    g_mock_calls = 0;
    g_mock_fail_until = 10;
    CHECK(bm_exit_boot_with_ops(NULL, &b, buf, sizeof(buf), mock_get_map, mock_exit, 3) == EFI_ABORTED, "EBS abort");
    return 1;
}

static const uint8_t * find_b(const uint8_t * hay, size_t hl, const char * needle) {
    size_t nl = strlen(needle);
    for (size_t i = 0; nl && hl >= nl && i <= hl - nl; ++i) {
        if (!memcmp(hay + i, needle, nl)) return hay + i;
    }
    return NULL;
}

static int test_negative_parsers(const uint8_t * g, size_t gl, const uint8_t * r, size_t rl) {
    uint8_t * am = (uint8_t *)malloc(8u << 20), * tmp = (uint8_t *)malloc(gl + 32u);
    CHECK(am && tmp, "neg alloc");
    struct bm_model m;
    struct bm_run run;
    struct bm_arena a = { am, 8u << 20, 0 }, tiny = { am, 512u, 0 };
    int ok = bm_gguf_open((struct bm_span){ g, 16u }, &m, &a) == BM_ERR_TRUNCATED &&
             bm_gguf_open((struct bm_span){ g, gl }, &m, &tiny) == BM_ERR_OOM;
    memcpy(tmp, g, gl);
    tmp[0] = 'X';
    a.used = 0;
    ok = ok && bm_gguf_open((struct bm_span){ tmp, gl }, &m, &a) == BM_ERR_GGUF;
    memcpy(tmp, g, gl);
    a.used = 0;
    ok = ok && bm_gguf_open((struct bm_span){ tmp, gl - 128u }, &m, &a) == BM_ERR_TRUNCATED;
    const uint8_t * kp = find_b(tmp, gl, "llama.attention.head_count_kv");
    if (kp) {
        wr32(tmp + (size_t)(kp - tmp) + strlen("llama.attention.head_count_kv") + 4u, 3u);
    }
    a.used = 0;
    ok = ok && kp && bm_gguf_open((struct bm_span){ tmp, gl }, &m, &a) == BM_ERR_SHAPE;
    memcpy(tmp, g, gl);
    const uint8_t * ap = find_b(tmp, gl, "general.architecture");
    if (ap) {
        tmp[(size_t)(ap - tmp) + strlen("general.architecture") + 12u] = 'x';
    }
    a.used = 0;
    ok = ok && ap && bm_gguf_open((struct bm_span){ tmp, gl }, &m, &a) == BM_ERR_TYPE;

    uint8_t sha[32];
    bm_sha256(g, gl, sha);
    sha[0] ^= 0xFFu;
    ok = ok && bm_run_parse((struct bm_span){ r, rl }, sha, 2048u, 512u, &run) == BM_ERR_HASH;
    sha[0] ^= 0xFFu;
    ok = ok && bm_run_parse((struct bm_span){ r, rl }, sha, 4u, 512u, &run) == BM_ERR_CTX;

    const struct { const char * k; float v; int ok; } rcs[] = {
        { "llama.rope.scaling.factor", 2.0f, 0 },
        { "llama.rope.scaling.attn_factor", 1.0f, 0 },
        { "llama.rope.scaling.factor", 1.0f, 1 },
    };
    for (size_t i = 0; ok && i < ALEN(rcs); ++i) {
        uint8_t * rb = NULL;
        size_t rbl = 0;
        ok = add_kv(g, gl, rcs[i].k, 6u, (const uint8_t *)&rcs[i].v, 4u, &rb, &rbl);
        if (ok) {
            a.used = 0;
            int rc = bm_gguf_open((struct bm_span){ rb, rbl }, &m, &a);
            ok = rcs[i].ok ? (rc == BM_OK) : (rc == BM_ERR_TYPE || rc == BM_ERR_GGUF);
            free(rb);
        }
    }
    memcpy(tmp, g, gl);
    memset(tmp + gl, 0, 32u);
    const uint8_t * tp = find_b(tmp, gl, "token_embd.weight");
    if (ok && tp) {
        size_t op = (size_t)(tp - tmp) + strlen("token_embd.weight") + 24u;
        wr64(tmp + op, bm_read_le64(tmp + op) + 4ull);
        a.used = 0;
        ok = bm_gguf_open((struct bm_span){ tmp, gl + 32u }, &m, &a) == BM_ERR_GGUF;
    } else {
        ok = 0;
    }
    free(tmp);
    free(am);
    CHECK(ok, "negative parser checks");
    return 1;
}

struct gen_rec { uint32_t count, tokens[256]; };
static void on_tok(void * u, uint32_t pos, uint32_t tid) {
    (void)pos;
    struct gen_rec * r = (struct gen_rec *)u;
    if (r->count < 256u) r->tokens[r->count++] = tid;
}

static int verify_oracle_parity(const char * gp, const char * rp, const char * refp, uint32_t avx2) {
    uint8_t * gb = NULL, * rb = NULL, * refb = NULL, * am = NULL;
    float * lg = NULL;
    size_t gl = 0, rl = 0, refl = 0;
    int ok = 0;
    if (!read_file_alloc(gp, &gb, &gl) || !read_file_alloc(rp, &rb, &rl) || !read_file_alloc(refp, &refb, &refl) ||
        !test_negative_parsers(gb, gl, rb, rl)) goto done;
    uint8_t sha[32];
    bm_sha256(gb, gl, sha);
    am = (uint8_t *)malloc(16u << 20);
    struct bm_arena ar = { am, 16u << 20, 0 };
    struct bm_model m; struct bm_run run; struct bm_ctx ctx;
    if (!am || bm_gguf_open((struct bm_span){ gb, gl }, &m, &ar) != BM_OK ||
        bm_run_parse((struct bm_span){ rb, rl }, sha, m.n_ctx_train, m.n_vocab, &run) != BM_OK ||
        bm_ctx_init(&ctx, &m, run.n_ctx, avx2, &ar) != BM_OK || refl < 60u || memcmp(refb, "SRRF", 4)) goto done;
    uint32_t rnp = bm_read_le32(refb + 44), rng = bm_read_le32(refb + 48), rnv = bm_read_le32(refb + 52), rns = bm_read_le32(refb + 56);
    size_t roff = 60u + rnp * 4u;
    const uint8_t * rg = refb + roff;
    roff += rng * 5u;
    lg = (float *)malloc((size_t)m.n_vocab * 4u);
    if (!lg) goto done;
    uint32_t last = 0u;
    double max_nmse = 0.0;
    for (uint32_t s = 0; s < rns; ++s) {
        uint32_t tin = (s < run.n_prompt) ? bm_read_le32(run.prompt_ids + s * 4u) : last;
        if (bm_forward(&ctx, tin, s, lg) != BM_OK || bm_read_le32(refb + roff) != s || bm_read_le32(refb + roff + 4) != tin) goto done;
        const uint8_t * rl_p = refb + roff + 8u;
        roff += 8u + (size_t)rnv * 4u;
        double num = 0.0, den = 0.0;
        uint32_t bi = 0u, rbi = 0u;
        float bv = lg[0];
        float rbv = 0.0f;
        memcpy(&rbv, rl_p, 4);
        for (uint32_t v = 0; v < rnv; ++v) {
            float rv = 0.0f;
            memcpy(&rv, rl_p + v * 4u, 4);
            if (!isfinite(lg[v]) || !isfinite(rv)) {
                goto done;
            }
            double d = (double)lg[v] - (double)rv;
            num += d * d;
            den += (double)rv * (double)rv;
            if (lg[v] > bv) {
                bv = lg[v];
                bi = v;
            }
            if (rv > rbv) {
                rbv = rv;
                rbi = v;
            }
        }
        double nmse = den ? num / den : num;
        if (nmse > max_nmse) max_nmse = nmse;
        if (nmse >= 1e-4 || bi != rbi) goto done;
        last = bi;
        if (s + 1u >= run.n_prompt && last != bm_read_le32(rg + (s + 1u - run.n_prompt) * 4u)) goto done;
    }
    printf("PASS parity(%s, %s): steps=%u max_nmse=%.3e\n", gp, avx2 ? "avx2" : "scalar", rns, max_nmse);
    if (run.n_gen > 1u) {
        uint8_t * me = (uint8_t *)calloc(1u, m.n_vocab);
        if (!me) goto done;
        memcpy(me, run.eog_table, m.n_vocab);
        uint32_t fg = bm_read_le32(rg);
        me[fg] = 1u;
        struct bm_run er = run; er.eog_table = me;
        for (uint32_t stop = 1u; ; stop = 0u) {
            struct gen_rec rec = { 0 }; struct bm_gen_stats st = { 0 }; ar.used = 0u;
            if (bm_gguf_open((struct bm_span){ gb, gl }, &m, &ar) != BM_OK ||
                bm_ctx_init(&ctx, &m, er.n_ctx, avx2, &ar) != BM_OK ||
                bm_generate(&ctx, &er, lg, stop, NULL, on_tok, &rec, &st) != BM_OK ||
                st.tokens_gen != (stop ? 1u : er.n_gen) || rec.count != st.tokens_gen ||
                (stop && (st.steps_done != er.n_prompt || rec.tokens[0] != fg))) {
                free(me);
                goto done;
            }
            if (!stop) break;
        }
        free(me);
    }
    ok = 1;
done:
    free(lg);
    free(am);
    free(gb);
    free(rb);
    free(refb);
    return ok;
}

int main(int argc, char ** argv) {
    static int (*const tests[])(void) = {
        test_sha256_kat, test_math_accuracy, test_quant_kernels, test_q8_tie_breaking, test_smp_partition,
        test_acpi_madt_parser, test_acpi_mcfg_and_pci_bars, test_pci_ecam_gop_and_paging_uc,
        test_gpu_ring_and_fw_verify, test_rdna2_pm4_mqd_and_probe, test_rdna2_psp_v2_bundle_and_ring,
        test_rdna2_psp_v2_wrapped_toc_asd_and_mmio_submit, test_arm64_madt_gicc_spcr_fdt,
        test_scratch_width_2048, test_run_unaligned_vocab, test_console_clip_and_sentinel, test_ebs_stale_key_retry,
    };
    for (size_t i = 0; i < ALEN(tests); ++i) {
        if (!tests[i]()) return 1;
    }
    for (int i = 1; i + 2 < argc; i += 3) {
        if (!verify_oracle_parity(argv[i], argv[i + 1], argv[i + 2], 0u)) return 1;
#if defined(__GNUC__) || defined(__clang__)
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") &&
            !verify_oracle_parity(argv[i], argv[i + 1], argv[i + 2], 1u)) return 1;
#endif
    }
    printf("ALL HOSTED CORE TESTS PASSED\n");
    return 0;
}

#ifdef BM_HOSTED_TEST
EFI_STATUS bm_read_inputs(EFI_HANDLE image, struct bm_boot * b) {
    (void)image;
    (void)b;
    return EFI_SUCCESS;
}
EFI_STATUS bm_capture_gop(struct bm_boot * b) {
    (void)b;
    return EFI_SUCCESS;
}
int bm_paging_build_and_verify(struct bm_boot * b) {
    (void)b;
    return BM_OK;
}
void bm_uart_set_base(uint64_t phys_base) {
    (void)phys_base;
}
uint64_t bm_uart_get_base(void) {
    return 0x3F8ull;
}
uint32_t bm_cpu_init_simd(void) {
    return BM_CPU_SSE2;
}
int bm_cpu_init_pat(uint64_t * out_pat) {
    if (out_pat) *out_pat = 0x0007040100070406ull;
    return BM_OK;
}
void bm_setup_sys_tables(struct bm_boot * b) {
    (void)b;
}
int bm_smp_prepare_trampoline(const struct bm_boot * b) {
    (void)b;
    return BM_OK;
}
uint32_t bm_smp_init(const struct bm_boot * b) {
    (void)b;
    return 4u;
}
uint32_t bm_smp_num_cores(void) {
    return 4u;
}
uint32_t bm_smp_pat_ok(void) {
    return 1u;
}
uint64_t bm_smp_worker_rows(uint32_t idx) {
    (void)idx;
    return 0ull;
}
void bm_smp_reset_stats(void) {
}
uint64_t bm_read_cycles(void) {
    return 0ull;
}
void bm_smp_parallel_for(uint32_t lo, uint32_t hi, bm_smp_fn fn, void * ctx) {
    for (uint32_t w = 0u; w < 4u; ++w) {
        uint32_t wlo = 0u, whi = 0u;
        bm_smp_partition(lo, hi, w, 4u, &wlo, &whi);
        if (wlo < whi) fn(ctx, wlo, whi, w);
    }
}
void bm_uart_init(void) {
}
void bm_uart_putc(char c) {
    (void)c;
}
void bm_uart_puts(const char * s) {
    (void)s;
}
_Noreturn void bm_enter(struct bm_boot * b) {
    (void)b;
    abort();
}
_Noreturn void bm_halt_forever(void) {
    abort();
}
#endif
