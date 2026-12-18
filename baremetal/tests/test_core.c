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

static uint32_t rd_u32_le(const uint8_t * p) {
    uint32_t v = 0;
    memcpy(&v, p, 4);
    return v;
}

static int read_file_alloc(const char * path, uint8_t ** out_buf, size_t * out_len) {
    FILE * f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return 0;
    }
    long sz = ftell(f);
    if (sz < 0) {
        fclose(f);
        return 0;
    }
    rewind(f);
    uint8_t * buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(f);
        return 0;
    }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return 0;
    }
    fclose(f);
    *out_buf = buf;
    *out_len = (size_t)sz;
    return 1;
}

static int test_sha256_kat(void) {
    uint8_t digest[32];
    static const uint8_t exp_empty[32] = {
        0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24,
        0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55
    };
    static const uint8_t exp_abc[32] = {
        0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
    };
    bm_sha256((const uint8_t *)"", 0, digest);
    if (memcmp(digest, exp_empty, 32) != 0) {
        fprintf(stderr, "FAIL: sha256 empty\n");
        return 0;
    }
    bm_sha256((const uint8_t *)"abc", 3, digest);
    if (memcmp(digest, exp_abc, 32) != 0) {
        fprintf(stderr, "FAIL: sha256 abc\n");
        return 0;
    }
    return 1;
}

static int test_math_accuracy(void) {
    for (int i = -2000; i <= 2000; ++i) {
        float x = (float)i * 0.02f;
        float e_bm = bm_expf(x);
        float e_ref = expf(x);
        if (!isfinite(e_ref)) continue;
        float rel = fabsf(e_bm - e_ref) / (fabsf(e_ref) + 1e-30f);
        if (rel > 1e-5f) {
            fprintf(stderr, "FAIL: expf(%g) got=%g ref=%g rel=%g\n", x, e_bm, e_ref, rel);
            return 0;
        }
        float s_bm = 0.0f, c_bm = 0.0f;
        bm_sincosf(x * 3.1f, &s_bm, &c_bm);
        float s_ref = sinf(x * 3.1f);
        float c_ref = cosf(x * 3.1f);
        if (fabsf(s_bm - s_ref) > 1e-5f || fabsf(c_bm - c_ref) > 1e-5f) {
            fprintf(stderr, "FAIL: sincosf(%g)\n", x * 3.1f);
            return 0;
        }
    }
    for (int i = 1; i <= 1000; ++i) {
        float x = (float)i * 0.137f;
        float sq_bm = bm_sqrtf(x);
        float sq_ref = sqrtf(x);
        if (fabsf(sq_bm - sq_ref) > 1e-6f * sq_ref) {
            fprintf(stderr, "FAIL: sqrtf(%g)\n", x);
            return 0;
        }
        float lg_bm = bm_logf(x);
        float lg_ref = logf(x);
        if (fabsf(lg_bm - lg_ref) > 1e-5f * (fabsf(lg_ref) + 1.0f)) {
            fprintf(stderr, "FAIL: logf(%g) got=%g ref=%g\n", x, lg_bm, lg_ref);
            return 0;
        }
    }
    return 1;
}

static int test_quant_kernels(void) {
    const uint32_t k = 128u;
    float a_f32[128], b_f32[128];
    uint16_t a_f16[128];
    struct bm_block_q4_0 w_q4[4];
    struct bm_block_q8_0 w_q8[4], x_q8[4];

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
            uint8_t lo = (uint8_t)((ib * 3u + j) & 0xfu);
            uint8_t hi = (uint8_t)((ib * 5u + j + 7u) & 0xfu);
            w_q4[ib].qs[j] = (uint8_t)(lo | (hi << 4));
        }
    }

    float f32_s = bm_dot_f32_scalar(a_f32, b_f32, k);
    float f32_a = bm_dot_f32_avx2(a_f32, b_f32, k);
    if (fabsf(f32_s - f32_a) > 1e-4f) {
        fprintf(stderr, "FAIL: f32 scalar=%g avx2=%g\n", f32_s, f32_a);
        return 0;
    }

    float f16_s = bm_dot_f16_scalar(a_f16, b_f32, k);
    float f16_a = bm_dot_f16_avx2(a_f16, b_f32, k);
    if (fabsf(f16_s - f16_a) > 1e-4f) {
        fprintf(stderr, "FAIL: f16 scalar=%g avx2=%g\n", f16_s, f16_a);
        return 0;
    }

    float q4_s = bm_dot_q4_0_q8_0_scalar(w_q4, x_q8, k);
    float q4_a = bm_dot_q4_0_q8_0_avx2(w_q4, x_q8, k);
    if (fabsf(q4_s - q4_a) > 1e-4f) {
        fprintf(stderr, "FAIL: q4_0 scalar=%g avx2=%g\n", q4_s, q4_a);
        return 0;
    }

    float q8_s = bm_dot_q8_0_q8_0_scalar(w_q8, x_q8, k);
    float q8_a = bm_dot_q8_0_q8_0_avx2(w_q8, x_q8, k);
    if (fabsf(q8_s - q8_a) > 1e-4f) {
        fprintf(stderr, "FAIL: q8_0 scalar=%g avx2=%g\n", q8_s, q8_a);
        return 0;
    }

    /* Q8_0 dequant round-trip check */
    float deq_q8[128];
    bm_dequant_q8_0(w_q8, deq_q8, k);
    for (uint32_t i = 0; i < k; ++i) {
        if (!isfinite(deq_q8[i]) || fabsf(deq_q8[i] - a_f32[i]) > 0.05f) {
            fprintf(stderr, "FAIL: q8_0 dequant idx=%u got=%g orig=%g\n", i, deq_q8[i], a_f32[i]);
            return 0;
        }
    }

    /* Q4_K and Q6_K scalar vs AVX2 + dequant exactness over 512 elements (2 QK_K superblocks) */
    const uint32_t kk = 512u;
    float xk_f32[512];
    struct bm_block_q8_K x_q8k[2];
    struct bm_block_q4_K w_q4k[2];
    struct bm_block_q6_K w_q6k[2];
    float deq_q4k[512];
    float deq_q6k[512];

    for (uint32_t i = 0; i < kk; ++i) {
        xk_f32[i] = sinf((float)i * 0.19f) * 3.1f + cosf((float)i * 0.07f);
    }
    bm_quantize_row_q8_K(xk_f32, x_q8k, kk);

    for (uint32_t ib = 0; ib < 2u; ++ib) {
        w_q4k[ib].d = bm_f32_to_fp16(0.0625f * (float)(ib + 1u));
        w_q4k[ib].dmin = bm_f32_to_fp16(0.03125f * (float)(ib + 1u));
        for (uint32_t j = 0; j < BM_K_SCALE_SIZE; ++j) {
            w_q4k[ib].scales[j] = (uint8_t)((ib * 17u + j * 11u + 5u) & 0xFFu);
        }
        for (uint32_t j = 0; j < 128u; ++j) {
            uint8_t lo = (uint8_t)((ib * 7u + j * 3u) & 0x0Fu);
            uint8_t hi = (uint8_t)((ib * 5u + j * 9u + 1u) & 0x0Fu);
            w_q4k[ib].qs[j] = (uint8_t)(lo | (hi << 4));
        }

        w_q6k[ib].d = bm_f32_to_fp16(0.05f * (float)(ib + 1u));
        for (uint32_t j = 0; j < 128u; ++j) {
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
    float q4k_ref_f32 = bm_dot_f32_scalar(deq_q4k, xk_f32, kk);
    float q6k_ref_f32 = bm_dot_f32_scalar(deq_q6k, xk_f32, kk);

    float q4k_s = bm_dot_q4_K_q8_K_scalar(w_q4k, x_q8k, kk);
    float q4k_a = bm_dot_q4_K_q8_K_avx2(w_q4k, x_q8k, kk);
    if (fabsf(q4k_s - q4k_a) > 1e-3f) {
        fprintf(stderr, "FAIL: q4_K scalar=%g avx2=%g\n", q4k_s, q4k_a);
        return 0;
    }
    if (fabsf(q4k_s - q4k_ref_f32) / (fabsf(q4k_ref_f32) + 1.0f) > 2e-2f) {
        fprintf(stderr, "FAIL: q4_K dot=%g vs dequant_f32=%g\n", q4k_s, q4k_ref_f32);
        return 0;
    }

    float q6k_s = bm_dot_q6_K_q8_K_scalar(w_q6k, x_q8k, kk);
    float q6k_a = bm_dot_q6_K_q8_K_avx2(w_q6k, x_q8k, kk);
    if (fabsf(q6k_s - q6k_a) > 1e-3f) {
        fprintf(stderr, "FAIL: q6_K scalar=%g avx2=%g\n", q6k_s, q6k_a);
        return 0;
    }
    if (fabsf(q6k_s - q6k_ref_f32) / (fabsf(q6k_ref_f32) + 1.0f) > 2e-2f) {
        fprintf(stderr, "FAIL: q6_K dot=%g vs dequant_f32=%g\n", q6k_s, q6k_ref_f32);
        return 0;
    }

    /* P2-1: 16-block (k=4096) zero-centered Q6_K bias cancellation test */
    {
        const uint32_t k_cancel = 16u * BM_QK_K;
        struct bm_block_q6_K wc[16];
        struct bm_block_q8_K xc[16];
        memset(wc, 0, sizeof(wc));
        memset(xc, 0, sizeof(xc));

        /* Strong constant DC activation (q8=+127 everywhere) + max scales (+120) */
        for (uint32_t ib = 0; ib < 16u; ++ib) {
            xc[ib].d = 1.0f / 127.0f;
            for (uint32_t j = 0; j < BM_QK_K; ++j) {
                xc[ib].qs[j] = 127;
            }
            for (uint32_t j = 0; j < 16u; ++j) {
                xc[ib].bsums[j] = (int16_t)(16 * 127);
            }

            /* Encode u = 32 (q = u - 32 = 0) everywhere: ql=0x00, qh=0xAA (bits=0b10 -> 2<<4 = 32) */
            wc[ib].d = bm_f32_to_fp16(1.0f);
            memset(wc[ib].ql, 0x00, sizeof(wc[ib].ql));
            memset(wc[ib].qh, 0xAA, sizeof(wc[ib].qh));
            for (uint32_t j = 0; j < 16u; ++j) {
                wc[ib].scales[j] = 120;
            }
        }

        float z_s = bm_dot_q6_K_q8_K_scalar(wc, xc, k_cancel);
        float z_a = bm_dot_q6_K_q8_K_avx2(wc, xc, k_cancel);
        if (z_s != 0.0f || z_a != 0.0f) {
            fprintf(stderr, "FAIL: q6_K 16-block zero cancellation scalar=%g avx2=%g\n", z_s, z_a);
            return 0;
        }

        /* Add tiny +1 residual on element 0 of block 0 (true dot = 1.0 * 120 * 1 * 1.0 = 120.0) */
        wc[0].ql[0] = 0x01u; /* u0[0] = 33 -> q = +1 while unsubtracted sum is ~2e9 */
        float r_s = bm_dot_q6_K_q8_K_scalar(wc, xc, k_cancel);
        float r_a = bm_dot_q6_K_q8_K_avx2(wc, xc, k_cancel);
        if (fabsf(r_s - 120.0f) > 1e-4f || fabsf(r_a - r_s) > 1e-6f) {
            fprintf(stderr, "FAIL: q6_K 16-block tiny residual scalar=%g avx2=%g expected=120.0\n", r_s, r_a);
            return 0;
        }
    }
    return 1;
}

static int test_smp_partition(void) {
    const uint32_t worker_counts[] = { 1u, 2u, 3u, 4u, 7u, 16u };
    const uint32_t ranges[][2] = {
        { 0u, 1u }, { 0u, 3u }, { 0u, 64u }, { 0u, 172u }, { 5u, 517u }, { 10u, 10u }
    };
    for (size_t wi = 0; wi < sizeof(worker_counts) / sizeof(worker_counts[0]); ++wi) {
        uint32_t nw = worker_counts[wi];
        for (size_t ri = 0; ri < sizeof(ranges) / sizeof(ranges[0]); ++ri) {
            uint32_t lo = ranges[ri][0];
            uint32_t hi = ranges[ri][1];
            uint32_t cur = lo;
            uint32_t total_seen = 0u;
            for (uint32_t w = 0; w < nw; ++w) {
                uint32_t wlo = 0u, whi = 0u;
                bm_smp_partition(lo, hi, w, nw, &wlo, &whi);
                if (wlo > whi || wlo != cur || whi > hi) {
                    fprintf(stderr, "FAIL: smp_partition [%u,%u) w=%u/%u -> [%u,%u)\n",
                            lo, hi, w, nw, wlo, whi);
                    return 0;
                }
                total_seen += (whi - wlo);
                cur = whi;
            }
            if (cur != hi || total_seen != (hi - lo)) {
                fprintf(stderr, "FAIL: smp_partition incomplete coverage [%u,%u) nw=%u\n", lo, hi, nw);
                return 0;
            }
        }
    }
    return 1;
}

static uint8_t fix_acpi_checksum(uint8_t * tbl, size_t len) {
    tbl[9] = 0u;
    uint8_t s = 0u;
    for (size_t i = 0; i < len; ++i) s = (uint8_t)(s + tbl[i]);
    tbl[9] = (uint8_t)(0u - s);
    return tbl[9];
}

static int test_acpi_madt_parser(void) {
    uint8_t madt[256];
    memset(madt, 0, sizeof(madt));
    memcpy(madt + 0, "APIC", 4);
    uint32_t lapic = 0xFEE00000u;
    memcpy(madt + 36, &lapic, 4);

    /* Add 6 entries: enabled(0), enabled(1), duplicate(1), disabled(2), online-capable(3), override */
    size_t off = 44u;
    const uint8_t entries_lapic[5][8] = {
        { 0u, 8u, 0u, 0u, 1u, 0u, 0u, 0u }, /* enabled apic 0 */
        { 0u, 8u, 1u, 2u, 1u, 0u, 0u, 0u }, /* enabled apic 2 */
        { 0u, 8u, 2u, 2u, 1u, 0u, 0u, 0u }, /* duplicate apic 2 */
        { 0u, 8u, 3u, 4u, 0u, 0u, 0u, 0u }, /* disabled apic 4 */
        { 0u, 8u, 4u, 6u, 2u, 0u, 0u, 0u }  /* online-capable apic 6 */
    };
    for (int i = 0; i < 5; ++i) {
        memcpy(madt + off, entries_lapic[i], 8u);
        off += 8u;
    }
    /* Type 5 LAPIC Address Override (12 bytes) */
    madt[off + 0] = 5u;
    madt[off + 1] = 12u;
    uint64_t ov = 0xFEE01000ull;
    memcpy(madt + off + 4, &ov, 8u);
    off += 12u;

    uint32_t tlen = (uint32_t)off;
    memcpy(madt + 4, &tlen, 4u);
    fix_acpi_checksum(madt, tlen);

    struct bm_madt_info info;
    if (bm_acpi_parse_madt(madt, tlen, &info) != BM_OK) {
        fprintf(stderr, "FAIL: valid MADT rejected\n");
        return 0;
    }
    if (!info.madt_found || info.lapic_phys != ov || info.n_cpus != 3u ||
        info.apic_ids[0] != 0u || info.apic_ids[1] != 2u || info.apic_ids[2] != 6u) {
        fprintf(stderr, "FAIL: valid MADT parsed wrong values n_cpus=%u lapic=0x%llx\n",
                info.n_cpus, (unsigned long long)info.lapic_phys);
        return 0;
    }

    /* Negative: bad checksum */
    madt[9] ^= 0xFFu;
    if (bm_acpi_parse_madt(madt, tlen, &info) == BM_OK) {
        fprintf(stderr, "FAIL: bad checksum MADT accepted\n");
        return 0;
    }
    fix_acpi_checksum(madt, tlen);

    /* Negative: bad signature */
    madt[0] = 'X';
    fix_acpi_checksum(madt, tlen);
    if (bm_acpi_parse_madt(madt, tlen, &info) == BM_OK) {
        fprintf(stderr, "FAIL: bad signature MADT accepted\n");
        return 0;
    }
    madt[0] = 'A';
    fix_acpi_checksum(madt, tlen);

    /* Negative: truncated */
    if (bm_acpi_parse_madt(madt, 32u, &info) == BM_OK ||
        bm_acpi_parse_madt(madt, tlen - 4u, &info) == BM_OK) {
        fprintf(stderr, "FAIL: truncated MADT accepted\n");
        return 0;
    }

    /* Negative: unaligned Type 5 LAPIC Address Override (P2-2) */
    {
        uint8_t unaligned_madt[256];
        memcpy(unaligned_madt, madt, tlen);
        uint64_t bad_ov = 0xFEE01004ull;
        memcpy(unaligned_madt + (tlen - 12u) + 4u, &bad_ov, 8u);
        fix_acpi_checksum(unaligned_madt, tlen);
        if (bm_acpi_parse_madt(unaligned_madt, tlen, &info) == BM_OK) {
            fprintf(stderr, "FAIL: unaligned LAPIC override accepted\n");
            return 0;
        }
    }

    /* Negative: unaligned 32-bit base lapic_phys without override (P2-2) */
    {
        uint8_t base_unaligned[256];
        uint32_t base_len = tlen - 12u; /* drop Type 5 override */
        memcpy(base_unaligned, madt, base_len);
        uint32_t bad_lapic = 0xFEE00100u;
        memcpy(base_unaligned + 4, &base_len, 4u);
        memcpy(base_unaligned + 36, &bad_lapic, 4u);
        fix_acpi_checksum(base_unaligned, base_len);
        if (bm_acpi_parse_madt(base_unaligned, base_len, &info) == BM_OK) {
            fprintf(stderr, "FAIL: unaligned base lapic_phys accepted\n");
            return 0;
        }
    }

    /* Negative: zero entry length (infinite loop guard) */
    madt[45] = 0u;
    fix_acpi_checksum(madt, tlen);
    if (bm_acpi_parse_madt(madt, tlen, &info) == BM_OK) {
        fprintf(stderr, "FAIL: zero-length MADT entry accepted\n");
        return 0;
    }
    return 1;
}

static void wr_be32(uint8_t * p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static int test_acpi_mcfg_and_pci_bars(void) {
    /* Valid MCFG with 1 segment at 0xB0000000 buses 0..255 */
    uint8_t mcfg[60];
    memset(mcfg, 0, sizeof(mcfg));
    memcpy(mcfg + 0, "MCFG", 4);
    uint32_t mlen = 60u;
    memcpy(mcfg + 4, &mlen, 4);
    uint64_t ecam = 0xB0000000ull;
    uint16_t seg = 0u;
    memcpy(mcfg + 44, &ecam, 8);
    memcpy(mcfg + 52, &seg, 2);
    mcfg[54] = 0u;   /* start_bus */
    mcfg[55] = 255u; /* end_bus */
    fix_acpi_checksum(mcfg, mlen);

    struct bm_mcfg_info info;
    if (bm_acpi_parse_mcfg(mcfg, mlen, &info) != BM_OK ||
        !info.mcfg_found || info.n_entries != 1u ||
        info.entries[0].base_addr != ecam ||
        info.entries[0].start_bus != 0u || info.entries[0].end_bus != 255u) {
        fprintf(stderr, "FAIL: valid MCFG parse\n");
        return 0;
    }

    /* Negative: bad checksum, unaligned ECAM, inverted bus range, truncated */
    mcfg[9] ^= 0xFFu;
    if (bm_acpi_parse_mcfg(mcfg, mlen, &info) == BM_OK) return 0;
    fix_acpi_checksum(mcfg, mlen);

    uint64_t bad_ecam = 0xB0001000ull;
    memcpy(mcfg + 44, &bad_ecam, 8);
    fix_acpi_checksum(mcfg, mlen);
    if (bm_acpi_parse_mcfg(mcfg, mlen, &info) == BM_OK) return 0;
    memcpy(mcfg + 44, &ecam, 8);

    mcfg[54] = 10u; mcfg[55] = 5u;
    fix_acpi_checksum(mcfg, mlen);
    if (bm_acpi_parse_mcfg(mcfg, mlen, &info) == BM_OK) return 0;
    if (bm_acpi_parse_mcfg(mcfg, 50u, &info) == BM_OK) return 0;

    /* 64-bit MMIO BAR above 4 GiB (256 MiB prefetchable, e.g., Van Gogh VRAM) */
    struct bm_pci_bar bar;
    if (bm_pci_decode_bar(0x0000000Cu, 0x00000001u, 0xF000000Cu, 0xFFFFFFFFu, &bar) != BM_OK ||
        !bar.valid || !bar.is_64bit || !bar.prefetchable || bar.is_io ||
        bar.base != 0x0000000100000000ull || bar.size != (256ull * 1024ull * 1024ull)) {
        fprintf(stderr, "FAIL: 64-bit BAR decode base=0x%llx size=0x%llx\n",
                (unsigned long long)bar.base, (unsigned long long)bar.size);
        return 0;
    }

    /* 32-bit MMIO BAR (512 KiB register aperture, non-prefetchable) */
    if (bm_pci_decode_bar(0xFE400000u, 0u, 0xFFF80000u, 0u, &bar) != BM_OK ||
        !bar.valid || bar.is_64bit || bar.is_io || bar.prefetchable ||
        bar.base != 0xFE400000ull || bar.size != (512ull * 1024ull)) {
        fprintf(stderr, "FAIL: 32-bit MMIO BAR decode\n");
        return 0;
    }

    /* I/O BAR (256 B) */
    if (bm_pci_decode_bar(0x0000C001u, 0u, 0xFFFFFF01u, 0u, &bar) != BM_OK ||
        !bar.valid || !bar.is_io || bar.base != 0xC000ull || bar.size != 256ull) {
        fprintf(stderr, "FAIL: IO BAR decode\n");
        return 0;
    }

    /* Invalid mask rejected */
    if (bm_pci_decode_bar(0xFE400000u, 0u, 0xFFFFFFFFu, 0u, &bar) == BM_OK) return 0;

    /* GPU classifier checks */
    if (bm_pci_classify_gpu(0x1002u, 0x163Fu, 0x03u, 0x00u) != BM_GPU_AMD_VANGOGH) return 0;
    if (bm_pci_classify_gpu(0x1002u, 0x73FFu, 0x03u, 0x00u) != BM_GPU_AMD_RDNA) return 0;
    if (bm_pci_classify_gpu(0x10DEu, 0x1F08u, 0x03u, 0x00u) != BM_GPU_NVIDIA) return 0;
    if (bm_pci_classify_gpu(0x1234u, 0x1111u, 0x03u, 0x00u) != BM_GPU_NONE) return 0;
    if (bm_pci_classify_gpu(0x1002u, 0x163Fu, 0x04u, 0x03u) != BM_GPU_NONE) return 0;

    /* P1-3: Nonzero MCFG start_bus = 0x40 uses bus-0-relative ECAM base + (bus << 20) */
    {
        uint8_t mcfg_nz[60];
        memset(mcfg_nz, 0, sizeof(mcfg_nz));
        memcpy(mcfg_nz + 0, "MCFG", 4);
        uint32_t nlen = 60u;
        memcpy(mcfg_nz + 4, &nlen, 4);
        uint64_t nz_base = 0xE0000000ull;
        uint16_t nz_seg = 0u;
        memcpy(mcfg_nz + 44, &nz_base, 8);
        memcpy(mcfg_nz + 52, &nz_seg, 2);
        mcfg_nz[54] = 0x40u; /* start_bus */
        mcfg_nz[55] = 0x4Fu; /* end_bus */
        fix_acpi_checksum(mcfg_nz, nlen);

        struct bm_mcfg_info nz_info;
        if (bm_acpi_parse_mcfg(mcfg_nz, nlen, &nz_info) != BM_OK ||
            nz_info.entries[0].start_bus != 0x40u || nz_info.entries[0].end_bus != 0x4Fu) {
            fprintf(stderr, "FAIL: P1-3 nonzero start_bus MCFG parse\n");
            return 0;
        }
        uint64_t ws = 0ull, we = 0ull;
        uint8_t mapped_end = 0u;
        if (!bm_pci_ecam_window(&nz_info.entries[0], BM_PCI_ECAM_MAX_BUS, (1ull << 36), &ws, &we, &mapped_end) ||
            ws != (nz_base + 0x04000000ull) || we != (nz_base + 0x05000000ull) || mapped_end != 0x4Fu) {
            fprintf(stderr, "FAIL: P1-3 ECAM window start=0x%llx end=0x%llx end_bus=0x%x\n",
                    (unsigned long long)ws, (unsigned long long)we, mapped_end);
            return 0;
        }
        uint64_t phys_b40 = bm_pci_ecam_phys(&nz_info.entries[0], 0x40u, 0u, 0u, 0u);
        if (phys_b40 != (nz_base + 0x04000000ull)) {
            fprintf(stderr, "FAIL: P1-3 ECAM phys for bus 0x40 got 0x%llx\n", (unsigned long long)phys_b40);
            return 0;
        }
        /* Reject window exceeding max_phys */
        if (bm_pci_ecam_window(&nz_info.entries[0], BM_PCI_ECAM_MAX_BUS, nz_base + 0x04500000ull, &ws, &we, &mapped_end)) {
            fprintf(stderr, "FAIL: P1-3 ECAM window exceeding max_phys accepted\n");
            return 0;
        }
    }

    /* P1-2: Whole-function GOP detection via display class + MEM decode (zero 512 MiB heuristic!) */
    {
        uint64_t bars_1gib[6] = { 0x80000000ull, 0ull, 0ull, 0ull, 0ull, 0x90000000ull };
        uint8_t  is_io[6]     = { 0u, 0u, 0u, 0u, 0u, 0u };
        /* 1 GiB display BAR at 0x80000000 with GOP at 0xB0000000 (768 MiB offset > 512 MiB) MUST return 1 */
        if (!bm_pci_func_owns_gop(BM_PCI_CLASS_DISPLAY, 0x0002u, bars_1gib, is_io, 0xB0000000ull, 4ull * 1024ull * 1024ull)) {
            fprintf(stderr, "FAIL: P1-2 active display with 1 GiB BAR at 0x80000000 and GOP at 0xB0000000 not detected\n");
            return 0;
        }
        /* Display function with MEM decode OFF (0x0000) and non-overlapping BARs is NOT active GOP */
        if (bm_pci_func_owns_gop(BM_PCI_CLASS_DISPLAY, 0x0000u, bars_1gib, is_io, 0xB0000000ull, 4ull * 1024ull * 1024ull)) {
            fprintf(stderr, "FAIL: P1-2 disabled display falsely flagged as GOP\n");
            return 0;
        }
        /* Non-display device with BAR matching GOP range is caught by secondary guard */
        if (!bm_pci_func_owns_gop(0x06u, 0x0002u, bars_1gib, is_io, 0x80000000ull, 1280ull * 800ull * 4ull)) {
            fprintf(stderr, "FAIL: P1-2 secondary BAR-in-GOP guard missed match\n");
            return 0;
        }
        uint64_t bars_other[6] = { 0xA0000000ull, 0ull, 0ull, 0ull, 0ull, 0xB0000000ull };
        if (bm_pci_func_owns_gop(0x06u, 0x0002u, bars_other, is_io, 0x80000000ull, 1280ull * 800ull * 4ull)) {
            fprintf(stderr, "FAIL: P1-2 unrelated non-display BAR falsely flagged as GOP\n");
            return 0;
        }
        uint8_t io_only[6] = { 1u, 0u, 0u, 0u, 0u, 0u };
        if (bm_pci_func_owns_gop(0x06u, 0x0002u, bars_1gib, io_only, 0x80000000ull, 4096ull)) {
            fprintf(stderr, "FAIL: P1-2 I/O BAR falsely flagged as GOP\n");
            return 0;
        }
    }

    return 1;
}

static int test_pci_ecam_gop_and_paging_uc(void) {
    /* 1. P1-4: bm_pci_scan_ecam rejects mcfg_found=1 with ecam_mapped=0 without touching memory */
    {
        struct bm_boot b;
        memset(&b, 0, sizeof(b));
        b.mcfg.mcfg_found = 1u;
        b.mcfg.ecam_mapped = 0u;
        b.mcfg.n_entries = 1u;
        b.mcfg.entries[0].base_addr = 0xDEAD00000000ull; /* unmapped sentinel */
        b.mcfg.entries[0].start_bus = 0u;
        b.mcfg.entries[0].end_bus = 0u;

        struct bm_pci_scan_result scan;
        if (bm_pci_scan_ecam(&b, &scan) != BM_ERR_PCI || scan.scan_ok != 0u) {
            fprintf(stderr, "FAIL: P1-4 unmapped ECAM not rejected\n");
            return 0;
        }
    }

    /* 2. P1-2 & P2-5 & P2-11: Real in-memory ECAM scan on active-GOP GPU & non-GOP GPU fallback */
    uint8_t * ecam_bus = (uint8_t *)aligned_alloc(1u << 20, 1u << 20);
    if (!ecam_bus) {
        fprintf(stderr, "FAIL: aligned_alloc(1 MiB) failed\n");
        return 0;
    }
    memset(ecam_bus, 0xFF, 1u << 20);

    /* Place an active-GOP AMD Van Gogh GPU at bus=0x40, dev=1, fn=0 (tests P1-2 1 GiB BAR + P1-3 + P2-New-3!) */
    uint8_t * dev1 = ecam_bus + ((size_t)1u << 15);
    memset(dev1, 0, 256u);
    uint32_t id_vg = ((uint32_t)BM_PCI_DEV_VANGOGH << 16) | (uint32_t)BM_PCI_VENDOR_AMD;
    uint16_t cmd_init16 = 0x0003u; /* IO + MEM enabled, Bus Master OFF */
    uint16_t sts_w1c = 0xF800u;    /* W1C Status error bits set in bytes 0x06..0x07 */
    uint32_t cls_vga = (0x03u << 24) | (0x00u << 16);
    uint32_t bar0_gop = 0x8000000Cu; /* 64-bit 1 GiB VRAM BAR0 starting at 0x80000000 */
    uint32_t bar1_hi = 0x00000000u;
    uint32_t bar5_mmio = 0x90000000u; /* 32-bit MMIO BAR5 on the SAME display function */
    memcpy(dev1 + 0x00u, &id_vg, 4);
    memcpy(dev1 + 0x04u, &cmd_init16, 2);
    memcpy(dev1 + 0x06u, &sts_w1c, 2);
    memcpy(dev1 + 0x08u, &cls_vga, 4);
    memcpy(dev1 + 0x10u, &bar0_gop, 4);
    memcpy(dev1 + 0x14u, &bar1_hi, 4);
    memcpy(dev1 + 0x24u, &bar5_mmio, 4);

    struct bm_boot b;
    memset(&b, 0, sizeof(b));
    b.mcfg.mcfg_found = 1u;
    b.mcfg.ecam_mapped = 1u;
    b.mcfg.ecam_mapped_start_bus = 0x40u;
    b.mcfg.ecam_mapped_end_bus = 0x40u;
    b.mcfg.n_entries = 1u;
    b.mcfg.entries[0].base_addr = (uint64_t)(uintptr_t)ecam_bus - (0x40ull << 20);
    b.mcfg.entries[0].start_bus = 0x40u;
    b.mcfg.entries[0].end_bus = 0x40u;
    /* Place GOP at 0xB0000000 (768 MiB inside 1 GiB BAR0, beyond old 512 MiB heuristic) */
    b.gop.fb_phys = 0xB0000000ull;
    b.gop.fb_size = 1280ull * 800ull * 4ull;

    struct bm_pci_scan_result scan;
    if (bm_pci_scan_ecam(&b, &scan) != BM_OK || !scan.scan_ok || scan.n_devices != 1u || scan.n_gpus != 1u) {
        fprintf(stderr, "FAIL: P1-2/P1-3 live ECAM scan failed n_dev=%u n_gpu=%u\n", scan.n_devices, scan.n_gpus);
        free(ecam_bus);
        return 0;
    }
    /* Active GOP function MUST NOT have had BAR5 destructively sized, Command mutated, or W1C Status touched */
    uint16_t cmd_after = 0u, sts_after = 0u;
    uint32_t bar5_after = 0u;
    memcpy(&cmd_after, dev1 + 0x04u, 2);
    memcpy(&sts_after, dev1 + 0x06u, 2);
    memcpy(&bar5_after, dev1 + 0x24u, 4);
    if (cmd_after != cmd_init16 || sts_after != sts_w1c || bar5_after != bar5_mmio ||
        scan.devices[0].bars[5].base != 0x90000000ull || scan.devices[0].bars[5].size != 0ull) {
        fprintf(stderr, "FAIL: P1-2 active GOP function mutated cmd=0x%x sts=0x%x bar5=0x%x size=%llu\n",
                cmd_after, sts_after, bar5_after, (unsigned long long)scan.devices[0].bars[5].size);
        free(ecam_bus);
        return 0;
    }

    /* P2-5 & P2-11: bm_gpu_probe_and_init must check FW BEFORE touching PCI Command Bus Master
     * and preserve distinct FW failure reasons in fallback_reason */
    uint8_t arena_mem[4096];
    const uint32_t statuses[] = { BM_FW_MISSING, BM_FW_EMPTY, BM_FW_OVERSIZE, BM_FW_OOM, BM_FW_IO_ERR };
    const char * expected_reasons[] = { "no_fw", "fw_empty", "fw_oversize", "fw_oom", "fw_io_err" };
    for (size_t i = 0; i < sizeof(statuses) / sizeof(statuses[0]); ++i) {
        b.gpu_fw_present = 0u;
        b.gpu_fw_status = statuses[i];
        struct bm_arena arena = { arena_mem, sizeof(arena_mem), 0u };
        struct bm_gpu_state gs;
        (void)bm_gpu_probe_and_init(&b, &arena, &gs);
        memcpy(&cmd_after, dev1 + 0x04u, 2);
        if (gs.gpu_ready != 0u || (cmd_after & 0x0004u) != 0u ||
            !gs.fallback_reason || strcmp(gs.fallback_reason, expected_reasons[i]) != 0) {
            fprintf(stderr, "FAIL: P2-5/P2-11 fw_status=%u got reason=%s cmd=0x%x\n",
                    statuses[i], gs.fallback_reason ? gs.fallback_reason : "(null)", cmd_after);
            free(ecam_bus);
            return 0;
        }
    }
    /* Tampered firmware blob also must NOT enable PCI bus mastering */
    uint8_t bad_fw[BM_GPU_FW_HDR_SIZE + 16u];
    memset(bad_fw, 0xAA, sizeof(bad_fw));
    b.gpu_fw_present = 1u;
    b.gpu_fw_status = BM_FW_LOADED;
    b.gpu_fw_phys = (uint64_t)(uintptr_t)bad_fw;
    b.gpu_fw_size = sizeof(bad_fw);
    bm_sha256(bad_fw, sizeof(bad_fw), b.gpu_fw_sha256);
    {
        struct bm_arena arena = { arena_mem, sizeof(arena_mem), 0u };
        struct bm_gpu_state gs;
        (void)bm_gpu_probe_and_init(&b, &arena, &gs);
        memcpy(&cmd_after, dev1 + 0x04u, 2);
        if (gs.gpu_ready != 0u || (cmd_after & 0x0004u) != 0u ||
            !gs.fallback_reason || strcmp(gs.fallback_reason, "fw_invalid") != 0) {
            fprintf(stderr, "FAIL: P2-5 tampered FW enabled busmaster or wrong reason=%s cmd=0x%x\n",
                    gs.fallback_reason ? gs.fallback_reason : "(null)", cmd_after);
            free(ecam_bus);
            return 0;
        }
    }

    /* P2-New-3: 16-bit PCI Command write preserves W1C Status in 0x06..0x07 and verifies readback */
    {
        /* Simulate hardware refusing to latch MEM/BusMaster bits -> must fail cleanly */
        bm_pci_test_set_drop_cmd_write(1);
        int rc_drop = bm_pci_enable_mmio_busmaster(&b, &scan.devices[0]);
        bm_pci_test_set_drop_cmd_write(0);
        if (rc_drop == BM_OK) {
            fprintf(stderr, "FAIL: P2-New-3 failed Command bit-latch was not rejected\n");
            free(ecam_bus);
            return 0;
        }

        /* Normal 16-bit write sets MEM+BusMaster (0x0006) without disturbing W1C Status (0xF800) */
        if (bm_pci_enable_mmio_busmaster(&b, &scan.devices[0]) != BM_OK) {
            fprintf(stderr, "FAIL: P2-New-3 valid 16-bit enable failed\n");
            free(ecam_bus);
            return 0;
        }
        memcpy(&cmd_after, dev1 + 0x04u, 2);
        memcpy(&sts_after, dev1 + 0x06u, 2);
        if ((cmd_after & 0x0006u) != 0x0006u || sts_after != sts_w1c) {
            fprintf(stderr, "FAIL: P2-New-3 cmd=0x%x sts=0x%x (expected sts=0x%x)\n",
                    cmd_after, sts_after, sts_w1c);
            free(ecam_bus);
            return 0;
        }
    }
    free(ecam_bus);

    /* 3. P2-6 & P2-7: Real bm_paging_map_mmio_uc sparse-4K, 2M-leaf split, WB/GOP rejection & monotonic pt_pages_used */
    const size_t pt_pages = 32u;
    uint8_t * pt_pool = (uint8_t *)aligned_alloc(BM_PAGE_SIZE, pt_pages * BM_PAGE_SIZE);
    if (!pt_pool) {
        fprintf(stderr, "FAIL: aligned_alloc(pt_pool) failed\n");
        return 0;
    }
    memset(pt_pool, 0, pt_pages * BM_PAGE_SIZE);

    EFI_MEMORY_DESCRIPTOR wb_desc;
    memset(&wb_desc, 0, sizeof(wb_desc));
    wb_desc.Type = EfiConventionalMemory;
    wb_desc.PhysicalStart = 0x10000000ull;
    wb_desc.NumberOfPages = 64ull; /* 256 KiB WB RAM */

    struct bm_boot pb;
    memset(&pb, 0, sizeof(pb));
    pb.map_ok = 1u;
    pb.pat_uc_idx = 3u;
    pb.pt_phys = (uint64_t)(uintptr_t)pt_pool;
    pb.pt_pages = pt_pages;
    pb.cr3_phys = (uint64_t)(uintptr_t)pt_pool; /* page 0 is PML4 */
    pb.pt_pages_used = 1ull;
    pb.memmap.map_phys = (uint64_t)(uintptr_t)&wb_desc;
    pb.memmap.desc_size = sizeof(wb_desc);
    pb.memmap.map_size = sizeof(wb_desc);
    pb.gop.fb_phys = 0x80000000ull;
    pb.gop.fb_size = 0x100000ull;

    /* 3a. Sparse 4 KiB page at 0xE0000000 followed by 2 MiB MMIO request MUST map all 512 4K pages UC/RW/NX */
    if (bm_paging_map_mmio_uc(&pb, 0xE0000000ull, BM_PAGE_SIZE) != BM_OK) {
        fprintf(stderr, "FAIL: P2-6 initial 4K map failed\n");
        free(pt_pool);
        return 0;
    }
    if (bm_paging_map_mmio_uc(&pb, 0xE0000000ull, BM_LARGE_PAGE_SIZE) != BM_OK) {
        fprintf(stderr, "FAIL: P2-6 2M map over sparse 4K page failed\n");
        free(pt_pool);
        return 0;
    }
    if (!bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE0000000ull, pb.pat_uc_idx) ||
        !bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE0001000ull, pb.pat_uc_idx) ||
        !bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE01FF000ull, pb.pat_uc_idx)) {
        fprintf(stderr, "FAIL: P2-6 sparse 4K caused skipped pages in 2 MiB MMIO interval\n");
        free(pt_pool);
        return 0;
    }

    /* 3b. Pre-existing non-UC 2 MiB leaf at 0xE1000000 split cleanly for 4-page MMIO BAR */
    {
        uint64_t * pml4 = (uint64_t *)(uintptr_t)pb.cr3_phys;
        uint64_t * pdpt = (uint64_t *)(uintptr_t)(pml4[(0xE1000000ull >> 39) & 0x1FFull] & 0x000FFFFFFFFFF000ull);
        uint64_t * pd   = (uint64_t *)(uintptr_t)(pdpt[(0xE1000000ull >> 30) & 0x1FFull] & 0x000FFFFFFFFFF000ull);
        /* Install non-UC (PAT=0 WB) 2 MiB leaf at 0xE1000000 */
        pd[(0xE1000000ull >> 21) & 0x1FFull] = 0xE1000000ull | (1ull << 0) | (1ull << 1) | (1ull << 7) | (1ull << 63);
        if (bm_paging_map_mmio_uc(&pb, 0xE1000000ull, 4ull * BM_PAGE_SIZE) != BM_OK) {
            fprintf(stderr, "FAIL: P2-6 2 MiB leaf split failed\n");
            free(pt_pool);
            return 0;
        }
        if (!bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE1000000ull, pb.pat_uc_idx) ||
            !bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE1003000ull, pb.pat_uc_idx) ||
            bm_paging_test_is_uc_rw_nx(pb.cr3_phys, 0xE1004000ull, pb.pat_uc_idx)) {
            fprintf(stderr, "FAIL: P2-6 2 MiB leaf split attributes wrong\n");
            free(pt_pool);
            return 0;
        }
    }

    /* 3c. Reject overlap with WB RAM or active GOP framebuffer */
    if (bm_paging_map_mmio_uc(&pb, 0x10001000ull, 0x4000ull) == BM_OK ||
        bm_paging_map_mmio_uc(&pb, 0x80010000ull, 0x4000ull) == BM_OK) {
        fprintf(stderr, "FAIL: P2-6 WB RAM or GOP FB overlap accepted\n");
        free(pt_pool);
        return 0;
    }

    /* 3d. P2-7: Monotonic pt_pages_used persistence on partial allocation OOM failure */
    {
        uint64_t before_used = pb.pt_pages_used;
        /* Allow room for 1 new intermediate table (PDPT) at a brand new 512 GiB PML4 slot, not enough for PD+PT */
        pb.pt_pages = before_used + 1ull;
        int rc_oom = bm_paging_map_mmio_uc(&pb, 0x0000008000000000ull, BM_PAGE_SIZE);
        if (rc_oom == BM_OK || pb.pt_pages_used != before_used + 1ull) {
            fprintf(stderr, "FAIL: P2-7 partial failure discarded pt_pages_used rc=%d before=%llu after=%llu\n",
                    rc_oom, (unsigned long long)before_used, (unsigned long long)pb.pt_pages_used);
            free(pt_pool);
            return 0;
        }
    }

    free(pt_pool);
    return 1;
}

static int test_gpu_ring_and_fw_verify(void) {
    /* Ring wraparound and monotonic fence semantics */
    volatile uint32_t rbuf[8];
    volatile uint64_t fence_mem = 0ull;
    bm_gpu_ring_t ring;
    if (bm_gpu_ring_init(&ring, rbuf, 6u, &fence_mem) == BM_OK) {
        fprintf(stderr, "FAIL: non-power-of-2 ring capacity accepted\n");
        return 0;
    }
    if (bm_gpu_ring_init(&ring, rbuf, 8u, &fence_mem) != BM_OK) return 0;

    /* Fill to capacity, verify full rejection, drain, wrap around 4x */
    for (uint32_t cyc = 0u; cyc < 4u; ++cyc) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (bm_gpu_ring_push(&ring, cyc * 100u + i) != BM_OK) return 0;
        }
        if (bm_gpu_ring_space(&ring) != 0u || bm_gpu_ring_push(&ring, 0xDEADu) != BM_ERR_OOM) return 0;
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t got = 0u;
            if (bm_gpu_ring_pop(&ring, &got) != BM_OK || got != cyc * 100u + i) return 0;
        }
        uint32_t dummy = 0u;
        if (bm_gpu_ring_pending(&ring) != 0u || bm_gpu_ring_pop(&ring, &dummy) != BM_ERR_IO) return 0;
    }

    uint64_t f1 = 0ull, f2 = 0ull;
    if (bm_gpu_ring_submit_fence(&ring, &f1) != BM_OK || f1 != 1ull) return 0;
    if (bm_gpu_ring_submit_fence(&ring, &f2) != BM_OK || f2 != 2ull) return 0;
    if (bm_gpu_ring_poll_fence(&ring, f1) != 0) return 0;
    bm_gpu_ring_signal_fence(&ring, 1ull);
    if (bm_gpu_ring_poll_fence(&ring, f1) != 1 || bm_gpu_ring_poll_fence(&ring, f2) != 0) return 0;
    bm_gpu_ring_signal_fence(&ring, 2ull);
    if (bm_gpu_ring_poll_fence(&ring, f2) != 1) return 0;

    /* SHA-256 verified GPU firmware loader & tamper rejection */
    uint8_t fw[BM_GPU_FW_HDR_SIZE + 64u];
    memset(fw, 0, sizeof(fw));
    for (size_t i = 0; i < 64u; ++i) fw[BM_GPU_FW_HDR_SIZE + i] = (uint8_t)(i * 7u + 3u);
    uint32_t magic = BM_GPU_FW_MAGIC;
    uint32_t ver = BM_GPU_FW_VERSION;
    uint16_t ven = BM_PCI_VENDOR_AMD;
    uint16_t dev = BM_PCI_DEV_VANGOGH;
    uint32_t psz = 64u;
    memcpy(fw + 0, &magic, 4);
    memcpy(fw + 4, &ver, 4);
    memcpy(fw + 8, &ven, 2);
    memcpy(fw + 10, &dev, 2);
    memcpy(fw + 12, &psz, 4);
    bm_sha256(fw + BM_GPU_FW_HDR_SIZE, psz, fw + 16);

    uint8_t whole_sha[32];
    bm_sha256(fw, sizeof(fw), whole_sha);

    struct bm_gpu_fw_header hdr;
    const uint8_t * payload = NULL;
    if (bm_gpu_fw_verify(fw, sizeof(fw), ven, dev, whole_sha, &hdr, &payload) != BM_OK ||
        hdr.payload_size != 64u || payload != fw + BM_GPU_FW_HDR_SIZE) {
        fprintf(stderr, "FAIL: valid GPU firmware rejected\n");
        return 0;
    }
    /* Wrong vendor rejected */
    if (bm_gpu_fw_verify(fw, sizeof(fw), BM_PCI_VENDOR_NVIDIA, 0u, whole_sha, &hdr, &payload) != BM_ERR_GPU) return 0;
    /* Tampered payload rejected */
    fw[BM_GPU_FW_HDR_SIZE + 10] ^= 0x01u;
    if (bm_gpu_fw_verify(fw, sizeof(fw), ven, dev, NULL, &hdr, &payload) != BM_ERR_HASH) return 0;
    fw[BM_GPU_FW_HDR_SIZE + 10] ^= 0x01u;
    /* Truncated rejected */
    if (bm_gpu_fw_verify(fw, sizeof(fw) - 1u, ven, dev, NULL, &hdr, &payload) != BM_ERR_TRUNCATED) return 0;
    return 1;
}

static int test_rdna2_pm4_mqd_and_probe(void) {
    /* 1. Verify BM_PM4_TYPE3 header bit layout: type=3 [31:30], count-1 [29:16], op [15:8], compute [1]=1 */
    {
        uint32_t h_nop = BM_PM4_TYPE3(BM_PM4_OP_NOP, 0x3FFFu);
        if (((h_nop >> 30) & 3u) != 3u ||
            ((h_nop >> 16) & 0x3FFFu) != 0x3FFFu ||
            ((h_nop >> 8) & 0xFFu) != 0x10u ||
            (h_nop & 0x03u) != 0x02u ||
            h_nop != 0xFFFF1002u) {
            fprintf(stderr, "FAIL: BM_PM4_TYPE3 NOP header=0x%08x\n", h_nop);
            return 0;
        }
        uint32_t h_disp = BM_PM4_TYPE3(BM_PM4_OP_DISPATCH_DIRECT, 3u);
        if (h_disp != 0xC0031502u) {
            fprintf(stderr, "FAIL: BM_PM4_TYPE3 DISPATCH_DIRECT header=0x%08x\n", h_disp);
            return 0;
        }
        uint32_t h_sh = BM_PM4_TYPE3(BM_PM4_OP_SET_SH_REG, 2u);
        if (h_sh != 0xC0027602u) {
            fprintf(stderr, "FAIL: BM_PM4_TYPE3 SET_SH_REG header=0x%08x\n", h_sh);
            return 0;
        }
        uint32_t h_acq = BM_PM4_TYPE3(BM_PM4_OP_ACQUIRE_MEM, 6u);
        if (h_acq != 0xC0065802u) {
            fprintf(stderr, "FAIL: BM_PM4_TYPE3 ACQUIRE_MEM header=0x%08x\n", h_acq);
            return 0;
        }
        uint32_t h_rel = BM_PM4_TYPE3(BM_PM4_OP_RELEASE_MEM, 6u);
        if (h_rel != 0xC0064902u) {
            fprintf(stderr, "FAIL: BM_PM4_TYPE3 RELEASE_MEM header=0x%08x\n", h_rel);
            return 0;
        }
    }

    /* 2. Individual PM4 packet encoders & negative validation */
    {
        volatile uint32_t rbuf[64];
        volatile uint64_t fmem = 0ull;
        bm_gpu_ring_t ring;
        if (bm_gpu_ring_init(&ring, rbuf, 64u, &fmem) != BM_OK) return 0;

        /* NOP count=1 and count=4 */
        if (bm_rdna2_emit_nop(&ring, 0u) != BM_ERR_ARG) return 0;
        if (bm_rdna2_emit_nop(&ring, 0x4001u) != BM_ERR_ARG) return 0;
        if (bm_rdna2_emit_nop(&ring, 1u) != BM_OK || bm_gpu_ring_pending(&ring) != 1u) return 0;
        uint32_t dw = 0u;
        if (bm_gpu_ring_pop(&ring, &dw) != BM_OK || dw != 0xFFFF1002u) return 0;

        if (bm_rdna2_emit_nop(&ring, 4u) != BM_OK || bm_gpu_ring_pending(&ring) != 4u) return 0;
        if (bm_gpu_ring_pop(&ring, &dw) != BM_OK || dw != BM_PM4_TYPE3(BM_PM4_OP_NOP, 2u)) return 0;
        for (int i = 0; i < 3; ++i) {
            if (bm_gpu_ring_pop(&ring, &dw) != BM_OK || dw != 0u) return 0;
        }

        /* SET_SH_REG: base subtraction (reg - 0x2C00) & invalid offset rejection */
        const uint32_t vals[2] = { 0x11223344u, 0x55667788u };
        if (bm_rdna2_emit_set_sh_reg(&ring, 0x2BFFu, vals, 1u) != BM_ERR_ARG) {
            fprintf(stderr, "FAIL: SET_SH_REG accepted reg < 0x2C00\n");
            return 0;
        }
        if (bm_rdna2_emit_set_sh_reg(&ring, 0x3000u, vals, 1u) != BM_ERR_ARG) {
            fprintf(stderr, "FAIL: SET_SH_REG accepted reg >= 0x3000\n");
            return 0;
        }
        if (bm_rdna2_emit_set_sh_reg(&ring, 0x2FFFu, vals, 2u) != BM_ERR_ARG) {
            fprintf(stderr, "FAIL: SET_SH_REG accepted range crossing 0x3000\n");
            return 0;
        }
        if (bm_rdna2_emit_set_sh_reg(&ring, BM_RDNA2_REG_COMPUTE_PGM_LO, vals, 0u) != BM_ERR_ARG) return 0;
        if (bm_rdna2_emit_set_sh_reg(&ring, BM_RDNA2_REG_COMPUTE_PGM_LO, NULL, 1u) != BM_ERR_ARG) return 0;
        if (bm_gpu_ring_pending(&ring) != 0u) return 0;

        if (bm_rdna2_emit_set_sh_reg(&ring, BM_RDNA2_REG_COMPUTE_PGM_LO, vals, 2u) != BM_OK ||
            bm_gpu_ring_pending(&ring) != 4u) {
            fprintf(stderr, "FAIL: SET_SH_REG valid emit failed\n");
            return 0;
        }
        uint32_t sh_out[4];
        for (int i = 0; i < 4; ++i) {
            if (bm_gpu_ring_pop(&ring, &sh_out[i]) != BM_OK) return 0;
        }
        if (sh_out[0] != BM_PM4_TYPE3(BM_PM4_OP_SET_SH_REG, 2u) ||
            sh_out[1] != (BM_RDNA2_REG_COMPUTE_PGM_LO - BM_RDNA2_SH_REG_BASE) ||
            sh_out[1] != 0x020Cu ||
            sh_out[2] != vals[0] || sh_out[3] != vals[1]) {
            fprintf(stderr, "FAIL: SET_SH_REG decode mismatch\n");
            return 0;
        }

        /* ACQUIRE_MEM */
        if (bm_rdna2_emit_acquire_mem(&ring, 0x80000u) != BM_ERR_ARG) return 0;
        if (bm_rdna2_emit_acquire_mem(&ring, BM_RDNA2_GCR_COMPUTE_SYNC) != BM_OK ||
            bm_gpu_ring_pending(&ring) != 8u) return 0;
        uint32_t acq[8];
        for (int i = 0; i < 8; ++i) {
            if (bm_gpu_ring_pop(&ring, &acq[i]) != BM_OK) return 0;
        }
        if (acq[0] != BM_PM4_TYPE3(BM_PM4_OP_ACQUIRE_MEM, 6u) ||
            acq[1] != 0u || acq[2] != 0xFFFFFFFFu || acq[3] != 0xFFu ||
            acq[4] != 0u || acq[5] != 0u || acq[6] != 0x0Au ||
            acq[7] != BM_RDNA2_GCR_COMPUTE_SYNC) {
            fprintf(stderr, "FAIL: ACQUIRE_MEM decode mismatch\n");
            return 0;
        }

        /* DISPATCH_DIRECT: reject zero dims & missing COMPUTE_SHADER_EN */
        if (bm_rdna2_emit_dispatch_direct(&ring, 0u, 1u, 1u, BM_RDNA2_COMPUTE_SHADER_EN) != BM_ERR_ARG) return 0;
        if (bm_rdna2_emit_dispatch_direct(&ring, 1u, 0u, 1u, BM_RDNA2_COMPUTE_SHADER_EN) != BM_ERR_ARG) return 0;
        if (bm_rdna2_emit_dispatch_direct(&ring, 1u, 1u, 0u, BM_RDNA2_COMPUTE_SHADER_EN) != BM_ERR_ARG) return 0;
        if (bm_rdna2_emit_dispatch_direct(&ring, 4u, 2u, 1u, BM_RDNA2_CS_W32_EN) != BM_ERR_ARG) return 0;
        if (bm_rdna2_emit_dispatch_direct(&ring, 4u, 2u, 1u, BM_RDNA2_COMPUTE_SHADER_EN | BM_RDNA2_CS_W32_EN) != BM_OK ||
            bm_gpu_ring_pending(&ring) != 5u) return 0;
        uint32_t dd[5];
        for (int i = 0; i < 5; ++i) {
            if (bm_gpu_ring_pop(&ring, &dd[i]) != BM_OK) return 0;
        }
        if (dd[0] != BM_PM4_TYPE3(BM_PM4_OP_DISPATCH_DIRECT, 3u) ||
            dd[1] != 4u || dd[2] != 2u || dd[3] != 1u ||
            dd[4] != (BM_RDNA2_COMPUTE_SHADER_EN | BM_RDNA2_CS_W32_EN)) {
            fprintf(stderr, "FAIL: DISPATCH_DIRECT decode mismatch\n");
            return 0;
        }

        /* RELEASE_MEM: reject unaligned or zero VA, verify 64-bit fence encoding */
        if (bm_rdna2_emit_release_mem_fence(&ring, 0ull, 1ull) != BM_ERR_ARG) return 0;
        if (bm_rdna2_emit_release_mem_fence(&ring, 0x10000004ull, 1ull) != BM_ERR_ARG) return 0;
        const uint64_t fva = 0x0000000123456780ull;
        const uint64_t fval = 0x1122334455667788ull;
        if (bm_rdna2_emit_release_mem_fence(&ring, fva, fval) != BM_OK ||
            bm_gpu_ring_pending(&ring) != 8u || ring.last_submitted != fval) return 0;
        uint32_t rm[8];
        for (int i = 0; i < 8; ++i) {
            if (bm_gpu_ring_pop(&ring, &rm[i]) != BM_OK) return 0;
        }
        if (rm[0] != BM_PM4_TYPE3(BM_PM4_OP_RELEASE_MEM, 6u) ||
            (rm[1] & 0x3Fu) != BM_RDNA2_EVENT_CACHE_FLUSH_AND_INV_TS ||
            ((rm[1] >> 8) & 0x0Fu) != BM_RDNA2_RELEASE_MEM_EVENT_INDEX_EOP ||
            ((rm[2] >> 29) & 0x07u) != BM_RDNA2_RELEASE_MEM_DATA_SEL_IMM64 ||
            rm[3] != (uint32_t)(fva & 0xFFFFFFFFull) ||
            rm[4] != (uint32_t)(fva >> 32) ||
            rm[5] != (uint32_t)(fval & 0xFFFFFFFFull) ||
            rm[6] != (uint32_t)(fval >> 32) ||
            rm[7] != 0u) {
            fprintf(stderr, "FAIL: RELEASE_MEM decode mismatch\n");
            return 0;
        }
    }

    /* 3. Full bm_rdna2_emit_compute_dispatch decode + atomic overflow protection + shader bytes */
    {
        if ((((uintptr_t)bm_rdna2_shader_noop_fence) & 0xFFu) != 0u ||
            (((uintptr_t)bm_rdna2_shader_f32_scale) & 0xFFu) != 0u ||
            bm_rdna2_shader_noop_fence[0] != 0xBF810000u ||
            bm_rdna2_shader_f32_scale[0] != 0x34020082u ||
            bm_rdna2_shader_f32_scale[1] != 0xDC308000u ||
            bm_rdna2_shader_f32_scale[2] != 0x02000001u ||
            bm_rdna2_shader_f32_scale[3] != 0xBF8C0000u ||
            bm_rdna2_shader_f32_scale[4] != 0x10040402u ||
            bm_rdna2_shader_f32_scale[5] != 0xDC708000u ||
            bm_rdna2_shader_f32_scale[6] != 0x00000201u ||
            bm_rdna2_shader_f32_scale[7] != 0xBF810000u) {
            fprintf(stderr, "FAIL: RDNA2 gfx1033 shader alignment or machine words mismatch\n");
            return 0;
        }

        volatile uint32_t rbuf[64];
        volatile uint64_t fmem = 0ull;
        bm_gpu_ring_t ring;
        if (bm_gpu_ring_init(&ring, rbuf, 64u, &fmem) != BM_OK) return 0;

        struct bm_rdna2_dispatch_desc d;
        memset(&d, 0, sizeof(d));
        d.shader_gpu_va = 0x0000000240001000ull;
        d.rsrc1 = BM_RDNA2_RSRC1_VGPRS(0u) | BM_RDNA2_RSRC1_SGPRS(0u) | BM_RDNA2_RSRC1_MEM_ORDERED;
        d.rsrc2 = BM_RDNA2_RSRC2_USER_SGPR(3u);
        d.rsrc3 = 0u;
        d.num_thread_x = 32u;
        d.num_thread_y = 1u;
        d.num_thread_z = 1u;
        d.grid_x = 8u;
        d.grid_y = 1u;
        d.grid_z = 1u;
        d.dispatch_initiator = BM_RDNA2_COMPUTE_SHADER_EN | BM_RDNA2_CS_W32_EN;
        d.gcr_cntl = BM_RDNA2_GCR_COMPUTE_SYNC;
        d.n_user_data = 3u;
        d.user_data[0] = 0x80000000u;
        d.user_data[1] = 0x00000001u;
        d.user_data[2] = 0x40000000u; /* 2.0f */
        d.fence_gpu_va = 0x0000000240002000ull;
        d.fence_val = 42ull;

        const uint32_t exp_dw = bm_rdna2_compute_dispatch_dwords(3u);
        if (exp_dw != 42u) {
            fprintf(stderr, "FAIL: compute_dispatch_dwords(3)=%u expected 42\n", exp_dw);
            return 0;
        }

        /* Overflow atomicity: leave space == exp_dw - 1 -> MUST fail BM_ERR_OOM with pending unchanged! */
        const uint32_t prefill = 64u - (exp_dw - 1u);
        if (bm_rdna2_emit_nop(&ring, prefill) != BM_OK) return 0;
        const uint32_t wptr_before = ring.wptr;
        const uint32_t pend_before = bm_gpu_ring_pending(&ring);
        if (bm_rdna2_emit_compute_dispatch(&ring, &d) != BM_ERR_OOM ||
            ring.wptr != wptr_before || bm_gpu_ring_pending(&ring) != pend_before) {
            fprintf(stderr, "FAIL: compute_dispatch overflow was not atomic!\n");
            return 0;
        }

        /* Drain prefill and test negative parameter guards */
        for (uint32_t i = 0u; i < prefill; ++i) {
            uint32_t tmp = 0u;
            if (bm_gpu_ring_pop(&ring, &tmp) != BM_OK) return 0;
        }
        d.shader_gpu_va += 4ull; /* unaligned */
        if (bm_rdna2_emit_compute_dispatch(&ring, &d) != BM_ERR_ARG || bm_gpu_ring_pending(&ring) != 0u) return 0;
        d.shader_gpu_va -= 4ull;
        d.num_thread_y = 64u; /* 32 * 64 = 2048 > 1024 */
        if (bm_rdna2_emit_compute_dispatch(&ring, &d) != BM_ERR_ARG || bm_gpu_ring_pending(&ring) != 0u) return 0;
        d.num_thread_y = 1u;

        /* Valid full dispatch emit and verbatim packet stream decode */
        if (bm_rdna2_emit_compute_dispatch(&ring, &d) != BM_OK ||
            bm_gpu_ring_pending(&ring) != exp_dw) {
            fprintf(stderr, "FAIL: valid compute_dispatch failed pending=%u\n", bm_gpu_ring_pending(&ring));
            return 0;
        }
        uint32_t stream[42];
        for (uint32_t i = 0u; i < exp_dw; ++i) {
            if (bm_gpu_ring_pop(&ring, &stream[i]) != BM_OK) return 0;
        }
        /* PGM_LO/HI shifted >> 8 */
        if (stream[0] != BM_PM4_TYPE3(BM_PM4_OP_SET_SH_REG, 2u) ||
            stream[1] != (BM_RDNA2_REG_COMPUTE_PGM_LO - BM_RDNA2_SH_REG_BASE) ||
            stream[2] != (uint32_t)((d.shader_gpu_va >> 8) & 0xFFFFFFFFull) ||
            stream[3] != (uint32_t)(d.shader_gpu_va >> 40)) {
            fprintf(stderr, "FAIL: dispatch PGM_LO/HI mismatch\n");
            return 0;
        }
        /* RSRC1/2 */
        if (stream[4] != BM_PM4_TYPE3(BM_PM4_OP_SET_SH_REG, 2u) ||
            stream[5] != (BM_RDNA2_REG_COMPUTE_PGM_RSRC1 - BM_RDNA2_SH_REG_BASE) ||
            stream[6] != d.rsrc1 || stream[7] != d.rsrc2) {
            fprintf(stderr, "FAIL: dispatch RSRC1/2 mismatch\n");
            return 0;
        }
        /* RSRC3 */
        if (stream[8] != BM_PM4_TYPE3(BM_PM4_OP_SET_SH_REG, 1u) ||
            stream[9] != (BM_RDNA2_REG_COMPUTE_PGM_RSRC3 - BM_RDNA2_SH_REG_BASE) ||
            stream[10] != d.rsrc3) {
            fprintf(stderr, "FAIL: dispatch RSRC3 mismatch\n");
            return 0;
        }
        /* NUM_THREAD_X/Y/Z */
        if (stream[11] != BM_PM4_TYPE3(BM_PM4_OP_SET_SH_REG, 3u) ||
            stream[12] != (BM_RDNA2_REG_COMPUTE_NUM_THREAD_X - BM_RDNA2_SH_REG_BASE) ||
            stream[13] != 32u || stream[14] != 1u || stream[15] != 1u) {
            fprintf(stderr, "FAIL: dispatch NUM_THREAD mismatch\n");
            return 0;
        }
        /* USER_DATA_0..2 */
        if (stream[16] != BM_PM4_TYPE3(BM_PM4_OP_SET_SH_REG, 3u) ||
            stream[17] != (BM_RDNA2_REG_COMPUTE_USER_DATA_0 - BM_RDNA2_SH_REG_BASE) ||
            stream[18] != d.user_data[0] || stream[19] != d.user_data[1] || stream[20] != d.user_data[2]) {
            fprintf(stderr, "FAIL: dispatch USER_DATA mismatch\n");
            return 0;
        }
        /* ACQUIRE_MEM (21..28) */
        if (stream[21] != BM_PM4_TYPE3(BM_PM4_OP_ACQUIRE_MEM, 6u) || stream[28] != d.gcr_cntl) {
            fprintf(stderr, "FAIL: dispatch ACQUIRE_MEM mismatch\n");
            return 0;
        }
        /* DISPATCH_DIRECT (29..33) */
        if (stream[29] != BM_PM4_TYPE3(BM_PM4_OP_DISPATCH_DIRECT, 3u) ||
            stream[30] != 8u || stream[31] != 1u || stream[32] != 1u ||
            stream[33] != d.dispatch_initiator) {
            fprintf(stderr, "FAIL: dispatch DISPATCH_DIRECT mismatch\n");
            return 0;
        }
        /* RELEASE_MEM (34..41) */
        if (stream[34] != BM_PM4_TYPE3(BM_PM4_OP_RELEASE_MEM, 6u) ||
            stream[37] != (uint32_t)(d.fence_gpu_va & 0xFFFFFFFFull) ||
            stream[38] != (uint32_t)(d.fence_gpu_va >> 32) ||
            stream[39] != 42u || stream[40] != 0u) {
            fprintf(stderr, "FAIL: dispatch RELEASE_MEM mismatch\n");
            return 0;
        }
    }

    /* 4. MEC Compute MQD initialization & validation (full 2048-byte v10_compute_mqd) */
    {
        if (sizeof(struct bm_rdna2_mqd) != 2048u || _Alignof(struct bm_rdna2_mqd) != 256u) {
            fprintf(stderr, "FAIL: bm_rdna2_mqd size/align mismatch\n");
            return 0;
        }
        struct bm_rdna2_mqd mqd;
        struct bm_rdna2_mqd_config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.mqd_gpu_va = 0x0000000100100000ull;
        cfg.ring_gpu_va = 0x0000000100200000ull;
        cfg.ring_size_bytes = 4096u;
        cfg.rptr_report_gpu_va = 0x0000000100300040ull;
        cfg.wptr_poll_gpu_va = 0x0000000100300080ull;
        cfg.eop_gpu_va = 0x0000000100400000ull;
        cfg.eop_size_bytes = BM_RDNA2_EOP_SIZE;
        cfg.doorbell_offset = 0x120u;
        cfg.use_doorbell = 1u;
        cfg.vmid = 2u;
        cfg.active = 0u;
        cfg.unord_dispatch = 1u;
        cfg.endian_swap = 0u;

        /* Reject non-power-of-2 ring size & misaligned ring VA & misaligned EOP VA */
        cfg.ring_size_bytes = 3072u;
        if (bm_rdna2_mqd_init(&mqd, &cfg) != BM_ERR_ARG) return 0;
        cfg.ring_size_bytes = 128u;
        if (bm_rdna2_mqd_init(&mqd, &cfg) != BM_ERR_ARG) return 0;
        cfg.ring_size_bytes = 4096u;
        cfg.ring_gpu_va += 64ull;
        if (bm_rdna2_mqd_init(&mqd, &cfg) != BM_ERR_ARG) return 0;
        cfg.ring_gpu_va -= 64ull;
        cfg.eop_gpu_va += 64ull;
        if (bm_rdna2_mqd_init(&mqd, &cfg) != BM_ERR_ARG) return 0;
        cfg.eop_gpu_va -= 64ull;

        if (bm_rdna2_mqd_init(&mqd, &cfg) != BM_OK) {
            fprintf(stderr, "FAIL: valid bm_rdna2_mqd_init failed\n");
            return 0;
        }
        /* 4096 B = 1024 dwords -> log2(1024) - 1 = 9; EOP 2048 B = 512 dwords -> 8 */
        const uint32_t exp_pq_ctrl =
            BM_RDNA2_PQ_CTRL_QUEUE_SIZE(9u) |
            BM_RDNA2_PQ_CTRL_RPTR_BLOCK_SIZE(9u) |
            BM_RDNA2_PQ_CTRL_UNORD_DISPATCH |
            BM_RDNA2_PQ_CTRL_PRIV_STATE |
            BM_RDNA2_PQ_CTRL_KMD_QUEUE;
        const uint32_t exp_db_ctrl =
            BM_RDNA2_DOORBELL_CTRL_OFFSET(0x120u) |
            BM_RDNA2_DOORBELL_CTRL_EN;
        if (mqd.header != BM_RDNA2_MQD_HEADER ||
            mqd.compute_static_thread_mgmt_se0 != 0xFFFFFFFFu ||
            mqd.compute_static_thread_mgmt_se1 != 0xFFFFFFFFu ||
            mqd.compute_static_thread_mgmt_se2 != 0xFFFFFFFFu ||
            mqd.compute_static_thread_mgmt_se3 != 0xFFFFFFFFu ||
            mqd.cp_hqd_pq_base_lo != (uint32_t)((cfg.ring_gpu_va >> 8) & 0xFFFFFFFFull) ||
            mqd.cp_hqd_pq_base_hi != (uint32_t)(cfg.ring_gpu_va >> 40) ||
            mqd.cp_hqd_pq_rptr_report_addr_lo != 0x00300040u ||
            mqd.cp_hqd_pq_rptr_report_addr_hi != 0x00000001u ||
            mqd.cp_hqd_pq_wptr_poll_addr_lo != 0x00300080u ||
            mqd.cp_hqd_pq_wptr_poll_addr_hi != 0x00000001u ||
            mqd.cp_hqd_pq_doorbell_control != exp_db_ctrl ||
            mqd.cp_hqd_pq_control != exp_pq_ctrl ||
            mqd.cp_hqd_ib_control != (3u << 20) ||
            mqd.cp_hqd_eop_base_addr_lo != (uint32_t)((cfg.eop_gpu_va >> 8) & 0xFFFFFFFFull) ||
            mqd.cp_hqd_eop_base_addr_hi != (uint32_t)(cfg.eop_gpu_va >> 40) ||
            mqd.cp_hqd_eop_control != 8u ||
            mqd.cp_hqd_vmid != 2u ||
            mqd.cp_hqd_active != 0u) {
            fprintf(stderr, "FAIL: MQD fields mismatch pq_ctrl=0x%08x db=0x%08x ib=0x%08x eop=0x%08x\n",
                    mqd.cp_hqd_pq_control, mqd.cp_hqd_pq_doorbell_control,
                    mqd.cp_hqd_ib_control, mqd.cp_hqd_eop_control);
            return 0;
        }
        /* Verify Raphael RDNA2 iGPU (0x164E) is classified RDNA2 and Polaris (0x67DF) is not */
        if (!bm_rdna2_is_rdna2_device(BM_PCI_VENDOR_AMD, 0x164Eu) ||
            bm_rdna2_is_rdna2_device(BM_PCI_VENDOR_AMD, 0x67DFu)) {
            fprintf(stderr, "FAIL: RDNA2 device ID classification mismatch\n");
            return 0;
        }
    }

    /* 5. BAR classifier on synthetic Steam Deck Van Gogh (1002:163f) & Navi2x */
    {
        struct bm_pci_device vg;
        memset(&vg, 0, sizeof(vg));
        vg.vendor_id = BM_PCI_VENDOR_AMD;
        vg.device_id = BM_PCI_DEV_VANGOGH;
        vg.bars[0].base = 0x0000000100000000ull;
        vg.bars[0].size = 256ull * 1024ull * 1024ull;
        vg.bars[0].is_64bit = 1u;
        vg.bars[0].prefetchable = 1u;
        vg.bars[0].valid = 1u;
        vg.bars[2].base = 0x0000000110000000ull;
        vg.bars[2].size = 2ull * 1024ull * 1024ull;
        vg.bars[2].is_64bit = 1u;
        vg.bars[2].prefetchable = 1u;
        vg.bars[2].valid = 1u;
        vg.bars[4].base = 0xF000ull;
        vg.bars[4].size = 256ull;
        vg.bars[4].is_io = 1u;
        vg.bars[4].valid = 1u;
        vg.bars[5].base = 0xFE400000ull;
        vg.bars[5].size = 512ull * 1024ull;
        vg.bars[5].valid = 1u;

        struct bm_rdna2_apertures ap;
        if (bm_rdna2_classify_bars(&vg, &ap) != BM_OK ||
            !ap.is_vangogh || !ap.is_rdna2 ||
            !ap.vram_valid || ap.vram_base != 0x0000000100000000ull ||
            !ap.doorbell_valid || ap.doorbell_base != 0x0000000110000000ull ||
            !ap.mmio_valid || ap.mmio_base != 0xFE400000ull || ap.mmio_size != 512ull * 1024ull) {
            fprintf(stderr, "FAIL: Van Gogh BAR classifier mismatch\n");
            return 0;
        }
        /* Reject non-AMD vendor and missing BAR5 MMIO */
        vg.vendor_id = BM_PCI_VENDOR_NVIDIA;
        if (bm_rdna2_classify_bars(&vg, &ap) != BM_ERR_PCI) return 0;
        vg.vendor_id = BM_PCI_VENDOR_AMD;
        vg.bars[5].valid = 0u;
        if (bm_rdna2_classify_bars(&vg, &ap) != BM_ERR_PCI) return 0;
    }

    /* 6. End-to-end bm_gpu_probe_and_init integration: no_fw, fw_invalid, staged RDNA2 PM4/MQD */
    {
        uint8_t * ecam_bus = (uint8_t *)aligned_alloc(1u << 20, 1u << 20);
        const size_t pt_pages = 32u;
        uint8_t * pt_pool = (uint8_t *)aligned_alloc(BM_PAGE_SIZE, pt_pages * BM_PAGE_SIZE);
        uint8_t * arena_mem = (uint8_t *)aligned_alloc(BM_PAGE_SIZE, 16384u);
        if (!ecam_bus || !pt_pool || !arena_mem) {
            free(ecam_bus); free(pt_pool); free(arena_mem);
            return 0;
        }
        memset(ecam_bus, 0xFF, 1u << 20);
        memset(pt_pool, 0, pt_pages * BM_PAGE_SIZE);
        memset(arena_mem, 0, 16384u);

        /* Synthetic Steam Deck Van Gogh (1002:163f) at bus=0, dev=2, fn=0 with BAR0 VRAM, BAR2 DB, BAR5 MMIO */
        uint8_t * dev2 = ecam_bus + ((size_t)2u << 15);
        memset(dev2, 0, 256u);
        uint32_t id_vg = ((uint32_t)BM_PCI_DEV_VANGOGH << 16) | (uint32_t)BM_PCI_VENDOR_AMD;
        uint16_t cmd16 = 0x0003u; /* IO+MEM enabled (active GOP), BusMaster OFF */
        uint32_t cls_vga = (0x03u << 24);
        uint32_t bar0_lo = 0x8000000Cu, bar0_hi = 0u;
        uint32_t bar2_lo = 0x9000000Cu, bar2_hi = 0u;
        uint32_t bar5_mmio = 0xFE400000u; /* 512 KiB aligned non-prefetchable MMIO */
        memcpy(dev2 + 0x00u, &id_vg, 4);
        memcpy(dev2 + 0x04u, &cmd16, 2);
        memcpy(dev2 + 0x08u, &cls_vga, 4);
        memcpy(dev2 + 0x10u, &bar0_lo, 4);
        memcpy(dev2 + 0x14u, &bar0_hi, 4);
        memcpy(dev2 + 0x18u, &bar2_lo, 4);
        memcpy(dev2 + 0x1Cu, &bar2_hi, 4);
        memcpy(dev2 + 0x24u, &bar5_mmio, 4);

        struct bm_boot b;
        memset(&b, 0, sizeof(b));
        b.map_ok = 1u;
        b.pat_uc_idx = 3u;
        b.pt_phys = (uint64_t)(uintptr_t)pt_pool;
        b.pt_pages = pt_pages;
        b.cr3_phys = (uint64_t)(uintptr_t)pt_pool;
        b.pt_pages_used = 1ull;
        b.mcfg.mcfg_found = 1u;
        b.mcfg.ecam_mapped = 1u;
        b.mcfg.ecam_mapped_start_bus = 0u;
        b.mcfg.ecam_mapped_end_bus = 0u;
        b.mcfg.n_entries = 1u;
        b.mcfg.entries[0].base_addr = (uint64_t)(uintptr_t)ecam_bus;
        b.mcfg.entries[0].start_bus = 0u;
        b.mcfg.entries[0].end_bus = 0u;
        b.gop.fb_phys = 0x80000000ull;
        b.gop.fb_size = 1280ull * 800ull * 4ull;

        /* 6a. Missing firmware -> honest "no_fw" with read-only BAR classification populated */
        {
            struct bm_arena arena = { arena_mem, 16384u, 0u };
            struct bm_gpu_state gs;
            if (bm_gpu_probe_and_init(&b, &arena, &gs) != BM_OK ||
                gs.gpu_ready != 0u || gs.mmio_mapped != 0u ||
                !gs.rdna2.apertures.is_vangogh || !gs.rdna2.apertures.mmio_valid ||
                strcmp(gs.fallback_reason, "no_fw") != 0) {
                fprintf(stderr, "FAIL: RDNA2 probe no_fw reason=%s\n",
                        gs.fallback_reason ? gs.fallback_reason : "(null)");
                free(ecam_bus); free(pt_pool); free(arena_mem);
                return 0;
            }
        }

        /* Build valid SHA-256-signed SRFW firmware blob for 1002:163f */
        uint8_t fw[BM_GPU_FW_HDR_SIZE + 64u];
        memset(fw, 0, sizeof(fw));
        for (size_t i = 0; i < 64u; ++i) fw[BM_GPU_FW_HDR_SIZE + i] = (uint8_t)(0x50u + i);
        uint32_t magic = BM_GPU_FW_MAGIC, ver = BM_GPU_FW_VERSION, psz = 64u;
        uint16_t ven = BM_PCI_VENDOR_AMD, did = BM_PCI_DEV_VANGOGH;
        memcpy(fw + 0, &magic, 4);
        memcpy(fw + 4, &ver, 4);
        memcpy(fw + 8, &ven, 2);
        memcpy(fw + 10, &did, 2);
        memcpy(fw + 12, &psz, 4);
        bm_sha256(fw + BM_GPU_FW_HDR_SIZE, psz, fw + 16);

        b.gpu_fw_present = 1u;
        b.gpu_fw_status = BM_FW_LOADED;
        b.gpu_fw_phys = (uint64_t)(uintptr_t)fw;
        b.gpu_fw_size = sizeof(fw);
        bm_sha256(fw, sizeof(fw), b.gpu_fw_sha256);

        /* 6b. Tampered FW -> "fw_invalid" */
        fw[BM_GPU_FW_HDR_SIZE] ^= 0xFFu;
        {
            struct bm_arena arena = { arena_mem, 16384u, 0u };
            struct bm_gpu_state gs;
            if (bm_gpu_probe_and_init(&b, &arena, &gs) != BM_OK ||
                gs.gpu_ready != 0u || strcmp(gs.fallback_reason, "fw_invalid") != 0) {
                fprintf(stderr, "FAIL: RDNA2 probe fw_invalid reason=%s\n",
                        gs.fallback_reason ? gs.fallback_reason : "(null)");
                free(ecam_bus); free(pt_pool); free(arena_mem);
                return 0;
            }
        }
        fw[BM_GPU_FW_HDR_SIZE] ^= 0xFFu;

        /* 6c. Valid FW + arena -> MMIO UC mapped, MQD 256B-aligned, PM4 smoke staged, HONEST gpu_ready=0 */
        {
            struct bm_arena arena = { arena_mem, 16384u, 0u };
            struct bm_gpu_state gs;
            if (bm_gpu_probe_and_init(&b, &arena, &gs) != BM_OK ||
                gs.fw_verified != 1u || gs.mmio_mapped != 1u ||
                gs.mmio_base != 0xFE400000ull || gs.mmio_size != BM_RDNA2_DEFAULT_MMIO_SIZE ||
                !bm_paging_test_is_uc_rw_nx(b.cr3_phys, 0xFE400000ull, b.pat_uc_idx) ||
                !gs.rdna2.apertures.vram_valid || !gs.rdna2.apertures.doorbell_valid ||
                !gs.rdna2.apertures.mmio_valid || !gs.rdna2.mqd_ready ||
                !gs.rdna2.pm4_ring_ready || gs.rdna2.mqd_phys == 0ull ||
                (gs.rdna2.mqd_phys & 0xFFull) != 0ull ||
                gs.rdna2.smoke_packets != 7u || gs.rdna2.smoke_dwords != 37u ||
                gs.gpu_ready != 0u ||
                strcmp(gs.fallback_reason, "rdna2_pm4_staged_psp_bringup_pending") != 0) {
                fprintf(stderr, "FAIL: RDNA2 probe staged bringup reason=%s mqd=%u pm4=%u dw=%u ready=%u\n",
                        gs.fallback_reason ? gs.fallback_reason : "(null)",
                        gs.rdna2.mqd_ready, gs.rdna2.pm4_ring_ready,
                        gs.rdna2.smoke_dwords, gs.gpu_ready);
                free(ecam_bus); free(pt_pool); free(arena_mem);
                return 0;
            }
        }

        /* 6d. Undersized arena -> honest "ring_oom" */
        {
            struct bm_arena tiny_arena = { arena_mem, 512u, 0u };
            struct bm_gpu_state gs;
            if (bm_gpu_probe_and_init(&b, &tiny_arena, &gs) != BM_OK ||
                gs.gpu_ready != 0u || strcmp(gs.fallback_reason, "ring_oom") != 0) {
                fprintf(stderr, "FAIL: RDNA2 probe tiny arena reason=%s\n",
                        gs.fallback_reason ? gs.fallback_reason : "(null)");
                free(ecam_bus); free(pt_pool); free(arena_mem);
                return 0;
            }
        }

        /* 6e. Non-RDNA2 AMD GPU (Polaris 1002:67DF) must NOT enter RDNA2 MQD/BAR5 staging */
        {
            uint32_t id_polaris = (0x67DFu << 16) | (uint32_t)BM_PCI_VENDOR_AMD;
            memcpy(dev2 + 0x00u, &id_polaris, 4);
            uint16_t did_polaris = 0x67DFu;
            memcpy(fw + 10, &did_polaris, 2);
            bm_sha256(fw, sizeof(fw), b.gpu_fw_sha256);

            struct bm_arena arena = { arena_mem, 16384u, 0u };
            struct bm_gpu_state gs;
            if (bm_gpu_probe_and_init(&b, &arena, &gs) != BM_OK ||
                gs.rdna2.apertures.is_rdna2 != 0u ||
                gs.rdna2.mqd_ready != 0u || gs.rdna2.pm4_ring_ready != 0u ||
                gs.gpu_ready != 0u ||
                strcmp(gs.fallback_reason, "no_mmio_bar") != 0) {
                fprintf(stderr, "FAIL: Non-RDNA2 AMD GPU unexpectedly staged RDNA2 reason=%s mqd=%u\n",
                        gs.fallback_reason ? gs.fallback_reason : "(null)", gs.rdna2.mqd_ready);
                free(ecam_bus); free(pt_pool); free(arena_mem);
                return 0;
            }
        }

        free(ecam_bus);
        free(pt_pool);
        free(arena_mem);
    }

    return 1;
}

static void make_fake_amd_ucode(uint8_t * buf, size_t total_len, uint32_t ucode_ver) {
    memset(buf, 0xA5, total_len);
    const uint32_t hdr_size = 64u;
    const uint32_t ucode_off = 64u;
    const uint32_t ucode_sz = (uint32_t)(total_len - ucode_off);
    const uint32_t sz_bytes = (uint32_t)total_len;
    const uint16_t hdr_maj = 2u;
    const uint16_t hdr_min = 0u;
    const uint16_t ip_maj = 10u;
    const uint16_t ip_min = 3u;
    const uint32_t crc = 0u;
    memcpy(buf + 0u, &sz_bytes, 4);
    memcpy(buf + 4u, &hdr_size, 4);
    memcpy(buf + 8u, &hdr_maj, 2);
    memcpy(buf + 10u, &hdr_min, 2);
    memcpy(buf + 12u, &ip_maj, 2);
    memcpy(buf + 14u, &ip_min, 2);
    memcpy(buf + 16u, &ucode_ver, 4);
    memcpy(buf + 20u, &ucode_sz, 4);
    memcpy(buf + 24u, &ucode_off, 4);
    memcpy(buf + 28u, &crc, 4);
}

static size_t build_srfw_v2_bundle(
    uint8_t * out,
    size_t out_cap,
    int include_asd,
    int include_mec1)
{
    uint8_t toc_blob[128];
    uint8_t asd_blob[128];
    uint8_t rlc_blob[192];
    uint8_t mec1_blob[192];
    memset(toc_blob, 0x11, sizeof(toc_blob));
    memset(asd_blob, 0x22, sizeof(asd_blob));
    make_fake_amd_ucode(rlc_blob, sizeof(rlc_blob), 0x00000105u);
    make_fake_amd_ucode(mec1_blob, sizeof(mec1_blob), 0x00000037u);

    const uint32_t types[4] = {
        BM_PSP_FW_TYPE_PSP_TOC,
        BM_PSP_FW_TYPE_PSP_ASD,
        BM_PSP_FW_TYPE_RLC_G,
        BM_PSP_FW_TYPE_CP_MEC_ME1
    };
    const uint8_t * ptrs[4] = { toc_blob, asd_blob, rlc_blob, mec1_blob };
    const uint32_t sizes[4] = {
        (uint32_t)sizeof(toc_blob),
        (uint32_t)sizeof(asd_blob),
        (uint32_t)sizeof(rlc_blob),
        (uint32_t)sizeof(mec1_blob)
    };
    const uint32_t vers[4] = { 1u, 2u, 0x105u, 0x37u };
    const int keep[4] = { 1, include_asd, 1, include_mec1 };

    uint32_t n_ent = 0u;
    for (int i = 0; i < 4; ++i) {
        if (keep[i]) n_ent++;
    }

    const uint32_t table_end = BM_RDNA2_FW_BUNDLE_HDR_SIZE + n_ent * BM_RDNA2_FW_ENTRY_SIZE;
    uint32_t cur_off = (table_end + 255u) & ~255u;
    const uint32_t total_payload = cur_off + n_ent * 256u;
    const size_t total_len = BM_GPU_FW_HDR_SIZE + total_payload;
    if (total_len > out_cap) {
        return 0u;
    }

    memset(out, 0, total_len);
    uint8_t * payload = out + BM_GPU_FW_HDR_SIZE;
    const uint32_t bmagic = BM_RDNA2_FW_BUNDLE_MAGIC;
    const uint32_t flags = 0u;
    const uint32_t resv = 0u;
    memcpy(payload + 0u, &bmagic, 4);
    memcpy(payload + 4u, &n_ent, 4);
    memcpy(payload + 8u, &flags, 4);
    memcpy(payload + 12u, &resv, 4);

    uint32_t idx = 0u;
    for (int i = 0; i < 4; ++i) {
        if (!keep[i]) continue;
        uint8_t * ep = payload + BM_RDNA2_FW_BUNDLE_HDR_SIZE + idx * BM_RDNA2_FW_ENTRY_SIZE;
        memcpy(ep + 0u, &types[i], 4);
        memcpy(ep + 4u, &cur_off, 4);
        memcpy(ep + 8u, &sizes[i], 4);
        memcpy(ep + 12u, &vers[i], 4);
        memcpy(payload + cur_off, ptrs[i], sizes[i]);
        bm_sha256(payload + cur_off, sizes[i], ep + 16u);
        cur_off += 256u;
        idx++;
    }

    const uint32_t srfw_magic = BM_GPU_FW_MAGIC;
    const uint32_t srfw_ver = BM_GPU_FW_VERSION_V2;
    const uint16_t ven = BM_PCI_VENDOR_AMD;
    const uint16_t did = BM_PCI_DEV_VANGOGH;
    memcpy(out + 0u, &srfw_magic, 4);
    memcpy(out + 4u, &srfw_ver, 4);
    memcpy(out + 8u, &ven, 2);
    memcpy(out + 10u, &did, 2);
    memcpy(out + 12u, &total_payload, 4);
    bm_sha256(payload, total_payload, out + 16u);
    return total_len;
}

static int test_rdna2_psp_v2_bundle_and_ring(void) {
    /* 1. AMD common_firmware_header validation */
    {
        uint8_t ucode[192];
        make_fake_amd_ucode(ucode, sizeof(ucode), 0x42u);
        uint32_t u_off = 0u, u_sz = 0u, u_ver = 0u;
        if (bm_rdna2_validate_amd_ucode_hdr(ucode, sizeof(ucode), &u_off, &u_sz, &u_ver) != BM_OK ||
            u_off != 64u || u_sz != 128u || u_ver != 0x42u) {
            fprintf(stderr, "FAIL: valid AMD ucode hdr rejected\n");
            return 0;
        }
        if (bm_rdna2_validate_amd_ucode_hdr(ucode, 16u, NULL, NULL, NULL) != BM_ERR_TRUNCATED) return 0;
        /* Zero major version rejected */
        ucode[8] = 0u; ucode[9] = 0u;
        if (bm_rdna2_validate_amd_ucode_hdr(ucode, sizeof(ucode), NULL, NULL, NULL) != BM_ERR_GPU) return 0;
        /* Out-of-bounds ucode extent rejected */
        make_fake_amd_ucode(ucode, sizeof(ucode), 0x42u);
        uint32_t bad_sz = 256u;
        memcpy(ucode + 20u, &bad_sz, 4);
        if (bm_rdna2_validate_amd_ucode_hdr(ucode, sizeof(ucode), NULL, NULL, NULL) != BM_ERR_TRUNCATED) return 0;
    }

    /* 2. SRFW v2 bundle parse + negative rejection */
    uint8_t fw[2048];
    const size_t fw_len = build_srfw_v2_bundle(fw, sizeof(fw), 1, 1);
    if (fw_len == 0u) {
        fprintf(stderr, "FAIL: build_srfw_v2_bundle failed\n");
        return 0;
    }

    uint8_t whole_sha[32];
    bm_sha256(fw, fw_len, whole_sha);
    struct bm_gpu_fw_header hdr;
    const uint8_t * payload = NULL;
    if (bm_gpu_fw_verify(fw, fw_len, BM_PCI_VENDOR_AMD, BM_PCI_DEV_VANGOGH, whole_sha, &hdr, &payload) != BM_OK ||
        hdr.version != BM_GPU_FW_VERSION_V2 || !payload) {
        fprintf(stderr, "FAIL: SRFW v2 outer verification failed\n");
        return 0;
    }

    struct bm_rdna2_fw_bundle bundle;
    if (bm_rdna2_psp_parse_bundle(payload, hdr.payload_size, &bundle) != BM_OK ||
        bundle.n_entries != 4u || !bundle.has_toc || !bundle.has_asd ||
        !bundle.has_rlc || !bundle.has_mec1) {
        fprintf(stderr, "FAIL: valid SRFW v2 bundle parse failed\n");
        return 0;
    }

    /* Tamper inside component payload -> BM_ERR_HASH */
    fw[BM_GPU_FW_HDR_SIZE + 256u] ^= 0x01u;
    if (bm_rdna2_psp_parse_bundle(payload, hdr.payload_size, &bundle) != BM_ERR_HASH) {
        fprintf(stderr, "FAIL: tampered v2 component SHA accepted\n");
        return 0;
    }
    fw[BM_GPU_FW_HDR_SIZE + 256u] ^= 0x01u;

    /* Missing CP_MEC_ME1 rejected */
    {
        uint8_t incomplete[2048];
        const size_t inc_len = build_srfw_v2_bundle(incomplete, sizeof(incomplete), 1, 0);
        struct bm_gpu_fw_header ihdr;
        const uint8_t * ipayload = NULL;
        if (bm_gpu_fw_verify(incomplete, inc_len, BM_PCI_VENDOR_AMD, BM_PCI_DEV_VANGOGH, NULL, &ihdr, &ipayload) != BM_OK) {
            return 0;
        }
        struct bm_rdna2_fw_bundle ibundle;
        if (bm_rdna2_psp_parse_bundle(ipayload, ihdr.payload_size, &ibundle) != BM_ERR_GPU) {
            fprintf(stderr, "FAIL: v2 bundle missing CP_MEC_ME1 accepted\n");
            return 0;
        }
    }

    /* 3. PSP ring atomic OOM & valid staging sequence */
    {
        struct bm_psp_rb_frame frames[BM_PSP_RING_FRAMES];
        struct bm_psp_cmd_buf cmds[BM_PSP_MAX_STAGED_CMDS];
        volatile uint32_t fence_mem = 0u;
        struct bm_psp_ring ring;
        if (bm_rdna2_psp_ring_init(&ring, frames, BM_PSP_RING_FRAMES, &fence_mem) != BM_OK) return 0;

        /* Re-parse clean bundle */
        if (bm_rdna2_psp_parse_bundle(payload, hdr.payload_size, &bundle) != BM_OK) return 0;

        /* Misaligned TMR rejected without mutating ring */
        uint32_t staged = 99u;
        if (bm_rdna2_psp_stage_bringup(&ring, cmds, BM_PSP_MAX_STAGED_CMDS, &bundle, 0x01000010ull, BM_PSP_TMR_DEFAULT_BYTES, &staged) != BM_ERR_ARG ||
            bm_rdna2_psp_ring_pending(&ring) != 0u) {
            fprintf(stderr, "FAIL: misaligned TMR not rejected atomically\n");
            return 0;
        }

        /* Too-small command pool rejected atomically (needs 5: TOC + TMR + ASD + RLC + MEC1) */
        if (bm_rdna2_psp_stage_bringup(&ring, cmds, 4u, &bundle, 0x01000000ull, BM_PSP_TMR_DEFAULT_BYTES, &staged) != BM_ERR_OOM ||
            bm_rdna2_psp_ring_pending(&ring) != 0u) {
            fprintf(stderr, "FAIL: small cmd pool not rejected atomically\n");
            return 0;
        }

        if (bm_rdna2_psp_stage_bringup(&ring, cmds, BM_PSP_MAX_STAGED_CMDS, &bundle, 0x02000000ull, BM_PSP_TMR_DEFAULT_BYTES, &staged) != BM_OK ||
            staged != 5u || bm_rdna2_psp_ring_pending(&ring) != 5u) {
            fprintf(stderr, "FAIL: valid PSP bringup staging failed staged=%u\n", staged);
            return 0;
        }
        if (cmds[0].cmd_id != BM_PSP_CMD_LOAD_TOC ||
            cmds[1].cmd_id != BM_PSP_CMD_SETUP_TMR ||
            cmds[2].cmd_id != BM_PSP_CMD_LOAD_ASD ||
            cmds[3].cmd_id != BM_PSP_CMD_LOAD_IP_FW || cmds[3].param2 != BM_PSP_FW_TYPE_RLC_G || cmds[3].param3 != 128u ||
            cmds[4].cmd_id != BM_PSP_CMD_LOAD_IP_FW || cmds[4].param2 != BM_PSP_FW_TYPE_CP_MEC_ME1 || cmds[4].param3 != 128u ||
            frames[0].fence_value != 1u || frames[4].fence_value != 5u) {
            fprintf(stderr, "FAIL: PSP staged command sequence mismatch\n");
            return 0;
        }
    }

    /* 4. End-to-end bm_gpu_probe_and_init with Van Gogh ECAM + SRFW v2 bundle */
    {
        const size_t ecam_sz = 1u << 20;
        uint8_t * ecam_bus = (uint8_t *)calloc(1u, ecam_sz);
        const size_t pt_pages = 32u;
        uint8_t * pt_pool = (uint8_t *)aligned_alloc(4096u, pt_pages * 4096u);
        uint8_t * arena_mem = (uint8_t *)aligned_alloc(4096u, 32768u);
        if (!pt_pool || !arena_mem || !ecam_bus) {
            free(ecam_bus); free(pt_pool); free(arena_mem);
            return 0;
        }
        memset(pt_pool, 0, pt_pages * 4096u);
        memset(arena_mem, 0, 32768u);
        memset(ecam_bus, 0xFF, ecam_sz);

        uint8_t * dev2 = ecam_bus + (2u << 15);
        memset(dev2, 0, 256u);
        uint16_t vid = BM_PCI_VENDOR_AMD, did = BM_PCI_DEV_VANGOGH, cmd = 0x0002u;
        memcpy(dev2 + 0x00u, &vid, 2);
        memcpy(dev2 + 0x02u, &did, 2);
        memcpy(dev2 + 0x04u, &cmd, 2);
        dev2[0x09u] = 0x00u; dev2[0x0Au] = 0x00u; dev2[0x0Bu] = BM_PCI_CLASS_DISPLAY; dev2[0x0Eu] = 0x00u;
        uint32_t bar0_lo = 0x8000000Cu, bar0_hi = 0x00000000u;
        uint32_t bar2_lo = 0x9000000Cu, bar2_hi = 0x00000000u;
        uint32_t bar5_mmio = 0xFE400000u;
        memcpy(dev2 + 0x10u, &bar0_lo, 4);
        memcpy(dev2 + 0x14u, &bar0_hi, 4);
        memcpy(dev2 + 0x18u, &bar2_lo, 4);
        memcpy(dev2 + 0x1Cu, &bar2_hi, 4);
        memcpy(dev2 + 0x24u, &bar5_mmio, 4);

        struct bm_boot b;
        memset(&b, 0, sizeof(b));
        b.map_ok = 1u;
        b.pat_uc_idx = 3u;
        b.pt_phys = (uint64_t)(uintptr_t)pt_pool;
        b.pt_pages = pt_pages;
        b.cr3_phys = (uint64_t)(uintptr_t)pt_pool;
        b.pt_pages_used = 1ull;
        b.mcfg.mcfg_found = 1u;
        b.mcfg.ecam_mapped = 1u;
        b.mcfg.ecam_mapped_start_bus = 0u;
        b.mcfg.ecam_mapped_end_bus = 0u;
        b.mcfg.n_entries = 1u;
        b.mcfg.entries[0].base_addr = (uint64_t)(uintptr_t)ecam_bus;
        b.mcfg.entries[0].start_bus = 0u;
        b.mcfg.entries[0].end_bus = 0u;
        b.gop.fb_phys = 0x80000000ull;
        b.gop.fb_size = 1280ull * 800ull * 4ull;
        b.gpu_fw_present = 1u;
        b.gpu_fw_status = BM_FW_LOADED;
        b.gpu_fw_phys = (uint64_t)(uintptr_t)fw;
        b.gpu_fw_size = fw_len;
        bm_sha256(fw, fw_len, b.gpu_fw_sha256);

        struct bm_arena arena = { arena_mem, 32768u, 0u };
        struct bm_gpu_state gs;
        if (bm_gpu_probe_and_init(&b, &arena, &gs) != BM_OK ||
            gs.fw_verified != 1u || gs.mmio_mapped != 1u ||
            !gs.rdna2.mqd_ready || !gs.rdna2.pm4_ring_ready ||
            !gs.rdna2.psp_bundle_verified || !gs.rdna2.psp_ring_ready ||
            gs.rdna2.psp_components != 4u || gs.rdna2.psp_cmds_staged != 5u ||
            gs.rdna2.psp_ring_phys == 0ull || (gs.rdna2.psp_ring_phys & 0xFFFull) != 0ull ||
            gs.gpu_ready != 0u ||
            strcmp(gs.fallback_reason, "rdna2_psp_v2_staged_hw_fence_pending") != 0) {
            fprintf(stderr, "FAIL: Van Gogh SRFW v2 probe reason=%s psp_ver=%u cmds=%u ready=%u\n",
                    gs.fallback_reason ? gs.fallback_reason : "(null)",
                    gs.rdna2.psp_bundle_verified, gs.rdna2.psp_cmds_staged, gs.gpu_ready);
            free(ecam_bus); free(pt_pool); free(arena_mem);
            return 0;
        }
        free(ecam_bus);
        free(pt_pool);
        free(arena_mem);
    }

    return 1;
}

struct mock_psp_mmio_ctx {
    struct bm_psp_ring * ring;
    struct bm_psp_cmd_buf * cmds;
    uint32_t bl_ready_after;
    uint32_t bl_reads;
    uint32_t ring_ready_after;
    uint32_t ring_reads;
    uint32_t ring_status_low;
    uint32_t fail_cmd_index;
    uint32_t fail_cmd_status;
    uint32_t timeout_cmd_index;
    uint32_t reg_ring_lo;
    uint32_t reg_ring_hi;
    uint32_t reg_ring_sz;
    uint32_t reg_ring_ctrl;
    uint32_t reg_wptr;
    uint32_t doorbell_writes;
    uint32_t last_wptr_dwords[16];
};

static uint32_t mock_psp_read32(void * vctx, uint32_t reg_dw) {
    struct mock_psp_mmio_ctx * m = (struct mock_psp_mmio_ctx *)vctx;
    if (reg_dw == BM_RDNA2_MM_MP0_SMN_C2PMSG_35) {
        m->bl_reads += 1u;
        if (m->bl_ready_after > 0u && m->bl_reads >= m->bl_ready_after) {
            return BM_PSP_C2PMSG_READY_BIT;
        }
        return 0u;
    }
    if (reg_dw == BM_RDNA2_MM_MP0_SMN_C2PMSG_64) {
        m->ring_reads += 1u;
        if (m->ring_ready_after > 0u && m->ring_reads >= m->ring_ready_after) {
            return BM_PSP_C2PMSG_READY_BIT | (m->ring_status_low & BM_PSP_C2PMSG_STATUS_MASK);
        }
        return m->reg_ring_ctrl;
    }
    return 0u;
}

static void mock_psp_write32(void * vctx, uint32_t reg_dw, uint32_t val) {
    struct mock_psp_mmio_ctx * m = (struct mock_psp_mmio_ctx *)vctx;
    if (reg_dw == BM_RDNA2_MM_MP0_SMN_C2PMSG_69) {
        m->reg_ring_lo = val;
    } else if (reg_dw == BM_RDNA2_MM_MP0_SMN_C2PMSG_70) {
        m->reg_ring_hi = val;
    } else if (reg_dw == BM_RDNA2_MM_MP0_SMN_C2PMSG_71) {
        m->reg_ring_sz = val;
    } else if (reg_dw == BM_RDNA2_MM_MP0_SMN_C2PMSG_64) {
        m->reg_ring_ctrl = val;
    } else if (reg_dw == BM_RDNA2_MM_MP0_SMN_C2PMSG_67) {
        m->reg_wptr = val;
        if (val > 0u && m->doorbell_writes < 16u) {
            const uint32_t idx = m->doorbell_writes++;
            m->last_wptr_dwords[idx] = val;
            if (idx != m->timeout_cmd_index) {
                if (idx == m->fail_cmd_index && m->cmds) {
                    m->cmds[idx].resp_status = m->fail_cmd_status;
                }
                if (m->ring && m->ring->fence_mem) {
                    *m->ring->fence_mem = idx + 1u;
                }
            }
        }
    }
}

static void mock_psp_udelay(void * vctx, uint32_t usec) {
    (void)vctx;
    (void)usec;
}

static int test_rdna2_psp_v2_wrapped_toc_asd_and_mmio_submit(void) {
    /*
     * 1. Build a realistic Linux amdgpu SRFW v2 bundle where PSP_TOC and PSP_ASD
     *    carry 256-byte psp_firmware_header_v1_0 containers (matching live Steam Deck
     *    /lib/firmware/amdgpu/vangogh_toc.bin and vangogh_asd.bin).
     */
    uint8_t toc_blob[320];
    uint8_t asd_blob[384];
    uint8_t rlc_blob[384];
    uint8_t mec_blob[384];
    make_fake_amd_ucode(toc_blob, sizeof(toc_blob), 0x01u);
    make_fake_amd_ucode(asd_blob, sizeof(asd_blob), 0x21000119u);
    make_fake_amd_ucode(rlc_blob, sizeof(rlc_blob), 0x64u);
    make_fake_amd_ucode(mec_blob, sizeof(mec_blob), 0x86u);

    uint8_t payload[4096];
    memset(payload, 0, sizeof(payload));
    const uint32_t fw_types[4] = {
        BM_PSP_FW_TYPE_PSP_TOC, BM_PSP_FW_TYPE_PSP_ASD,
        BM_PSP_FW_TYPE_RLC_G, BM_PSP_FW_TYPE_CP_MEC_ME1
    };
    const uint8_t * blobs[4] = { toc_blob, asd_blob, rlc_blob, mec_blob };
    const uint32_t sizes[4] = {
        (uint32_t)sizeof(toc_blob), (uint32_t)sizeof(asd_blob),
        (uint32_t)sizeof(rlc_blob), (uint32_t)sizeof(mec_blob)
    };
    uint32_t u32_magic = BM_RDNA2_FW_BUNDLE_MAGIC;
    uint32_t u32_n = 4u;
    memcpy(payload + 0u, &u32_magic, 4);
    memcpy(payload + 4u, &u32_n, 4);

    uint32_t cur = 256u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint8_t * ep = payload + 16u + (size_t)i * 48u;
        uint32_t ver = 0u;
        memcpy(ep + 0u, &fw_types[i], 4);
        memcpy(ep + 4u, &cur, 4);
        memcpy(ep + 8u, &sizes[i], 4);
        memcpy(ep + 12u, &ver, 4);
        bm_sha256(blobs[i], sizes[i], ep + 16u);
        memcpy(payload + cur, blobs[i], sizes[i]);
        cur = (cur + sizes[i] + 255u) & ~255u;
    }

    struct bm_rdna2_fw_bundle bundle;
    if (bm_rdna2_psp_parse_bundle(payload, cur, &bundle) != BM_OK ||
        bundle.n_entries != 4u ||
        bundle.entries[0].ucode_offset != 64u ||
        bundle.entries[0].ucode_size != sizeof(toc_blob) - 64u ||
        bundle.entries[0].ucode_version != 0x01u ||
        bundle.entries[1].ucode_offset != 64u ||
        bundle.entries[1].ucode_size != sizeof(asd_blob) - 64u ||
        bundle.entries[1].ucode_version != 0x21000119u) {
        fprintf(stderr, "FAIL: wrapped PSP_TOC/PSP_ASD header unwrap failed\n");
        return 0;
    }

    struct bm_psp_rb_frame frames[BM_PSP_RING_FRAMES];
    struct bm_psp_cmd_buf * cmds = (struct bm_psp_cmd_buf *)aligned_alloc(
        64u, BM_PSP_MAX_STAGED_CMDS * sizeof(struct bm_psp_cmd_buf));
    if (!cmds) return 0;
    volatile uint32_t fence_mem = 0u;
    struct bm_psp_ring ring;
    if (bm_rdna2_psp_ring_init(&ring, frames, BM_PSP_RING_FRAMES, &fence_mem) != BM_OK) {
        free(cmds);
        return 0;
    }

    uint32_t staged = 0u;
    if (bm_rdna2_psp_stage_bringup(
            &ring, cmds, BM_PSP_MAX_STAGED_CMDS, &bundle,
            0x02000000ull, BM_PSP_TMR_DEFAULT_BYTES, &staged) != BM_OK ||
        staged != 5u) {
        fprintf(stderr, "FAIL: wrapped PSP stage bringup failed staged=%u\n", staged);
        free(cmds);
        return 0;
    }

    /* Verify LOAD_TOC and LOAD_ASD point past the AMD header (+64) with unwrapped sizes */
    const uint64_t toc_pa = ((uint64_t)cmds[0].param1 << 32) | cmds[0].param0;
    const uint64_t asd_pa = ((uint64_t)cmds[2].param1 << 32) | cmds[2].param0;
    if (cmds[0].cmd_id != BM_PSP_CMD_LOAD_TOC ||
        toc_pa != (uint64_t)(uintptr_t)(bundle.entries[0].data_ptr + 64u) ||
        cmds[0].param2 != sizeof(toc_blob) - 64u ||
        cmds[2].cmd_id != BM_PSP_CMD_LOAD_ASD ||
        asd_pa != (uint64_t)(uintptr_t)(bundle.entries[1].data_ptr + 64u) ||
        cmds[2].param2 != sizeof(asd_blob) - 64u) {
        fprintf(stderr, "FAIL: LOAD_TOC/LOAD_ASD did not strip psp_firmware_header\n");
        free(cmds);
        return 0;
    }

    /* 2. Happy-path MMIO submission via mock Van Gogh MP0 BAR5 */
    {
        struct mock_psp_mmio_ctx mctx;
        memset(&mctx, 0, sizeof(mctx));
        mctx.ring = &ring;
        mctx.cmds = cmds;
        mctx.bl_ready_after = 2u;
        mctx.ring_ready_after = 2u;
        mctx.fail_cmd_index = 99u;
        mctx.timeout_cmd_index = 99u;

        struct bm_rdna2_mmio_ops ops = { &mctx, mock_psp_read32, mock_psp_write32, mock_psp_udelay };
        struct bm_psp_mmio_result res;
        if (bm_rdna2_psp_mmio_submit_bringup(&ops, &ring, cmds, staged, 8u, &res) != BM_OK ||
            res.cmds_completed != 5u || res.timed_out != 0u || res.last_resp_status != 0u ||
            mctx.doorbell_writes != 5u ||
            mctx.reg_ring_sz != BM_PSP_RING_FRAMES * sizeof(struct bm_psp_rb_frame) ||
            mctx.reg_ring_ctrl != (BM_PSP_RING_TYPE_KM << BM_PSP_RING_CREATE_SHIFT) ||
            mctx.last_wptr_dwords[0] != 8u || mctx.last_wptr_dwords[4] != 40u ||
            bm_rdna2_psp_ring_pending(&ring) != 0u) {
            fprintf(stderr, "FAIL: PSP MMIO happy path completed=%u doorbells=%u pending=%u\n",
                    res.cmds_completed, mctx.doorbell_writes, bm_rdna2_psp_ring_pending(&ring));
            free(cmds);
            return 0;
        }
    }

    /* 3. Negative MMIO paths: BL timeout, ring status error, fence timeout, PSP resp_status != 0 */
    for (uint32_t neg = 0u; neg < 4u; ++neg) {
        if (bm_rdna2_psp_ring_init(&ring, frames, BM_PSP_RING_FRAMES, &fence_mem) != BM_OK ||
            bm_rdna2_psp_stage_bringup(
                &ring, cmds, BM_PSP_MAX_STAGED_CMDS, &bundle,
                0x02000000ull, BM_PSP_TMR_DEFAULT_BYTES, &staged) != BM_OK) {
            free(cmds);
            return 0;
        }
        struct mock_psp_mmio_ctx mctx;
        memset(&mctx, 0, sizeof(mctx));
        mctx.ring = &ring;
        mctx.cmds = cmds;
        mctx.bl_ready_after = (neg == 0u) ? 0u : 1u;
        mctx.ring_ready_after = 1u;
        mctx.ring_status_low = (neg == 1u) ? 0x000Bu : 0u;
        mctx.timeout_cmd_index = (neg == 2u) ? 1u : 99u;
        mctx.fail_cmd_index = (neg == 3u) ? 2u : 99u;
        mctx.fail_cmd_status = 0xDEADu;

        struct bm_rdna2_mmio_ops ops = { &mctx, mock_psp_read32, mock_psp_write32, mock_psp_udelay };
        struct bm_psp_mmio_result res;
        int rc = bm_rdna2_psp_mmio_submit_bringup(&ops, &ring, cmds, staged, 4u, &res);
        if (rc != BM_ERR_GPU) {
            fprintf(stderr, "FAIL: PSP MMIO negative case %u did not fail closed (rc=%d)\n", neg, rc);
            free(cmds);
            return 0;
        }
        if ((neg == 0u || neg == 2u) && res.timed_out != 1u) {
            fprintf(stderr, "FAIL: PSP MMIO timeout case %u missing timed_out=1\n", neg);
            free(cmds);
            return 0;
        }
        if (neg == 3u && (res.last_resp_status != 0xDEADu || res.cmds_completed != 2u)) {
            fprintf(stderr, "FAIL: PSP MMIO resp_status case mismatch status=0x%x completed=%u\n",
                    res.last_resp_status, res.cmds_completed);
            free(cmds);
            return 0;
        }
    }

    free(cmds);
    return 1;
}

static int test_arm64_madt_gicc_spcr_fdt(void) {
    /* 1. ACPI MADT GICC (type 11, 80 bytes per entry): 4 enabled + 1 dup + 1 disabled */
    uint8_t madt[44u + 6u * 80u];
    memset(madt, 0, sizeof(madt));
    memcpy(madt + 0, "APIC", 4);
    uint32_t mlen = (uint32_t)sizeof(madt);
    memcpy(madt + 4, &mlen, 4);
    const uint64_t gicc_mpidrs[6] = { 0ull, 1ull, 1ull, 2ull, 3ull, 4ull };
    const uint32_t gicc_flags[6]  = { 1u,   1u,   1u,   8u,   1u,   0u   };
    for (int i = 0; i < 6; ++i) {
        uint8_t * e = madt + 44u + (size_t)i * 80u;
        e[0] = 11u;
        e[1] = 80u;
        memcpy(e + 12, &gicc_flags[i], 4);
        memcpy(e + 68, &gicc_mpidrs[i], 8);
    }
    fix_acpi_checksum(madt, mlen);

    uint64_t out_mpidrs[BM_MAX_CPUS];
    uint32_t n_cpus = 0u;
    if (bm_acpi_parse_madt_gicc(madt, mlen, out_mpidrs, &n_cpus) != BM_OK ||
        n_cpus != 4u || out_mpidrs[0] != 0ull || out_mpidrs[1] != 1ull ||
        out_mpidrs[2] != 2ull || out_mpidrs[3] != 3ull) {
        fprintf(stderr, "FAIL: ARM64 MADT GICC parse n_cpus=%u\n", n_cpus);
        return 0;
    }
    madt[9] ^= 0xFFu;
    if (bm_acpi_parse_madt_gicc(madt, mlen, out_mpidrs, &n_cpus) == BM_OK) return 0;

    /* 2. ACPI SPCR (PL011 at 0x09040000) */
    uint8_t spcr[80];
    memset(spcr, 0, sizeof(spcr));
    memcpy(spcr + 0, "SPCR", 4);
    uint32_t slen = 80u;
    memcpy(spcr + 4, &slen, 4);
    spcr[36] = 0x03u; /* PL011 */
    spcr[40] = 0x00u; /* System Memory */
    uint64_t uart_addr = 0x09040000ull;
    memcpy(spcr + 44, &uart_addr, 8);
    fix_acpi_checksum(spcr, slen);

    uint64_t parsed_uart = 0ull;
    if (bm_acpi_parse_spcr(spcr, slen, &parsed_uart) != BM_OK || parsed_uart != uart_addr) {
        fprintf(stderr, "FAIL: ARM64 SPCR valid parse\n");
        return 0;
    }
    spcr[36] = 0x00u; /* 16550 non-PL011 rejected */
    fix_acpi_checksum(spcr, slen);
    if (bm_acpi_parse_spcr(spcr, slen, &parsed_uart) == BM_OK) return 0;

    /* 3. Synthetic FDT with /cpus (2 cores), /psci (method="smc"), and /pl011@9020000 */
    uint8_t fdt[1024];
    memset(fdt, 0, sizeof(fdt));
    static const char strs[] = "#address-cells\0device_type\0reg\0compatible\0method\0";
    /* String offsets: #address-cells=0, device_type=15, reg=27, compatible=31, method=42 */
    const uint32_t off_struct = 40u;
    uint8_t * s = fdt + off_struct;
    size_t p = 0u;
    /* Root node "" */
    wr_be32(s + p, 1u); p += 4; p += 4; /* FDT_BEGIN_NODE "" + pad */
    wr_be32(s + p, 3u); wr_be32(s + p + 4, 4u); wr_be32(s + p + 8, 0u); wr_be32(s + p + 12, 2u); p += 16; /* #address-cells = 2 */
    /* /cpus */
    wr_be32(s + p, 1u); p += 4; memcpy(s + p, "cpus", 5); p += 8;
    wr_be32(s + p, 3u); wr_be32(s + p + 4, 4u); wr_be32(s + p + 8, 0u); wr_be32(s + p + 12, 1u); p += 16; /* #address-cells = 1 */
    /* cpu@0 */
    wr_be32(s + p, 1u); p += 4; memcpy(s + p, "cpu@0", 6); p += 8;
    wr_be32(s + p, 3u); wr_be32(s + p + 4, 4u); wr_be32(s + p + 8, 15u); memcpy(s + p + 12, "cpu", 4); p += 16;
    wr_be32(s + p, 3u); wr_be32(s + p + 4, 4u); wr_be32(s + p + 8, 27u); wr_be32(s + p + 12, 0u); p += 16;
    wr_be32(s + p, 2u); p += 4;
    /* cpu@1 */
    wr_be32(s + p, 1u); p += 4; memcpy(s + p, "cpu@1", 6); p += 8;
    wr_be32(s + p, 3u); wr_be32(s + p + 4, 4u); wr_be32(s + p + 8, 15u); memcpy(s + p + 12, "cpu", 4); p += 16;
    wr_be32(s + p, 3u); wr_be32(s + p + 4, 4u); wr_be32(s + p + 8, 27u); wr_be32(s + p + 12, 1u); p += 16;
    wr_be32(s + p, 2u); p += 4;
    /* end /cpus */
    wr_be32(s + p, 2u); p += 4;
    /* /psci */
    wr_be32(s + p, 1u); p += 4; memcpy(s + p, "psci", 5); p += 8;
    wr_be32(s + p, 3u); wr_be32(s + p + 4, 4u); wr_be32(s + p + 8, 42u); memcpy(s + p + 12, "smc", 4); p += 16;
    wr_be32(s + p, 2u); p += 4;
    /* /pl011@9020000 */
    wr_be32(s + p, 1u); p += 4; memcpy(s + p, "pl011@9020000", 14); p += 16;
    wr_be32(s + p, 3u); wr_be32(s + p + 4, 10u); wr_be32(s + p + 8, 31u); memcpy(s + p + 12, "arm,pl011", 10); p += 24;
    wr_be32(s + p, 3u); wr_be32(s + p + 4, 8u); wr_be32(s + p + 8, 27u); wr_be32(s + p + 12, 0u); wr_be32(s + p + 16, 0x09020000u); p += 20;
    wr_be32(s + p, 2u); p += 4;
    /* end root + FDT_END */
    wr_be32(s + p, 2u); p += 4;
    wr_be32(s + p, 9u); p += 4;

    const uint32_t size_struct = (uint32_t)p;
    const uint32_t off_strings = off_struct + size_struct;
    const uint32_t size_strings = (uint32_t)sizeof(strs);
    const uint32_t total = off_strings + size_strings;
    memcpy(fdt + off_strings, strs, size_strings);

    wr_be32(fdt + 0, 0xD00DFEEDu);
    wr_be32(fdt + 4, total);
    wr_be32(fdt + 8, off_struct);
    wr_be32(fdt + 12, off_strings);
    wr_be32(fdt + 32, size_strings);
    wr_be32(fdt + 36, size_struct);

    struct bm_arm64_topo topo;
    if (bm_fdt_parse_topology(fdt, total, &topo) != BM_OK ||
        topo.n_cpus != 2u || topo.mpidrs[0] != 0ull || topo.mpidrs[1] != 1ull ||
        topo.uart_phys != 0x09020000ull || topo.uart_src != BM_UART_SRC_FDT ||
        topo.psci_conduit != BM_PSCI_CONDUIT_SMC) {
        fprintf(stderr, "FAIL: ARM64 FDT parse n=%u uart=0x%llx psci=%u\n",
                topo.n_cpus, (unsigned long long)topo.uart_phys, topo.psci_conduit);
        return 0;
    }
    if (bm_fdt_parse_topology(fdt, total - 8u, &topo) == BM_OK) return 0;

    /* 4. P2-8: ACPI FADT (FACP) ARM_BOOT_ARCH PSCI conduit flags (SMC vs HVC) */
    {
        uint8_t fadt[276];
        memset(fadt, 0, sizeof(fadt));
        memcpy(fadt + 0, "FACP", 4);
        uint32_t flen = (uint32_t)sizeof(fadt);
        memcpy(fadt + 4, &flen, 4);
        fadt[8] = 6u; /* ACPI 6.x */

        /* PSCI_COMPLIANT (bit 0) = 1, PSCI_USE_HVC (bit 1) = 0 -> SMC */
        uint16_t aba = 0x0001u;
        memcpy(fadt + 129, &aba, 2);
        fix_acpi_checksum(fadt, flen);
        uint32_t conduit = BM_PSCI_CONDUIT_AUTO;
        if (bm_acpi_parse_fadt_psci(fadt, flen, &conduit) != BM_OK || conduit != BM_PSCI_CONDUIT_SMC) {
            fprintf(stderr, "FAIL: P2-8 FADT SMC conduit got %u\n", conduit);
            return 0;
        }

        /* PSCI_COMPLIANT (bit 0) = 1, PSCI_USE_HVC (bit 1) = 1 -> HVC */
        aba = 0x0003u;
        memcpy(fadt + 129, &aba, 2);
        fix_acpi_checksum(fadt, flen);
        if (bm_acpi_parse_fadt_psci(fadt, flen, &conduit) != BM_OK || conduit != BM_PSCI_CONDUIT_HVC) {
            fprintf(stderr, "FAIL: P2-8 FADT HVC conduit got %u\n", conduit);
            return 0;
        }

        /* PSCI_COMPLIANT = 0 -> explicitly BM_PSCI_CONDUIT_NONE (do NOT issue PSCI_CPU_ON) */
        aba = 0x0000u;
        memcpy(fadt + 129, &aba, 2);
        fix_acpi_checksum(fadt, flen);
        if (bm_acpi_parse_fadt_psci(fadt, flen, &conduit) != BM_OK || conduit != BM_PSCI_CONDUIT_NONE) {
            fprintf(stderr, "FAIL: P2-8 PSCI_COMPLIANT=0 got conduit=%u\n", conduit);
            return 0;
        }

        /* End-to-end 2-CPU ACPI RSDP -> XSDT -> MADT(2 CPUs) + FADT(PSCI_COMPLIANT=0) */
        uint8_t madt2[44u + 2u * 80u];
        memset(madt2, 0, sizeof(madt2));
        memcpy(madt2 + 0, "APIC", 4);
        uint32_t m2len = (uint32_t)sizeof(madt2);
        memcpy(madt2 + 4, &m2len, 4);
        for (uint32_t ci = 0u; ci < 2u; ++ci) {
            uint8_t * e = madt2 + 44u + (size_t)ci * 80u;
            uint32_t fl = 1u;
            uint64_t mp = (uint64_t)ci;
            e[0] = 11u; e[1] = 80u;
            memcpy(e + 12, &fl, 4);
            memcpy(e + 68, &mp, 8);
        }
        fix_acpi_checksum(madt2, m2len);

        uint8_t xsdt[36u + 16u];
        memset(xsdt, 0, sizeof(xsdt));
        memcpy(xsdt + 0, "XSDT", 4);
        uint32_t xlen = (uint32_t)sizeof(xsdt);
        memcpy(xsdt + 4, &xlen, 4);
        uint64_t p_madt2 = (uint64_t)(uintptr_t)madt2;
        uint64_t p_fadt = (uint64_t)(uintptr_t)fadt;
        memcpy(xsdt + 36, &p_madt2, 8);
        memcpy(xsdt + 44, &p_fadt, 8);
        fix_acpi_checksum(xsdt, xlen);

        uint8_t rsdp[36];
        memset(rsdp, 0, sizeof(rsdp));
        memcpy(rsdp + 0, "RSD PTR ", 8);
        rsdp[15] = 2u;
        uint32_t rlen = 36u;
        uint64_t p_xsdt = (uint64_t)(uintptr_t)xsdt;
        memcpy(rsdp + 20, &rlen, 4);
        memcpy(rsdp + 24, &p_xsdt, 8);
        uint8_t s1 = 0u, s2 = 0u;
        for (size_t i = 0; i < 20u; ++i) s1 = (uint8_t)(s1 + rsdp[i]);
        rsdp[8] = (uint8_t)(0u - s1);
        for (size_t i = 0; i < 36u; ++i) s2 = (uint8_t)(s2 + rsdp[i]);
        rsdp[32] = (uint8_t)(0u - s2);

        struct bm_arm64_topo acpi_topo;
        if (bm_arm64_discover_topology((uint64_t)(uintptr_t)rsdp, 0ull, &acpi_topo) != BM_OK ||
            acpi_topo.n_cpus != 2u || acpi_topo.psci_conduit != BM_PSCI_CONDUIT_NONE) {
            fprintf(stderr, "FAIL: P2-8 2-CPU ACPI PSCI_COMPLIANT=0 discovery n_cpus=%u conduit=%u\n",
                    acpi_topo.n_cpus, acpi_topo.psci_conduit);
            return 0;
        }

        /* Truncated < 131 bytes rejected */
        if (bm_acpi_parse_fadt_psci(fadt, 128u, &conduit) == BM_OK) return 0;
    }

    /* 5. P2-9: FDT disabled PL011 preceding enabled PL011 + /soc parent ranges translation + disabled CPU */
    {
        uint8_t fdt2[1536];
        memset(fdt2, 0, sizeof(fdt2));
        /* Offsets: #address-cells=0, #size-cells=15, status=27, compatible=34, reg=45, ranges=49, device_type=56 */
        static const char strs2[] = "#address-cells\0#size-cells\0status\0compatible\0reg\0ranges\0device_type\0";
        const uint32_t s_off = 40u;
        uint8_t * s2 = fdt2 + s_off;
        size_t q = 0u;

        /* Root "" (#address-cells=2, #size-cells=2) */
        wr_be32(s2 + q, 1u); q += 4; q += 4;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 4u); wr_be32(s2 + q + 8, 0u); wr_be32(s2 + q + 12, 2u); q += 16;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 4u); wr_be32(s2 + q + 8, 15u); wr_be32(s2 + q + 12, 2u); q += 16;

        /* /cpus with enabled cpu@0 and disabled cpu@9 */
        wr_be32(s2 + q, 1u); q += 4; memcpy(s2 + q, "cpus", 5); q += 8;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 4u); wr_be32(s2 + q + 8, 0u); wr_be32(s2 + q + 12, 1u); q += 16;
        wr_be32(s2 + q, 1u); q += 4; memcpy(s2 + q, "cpu@0", 6); q += 8;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 4u); wr_be32(s2 + q + 8, 56u); memcpy(s2 + q + 12, "cpu", 4); q += 16;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 4u); wr_be32(s2 + q + 8, 45u); wr_be32(s2 + q + 12, 0u); q += 16;
        wr_be32(s2 + q, 2u); q += 4;
        wr_be32(s2 + q, 1u); q += 4; memcpy(s2 + q, "cpu@9", 6); q += 8;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 4u); wr_be32(s2 + q + 8, 56u); memcpy(s2 + q + 12, "cpu", 4); q += 16;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 9u); wr_be32(s2 + q + 8, 27u); memcpy(s2 + q + 12, "disabled", 9); q += 24;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 4u); wr_be32(s2 + q + 8, 45u); wr_be32(s2 + q + 12, 9u); q += 16;
        wr_be32(s2 + q, 2u); q += 4;
        wr_be32(s2 + q, 2u); q += 4; /* end /cpus */

        /* Disabled PL011 at 0x09010000 preceding enabled /soc PL011 */
        wr_be32(s2 + q, 1u); q += 4; memcpy(s2 + q, "pl011@9010000", 14); q += 16;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 10u); wr_be32(s2 + q + 8, 34u); memcpy(s2 + q + 12, "arm,pl011", 10); q += 24;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 9u); wr_be32(s2 + q + 8, 27u); memcpy(s2 + q + 12, "disabled", 9); q += 24;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 8u); wr_be32(s2 + q + 8, 45u); wr_be32(s2 + q + 12, 0u); wr_be32(s2 + q + 16, 0x09010000u); q += 20;
        wr_be32(s2 + q, 2u); q += 4;

        /* /soc with #address-cells=1, #size-cells=1, ranges=<0x00000000  0x0 0x40000000  0x00100000> */
        wr_be32(s2 + q, 1u); q += 4; memcpy(s2 + q, "soc", 4); q += 4;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 4u); wr_be32(s2 + q + 8, 0u); wr_be32(s2 + q + 12, 1u); q += 16;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 4u); wr_be32(s2 + q + 8, 15u); wr_be32(s2 + q + 12, 1u); q += 16;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 16u); wr_be32(s2 + q + 8, 49u);
        wr_be32(s2 + q + 12, 0x00000000u); /* child_base (1 cell) */
        wr_be32(s2 + q + 16, 0x00000000u); /* parent_base hi (2 cells) */
        wr_be32(s2 + q + 20, 0x40000000u); /* parent_base lo */
        wr_be32(s2 + q + 24, 0x00100000u); /* length (1 cell) */
        q += 28;
        /* /soc/uart@10000 with status="okay", reg=<0x00010000 0x1000> -> translates to 0x40010000 */
        wr_be32(s2 + q, 1u); q += 4; memcpy(s2 + q, "uart@10000", 11); q += 12;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 10u); wr_be32(s2 + q + 8, 34u); memcpy(s2 + q + 12, "arm,pl011", 10); q += 24;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 5u); wr_be32(s2 + q + 8, 27u); memcpy(s2 + q + 12, "okay", 5); q += 20;
        wr_be32(s2 + q, 3u); wr_be32(s2 + q + 4, 8u); wr_be32(s2 + q + 8, 45u); wr_be32(s2 + q + 12, 0x00010000u); wr_be32(s2 + q + 16, 0x1000u); q += 20;
        wr_be32(s2 + q, 2u); q += 4; /* end uart */
        wr_be32(s2 + q, 2u); q += 4; /* end /soc */
        wr_be32(s2 + q, 2u); q += 4; /* end root */
        wr_be32(s2 + q, 9u); q += 4; /* FDT_END */

        const uint32_t sz_s = (uint32_t)q;
        const uint32_t off_str = s_off + sz_s;
        const uint32_t sz_str = (uint32_t)sizeof(strs2);
        const uint32_t tot2 = off_str + sz_str;
        memcpy(fdt2 + off_str, strs2, sz_str);
        wr_be32(fdt2 + 0, 0xD00DFEEDu);
        wr_be32(fdt2 + 4, tot2);
        wr_be32(fdt2 + 8, s_off);
        wr_be32(fdt2 + 12, off_str);
        wr_be32(fdt2 + 32, sz_str);
        wr_be32(fdt2 + 36, sz_s);

        struct bm_arm64_topo t2;
        if (bm_fdt_parse_topology(fdt2, tot2, &t2) != BM_OK ||
            t2.n_cpus != 1u || t2.mpidrs[0] != 0ull ||
            t2.uart_phys != 0x40010000ull || t2.uart_src != BM_UART_SRC_FDT) {
            fprintf(stderr, "FAIL: P2-9 FDT status/ranges parse n_cpus=%u uart=0x%llx\n",
                    t2.n_cpus, (unsigned long long)t2.uart_phys);
            return 0;
        }
    }
    return 1;
}

static int test_q8_tie_breaking(void) {
    float x[32];
    struct bm_block_q8_0 y[1];
    memset(x, 0, sizeof(x));
    x[0] = 0.5f;
    x[1] = -0.5f;
    x[2] = 2.5f;
    x[3] = -2.5f;
    x[4] = 1.5f;
    x[5] = -1.5f;
    x[6] = 127.0f;

    bm_quantize_row_q8_0(x, y, 32u);
    if (y[0].d != bm_f32_to_fp16(1.0f)) {
        fprintf(stderr, "FAIL: q8 tie-break scale mismatch: got 0x%04x\n", y[0].d);
        return 0;
    }
    if (y[0].qs[0] != 0 || y[0].qs[1] != 0 ||
        y[0].qs[2] != 2 || y[0].qs[3] != -2 ||
        y[0].qs[4] != 2 || y[0].qs[5] != -2 ||
        y[0].qs[6] != 127) {
        fprintf(stderr, "FAIL: q8 tie-break mismatch: %d %d %d %d %d %d %d\n",
                y[0].qs[0], y[0].qs[1], y[0].qs[2], y[0].qs[3],
                y[0].qs[4], y[0].qs[5], y[0].qs[6]);
        return 0;
    }
    return 1;
}

static int test_scratch_width_2048(void) {
    struct bm_model m;
    memset(&m, 0, sizeof(m));
    m.n_vocab = 512u;
    m.n_ctx_train = 64u;
    m.n_embd = 2048u;
    m.n_ff = 5632u;
    m.n_head = 32u;
    m.n_head_kv = 8u;
    m.head_dim = 64u;
    m.n_rot = 64u;
    m.n_layer = 1u;
    m.max_cols = 5632u;
    m.rope_freq_base = 10000.0f;

    const uint32_t n_ctx = 64u;
    const size_t exact = bm_ctx_scratch_bytes(&m, n_ctx);
    if (exact == 0u) {
        fprintf(stderr, "FAIL: bm_ctx_scratch_bytes returned 0\n");
        return 0;
    }

    uint8_t * buf = (uint8_t *)malloc(exact + 1u);
    if (!buf) return 0;

    struct bm_arena a = { buf, exact, 0u };
    struct bm_ctx ctx;
    int rc = bm_ctx_init(&ctx, &m, n_ctx, 0u, &a);
    if (rc != BM_OK || a.used > exact) {
        fprintf(stderr, "FAIL: width-2048 ctx_init rc=%s used=%zu exact=%zu\n",
                bm_err_name(rc), a.used, exact);
        free(buf);
        return 0;
    }

    /* Also verify worst-case unaligned arena->used = 1 fits within exact advertised bytes */
    struct bm_arena a_unaligned = { buf, exact + 1u, 1u };
    rc = bm_ctx_init(&ctx, &m, n_ctx, 0u, &a_unaligned);
    if (rc != BM_OK || a_unaligned.used > exact + 1u) {
        fprintf(stderr, "FAIL: width-2048 unaligned ctx_init rc=%s used=%zu cap=%zu\n",
                bm_err_name(rc), a_unaligned.used, exact + 1u);
        free(buf);
        return 0;
    }

    free(buf);
    return 1;
}

static int test_run_unaligned_vocab(void) {
    /* n_vocab = 5 (vocab % 4 != 0) makes piece_offsets start at odd offset */
    uint8_t sha[32];
    memset(sha, 0x3Cu, sizeof(sha));
    const uint32_t n_ctx = 16u;
    const uint32_t n_prompt = 1u;
    const uint32_t n_gen = 2u;
    const uint32_t n_vocab = 5u;
    const size_t total = 56u + n_prompt * 4u + n_vocab + (n_vocab + 1u) * 4u + 5u;

    uint8_t * raw = (uint8_t *)calloc(1u, total + 1u);
    if (!raw) return 0;
    uint8_t * b = raw + 1u; /* intentionally misaligned base too */

    uint32_t magic = BM_RUN_MAGIC;
    uint32_t ver = BM_RUN_VERSION;
    memcpy(b + 0, &magic, 4);
    memcpy(b + 4, &ver, 4);
    memcpy(b + 8, sha, 32);
    memcpy(b + 40, &n_ctx, 4);
    memcpy(b + 44, &n_prompt, 4);
    memcpy(b + 48, &n_gen, 4);
    memcpy(b + 52, &n_vocab, 4);

    size_t off = 56u;
    uint32_t pid = 2u;
    memcpy(b + off, &pid, 4);
    off += 4u;
    /* eog_table: 5 bytes */
    b[off + 0] = 0u;
    b[off + 1] = 1u;
    b[off + 2] = 0u;
    b[off + 3] = 0u;
    b[off + 4] = 0u;
    off += n_vocab;

    /* piece_offsets: 6 x uint32 at odd offset */
    for (uint32_t i = 0; i <= n_vocab; ++i) {
        uint32_t po = i;
        memcpy(b + off + (size_t)i * 4u, &po, 4);
    }
    off += (n_vocab + 1u) * 4u;
    memcpy(b + off, "abcde", 5u);

    struct bm_run run;
    int rc = bm_run_parse((struct bm_span){ b, total }, sha, 64u, n_vocab, &run);
    if (rc != BM_OK) {
        fprintf(stderr, "FAIL: unaligned vocab=%u bm_run_parse rc=%s\n", n_vocab, bm_err_name(rc));
        free(raw);
        return 0;
    }
    if (bm_read_le32(run.prompt_ids) != 2u || bm_read_le32(run.piece_offsets + 5u * 4u) != 5u) {
        fprintf(stderr, "FAIL: bm_read_le32 mismatch on unaligned RUN.BIN\n");
        free(raw);
        return 0;
    }

    free(raw);
    return 1;
}

static size_t skip_gguf_val(const uint8_t * d, size_t len, size_t pos, uint32_t vt) {
    if (vt <= 1u || vt == 7u) return (pos + 1u <= len) ? pos + 1u : 0u;
    if (vt == 2u || vt == 3u) return (pos + 2u <= len) ? pos + 2u : 0u;
    if (vt >= 4u && vt <= 6u) return (pos + 4u <= len) ? pos + 4u : 0u;
    if (vt >= 10u && vt <= 12u) return (pos + 8u <= len) ? pos + 8u : 0u;
    if (vt == 8u) {
        if (pos + 8u > len) return 0u;
        uint64_t sl = 0;
        memcpy(&sl, d + pos, 8);
        pos += 8u;
        return (sl <= len - pos) ? pos + (size_t)sl : 0u;
    }
    if (vt == 9u) {
        if (pos + 12u > len) return 0u;
        uint32_t et = 0;
        uint64_t cnt = 0;
        memcpy(&et, d + pos, 4);
        memcpy(&cnt, d + pos + 4, 8);
        pos += 12u;
        for (uint64_t i = 0; i < cnt; ++i) {
            pos = skip_gguf_val(d, len, pos, et);
            if (!pos) return 0u;
        }
        return pos;
    }
    return 0u;
}

static int build_gguf_with_extra_kv(
    const uint8_t * orig, size_t orig_len,
    const char * key, uint32_t vtype, const uint8_t * val, size_t val_len,
    uint8_t ** out_buf, size_t * out_len)
{
    if (orig_len < 24u) return 0;
    uint64_t nt = 0, nkv = 0;
    memcpy(&nt, orig + 8, 8);
    memcpy(&nkv, orig + 16, 8);
    size_t pos = 24u;
    for (uint64_t i = 0; i < nkv; ++i) {
        pos = skip_gguf_val(orig, orig_len, pos, 8u);
        if (!pos || pos + 4u > orig_len) return 0;
        uint32_t vt = 0;
        memcpy(&vt, orig + pos, 4);
        pos += 4u;
        pos = skip_gguf_val(orig, orig_len, pos, vt);
        if (!pos) return 0;
    }
    size_t kv_end = pos;
    for (uint64_t i = 0; i < nt; ++i) {
        pos = skip_gguf_val(orig, orig_len, pos, 8u);
        if (!pos || pos + 4u > orig_len) return 0;
        uint32_t nd = 0;
        memcpy(&nd, orig + pos, 4);
        pos += 4u + (size_t)nd * 8u + 12u;
        if (pos > orig_len) return 0;
    }
    size_t ti_end = pos;
    size_t orig_data_off = (ti_end + 31u) & ~(size_t)31u;
    if (orig_data_off > orig_len) return 0;

    uint64_t klen = strlen(key);
    size_t extra_kv_sz = 8u + (size_t)klen + 4u + val_len;
    size_t new_ti_end = ti_end + extra_kv_sz;
    size_t new_data_off = (new_ti_end + 31u) & ~(size_t)31u;
    size_t data_sz = orig_len - orig_data_off;
    size_t total = new_data_off + data_sz;

    uint8_t * nb = (uint8_t *)calloc(1u, total);
    if (!nb) return 0;
    memcpy(nb, orig, kv_end);
    uint64_t new_nkv = nkv + 1ull;
    memcpy(nb + 16, &new_nkv, 8);

    size_t w = kv_end;
    memcpy(nb + w, &klen, 8); w += 8u;
    memcpy(nb + w, key, (size_t)klen); w += (size_t)klen;
    memcpy(nb + w, &vtype, 4); w += 4u;
    memcpy(nb + w, val, val_len); w += val_len;

    memcpy(nb + w, orig + kv_end, ti_end - kv_end);
    memcpy(nb + new_data_off, orig + orig_data_off, data_sz);
    *out_buf = nb;
    *out_len = total;
    return 1;
}

static int test_console_clip_and_sentinel(void) {
    const uint32_t w = 160u, h = 32u, ppsl = 176u;
    uint32_t * fb = (uint32_t *)calloc((size_t)ppsl * h, sizeof(uint32_t));
    if (!fb) return 0;

    struct bm_gop_info gop = {
        (uint64_t)(uintptr_t)fb,
        (uint64_t)ppsl * h * sizeof(uint32_t),
        w, h, ppsl, BM_PIX_BGRX
    };
    struct bm_console con;
    if (bm_console_init(&con, &gop) != BM_OK) {
        free(fb);
        return 0;
    }
    fb[w] = 0x5A5A5A5Au;
    bm_console_render_digest_test(&con);
    if (fb[w] != 0x5A5A5A5Au) {
        fprintf(stderr, "FAIL: GOP pitch padding sentinel clobbered\n");
        free(fb);
        return 0;
    }
    uint32_t crc_bgrx = bm_console_region_digest(&con, 0, 0, 128, 16);

    gop.pixel_format = BM_PIX_RGBX;
    if (bm_console_init(&con, &gop) != BM_OK) {
        free(fb);
        return 0;
    }
    bm_console_render_digest_test(&con);
    uint32_t crc_rgbx = bm_console_region_digest(&con, 0, 0, 128, 16);
    free(fb);

    if (crc_bgrx == 0 || crc_bgrx != crc_rgbx) {
        fprintf(stderr, "FAIL: GOP digest mismatch rgbx=%08x bgrx=%08x\n", crc_rgbx, crc_bgrx);
        return 0;
    }
    return 1;
}

/* Mock ExitBootServices retry test */
static int g_mock_calls = 0;
static int g_mock_fail_until = 0;

static EFI_STATUS EFIAPI mock_get_mem_map(
    uintptr_t * size, EFI_MEMORY_DESCRIPTOR * map, uintptr_t * key, uintptr_t * dsize, uint32_t * dver)
{
    if (*size < 96u) {
        *size = 96u;
        return EFI_BUFFER_TOO_SMALL;
    }
    *size = 96u;
    *dsize = 48u;
    *dver = 1u;
    *key = (uintptr_t)(100 + g_mock_calls);
    if (map) {
        memset(map, 0, 96u);
    }
    return EFI_SUCCESS;
}

static EFI_STATUS EFIAPI mock_exit_boot(EFI_HANDLE img, uintptr_t key) {
    (void)img;
    (void)key;
    ++g_mock_calls;
    if (g_mock_calls <= g_mock_fail_until) {
        return EFI_INVALID_PARAMETER;
    }
    return EFI_SUCCESS;
}

static int test_ebs_stale_key_retry(void) {
    uint8_t map_buf[4096];
    struct bm_boot b;
    memset(&b, 0, sizeof(b));
    g_mock_calls = 0;
    g_mock_fail_until = 2;
    EFI_STATUS st = bm_exit_boot_with_ops(NULL, &b, map_buf, sizeof(map_buf), mock_get_mem_map, mock_exit_boot, 4);
    if (st != EFI_SUCCESS || b.ebs_retries != 2u) {
        fprintf(stderr, "FAIL: EBS stale retry expected success with 2 retries, got st=%llu retries=%u\n",
                (unsigned long long)st, b.ebs_retries);
        return 0;
    }

    memset(&b, 0, sizeof(b));
    g_mock_calls = 0;
    g_mock_fail_until = 10;
    st = bm_exit_boot_with_ops(NULL, &b, map_buf, sizeof(map_buf), mock_get_mem_map, mock_exit_boot, 3);
    if (st != EFI_ABORTED) {
        fprintf(stderr, "FAIL: EBS retry exhaustion expected EFI_ABORTED\n");
        return 0;
    }
    return 1;
}

static const uint8_t * find_bytes(const uint8_t * hay, size_t hay_len, const char * needle) {
    size_t nl = strlen(needle);
    if (nl == 0 || hay_len < nl) return NULL;
    for (size_t i = 0; i <= hay_len - nl; ++i) {
        if (memcmp(hay + i, needle, nl) == 0) return hay + i;
    }
    return NULL;
}

static int test_negative_parsers(const uint8_t * gguf_data, size_t gguf_len, const uint8_t * run_data, size_t run_len) {
    uint8_t * arena_mem = (uint8_t *)malloc(8u * 1024u * 1024u);
    uint8_t * tmp = (uint8_t *)malloc(gguf_len);
    if (!arena_mem || !tmp) return 0;

    struct bm_model m;
    struct bm_arena a = { arena_mem, 8u * 1024u * 1024u, 0 };

    /* 1. Truncated GGUF */
    struct bm_span s_trunc = { gguf_data, 16u };
    if (bm_gguf_open(s_trunc, &m, &a) != BM_ERR_TRUNCATED) {
        fprintf(stderr, "FAIL: truncated GGUF not rejected\n");
        free(tmp); free(arena_mem); return 0;
    }

    /* 2. Bad magic */
    memcpy(tmp, gguf_data, gguf_len);
    tmp[0] = 'X';
    a.used = 0;
    if (bm_gguf_open((struct bm_span){ tmp, gguf_len }, &m, &a) != BM_ERR_GGUF) {
        fprintf(stderr, "FAIL: bad magic not rejected\n");
        free(tmp); free(arena_mem); return 0;
    }

    /* 3. Truncated tensor blob */
    memcpy(tmp, gguf_data, gguf_len);
    a.used = 0;
    if (bm_gguf_open((struct bm_span){ tmp, gguf_len - 128u }, &m, &a) != BM_ERR_TRUNCATED) {
        fprintf(stderr, "FAIL: truncated tensor blob not rejected\n");
        free(tmp); free(arena_mem); return 0;
    }

    /* 4. Invalid shape (head_count_kv=3, not dividing head_count=8) */
    memcpy(tmp, gguf_data, gguf_len);
    const uint8_t * kv_pos = find_bytes(tmp, gguf_len, "llama.attention.head_count_kv");
    if (!kv_pos) { free(tmp); free(arena_mem); return 0; }
    size_t kv_off = (size_t)(kv_pos - tmp) + strlen("llama.attention.head_count_kv") + 4u;
    uint32_t bad_kv = 3u;
    memcpy(tmp + kv_off, &bad_kv, 4);
    a.used = 0;
    if (bm_gguf_open((struct bm_span){ tmp, gguf_len }, &m, &a) != BM_ERR_SHAPE) {
        fprintf(stderr, "FAIL: invalid shape not rejected\n");
        free(tmp); free(arena_mem); return 0;
    }

    /* 5. Unsupported architecture / type */
    memcpy(tmp, gguf_data, gguf_len);
    const uint8_t * arch_pos = find_bytes(tmp, gguf_len, "general.architecture");
    if (!arch_pos) { free(tmp); free(arena_mem); return 0; }
    size_t arch_off = (size_t)(arch_pos - tmp) + strlen("general.architecture") + 4u + 8u;
    tmp[arch_off] = 'x';
    a.used = 0;
    if (bm_gguf_open((struct bm_span){ tmp, gguf_len }, &m, &a) != BM_ERR_TYPE) {
        fprintf(stderr, "FAIL: unsupported arch/type not rejected\n");
        free(tmp); free(arena_mem); return 0;
    }

    /* 6. Insufficient RAM (OOM) */
    struct bm_arena tiny_a = { arena_mem, 512u, 0 };
    if (bm_gguf_open((struct bm_span){ gguf_data, gguf_len }, &m, &tiny_a) != BM_ERR_OOM) {
        fprintf(stderr, "FAIL: insufficient RAM not rejected with BM_ERR_OOM\n");
        free(tmp); free(arena_mem); return 0;
    }

    /* 7. Bad RUN hash & oversize ctx */
    uint8_t sha[32];
    bm_sha256(gguf_data, gguf_len, sha);
    sha[0] ^= 0xffu;
    struct bm_run r;
    if (bm_run_parse((struct bm_span){ run_data, run_len }, sha, 2048u, 512u, &r) != BM_ERR_HASH) {
        fprintf(stderr, "FAIL: bad RUN hash not rejected\n");
        free(tmp); free(arena_mem); return 0;
    }
    sha[0] ^= 0xffu;
    if (bm_run_parse((struct bm_span){ run_data, run_len }, sha, 4u, 512u, &r) != BM_ERR_CTX) {
        fprintf(stderr, "FAIL: oversize ctx not rejected\n");
        free(tmp); free(arena_mem); return 0;
    }

    /* 8. P1-1: Reject unsupported RoPE scaling metadata */
    {
        float bad_factor = 2.0f;
        uint8_t * rbuf = NULL;
        size_t rlen = 0;
        if (!build_gguf_with_extra_kv(gguf_data, gguf_len, "llama.rope.scaling.factor", 6u,
                                      (const uint8_t *)&bad_factor, 4u, &rbuf, &rlen)) {
            free(tmp); free(arena_mem); return 0;
        }
        a.used = 0;
        int rc_scale = bm_gguf_open((struct bm_span){ rbuf, rlen }, &m, &a);
        free(rbuf);
        if (rc_scale != BM_ERR_TYPE && rc_scale != BM_ERR_GGUF) {
            fprintf(stderr, "FAIL: rope.scaling.factor=2.0 not rejected (rc=%s)\n", bm_err_name(rc_scale));
            free(tmp); free(arena_mem); return 0;
        }

        float attn_factor = 1.0f;
        if (!build_gguf_with_extra_kv(gguf_data, gguf_len, "llama.rope.scaling.attn_factor", 6u,
                                      (const uint8_t *)&attn_factor, 4u, &rbuf, &rlen)) {
            free(tmp); free(arena_mem); return 0;
        }
        a.used = 0;
        rc_scale = bm_gguf_open((struct bm_span){ rbuf, rlen }, &m, &a);
        free(rbuf);
        if (rc_scale != BM_ERR_TYPE && rc_scale != BM_ERR_GGUF) {
            fprintf(stderr, "FAIL: rope.scaling.attn_factor not rejected (rc=%s)\n", bm_err_name(rc_scale));
            free(tmp); free(arena_mem); return 0;
        }

        float ok_factor = 1.0f;
        if (!build_gguf_with_extra_kv(gguf_data, gguf_len, "llama.rope.scaling.factor", 6u,
                                      (const uint8_t *)&ok_factor, 4u, &rbuf, &rlen)) {
            free(tmp); free(arena_mem); return 0;
        }
        a.used = 0;
        rc_scale = bm_gguf_open((struct bm_span){ rbuf, rlen }, &m, &a);
        free(rbuf);
        if (rc_scale != BM_OK) {
            fprintf(stderr, "FAIL: rope.scaling.factor=1.0 should succeed (rc=%s)\n", bm_err_name(rc_scale));
            free(tmp); free(arena_mem); return 0;
        }
    }

    /* 9. P2-2: Reject misaligned tensor offset ((data_off + offset) % alignment != 0) */
    {
        uint8_t * mbuf = (uint8_t *)malloc(gguf_len + 32u);
        if (!mbuf) { free(tmp); free(arena_mem); return 0; }
        memcpy(mbuf, gguf_data, gguf_len);
        memset(mbuf + gguf_len, 0, 32u);
        const uint8_t * tpos = find_bytes(mbuf, gguf_len, "token_embd.weight");
        if (!tpos) { free(mbuf); free(tmp); free(arena_mem); return 0; }
        size_t off_pos = (size_t)(tpos - mbuf) + strlen("token_embd.weight") + 4u + 2u * 8u + 4u;
        uint64_t cur_off = 0;
        memcpy(&cur_off, mbuf + off_pos, 8);
        cur_off += 4ull; /* 4 mod 32 != 0 */
        memcpy(mbuf + off_pos, &cur_off, 8);
        a.used = 0;
        int rc_align = bm_gguf_open((struct bm_span){ mbuf, gguf_len + 32u }, &m, &a);
        free(mbuf);
        if (rc_align != BM_ERR_GGUF) {
            fprintf(stderr, "FAIL: misaligned tensor offset not rejected with BM_ERR_GGUF (rc=%s)\n",
                    bm_err_name(rc_align));
            free(tmp); free(arena_mem); return 0;
        }
    }

    free(tmp);
    free(arena_mem);
    return 1;
}

struct test_gen_rec {
    uint32_t count;
    uint32_t tokens[256];
};

static void test_on_token(void * user, uint32_t pos, uint32_t tok_id) {
    (void)pos;
    struct test_gen_rec * rec = (struct test_gen_rec *)user;
    if (rec->count < 256u) {
        rec->tokens[rec->count++] = tok_id;
    }
}

static int verify_oracle_parity(const char * gguf_path, const char * run_path, const char * ref_path, uint32_t use_avx2) {
    uint8_t * gguf_buf = NULL, * run_buf = NULL, * ref_buf = NULL;
    size_t gguf_len = 0, run_len = 0, ref_len = 0;
    if (!read_file_alloc(gguf_path, &gguf_buf, &gguf_len) ||
        !read_file_alloc(run_path, &run_buf, &run_len) ||
        !read_file_alloc(ref_path, &ref_buf, &ref_len)) {
        fprintf(stderr, "FAIL: cannot read fixture/run/ref files\n");
        free(gguf_buf); free(run_buf); free(ref_buf);
        return 0;
    }

    if (!test_negative_parsers(gguf_buf, gguf_len, run_buf, run_len)) {
        free(gguf_buf); free(run_buf); free(ref_buf);
        return 0;
    }

    uint8_t model_sha[32];
    bm_sha256(gguf_buf, gguf_len, model_sha);

    size_t arena_cap = 16u * 1024u * 1024u;
    uint8_t * arena_mem = (uint8_t *)malloc(arena_cap);
    struct bm_arena arena = { arena_mem, arena_cap, 0 };

    struct bm_model model;
    int rc = bm_gguf_open((struct bm_span){ gguf_buf, gguf_len }, &model, &arena);
    if (rc != BM_OK) {
        fprintf(stderr, "FAIL: bm_gguf_open rc=%s\n", bm_err_name(rc));
        free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
        return 0;
    }

    struct bm_run run;
    rc = bm_run_parse((struct bm_span){ run_buf, run_len }, model_sha, model.n_ctx_train, model.n_vocab, &run);
    if (rc != BM_OK) {
        fprintf(stderr, "FAIL: bm_run_parse rc=%s\n", bm_err_name(rc));
        free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
        return 0;
    }

    struct bm_ctx ctx;
    rc = bm_ctx_init(&ctx, &model, run.n_ctx, use_avx2, &arena);
    if (rc != BM_OK) {
        fprintf(stderr, "FAIL: bm_ctx_init rc=%s\n", bm_err_name(rc));
        free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
        return 0;
    }

    /* Parse ref.bin */
    if (ref_len < 60u || memcmp(ref_buf, "SRRF", 4) != 0) {
        fprintf(stderr, "FAIL: invalid ref.bin\n");
        free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
        return 0;
    }
    uint32_t r_nprompt = rd_u32_le(ref_buf + 44);
    uint32_t r_ngen    = rd_u32_le(ref_buf + 48);
    uint32_t r_nvocab  = rd_u32_le(ref_buf + 52);
    uint32_t r_nsteps  = rd_u32_le(ref_buf + 56);
    size_t roff = 60u + r_nprompt * 4u;
    const uint8_t * r_gen_ptr = ref_buf + roff;
    roff += r_ngen * 4u + r_ngen;

    float * logits = (float *)malloc((size_t)model.n_vocab * sizeof(float));
    uint32_t pos = 0;
    uint32_t last_tok = 0;
    double max_nmse = 0.0;

    for (uint32_t s = 0; s < r_nsteps; ++s) {
        uint32_t tok_in = (s < run.n_prompt) ? bm_read_le32(run.prompt_ids + (size_t)s * 4u) : last_tok;
        rc = bm_forward(&ctx, tok_in, pos, logits);
        if (rc != BM_OK) {
            fprintf(stderr, "FAIL: bm_forward s=%u rc=%s\n", s, bm_err_name(rc));
            free(logits); free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
            return 0;
        }
        uint32_t ref_pos = rd_u32_le(ref_buf + roff);
        uint32_t ref_tok = rd_u32_le(ref_buf + roff + 4);
        roff += 8u;
        if (ref_pos != pos || ref_tok != tok_in) {
            fprintf(stderr, "FAIL: step alignment mismatch pos=%u/%u tok=%u/%u\n", pos, ref_pos, tok_in, ref_tok);
            free(logits); free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
            return 0;
        }
        const uint8_t * ref_lg_raw = ref_buf + roff;
        roff += (size_t)r_nvocab * 4u;

        double num = 0.0, den = 0.0;
        uint32_t best_i = 0;
        float best_v = logits[0];
        uint32_t ref_best_i = 0;
        float ref_best_v = 0.0f;
        memcpy(&ref_best_v, ref_lg_raw, 4);

        for (uint32_t v = 0; v < r_nvocab; ++v) {
            float rv = 0.0f;
            memcpy(&rv, ref_lg_raw + (size_t)v * 4u, 4);
            if (!isfinite(logits[v]) || !isfinite(rv)) {
                fprintf(stderr, "FAIL: non-finite logit at step=%u idx=%u\n", s, v);
                free(logits); free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
                return 0;
            }
            double diff = (double)logits[v] - (double)rv;
            num += diff * diff;
            den += (double)rv * (double)rv;
            if (logits[v] > best_v) { best_v = logits[v]; best_i = v; }
            if (rv > ref_best_v) { ref_best_v = rv; ref_best_i = v; }
        }
        double nmse = (den == 0.0) ? num : (num / den);
        if (nmse > max_nmse) max_nmse = nmse;
        if (nmse >= 1e-4 || best_i != ref_best_i) {
            fprintf(stderr, "FAIL: parity mismatch step=%u nmse=%g guest_id=%u ref_id=%u\n",
                    s, nmse, best_i, ref_best_i);
            free(logits); free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
            return 0;
        }
        last_tok = best_i;
        if (s + 1u >= run.n_prompt) {
            uint32_t gidx = s + 1u - run.n_prompt;
            uint32_t exp_gen = rd_u32_le(r_gen_ptr + (size_t)gidx * 4u);
            if (last_tok != exp_gen) {
                fprintf(stderr, "FAIL: gen[%u]=%u expected=%u\n", gidx, last_tok, exp_gen);
                free(logits); free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
                return 0;
            }
        }
        ++pos;
    }

    printf("PASS parity(%s, %s): steps=%u max_nmse=%.3e\n",
           gguf_path, use_avx2 ? "avx2" : "scalar", r_nsteps, max_nmse);

    /* P2-9: Exercise the ACTUAL shared production bm_generate helper for EOG stopping & CI mode */
    if (run.n_gen > 1u) {
        uint8_t * mut_eog = (uint8_t *)calloc(1u, model.n_vocab);
        if (!mut_eog) {
            free(logits); free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
            return 0;
        }
        memcpy(mut_eog, run.eog_table, model.n_vocab);
        uint32_t first_gen_tok = rd_u32_le(r_gen_ptr);
        mut_eog[first_gen_tok] = 1u;

        struct bm_run eog_run = run;
        eog_run.eog_table = mut_eog;

        struct test_gen_rec rec;
        memset(&rec, 0, sizeof(rec));
        struct bm_gen_stats stats;
        memset(&stats, 0, sizeof(stats));

        /* Re-init ctx and run production mode (stop_on_eog=1): must stop after 1 token */
        arena.used = 0u;
        rc = bm_gguf_open((struct bm_span){ gguf_buf, gguf_len }, &model, &arena);
        if (rc != BM_OK || bm_ctx_init(&ctx, &model, eog_run.n_ctx, use_avx2, &arena) != BM_OK) {
            free(mut_eog); free(logits); free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
            return 0;
        }
        rc = bm_generate(&ctx, &eog_run, logits, 1u, NULL, test_on_token, &rec, &stats);
        if (rc != BM_OK || stats.tokens_gen != 1u || stats.steps_done != eog_run.n_prompt ||
            rec.count != 1u || rec.tokens[0] != first_gen_tok) {
            fprintf(stderr, "FAIL: production bm_generate EOG stop: rc=%s tokens=%u steps=%u count=%u\n",
                    bm_err_name(rc), stats.tokens_gen, stats.steps_done, rec.count);
            free(mut_eog); free(logits); free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
            return 0;
        }

        /* Also verify CI mode (stop_on_eog=0) on the same EOG run completes all n_gen tokens */
        memset(&rec, 0, sizeof(rec));
        memset(&stats, 0, sizeof(stats));
        arena.used = 0u;
        rc = bm_gguf_open((struct bm_span){ gguf_buf, gguf_len }, &model, &arena);
        if (rc != BM_OK || bm_ctx_init(&ctx, &model, eog_run.n_ctx, use_avx2, &arena) != BM_OK) {
            free(mut_eog); free(logits); free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
            return 0;
        }
        rc = bm_generate(&ctx, &eog_run, logits, 0u, NULL, test_on_token, &rec, &stats);
        if (rc != BM_OK || stats.tokens_gen != eog_run.n_gen || rec.count != eog_run.n_gen) {
            fprintf(stderr, "FAIL: CI mode bm_generate with EOG token: rc=%s tokens=%u expected=%u\n",
                    bm_err_name(rc), stats.tokens_gen, eog_run.n_gen);
            free(mut_eog); free(logits); free(arena_mem); free(gguf_buf); free(run_buf); free(ref_buf);
            return 0;
        }
        free(mut_eog);
    }

    free(logits);
    free(arena_mem);
    free(gguf_buf);
    free(run_buf);
    free(ref_buf);
    return 1;
}

int main(int argc, char ** argv) {
    if (!test_sha256_kat()) return 1;
    if (!test_math_accuracy()) return 1;
    if (!test_quant_kernels()) return 1;
    if (!test_q8_tie_breaking()) return 1;
    if (!test_smp_partition()) return 1;
    if (!test_acpi_madt_parser()) return 1;
    if (!test_acpi_mcfg_and_pci_bars()) return 1;
    if (!test_pci_ecam_gop_and_paging_uc()) return 1;
    if (!test_gpu_ring_and_fw_verify()) return 1;
    if (!test_rdna2_pm4_mqd_and_probe()) return 1;
    if (!test_rdna2_psp_v2_bundle_and_ring()) return 1;
    if (!test_rdna2_psp_v2_wrapped_toc_asd_and_mmio_submit()) return 1;
    if (!test_arm64_madt_gicc_spcr_fdt()) return 1;
    if (!test_scratch_width_2048()) return 1;
    if (!test_run_unaligned_vocab()) return 1;
    if (!test_console_clip_and_sentinel()) return 1;
    if (!test_ebs_stale_key_retry()) return 1;

    for (int i = 1; i + 2 < argc; i += 3) {
        if (!verify_oracle_parity(argv[i], argv[i + 1], argv[i + 2], 0u)) return 1;
#if defined(__GNUC__) || defined(__clang__)
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            if (!verify_oracle_parity(argv[i], argv[i + 1], argv[i + 2], 1u)) return 1;
        }
#endif
    }
    printf("ALL HOSTED CORE TESTS PASSED\n");
    return 0;
}

#ifdef BM_HOSTED_TEST
EFI_STATUS bm_read_inputs(EFI_HANDLE image, struct bm_boot * b) { (void)image; (void)b; return EFI_SUCCESS; }
EFI_STATUS bm_capture_gop(struct bm_boot * b) { (void)b; return EFI_SUCCESS; }
int bm_paging_build_and_verify(struct bm_boot * b) { (void)b; return BM_OK; }
void bm_uart_set_base(uint64_t phys_base) { (void)phys_base; }
uint64_t bm_uart_get_base(void) { return 0x3F8ull; }
uint32_t bm_cpu_init_simd(void) { return BM_CPU_SSE2; }
int bm_cpu_init_pat(uint64_t * out_pat) { if (out_pat) *out_pat = 0x0007040100070406ull; return BM_OK; }
void bm_setup_sys_tables(struct bm_boot * b) { (void)b; }
int bm_smp_prepare_trampoline(const struct bm_boot * b) { (void)b; return BM_OK; }
uint32_t bm_smp_init(const struct bm_boot * b) { (void)b; return 4u; }
uint32_t bm_smp_num_cores(void) { return 4u; }
uint32_t bm_smp_pat_ok(void) { return 1u; }
uint64_t bm_smp_worker_rows(uint32_t worker_idx) { (void)worker_idx; return 0ull; }
void bm_smp_reset_stats(void) {}
uint64_t bm_read_cycles(void) { return 0ull; }
void bm_smp_parallel_for(uint32_t lo, uint32_t hi, bm_smp_fn fn, void * ctx) {
    /* Simulate 4-core disjoint row sharding in hosted parity tests */
    for (uint32_t w = 0u; w < 4u; ++w) {
        uint32_t wlo = 0u, whi = 0u;
        bm_smp_partition(lo, hi, w, 4u, &wlo, &whi);
        if (wlo < whi) fn(ctx, wlo, whi, w);
    }
}
void bm_uart_init(void) {}
void bm_uart_putc(char c) { (void)c; }
void bm_uart_puts(const char * s) { (void)s; }
_Noreturn void bm_enter(struct bm_boot * b) { (void)b; abort(); }
_Noreturn void bm_halt_forever(void) { abort(); }
#endif
