#include "bm.h"
#include "efi.h"
#include "model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
uint32_t bm_cpu_init_simd(void) { return BM_CPU_SSE2; }
void bm_setup_sys_tables(struct bm_boot * b) { (void)b; }
void bm_uart_init(void) {}
void bm_uart_putc(char c) { (void)c; }
void bm_uart_puts(const char * s) { (void)s; }
_Noreturn void bm_enter(struct bm_boot * b) { (void)b; abort(); }
_Noreturn void bm_halt_forever(void) { abort(); }
#endif
