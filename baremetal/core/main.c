#include "bm.h"
#include "model.h"
#include "../gpu/gpu.h"

void bm_uart_write(const char * s, size_t n) {
    if (!s) {
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        bm_uart_putc(s[i]);
    }
}

void bm_uart_puts(const char * s) {
    if (!s) {
        return;
    }
    for (size_t i = 0; s[i] != '\0'; ++i) {
        bm_uart_putc(s[i]);
    }
}

void bm_uart_put_u64(uint64_t v) {
    char buf[24];
    size_t n = 0;
    do {
        buf[n++] = (char)('0' + (v % 10ull));
        v /= 10ull;
    } while (v > 0ull);
    while (n > 0) {
        bm_uart_putc(buf[--n]);
    }
}

void bm_uart_put_hex(uint64_t v) {
    static const char hex[] = "0123456789abcdef";
    bm_uart_puts("0x");
    int started = 0;
    for (int shift = 60; shift >= 0; shift -= 4) {
        uint8_t d = (uint8_t)((v >> shift) & 0xfu);
        if (d != 0u || started || shift == 0) {
            bm_uart_putc(hex[d]);
            started = 1;
        }
    }
}

void bm_uart_put_hex32(uint32_t v) {
    static const char hex[] = "0123456789abcdef";
    for (int shift = 28; shift >= 0; shift -= 4) {
        bm_uart_putc(hex[(v >> shift) & 0xfu]);
    }
}

static void uart_put_hex_byte(uint8_t b) {
    static const char hex[] = "0123456789abcdef";
    bm_uart_putc(hex[(b >> 4) & 0xfu]);
    bm_uart_putc(hex[b & 0xfu]);
}

static void uart_kv_str(const char * k, const char * v) {
    bm_uart_puts(k);
    bm_uart_puts(v);
}

static void uart_kv_u64(const char * k, uint64_t v) {
    bm_uart_puts(k);
    bm_uart_put_u64(v);
}

static void uart_kv_hex(const char * k, uint64_t v) {
    bm_uart_puts(k);
    bm_uart_put_hex(v);
}

static void uart_put_sha256(const uint8_t sha[32]) {
    for (int i = 0; i < 32; ++i) {
        uart_put_hex_byte(sha[i]);
    }
}

static void uart_put_base64(const uint8_t * data, size_t n) {
    static const char b64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t i = 0;
    while (i + 3u <= n) {
        uint32_t v = ((uint32_t)data[i] << 16) |
                     ((uint32_t)data[i + 1u] << 8) |
                     (uint32_t)data[i + 2u];
        bm_uart_putc(b64[(v >> 18) & 0x3fu]);
        bm_uart_putc(b64[(v >> 12) & 0x3fu]);
        bm_uart_putc(b64[(v >> 6) & 0x3fu]);
        bm_uart_putc(b64[v & 0x3fu]);
        i += 3u;
    }
    size_t rem = n - i;
    if (rem == 1u) {
        uint32_t v = (uint32_t)data[i] << 16;
        bm_uart_putc(b64[(v >> 18) & 0x3fu]);
        bm_uart_putc(b64[(v >> 12) & 0x3fu]);
        bm_uart_putc('=');
        bm_uart_putc('=');
    } else if (rem == 2u) {
        uint32_t v = ((uint32_t)data[i] << 16) | ((uint32_t)data[i + 1u] << 8);
        bm_uart_putc(b64[(v >> 18) & 0x3fu]);
        bm_uart_putc(b64[(v >> 12) & 0x3fu]);
        bm_uart_putc(b64[(v >> 6) & 0x3fu]);
        bm_uart_putc('=');
    }
}

static void uart_put_escaped_piece(const uint8_t * p, uint32_t len) {
    bm_uart_putc('"');
    for (uint32_t i = 0; i < len; ++i) {
        uint8_t c = p[i];
        if (c == '\\') {
            bm_uart_puts("\\\\");
        } else if (c == '"') {
            bm_uart_puts("\\\"");
        } else if (c == '\n') {
            bm_uart_puts("\\n");
        } else if (c == '\r') {
            bm_uart_puts("\\r");
        } else if (c == '\t') {
            bm_uart_puts("\\t");
        } else if (c <= 0x20u || c >= 0x7fu) {
            bm_uart_puts("\\x");
            uart_put_hex_byte(c);
        } else {
            bm_uart_putc((char)c);
        }
    }
    bm_uart_putc('"');
}

static _Noreturn void fail_and_exit(const struct bm_boot * b, const char * stage, int err) {
    uart_kv_str("BM1 ERROR stage=", stage);
    uart_kv_str(" code=", bm_err_name(err));
    bm_uart_puts("\n");
#ifdef BM_CI
    if (b && b->ci_mode) {
        bm_ci_exit(0x21u);
    }
#else
    (void)b;
#endif
    bm_halt_forever();
}

static void emit_step_logits(uint32_t pos, uint32_t n_vocab, const float * logits) {
    const uint8_t * raw = (const uint8_t *)logits;
    const size_t nbytes = (size_t)n_vocab * sizeof(float);
    uint32_t crc = bm_crc32_update(0u, raw, nbytes);
    bm_uart_puts("BM1 LOGITS ");
    bm_uart_put_u64(pos);
    bm_uart_putc(' ');
    bm_uart_put_u64(n_vocab);
    bm_uart_putc(' ');
    uart_put_base64(raw, nbytes);
    bm_uart_putc(' ');
    bm_uart_put_hex32(crc);
    bm_uart_putc('\n');
}

static void emit_token_rec(
    struct bm_console * con,
    const struct bm_run * run,
    uint32_t pos,
    uint32_t tok_id)
{
    uint32_t p0 = bm_read_le32(run->piece_offsets + (size_t)tok_id * 4u);
    uint32_t p1 = bm_read_le32(run->piece_offsets + ((size_t)tok_id + 1u) * 4u);
    uint32_t plen = p1 - p0;
    const uint8_t * pbytes = run->piece_bytes + p0;
    uint32_t is_eog = run->eog_table[tok_id] ? 1u : 0u;

    bm_uart_puts("BM1 TOKEN ");
    bm_uart_put_u64(pos);
    bm_uart_putc(' ');
    bm_uart_put_u64(tok_id);
    bm_uart_putc(' ');
    uart_put_escaped_piece(pbytes, plen);
    bm_uart_puts(" eog=");
    bm_uart_put_u64(is_eog);
    bm_uart_putc('\n');

    if (con && con->fb) {
        for (uint32_t i = 0; i < plen; ++i) {
            bm_console_putc(con, (char)pbytes[i]);
        }
    }
}

struct bm_emit_ctx {
    struct bm_console * con;
    const struct bm_run * run;
};

static void on_gen_logits(void * user, uint32_t pos, uint32_t n_vocab, const float * logits) {
    (void)user;
    emit_step_logits(pos, n_vocab, logits);
}

static void on_gen_token(void * user, uint32_t pos, uint32_t tok_id) {
    struct bm_emit_ctx * ec = (struct bm_emit_ctx *)user;
    emit_token_rec(ec->con, ec->run, pos, tok_id);
}

static struct bm_gpu_state g_gpu_state;

_Noreturn void bm_main(struct bm_boot * b) {
    if (!b || b->magic != BM_BOOT_MAGIC || b->version != BM_BOOT_VERSION || !b->reloc_self) {
        fail_and_exit(b, "boot_hdr", BM_ERR_ARG);
    }

    int st_rc = bm_cpu_verify_priv_and_state(b);
    if (st_rc != BM_OK) {
        fail_and_exit(b, "cpu_state", st_rc);
    }

    uart_kv_u64("BM1 POST_EBS retries=", b->ebs_retries);
    bm_uart_putc('\n');

#if defined(__aarch64__) || defined(_M_ARM64)
    const uint32_t use_simd = ((b->cpu_features & BM_CPU_NEON) != 0u) ? 1u : 0u;
    const char * cpu_path_name = use_simd ? "NEON" : "SCALAR";
#else
    const uint32_t use_simd = ((b->cpu_features & (BM_CPU_AVX2 | BM_CPU_FMA | BM_CPU_F16C)) == (BM_CPU_AVX2 | BM_CPU_FMA | BM_CPU_F16C)) ? 1u : 0u;
    const char * cpu_path_name = use_simd ? "AVX2_FMA" : "SSE2";
#endif
    uart_kv_str("BM1 CPU_PATH path=", cpu_path_name);
    uart_kv_hex(" feat=", b->cpu_features);
    bm_uart_putc('\n');

    uart_kv_hex("BM1 MAP_OK cr3=", b->cr3_phys);
    uart_kv_hex(" pat=", b->pat_msr);
    uart_kv_u64(" wb=", b->pat_wb_idx);
    uart_kv_u64(" uc=", b->pat_uc_idx);
    uart_kv_u64(" wc=", b->pat_wc_idx);
    bm_uart_puts(" large_2m=1 guard_ok=1 nx_ok=1 wp_ok=1\n");

    const uint32_t n_cores = bm_smp_init(b);
    uart_kv_u64("BM1 SMP_OK cores=", n_cores);
    uart_kv_u64(" pat_ok=", bm_smp_pat_ok());
#if defined(__aarch64__) || defined(_M_ARM64)
    {
        const char * topo_s = (b->arm64.topo_src == BM_TOPO_SRC_ACPI) ? "acpi"
                            : (b->arm64.topo_src == BM_TOPO_SRC_FDT)  ? "fdt"
                            : "none";
        const char * usrc_s = (b->arm64.uart_src == BM_UART_SRC_SPCR) ? "spcr"
                            : (b->arm64.uart_src == BM_UART_SRC_FDT)  ? "fdt"
                            : "default";
        uart_kv_str(" topo=", topo_s);
        uart_kv_hex(" uart=", bm_uart_get_base());
        uart_kv_str(" uart_src=", usrc_s);
    }
#endif
    bm_uart_putc('\n');

    struct bm_arena arena;
    arena.base = (uint8_t *)(uintptr_t)b->arena_phys;
    arena.size = (size_t)b->arena_size;
    arena.used = 0u;

    bm_memset(&g_gpu_state, 0, sizeof(g_gpu_state));
#if defined(__x86_64__) || defined(_M_X64)
    (void)bm_gpu_probe_and_init(b, &arena, &g_gpu_state);
    uart_kv_hex("BM1 PCI_OK ecam=", g_gpu_state.pci.ecam_base);
    uart_kv_u64(" devs=", g_gpu_state.pci.n_devices);
    uart_kv_u64(" gpus=", g_gpu_state.pci.n_gpus);
    uart_kv_str(" gpu=", bm_gpu_kind_name(g_gpu_state.selected_gpu_kind));
    uart_kv_str(" backend=", g_gpu_state.gpu_ready ? "GPU" : "SMP_CPU");
    uart_kv_str(" reason=", g_gpu_state.fallback_reason ? g_gpu_state.fallback_reason : "none");
    bm_uart_putc('\n');
#endif

    struct bm_console con;
    int gop_rc = bm_console_init(&con, &b->gop);
    if (gop_rc != BM_OK) {
        fail_and_exit(b, "gop_init", gop_rc);
    }

    int sentinel_na = (b->gop.pixels_per_scanline <= b->gop.width);
    uint32_t sentinel_saved = 0;
    volatile uint32_t * sentinel_ptr = NULL;
    if (!sentinel_na) {
        sentinel_ptr = con.fb + b->gop.width;
        sentinel_saved = *sentinel_ptr;
        *sentinel_ptr = 0x5A5A5A5Au;
    }

    bm_console_render_digest_test(&con);

    int sentinel_ok = 1;
    if (!sentinel_na) {
        sentinel_ok = (*sentinel_ptr == 0x5A5A5A5Au);
        *sentinel_ptr = sentinel_saved;
    }
    uint32_t gop_crc = bm_console_region_digest(&con, 0u, 0u, 128u, 16u);
    if (!sentinel_ok) {
        fail_and_exit(b, "gop_sentinel", BM_ERR_GOP);
    }

    if (b->target_steamdeck) {
        bm_console_puts(&con, "SANDRUNE STEAM DECK BARE-METAL (ZEN2 AVX2 SMP)\n");
        bm_console_puts(&con, "GPU PROBE: ");
        bm_console_puts(&con, bm_gpu_kind_name(g_gpu_state.selected_gpu_kind));
        bm_console_puts(&con, " | BACKEND: ");
        bm_console_puts(&con, g_gpu_state.gpu_ready ? "GPU\n" : "SMP_CPU\n");
    }

    uint8_t model_sha[32];
    bm_sha256((const uint8_t *)(uintptr_t)b->model_phys, (size_t)b->model_size, model_sha);
    bm_uart_puts("BM1 MODEL_SHA sha=");
    uart_put_sha256(model_sha);
    bm_uart_puts(" bytes=");
    bm_uart_put_u64(b->model_size);
    bm_uart_putc('\n');

    struct bm_span model_span = { (const uint8_t *)(uintptr_t)b->model_phys, (size_t)b->model_size };
    struct bm_model model;
    int gguf_rc = bm_gguf_open(model_span, &model, &arena);
    if (gguf_rc != BM_OK) {
        fail_and_exit(b, "gguf_open", gguf_rc);
    }

    struct bm_span run_span = { (const uint8_t *)(uintptr_t)b->run_phys, (size_t)b->run_size };
    struct bm_run run;
    int run_rc = bm_run_parse(run_span, model_sha, model.n_ctx_train, model.n_vocab, &run);
    if (run_rc != BM_OK) {
        fail_and_exit(b, "run_parse", run_rc);
    }

    struct bm_ctx ctx;
    int ctx_rc = bm_ctx_init(&ctx, &model, run.n_ctx, use_simd, &arena);
    if (ctx_rc != BM_OK) {
        fail_and_exit(b, "ctx_init", ctx_rc);
    }

    float * logits = (float *)bm_arena_alloc(&arena, (size_t)model.n_vocab * sizeof(float), 32);
    if (!logits) {
        fail_and_exit(b, "logits_alloc", BM_ERR_OOM);
    }

    bm_smp_reset_stats();
    const uint64_t cyc_start = bm_read_cycles();

    struct bm_emit_ctx emit_ctx = { &con, &run };
    struct bm_gen_stats gen_stats;
    int gen_rc = bm_generate(
        &ctx,
        &run,
        logits,
        b->ci_mode ? 0u : 1u,
        b->ci_mode ? on_gen_logits : NULL,
        on_gen_token,
        &emit_ctx,
        &gen_stats);
    const uint64_t cyc_end = bm_read_cycles();
    if (gen_rc != BM_OK) {
        fail_and_exit(b, gen_stats.fail_stage ? gen_stats.fail_stage : "generate", gen_rc);
    }

    bm_console_puts(&con, "\n");
    uart_kv_u64("BM1 SMP_STATS cores=", n_cores);
    uart_kv_u64(" cycles=", cyc_end - cyc_start);
    bm_uart_puts(" rows=");
    for (uint32_t w = 0u; w < n_cores; ++w) {
        if (w > 0u) bm_uart_putc(',');
        bm_uart_put_u64(bm_smp_worker_rows(w));
    }
    bm_uart_puts("\nBM1 GOP_DIGEST x=0 y=0 w=128 h=16 crc=");
    bm_uart_put_hex32(gop_crc);
    uart_kv_str(" sentinel=", sentinel_na ? "NA" : "OK");
    uart_kv_u64("\nBM1 DONE steps=", gen_stats.steps_done);
    uart_kv_u64(" tokens=", gen_stats.tokens_gen);
    bm_uart_putc('\n');

#ifdef BM_CI
    if (b->ci_mode) {
        bm_ci_exit(0x10u);
    }
#endif
    bm_halt_forever();
}
