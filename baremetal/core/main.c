#include "bm.h"
#include "model.h"

static void uart_put_hex_byte(uint8_t b) {
    static const char hex[] = "0123456789abcdef";
    bm_uart_putc(hex[(b >> 4) & 0xfu]);
    bm_uart_putc(hex[b & 0xfu]);
}

static void uart_put_sha256(const uint8_t sha[32]) {
    for (int i = 0; i < 32; ++i) {
        uart_put_hex_byte(sha[i]);
    }
}

static uint32_t crc32_bytes(const uint8_t * data, size_t n) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xedb88320u & mask);
        }
    }
    return ~crc;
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

static uint32_t argmax_f32(const float * v, uint32_t n) {
    uint32_t best_i = 0;
    float best_v = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > best_v) {
            best_v = v[i];
            best_i = i;
        }
    }
    return best_i;
}

static _Noreturn void fail_and_exit(const struct bm_boot * b, const char * stage, int err) {
    bm_uart_puts("BM1 ERROR stage=");
    bm_uart_puts(stage);
    bm_uart_puts(" code=");
    bm_uart_puts(bm_err_name(err));
    bm_uart_puts("\n");
    if (b && b->ci_mode) {
        bm_ci_exit(0x21u);
    }
    bm_halt_forever();
}

static void emit_step_logits(uint32_t pos, uint32_t n_vocab, const float * logits) {
    const uint8_t * raw = (const uint8_t *)logits;
    const size_t nbytes = (size_t)n_vocab * sizeof(float);
    uint32_t crc = crc32_bytes(raw, nbytes);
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
    uint32_t p0 = 0, p1 = 0;
    bm_memcpy(&p0, run->piece_offsets + tok_id, 4);
    bm_memcpy(&p1, run->piece_offsets + tok_id + 1u, 4);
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

_Noreturn void bm_main(const struct bm_boot * b) {
    if (!b || b->magic != BM_BOOT_MAGIC || b->version != BM_BOOT_VERSION || !b->reloc_self) {
        fail_and_exit(b, "boot_hdr", BM_ERR_ARG);
    }

    int st_rc = bm_cpu_verify_priv_and_state(b);
    if (st_rc != BM_OK) {
        fail_and_exit(b, "cpu_state", st_rc);
    }

    bm_uart_puts("BM1 POST_EBS retries=");
    bm_uart_put_u64(b->ebs_retries);
    bm_uart_putc('\n');

    const uint32_t use_avx2 = ((b->cpu_features & (BM_CPU_AVX2 | BM_CPU_FMA)) == (BM_CPU_AVX2 | BM_CPU_FMA)) ? 1u : 0u;
    bm_uart_puts("BM1 CPU_PATH path=");
    bm_uart_puts(use_avx2 ? "AVX2_FMA" : "SSE2");
    bm_uart_puts(" feat=");
    bm_uart_put_hex(b->cpu_features);
    bm_uart_putc('\n');

    bm_uart_puts("BM1 MAP_OK cr3=");
    bm_uart_put_hex(b->cr3_phys);
    bm_uart_puts(" pat=");
    bm_uart_put_hex(b->pat_msr);
    bm_uart_puts(" wb=");
    bm_uart_put_u64(b->pat_wb_idx);
    bm_uart_puts(" uc=");
    bm_uart_put_u64(b->pat_uc_idx);
    bm_uart_puts(" wc=");
    bm_uart_put_u64(b->pat_wc_idx);
    bm_uart_putc('\n');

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

    uint8_t model_sha[32];
    bm_sha256((const uint8_t *)(uintptr_t)b->model_phys, (size_t)b->model_size, model_sha);
    bm_uart_puts("BM1 MODEL_SHA sha=");
    uart_put_sha256(model_sha);
    bm_uart_puts(" bytes=");
    bm_uart_put_u64(b->model_size);
    bm_uart_putc('\n');

    struct bm_arena arena;
    arena.base = (uint8_t *)(uintptr_t)b->arena_phys;
    arena.size = (size_t)b->arena_size;
    arena.used = 0u;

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
    int ctx_rc = bm_ctx_init(&ctx, &model, run.n_ctx, use_avx2, &arena);
    if (ctx_rc != BM_OK) {
        fail_and_exit(b, "ctx_init", ctx_rc);
    }

    float * logits = (float *)bm_arena_alloc(&arena, (size_t)model.n_vocab * sizeof(float), 32);
    if (!logits) {
        fail_and_exit(b, "logits_alloc", BM_ERR_OOM);
    }

    uint32_t pos = 0;
    uint32_t last_tok = 0;
    uint32_t steps_done = 0;
    uint32_t tokens_gen = 0;

    for (uint32_t i = 0; i < run.n_prompt; ++i) {
        uint32_t ptok = 0;
        bm_memcpy(&ptok, run.prompt_ids + i, 4);
        int frc = bm_forward(&ctx, ptok, pos, logits);
        if (frc != BM_OK) {
            fail_and_exit(b, "forward_prompt", frc);
        }
        if (b->ci_mode) {
            emit_step_logits(pos, model.n_vocab, logits);
        }
        last_tok = argmax_f32(logits, model.n_vocab);
        ++pos;
        ++steps_done;
    }

    emit_token_rec(&con, &run, pos - 1u, last_tok);
    ++tokens_gen;

    for (uint32_t g = 1; g < run.n_gen; ++g) {
        if (!b->ci_mode && run.eog_table[last_tok] != 0u) {
            break;
        }
        int frc = bm_forward(&ctx, last_tok, pos, logits);
        if (frc != BM_OK) {
            fail_and_exit(b, "forward_gen", frc);
        }
        if (b->ci_mode) {
            emit_step_logits(pos, model.n_vocab, logits);
        }
        last_tok = argmax_f32(logits, model.n_vocab);
        emit_token_rec(&con, &run, pos, last_tok);
        ++pos;
        ++steps_done;
        ++tokens_gen;
    }

    bm_console_puts(&con, "\n");
    bm_uart_puts("BM1 GOP_DIGEST x=0 y=0 w=128 h=16 crc=");
    bm_uart_put_hex32(gop_crc);
    bm_uart_puts(" sentinel=");
    bm_uart_puts(sentinel_na ? "NA" : "OK");
    bm_uart_putc('\n');

    bm_uart_puts("BM1 DONE steps=");
    bm_uart_put_u64(steps_done);
    bm_uart_puts(" tokens=");
    bm_uart_put_u64(tokens_gen);
    bm_uart_putc('\n');

    if (b->ci_mode) {
        bm_ci_exit(0x10u);
    }
    bm_halt_forever();
}
