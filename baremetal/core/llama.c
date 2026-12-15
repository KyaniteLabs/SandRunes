#include "model.h"

static void rmsnorm(float * out, const float * x, const struct bm_tensor_view * w, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        ss += x[i] * x[i];
    }
    ss = ss / (float)n + eps;
    const float inv = 1.0f / bm_sqrtf(ss);
    const float * wf = (const float *)w->data;
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = (x[i] * inv) * wf[i];
    }
}

static int read_embedding_row(const struct bm_tensor_view * emb, uint32_t token, float * out, uint32_t n_embd) {
    if (token >= emb->ne[1]) {
        return BM_ERR_ARG;
    }
    const uint8_t * base = (const uint8_t *)emb->data;
    switch (emb->dtype) {
        case BM_TYPE_F32: {
            const float * row = (const float *)(base + (size_t)token * (size_t)n_embd * sizeof(float));
            bm_memcpy(out, row, (size_t)n_embd * sizeof(float));
            return BM_OK;
        }
        case BM_TYPE_F16: {
            const uint16_t * row = (const uint16_t *)(base + (size_t)token * (size_t)n_embd * sizeof(uint16_t));
            for (uint32_t i = 0; i < n_embd; ++i) {
                out[i] = bm_fp16_to_f32(row[i]);
            }
            return BM_OK;
        }
        case BM_TYPE_Q4_0: {
            const uint32_t nb = n_embd / BM_QK_32;
            const struct bm_block_q4_0 * row = (const struct bm_block_q4_0 *)(base + (size_t)token * (size_t)nb * sizeof(struct bm_block_q4_0));
            for (uint32_t ib = 0; ib < nb; ++ib) {
                const float d = bm_fp16_to_f32(row[ib].d);
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint8_t b = row[ib].qs[j];
                    out[ib * 32u + j] = (float)((int32_t)(b & 0x0Fu) - 8) * d;
                    out[ib * 32u + j + 16u] = (float)((int32_t)(b >> 4) - 8) * d;
                }
            }
            return BM_OK;
        }
        case BM_TYPE_Q8_0: {
            const uint32_t nb = n_embd / BM_QK_32;
            const struct bm_block_q8_0 * row = (const struct bm_block_q8_0 *)(base + (size_t)token * (size_t)nb * sizeof(struct bm_block_q8_0));
            bm_dequant_q8_0(row, out, n_embd);
            return BM_OK;
        }
        case BM_TYPE_Q4_K: {
            const uint32_t nb = n_embd / BM_QK_K;
            const struct bm_block_q4_K * row = (const struct bm_block_q4_K *)(base + (size_t)token * (size_t)nb * sizeof(struct bm_block_q4_K));
            bm_dequant_q4_K(row, out, n_embd);
            return BM_OK;
        }
        case BM_TYPE_Q6_K: {
            const uint32_t nb = n_embd / BM_QK_K;
            const struct bm_block_q6_K * row = (const struct bm_block_q6_K *)(base + (size_t)token * (size_t)nb * sizeof(struct bm_block_q6_K));
            bm_dequant_q6_K(row, out, n_embd);
            return BM_OK;
        }
        default:
            return BM_ERR_TYPE;
    }
}

static inline int needs_q8(const struct bm_tensor_view * w) {
    return w->dtype == BM_TYPE_Q4_0 || w->dtype == BM_TYPE_Q8_0;
}

static inline int needs_q8_k(const struct bm_tensor_view * w) {
    return w->dtype == BM_TYPE_Q4_K || w->dtype == BM_TYPE_Q6_K;
}

static size_t align_up_sz(size_t v, size_t align, int * ok) {
    size_t mask = align - 1u;
    size_t tmp = 0;
    if (!*ok || !bm_checked_add_sz(v, mask, &tmp)) {
        *ok = 0;
        return 0u;
    }
    return tmp & ~mask;
}

static void add_arena_alloc_sz(size_t * total, size_t bytes, size_t align, int * ok) {
    size_t aligned = align_up_sz(bytes, align, ok);
    size_t sum = 0;
    if (!*ok || !bm_checked_add_sz(*total, aligned, &sum)) {
        *ok = 0;
        return;
    }
    *total = sum;
}

size_t bm_ctx_scratch_bytes(const struct bm_model * m, uint32_t n_ctx) {
    if (!m || n_ctx == 0u || m->n_head == 0u || m->n_head_kv == 0u || m->head_dim == 0u) {
        return 0u;
    }
    uint64_t kv_floats = 0;
    if (!bm_checked_mul_u64(2ull, n_ctx, &kv_floats) ||
        !bm_checked_mul_u64(kv_floats, m->n_layer, &kv_floats) ||
        !bm_checked_mul_u64(kv_floats, m->n_head_kv, &kv_floats) ||
        !bm_checked_mul_u64(kv_floats, m->head_dim, &kv_floats) ||
        kv_floats > SIZE_MAX / sizeof(float)) {
        return 0u;
    }

    size_t q_dim = 0, kv_dim = 0, rope_elems = 0;
    if (!bm_checked_mul_sz((size_t)m->n_head, (size_t)m->head_dim, &q_dim) ||
        !bm_checked_mul_sz((size_t)m->n_head_kv, (size_t)m->head_dim, &kv_dim) ||
        !bm_checked_mul_sz((size_t)n_ctx, (size_t)(m->n_rot / 2u), &rope_elems)) {
        return 0u;
    }
    size_t q_bytes = 0, kv_bytes = 0, embd_bytes = 0, ff_bytes = 0, ctx_bytes = 0, rope_bytes = 0, q8_bytes = 0, q8k_bytes = 0;
    const size_t q8_blocks = (size_t)m->max_cols / BM_QK_32 + 1u;
    const size_t q8k_blocks = (size_t)m->max_cols / BM_QK_K + 1u;
    if (!bm_checked_mul_sz(q_dim, sizeof(float), &q_bytes) ||
        !bm_checked_mul_sz(kv_dim, sizeof(float), &kv_bytes) ||
        !bm_checked_mul_sz((size_t)m->n_embd, sizeof(float), &embd_bytes) ||
        !bm_checked_mul_sz((size_t)m->n_ff, sizeof(float), &ff_bytes) ||
        !bm_checked_mul_sz((size_t)n_ctx, sizeof(float), &ctx_bytes) ||
        !bm_checked_mul_sz(rope_elems, sizeof(float), &rope_bytes) ||
        !bm_checked_mul_sz(q8_blocks, sizeof(struct bm_block_q8_0), &q8_bytes) ||
        !bm_checked_mul_sz(q8k_blocks, sizeof(struct bm_block_q8_K), &q8k_bytes)) {
        return 0u;
    }

    int ok = 1;
    size_t total = 31u; /* worst-case initial arena->used % 32 alignment slack */
    add_arena_alloc_sz(&total, (size_t)kv_floats * sizeof(float), 32u, &ok);
    add_arena_alloc_sz(&total, embd_bytes, 32u, &ok); /* x */
    add_arena_alloc_sz(&total, embd_bytes, 32u, &ok); /* xb */
    add_arena_alloc_sz(&total, embd_bytes, 32u, &ok); /* xb2 */
    add_arena_alloc_sz(&total, q_bytes, 32u, &ok);    /* q */
    add_arena_alloc_sz(&total, kv_bytes, 32u, &ok);   /* k */
    add_arena_alloc_sz(&total, kv_bytes, 32u, &ok);   /* v */
    add_arena_alloc_sz(&total, q_bytes, 32u, &ok);    /* att_out */
    add_arena_alloc_sz(&total, ff_bytes, 32u, &ok);   /* hb */
    add_arena_alloc_sz(&total, ff_bytes, 32u, &ok);   /* hb2 */
    add_arena_alloc_sz(&total, ctx_bytes, 32u, &ok);  /* att_scores */
    add_arena_alloc_sz(&total, rope_bytes, 32u, &ok); /* rope_cos */
    add_arena_alloc_sz(&total, rope_bytes, 32u, &ok); /* rope_sin */
    add_arena_alloc_sz(&total, q8_bytes, 32u, &ok);   /* q8_act */
    add_arena_alloc_sz(&total, q8k_bytes, 32u, &ok);  /* q8_k_act */
    return ok ? total : 0u;
}

int bm_ctx_init(struct bm_ctx * ctx, const struct bm_model * m, uint32_t n_ctx, uint32_t use_avx2, struct bm_arena * a) {
    if (!ctx || !m || !a || n_ctx == 0u || n_ctx > m->n_ctx_train) {
        return BM_ERR_CTX;
    }
    bm_memset(ctx, 0, sizeof(*ctx));
    ctx->model = m;
    ctx->n_ctx = n_ctx;
    ctx->use_avx2 = use_avx2 ? 1u : 0u;

    uint64_t kv_floats = 0;
    if (!bm_checked_mul_u64(2ull, n_ctx, &kv_floats) ||
        !bm_checked_mul_u64(kv_floats, m->n_layer, &kv_floats) ||
        !bm_checked_mul_u64(kv_floats, m->n_head_kv, &kv_floats) ||
        !bm_checked_mul_u64(kv_floats, m->head_dim, &kv_floats) ||
        kv_floats > SIZE_MAX / sizeof(float)) {
        return BM_ERR_CTX;
    }

    const uint32_t q_dim = m->n_head * m->head_dim;
    const uint32_t kv_dim = m->n_head_kv * m->head_dim;
    const uint32_t half_rot = m->n_rot / 2u;
    const size_t rope_elems = (size_t)n_ctx * (size_t)half_rot;
    const size_t q8_blocks = (size_t)m->max_cols / BM_QK_32 + 1u;
    const size_t q8k_blocks = (size_t)m->max_cols / BM_QK_K + 1u;

    ctx->kv_cache   = (float *)bm_arena_alloc(a, (size_t)kv_floats * sizeof(float), 32);
    ctx->x          = (float *)bm_arena_alloc(a, (size_t)m->n_embd * sizeof(float), 32);
    ctx->xb         = (float *)bm_arena_alloc(a, (size_t)m->n_embd * sizeof(float), 32);
    ctx->xb2        = (float *)bm_arena_alloc(a, (size_t)m->n_embd * sizeof(float), 32);
    ctx->q          = (float *)bm_arena_alloc(a, (size_t)q_dim * sizeof(float), 32);
    ctx->k          = (float *)bm_arena_alloc(a, (size_t)kv_dim * sizeof(float), 32);
    ctx->v          = (float *)bm_arena_alloc(a, (size_t)kv_dim * sizeof(float), 32);
    ctx->att_out    = (float *)bm_arena_alloc(a, (size_t)q_dim * sizeof(float), 32);
    ctx->hb         = (float *)bm_arena_alloc(a, (size_t)m->n_ff * sizeof(float), 32);
    ctx->hb2        = (float *)bm_arena_alloc(a, (size_t)m->n_ff * sizeof(float), 32);
    ctx->att_scores = (float *)bm_arena_alloc(a, (size_t)n_ctx * sizeof(float), 32);
    ctx->rope_cos   = (float *)bm_arena_alloc(a, rope_elems * sizeof(float), 32);
    ctx->rope_sin   = (float *)bm_arena_alloc(a, rope_elems * sizeof(float), 32);
    ctx->q8_act     = (struct bm_block_q8_0 *)bm_arena_alloc(a, q8_blocks * sizeof(struct bm_block_q8_0), 32);
    ctx->q8_k_act   = (struct bm_block_q8_K *)bm_arena_alloc(a, q8k_blocks * sizeof(struct bm_block_q8_K), 32);

    if (!ctx->kv_cache || !ctx->x || !ctx->xb || !ctx->xb2 ||
        !ctx->q || !ctx->k || !ctx->v || !ctx->att_out ||
        !ctx->hb || !ctx->hb2 || !ctx->att_scores ||
        !ctx->rope_cos || !ctx->rope_sin || !ctx->q8_act || !ctx->q8_k_act) {
        return BM_ERR_OOM;
    }

    /* Precompute RoPE sin/cos once */
    const float log_base = bm_logf(m->rope_freq_base);
    for (uint32_t i = 0; i < half_rot; ++i) {
        const float expo = -((float)(2u * i) / (float)m->n_rot) * log_base;
        const float inv_freq = bm_expf(expo);
        for (uint32_t p = 0; p < n_ctx; ++p) {
            float s = 0.0f, c = 0.0f;
            bm_sincosf((float)p * inv_freq, &s, &c);
            ctx->rope_cos[(size_t)p * half_rot + i] = c;
            ctx->rope_sin[(size_t)p * half_rot + i] = s;
        }
    }
    return BM_OK;
}

static void apply_rope_pair(float * vec, uint32_t n_heads, uint32_t head_dim, const float * cos_row, const float * sin_row, uint32_t n_rot) {
    const uint32_t half_rot = n_rot / 2u;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float * vh = vec + (size_t)h * head_dim;
        for (uint32_t i = 0; i < half_rot; ++i) {
            const float v0 = vh[2u * i];
            const float v1 = vh[2u * i + 1u];
            const float c = cos_row[i];
            const float s = sin_row[i];
            vh[2u * i]      = v0 * c - v1 * s;
            vh[2u * i + 1u] = v0 * s + v1 * c;
        }
    }
}

int bm_forward(struct bm_ctx * ctx, uint32_t token, uint32_t pos, float * logits) {
    if (!ctx || !ctx->model || !logits) {
        return BM_ERR_ARG;
    }
    if (pos >= ctx->n_ctx) {
        return BM_ERR_CTX;
    }
    const struct bm_model * m = ctx->model;
    if (token >= m->n_vocab) {
        return BM_ERR_ARG;
    }

    int rc = read_embedding_row(&m->tok_embd, token, ctx->x, m->n_embd);
    if (rc != BM_OK) {
        return rc;
    }

    const uint32_t n_embd = m->n_embd;
    const uint32_t n_ff = m->n_ff;
    const uint32_t n_head = m->n_head;
    const uint32_t n_head_kv = m->n_head_kv;
    const uint32_t head_dim = m->head_dim;
    const uint32_t q_dim = n_head * head_dim;
    const uint32_t kv_dim = n_head_kv * head_dim;
    const uint32_t n_rep = n_head / n_head_kv;
    const uint32_t half_rot = m->n_rot / 2u;
    const float kq_scale = 1.0f / bm_sqrtf((float)head_dim);
    const size_t kv_layer_stride = (size_t)2u * (size_t)kv_dim;
    const size_t kv_pos_stride = (size_t)m->n_layer * kv_layer_stride;
    const float * cos_row = ctx->rope_cos + (size_t)pos * half_rot;
    const float * sin_row = ctx->rope_sin + (size_t)pos * half_rot;

    for (uint32_t l = 0; l < m->n_layer; ++l) {
        const struct bm_layer * ly = &m->layers[l];

        rmsnorm(ctx->xb, ctx->x, &ly->attn_norm, n_embd, m->rms_eps);

        if ((needs_q8(&ly->wq) || needs_q8(&ly->wk) || needs_q8(&ly->wv)) &&
            (n_embd % BM_QK_32) == 0u) {
            bm_quantize_row_q8_0(ctx->xb, ctx->q8_act, n_embd);
        }
        if ((needs_q8_k(&ly->wq) || needs_q8_k(&ly->wk) || needs_q8_k(&ly->wv)) &&
            (n_embd % BM_QK_K) == 0u) {
            bm_quantize_row_q8_K(ctx->xb, ctx->q8_k_act, n_embd);
        }
        bm_gemv_dispatch(&ly->wq, ctx->xb, ctx->q8_act, ctx->q8_k_act, ctx->q, 0u, q_dim, ctx->use_avx2);
        bm_gemv_dispatch(&ly->wk, ctx->xb, ctx->q8_act, ctx->q8_k_act, ctx->k, 0u, kv_dim, ctx->use_avx2);
        bm_gemv_dispatch(&ly->wv, ctx->xb, ctx->q8_act, ctx->q8_k_act, ctx->v, 0u, kv_dim, ctx->use_avx2);

        apply_rope_pair(ctx->q, n_head, head_dim, cos_row, sin_row, m->n_rot);
        apply_rope_pair(ctx->k, n_head_kv, head_dim, cos_row, sin_row, m->n_rot);

        float * k_slot = ctx->kv_cache + (size_t)pos * kv_pos_stride + (size_t)l * kv_layer_stride;
        float * v_slot = k_slot + kv_dim;
        bm_memcpy(k_slot, ctx->k, (size_t)kv_dim * sizeof(float));
        bm_memcpy(v_slot, ctx->v, (size_t)kv_dim * sizeof(float));

        for (uint32_t h = 0; h < n_head; ++h) {
            const float * qh = ctx->q + (size_t)h * head_dim;
            const uint32_t kvh = h / n_rep;
            float max_s = -1e30f;

            for (uint32_t t = 0; t <= pos; ++t) {
                const float * kt = ctx->kv_cache + (size_t)t * kv_pos_stride
                                 + (size_t)l * kv_layer_stride + (size_t)kvh * head_dim;
#if defined(__x86_64__) || defined(_M_X64)
                float s = (ctx->use_avx2 ? bm_dot_f32_avx2(qh, kt, head_dim)
                                         : bm_dot_f32_scalar(qh, kt, head_dim)) * kq_scale;
#elif defined(__aarch64__) || defined(_M_ARM64)
                float s = (ctx->use_avx2 ? bm_dot_f32_neon(qh, kt, head_dim)
                                         : bm_dot_f32_scalar(qh, kt, head_dim)) * kq_scale;
#else
                float s = bm_dot_f32_scalar(qh, kt, head_dim) * kq_scale;
#endif
                ctx->att_scores[t] = s;
                if (t == 0u || s > max_s) {
                    max_s = s;
                }
            }

            float sum_e = 0.0f;
            for (uint32_t t = 0; t <= pos; ++t) {
                float e = bm_expf(ctx->att_scores[t] - max_s);
                ctx->att_scores[t] = e;
                sum_e += e;
            }
            const float inv_sum = 1.0f / sum_e;
            for (uint32_t t = 0; t <= pos; ++t) {
                ctx->att_scores[t] *= inv_sum;
            }

            float * oh = ctx->att_out + (size_t)h * head_dim;
            bm_memset(oh, 0, (size_t)head_dim * sizeof(float));
            for (uint32_t t = 0; t <= pos; ++t) {
                const float w = ctx->att_scores[t];
                const float * vt = ctx->kv_cache + (size_t)t * kv_pos_stride
                                 + (size_t)l * kv_layer_stride + kv_dim + (size_t)kvh * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    oh[d] += w * vt[d];
                }
            }
        }

        if (needs_q8(&ly->wo) && (q_dim % BM_QK_32) == 0u) {
            bm_quantize_row_q8_0(ctx->att_out, ctx->q8_act, q_dim);
        }
        if (needs_q8_k(&ly->wo) && (q_dim % BM_QK_K) == 0u) {
            bm_quantize_row_q8_K(ctx->att_out, ctx->q8_k_act, q_dim);
        }
        bm_gemv_dispatch(&ly->wo, ctx->att_out, ctx->q8_act, ctx->q8_k_act, ctx->xb2, 0u, n_embd, ctx->use_avx2);
        for (uint32_t i = 0; i < n_embd; ++i) {
            ctx->x[i] += ctx->xb2[i];
        }

        rmsnorm(ctx->xb, ctx->x, &ly->ffn_norm, n_embd, m->rms_eps);
        if ((needs_q8(&ly->w_gate) || needs_q8(&ly->w_up)) && (n_embd % BM_QK_32) == 0u) {
            bm_quantize_row_q8_0(ctx->xb, ctx->q8_act, n_embd);
        }
        if ((needs_q8_k(&ly->w_gate) || needs_q8_k(&ly->w_up)) && (n_embd % BM_QK_K) == 0u) {
            bm_quantize_row_q8_K(ctx->xb, ctx->q8_k_act, n_embd);
        }
        bm_gemv_dispatch(&ly->w_gate, ctx->xb, ctx->q8_act, ctx->q8_k_act, ctx->hb, 0u, n_ff, ctx->use_avx2);
        bm_gemv_dispatch(&ly->w_up, ctx->xb, ctx->q8_act, ctx->q8_k_act, ctx->hb2, 0u, n_ff, ctx->use_avx2);

        for (uint32_t i = 0; i < n_ff; ++i) {
            const float g = ctx->hb[i];
            const float silu = g / (1.0f + bm_expf(-g));
            ctx->hb[i] = silu * ctx->hb2[i];
        }

        if (needs_q8(&ly->w_down) && (n_ff % BM_QK_32) == 0u) {
            bm_quantize_row_q8_0(ctx->hb, ctx->q8_act, n_ff);
        }
        if (needs_q8_k(&ly->w_down) && (n_ff % BM_QK_K) == 0u) {
            bm_quantize_row_q8_K(ctx->hb, ctx->q8_k_act, n_ff);
        }
        bm_gemv_dispatch(&ly->w_down, ctx->hb, ctx->q8_act, ctx->q8_k_act, ctx->xb2, 0u, n_embd, ctx->use_avx2);
        for (uint32_t i = 0; i < n_embd; ++i) {
            ctx->x[i] += ctx->xb2[i];
        }
    }

    rmsnorm(ctx->xb, ctx->x, &m->output_norm, n_embd, m->rms_eps);
    if (needs_q8(&m->output) && (n_embd % BM_QK_32) == 0u) {
        bm_quantize_row_q8_0(ctx->xb, ctx->q8_act, n_embd);
    }
    if (needs_q8_k(&m->output) && (n_embd % BM_QK_K) == 0u) {
        bm_quantize_row_q8_K(ctx->xb, ctx->q8_k_act, n_embd);
    }
    bm_gemv_dispatch(&m->output, ctx->xb, ctx->q8_act, ctx->q8_k_act, logits, 0u, m->n_vocab, ctx->use_avx2);
    return BM_OK;
}

uint32_t bm_argmax_f32(const float * v, uint32_t n) {
    if (!v || n == 0u) {
        return 0u;
    }
    uint32_t best_i = 0u;
    float best_v = v[0];
    for (uint32_t i = 1u; i < n; ++i) {
        if (v[i] > best_v) {
            best_v = v[i];
            best_i = i;
        }
    }
    return best_i;
}

int bm_generate(
    struct bm_ctx * ctx,
    const struct bm_run * run,
    float * logits,
    uint32_t stop_on_eog,
    bm_logits_cb on_logits,
    bm_token_cb on_token,
    void * cb_user,
    struct bm_gen_stats * out_stats)
{
    if (!ctx || !ctx->model || !run || !logits ||
        run->n_prompt == 0u || run->n_gen == 0u || ctx->model->n_vocab == 0u) {
        return BM_ERR_ARG;
    }
    if (out_stats) {
        bm_memset(out_stats, 0, sizeof(*out_stats));
    }

    const uint32_t n_vocab = ctx->model->n_vocab;
    uint32_t pos = 0u;
    uint32_t last_tok = 0u;
    uint32_t steps_done = 0u;
    uint32_t tokens_gen = 0u;

    for (uint32_t i = 0u; i < run->n_prompt; ++i) {
        uint32_t ptok = bm_read_le32(run->prompt_ids + (size_t)i * 4u);
        int frc = bm_forward(ctx, ptok, pos, logits);
        if (frc != BM_OK) {
            if (out_stats) {
                out_stats->steps_done = steps_done;
                out_stats->tokens_gen = tokens_gen;
                out_stats->last_tok = last_tok;
                out_stats->fail_stage = "forward_prompt";
            }
            return frc;
        }
        if (on_logits) {
            on_logits(cb_user, pos, n_vocab, logits);
        }
        last_tok = bm_argmax_f32(logits, n_vocab);
        ++pos;
        ++steps_done;
    }

    if (on_token) {
        on_token(cb_user, pos - 1u, last_tok);
    }
    ++tokens_gen;

    for (uint32_t g = 1u; g < run->n_gen; ++g) {
        if (stop_on_eog && run->eog_table && run->eog_table[last_tok] != 0u) {
            break;
        }
        int frc = bm_forward(ctx, last_tok, pos, logits);
        if (frc != BM_OK) {
            if (out_stats) {
                out_stats->steps_done = steps_done;
                out_stats->tokens_gen = tokens_gen;
                out_stats->last_tok = last_tok;
                out_stats->fail_stage = "forward_gen";
            }
            return frc;
        }
        if (on_logits) {
            on_logits(cb_user, pos, n_vocab, logits);
        }
        last_tok = bm_argmax_f32(logits, n_vocab);
        if (on_token) {
            on_token(cb_user, pos, last_tok);
        }
        ++pos;
        ++steps_done;
        ++tokens_gen;
    }

    if (out_stats) {
        out_stats->steps_done = steps_done;
        out_stats->tokens_gen = tokens_gen;
        out_stats->last_tok = last_tok;
        out_stats->fail_stage = NULL;
    }
    return BM_OK;
}
