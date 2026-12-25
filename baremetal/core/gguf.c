#include "model.h"

#define GGUF_MAGIC_U32 0x46554747u /* "GGUF" LE */
#define GGUF_VERSION_3 3u

enum {
    GGUF_T_UINT8 = 0, GGUF_T_INT8 = 1, GGUF_T_UINT16 = 2, GGUF_T_INT16 = 3,
    GGUF_T_UINT32 = 4, GGUF_T_INT32 = 5, GGUF_T_FLOAT32 = 6, GGUF_T_BOOL = 7,
    GGUF_T_STRING = 8, GGUF_T_ARRAY = 9, GGUF_T_UINT64 = 10, GGUF_T_INT64 = 11,
    GGUF_T_FLOAT64 = 12
};

#define BM_MAX_KV      4096u
#define BM_MAX_TENSORS 4096u
#define BM_MAX_STRLEN  65536u
#define BM_MAX_ARRLEN  1048576u

struct cursor {
    const uint8_t * data;
    size_t size;
    size_t pos;
};

static int rd_bytes(struct cursor * c, void * out, size_t n) {
    if (n > c->size - c->pos) {
        return 0;
    }
    if (out && n > 0) {
        bm_memcpy(out, c->data + c->pos, n);
    }
    c->pos += n;
    return 1;
}

static int rd_u32(struct cursor * c, uint32_t * out) {
    return rd_bytes(c, out, 4);
}

static int rd_u64(struct cursor * c, uint64_t * out) {
    return rd_bytes(c, out, 8);
}

static int rd_f32(struct cursor * c, float * out) {
    return rd_bytes(c, out, 4);
}

static int rd_str(struct cursor * c, const uint8_t ** ptr, uint32_t * len) {
    uint64_t l64 = 0;
    if (!rd_u64(c, &l64) || l64 > BM_MAX_STRLEN || l64 > c->size - c->pos) {
        return 0;
    }
    *ptr = c->data + c->pos;
    *len = (uint32_t)l64;
    for (uint32_t i = 0; i < *len; ++i) {
        if ((*ptr)[i] == '\0') {
            return 0;
        }
    }
    c->pos += (size_t)l64;
    return 1;
}

static int str_eq_c(const uint8_t * s, uint32_t len, const char * lit) {
    size_t l = bm_strlen(lit);
    return len == l && bm_memcmp(s, lit, l) == 0;
}

static int str_starts_with_c(const uint8_t * s, uint32_t len, const char * pre) {
    size_t pl = bm_strlen(pre);
    return len >= pl && bm_memcmp(s, pre, pl) == 0;
}

static int str_ends_with_c(const uint8_t * s, uint32_t len, const char * suf) {
    size_t sl = bm_strlen(suf);
    return len >= sl && bm_memcmp(s + (len - sl), suf, sl) == 0;
}

static int is_f32_finite(float f) {
    uint32_t u = 0;
    bm_memcpy(&u, &f, 4);
    return (u & 0x7f800000u) != 0x7f800000u;
}

static int skip_scalar(struct cursor * c, uint32_t t, int depth) {
    if (depth > 2) {
        return 0;
    }
    if (t <= GGUF_T_INT8 || t == GGUF_T_BOOL) {
        return rd_bytes(c, NULL, 1);
    }
    if (t == GGUF_T_UINT16 || t == GGUF_T_INT16) {
        return rd_bytes(c, NULL, 2);
    }
    if (t >= GGUF_T_UINT32 && t <= GGUF_T_FLOAT32) {
        return rd_bytes(c, NULL, 4);
    }
    if (t >= GGUF_T_UINT64 && t <= GGUF_T_FLOAT64) {
        return rd_bytes(c, NULL, 8);
    }
    if (t == GGUF_T_STRING) {
        const uint8_t * p = NULL;
        uint32_t n = 0;
        return rd_str(c, &p, &n);
    }
    if (t == GGUF_T_ARRAY) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!rd_u32(c, &et) || !rd_u64(c, &cnt) || cnt > BM_MAX_ARRLEN || et == GGUF_T_ARRAY) {
            return 0;
        }
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_scalar(c, et, depth + 1)) {
                return 0;
            }
        }
        return 1;
    }
    return 0;
}

struct raw_str {
    const uint8_t * ptr;
    uint32_t len;
};

struct raw_tensor {
    const uint8_t * name;
    uint32_t name_len;
    uint32_t n_dims;
    uint64_t ne[4];
    uint32_t dtype;
    uint64_t offset;
    size_t nbytes;
};

static int compute_tensor_bytes(uint32_t dtype, uint32_t n_dims, const uint64_t ne[4], size_t * out_bytes) {
    if (n_dims < 1u || n_dims > 4u) {
        return BM_ERR_SHAPE;
    }
    uint64_t n_rows = 1u;
    for (uint32_t d = 0; d < n_dims; ++d) {
        if (ne[d] == 0u || (d > 0u && !bm_checked_mul_u64(n_rows, ne[d], &n_rows))) {
            return BM_ERR_SHAPE;
        }
    }
    uint64_t qk = 1ull;
    uint64_t elem_sz = 0ull;
    switch (dtype) {
        case BM_TYPE_F32:  elem_sz = 4ull; break;
        case BM_TYPE_F16:  elem_sz = 2ull; break;
        case BM_TYPE_Q4_0: qk = BM_QK_32; elem_sz = sizeof(struct bm_block_q4_0); break;
        case BM_TYPE_Q8_0: qk = BM_QK_32; elem_sz = sizeof(struct bm_block_q8_0); break;
        case BM_TYPE_Q4_K: qk = BM_QK_K;  elem_sz = sizeof(struct bm_block_q4_K); break;
        case BM_TYPE_Q6_K: qk = BM_QK_K;  elem_sz = sizeof(struct bm_block_q6_K); break;
        default: return BM_ERR_TYPE;
    }
    uint64_t row_bytes = 0ull;
    uint64_t total = 0ull;
    if ((ne[0] % qk) != 0ull ||
        !bm_checked_mul_u64(ne[0] / qk, elem_sz, &row_bytes) ||
        !bm_checked_mul_u64(n_rows, row_bytes, &total) || total > SIZE_MAX) {
        return BM_ERR_SHAPE;
    }
    *out_bytes = (size_t)total;
    return BM_OK;
}

static const struct raw_tensor * find_raw_tensor(const struct raw_tensor * ts, uint32_t n_tensors, const char * name) {
    size_t nl = bm_strlen(name);
    for (uint32_t i = 0; i < n_tensors; ++i) {
        if (ts[i].name_len == nl && bm_memcmp(ts[i].name, name, nl) == 0) {
            return &ts[i];
        }
    }
    return NULL;
}

static int bind_tensor(
    const struct raw_tensor * ts, uint32_t n_tensors, const uint8_t * data_base,
    const char * name, uint32_t n_dims, uint64_t d0, uint64_t d1, struct bm_tensor_view * out)
{
    const struct raw_tensor * rt = find_raw_tensor(ts, n_tensors, name);
    if (!rt) {
        return BM_ERR_GGUF;
    }
    if (rt->n_dims != n_dims || rt->ne[0] != d0 ||
        (n_dims == 1u && rt->dtype != BM_TYPE_F32) ||
        (n_dims == 2u && rt->ne[1] != d1)) {
        return BM_ERR_SHAPE;
    }
    out->data = data_base + rt->offset;
    out->dtype = rt->dtype;
    out->n_dims = rt->n_dims;
    bm_memcpy(out->ne, rt->ne, sizeof(out->ne));
    out->nbytes = rt->nbytes;
    return BM_OK;
}

static void fmt_layer_tensor(char * buf, size_t cap, uint32_t layer, const char * suffix) {
    static const char prefix[] = "blk.";
    size_t pos = 0;
    for (size_t i = 0; prefix[i] && pos + 1 < cap; ++i) {
        buf[pos++] = prefix[i];
    }
    char digits[16];
    size_t nd = 0;
    uint32_t v = layer;
    do {
        digits[nd++] = (char)('0' + (v % 10u));
        v /= 10u;
    } while (v > 0u && nd < sizeof(digits));
    while (nd > 0 && pos + 1 < cap) {
        buf[pos++] = digits[--nd];
    }
    if (pos + 1 < cap) {
        buf[pos++] = '.';
    }
    for (size_t i = 0; suffix[i] && pos + 1 < cap; ++i) {
        buf[pos++] = suffix[i];
    }
    buf[pos] = '\0';
}

int bm_gguf_open(struct bm_span file, struct bm_model * m, struct bm_arena * a) {
    if (!file.data || file.size < 24u || !m || !a) {
        return BM_ERR_TRUNCATED;
    }
    bm_memset(m, 0, sizeof(*m));
    struct cursor c = { file.data, file.size, 0 };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors64 = 0, n_kv64 = 0;
    if (!rd_u32(&c, &magic) || !rd_u32(&c, &version) ||
        !rd_u64(&c, &n_tensors64) || !rd_u64(&c, &n_kv64)) {
        return BM_ERR_TRUNCATED;
    }
    if (magic != GGUF_MAGIC_U32 || version != GGUF_VERSION_3 ||
        n_tensors64 == 0u || n_tensors64 > BM_MAX_TENSORS || n_kv64 > BM_MAX_KV) {
        return BM_ERR_GGUF;
    }

    const uint32_t n_tensors = (uint32_t)n_tensors64;
    const uint32_t n_kv = (uint32_t)n_kv64;
    size_t scratch_mark = a->used;
    struct raw_str * seen_keys = (struct raw_str *)bm_arena_alloc(a, (size_t)n_kv * sizeof(struct raw_str), 8);
    struct raw_tensor * raw_ts = (struct raw_tensor *)bm_arena_alloc(a, (size_t)n_tensors * sizeof(struct raw_tensor), 8);
    if (!seen_keys || !raw_ts) {
        return BM_ERR_OOM;
    }

    uint32_t alignment = 32u;
    uint32_t n_vocab_from_tokens = 0u;
    int has_arch = 0;
    m->rms_eps = 1e-5f;
    m->rope_freq_base = 10000.0f;

    const struct { const char * key; uint32_t * dst; } u32_kvs[] = {
        { "llama.vocab_size",              &m->n_vocab },
        { "llama.context_length",          &m->n_ctx_train },
        { "llama.embedding_length",        &m->n_embd },
        { "llama.feed_forward_length",     &m->n_ff },
        { "llama.attention.head_count",    &m->n_head },
        { "llama.attention.head_count_kv", &m->n_head_kv },
        { "llama.block_count",             &m->n_layer },
        { "llama.rope.dimension_count",    &m->n_rot },
    };

    for (uint32_t i = 0; i < n_kv; ++i) {
        const uint8_t * kptr = NULL;
        uint32_t klen = 0, vtype = 0;
        if (!rd_str(&c, &kptr, &klen) || !rd_u32(&c, &vtype)) {
            return BM_ERR_TRUNCATED;
        }
        for (uint32_t prev = 0; prev < i; ++prev) {
            if (seen_keys[prev].len == klen && bm_memcmp(seen_keys[prev].ptr, kptr, klen) == 0) {
                return BM_ERR_GGUF;
            }
        }
        seen_keys[i] = (struct raw_str){ kptr, klen };

        int handled = 0;
        for (size_t k = 0; k < sizeof(u32_kvs) / sizeof(u32_kvs[0]); ++k) {
            if (str_eq_c(kptr, klen, u32_kvs[k].key)) {
                if (vtype != GGUF_T_UINT32 || !rd_u32(&c, u32_kvs[k].dst)) {
                    return BM_ERR_GGUF;
                }
                handled = 1;
                break;
            }
        }
        if (handled) {
            continue;
        }

        if (str_eq_c(kptr, klen, "general.architecture")) {
            const uint8_t * vp = NULL;
            uint32_t vl = 0;
            if (vtype != GGUF_T_STRING || !rd_str(&c, &vp, &vl)) return BM_ERR_GGUF;
            if (!str_eq_c(vp, vl, "llama")) return BM_ERR_TYPE;
            has_arch = 1;
        } else if (str_eq_c(kptr, klen, "general.alignment")) {
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &alignment) ||
                alignment == 0u || (alignment & (alignment - 1u)) != 0u || alignment > 4096u) {
                return BM_ERR_GGUF;
            }
        } else if (str_eq_c(kptr, klen, "tokenizer.ggml.tokens")) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (vtype != GGUF_T_ARRAY || !rd_u32(&c, &et) || !rd_u64(&c, &cnt) ||
                et != GGUF_T_STRING || cnt > BM_MAX_ARRLEN) {
                return BM_ERR_GGUF;
            }
            n_vocab_from_tokens = (uint32_t)cnt;
            for (uint64_t j = 0; j < cnt; ++j) {
                const uint8_t * tp = NULL;
                uint32_t tl = 0;
                if (!rd_str(&c, &tp, &tl)) return BM_ERR_TRUNCATED;
            }
        } else if (str_eq_c(kptr, klen, "llama.attention.layer_norm_rms_epsilon") ||
                   str_eq_c(kptr, klen, "llama.rope.freq_base")) {
            float * dst = str_eq_c(kptr, klen, "llama.rope.freq_base") ? &m->rope_freq_base : &m->rms_eps;
            if (vtype != GGUF_T_FLOAT32 || !rd_f32(&c, dst) || !is_f32_finite(*dst) || *dst <= 0.0f) {
                return BM_ERR_GGUF;
            }
        } else if (str_eq_c(kptr, klen, "llama.expert_count")) {
            uint32_t exp_cnt = 0;
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &exp_cnt)) return BM_ERR_GGUF;
            if (exp_cnt != 0u) return BM_ERR_TYPE;
        } else if (str_eq_c(kptr, klen, "llama.rope.scaling.type")) {
            const uint8_t * vp = NULL;
            uint32_t vl = 0;
            if (vtype != GGUF_T_STRING || !rd_str(&c, &vp, &vl)) return BM_ERR_GGUF;
            if (!str_eq_c(vp, vl, "none")) return BM_ERR_TYPE;
        } else if (str_eq_c(kptr, klen, "llama.rope.scaling.factor") ||
                   str_eq_c(kptr, klen, "llama.rope.scale_linear")) {
            float factor = 0.0f;
            if (vtype != GGUF_T_FLOAT32 || !rd_f32(&c, &factor)) return BM_ERR_GGUF;
            if (!is_f32_finite(factor) || factor != 1.0f) return BM_ERR_TYPE;
        } else if (str_starts_with_c(kptr, klen, "llama.rope.scaling.")) {
            return skip_scalar(&c, vtype, 0) ? BM_ERR_TYPE : BM_ERR_GGUF;
        } else if (str_eq_c(kptr, klen, "llama.attention.key_length") ||
                   str_eq_c(kptr, klen, "llama.attention.value_length")) {
            uint32_t kv_len = 0;
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &kv_len)) return BM_ERR_GGUF;
            if (kv_len == 0u) return BM_ERR_SHAPE;
        } else if (!skip_scalar(&c, vtype, 0)) {
            return BM_ERR_GGUF;
        }
    }

    if (!has_arch) {
        return BM_ERR_GGUF;
    }
    if (m->n_vocab == 0u) {
        m->n_vocab = n_vocab_from_tokens;
    }
    if (!m->n_vocab || !m->n_embd || !m->n_ff || !m->n_head || !m->n_head_kv ||
        !m->n_layer || !m->n_ctx_train || (m->n_embd % m->n_head) || (m->n_head % m->n_head_kv)) {
        return BM_ERR_SHAPE;
    }
    m->head_dim = m->n_embd / m->n_head;
    if (m->n_rot == 0u) {
        m->n_rot = m->head_dim;
    }
    if (m->n_rot != m->head_dim || (m->head_dim % 2u) != 0u) {
        return BM_ERR_SHAPE;
    }

    for (uint32_t i = 0; i < n_tensors; ++i) {
        struct raw_tensor * rt = &raw_ts[i];
        bm_memset(rt, 0, sizeof(*rt));
        for (int d = 0; d < 4; ++d) {
            rt->ne[d] = 1ull;
        }
        if (!rd_str(&c, &rt->name, &rt->name_len) || !rd_u32(&c, &rt->n_dims)) {
            return BM_ERR_TRUNCATED;
        }
        if (rt->n_dims < 1u || rt->n_dims > 4u) {
            return BM_ERR_SHAPE;
        }
        for (uint32_t d = 0; d < rt->n_dims; ++d) {
            if (!rd_u64(&c, &rt->ne[d])) return BM_ERR_TRUNCATED;
        }
        if (!rd_u32(&c, &rt->dtype) || !rd_u64(&c, &rt->offset)) {
            return BM_ERR_TRUNCATED;
        }
        for (uint32_t prev = 0; prev < i; ++prev) {
            if (raw_ts[prev].name_len == rt->name_len &&
                bm_memcmp(raw_ts[prev].name, rt->name, rt->name_len) == 0) {
                return BM_ERR_GGUF;
            }
        }
        if (str_ends_with_c(rt->name, rt->name_len, ".bias") ||
            str_ends_with_c(rt->name, rt->name_len, "rope_freqs.weight")) {
            return BM_ERR_TYPE;
        }
        int brc = compute_tensor_bytes(rt->dtype, rt->n_dims, rt->ne, &rt->nbytes);
        if (brc != BM_OK) {
            return brc;
        }
    }

    size_t align_mask = (size_t)alignment - 1u;
    size_t data_off = 0;
    if (!bm_checked_add_sz(c.pos, align_mask, &data_off)) {
        return BM_ERR_TRUNCATED;
    }
    data_off &= ~align_mask;
    if (data_off > file.size) {
        return BM_ERR_TRUNCATED;
    }

    const size_t data_len = file.size - data_off;
    for (uint32_t i = 0; i < n_tensors; ++i) {
        uint64_t abs_off = 0, end_i = 0;
        if (!bm_checked_add_u64((uint64_t)data_off, raw_ts[i].offset, &abs_off) ||
            (abs_off & (uint64_t)align_mask) != 0ull) {
            return BM_ERR_GGUF;
        }
        if (!bm_checked_add_u64(raw_ts[i].offset, raw_ts[i].nbytes, &end_i) || end_i > data_len) {
            return BM_ERR_TRUNCATED;
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (raw_ts[i].offset < raw_ts[j].offset + raw_ts[j].nbytes &&
                raw_ts[j].offset < raw_ts[i].offset + raw_ts[i].nbytes) {
                return BM_ERR_GGUF;
            }
        }
    }

    const uint8_t * data_base = file.data + data_off;
    m->layers = (struct bm_layer *)bm_arena_alloc(a, (size_t)m->n_layer * sizeof(struct bm_layer), 8);
    if (!m->layers) {
        a->used = scratch_mark;
        return BM_ERR_OOM;
    }

    int rc = bind_tensor(raw_ts, n_tensors, data_base, "token_embd.weight", 2u, m->n_embd, m->n_vocab, &m->tok_embd);
    if (rc != BM_OK) return rc;
    rc = bind_tensor(raw_ts, n_tensors, data_base, "output_norm.weight", 1u, m->n_embd, 0u, &m->output_norm);
    if (rc != BM_OK) return rc;

    if (find_raw_tensor(raw_ts, n_tensors, "output.weight")) {
        rc = bind_tensor(raw_ts, n_tensors, data_base, "output.weight", 2u, m->n_embd, m->n_vocab, &m->output);
        if (rc != BM_OK) return rc;
        m->tied_embeddings = 0u;
    } else {
        m->output = m->tok_embd;
        m->tied_embeddings = 1u;
    }

    const uint64_t kv_dim = (uint64_t)m->n_head_kv * (uint64_t)m->head_dim;
    const uint64_t q_dim = (uint64_t)m->n_head * (uint64_t)m->head_dim;
    for (uint32_t l = 0; l < m->n_layer; ++l) {
        struct bm_layer * ly = &m->layers[l];
        const struct { const char * suf; uint32_t nd; uint64_t d0, d1; struct bm_tensor_view * dst; } spec[] = {
            { "attn_norm.weight",   1u, m->n_embd, 0u,        &ly->attn_norm },
            { "attn_q.weight",      2u, m->n_embd, q_dim,     &ly->wq },
            { "attn_k.weight",      2u, m->n_embd, kv_dim,    &ly->wk },
            { "attn_v.weight",      2u, m->n_embd, kv_dim,    &ly->wv },
            { "attn_output.weight", 2u, q_dim,     m->n_embd, &ly->wo },
            { "ffn_norm.weight",    1u, m->n_embd, 0u,        &ly->ffn_norm },
            { "ffn_gate.weight",    2u, m->n_embd, m->n_ff,   &ly->w_gate },
            { "ffn_up.weight",      2u, m->n_embd, m->n_ff,   &ly->w_up },
            { "ffn_down.weight",    2u, m->n_ff,   m->n_embd, &ly->w_down },
        };
        char name[64];
        for (size_t s = 0; s < sizeof(spec) / sizeof(spec[0]); ++s) {
            fmt_layer_tensor(name, sizeof(name), l, spec[s].suf);
            rc = bind_tensor(raw_ts, n_tensors, data_base, name, spec[s].nd, spec[s].d0, spec[s].d1, spec[s].dst);
            if (rc != BM_OK) return rc;
        }
    }

    m->max_cols = (m->n_embd > m->n_ff) ? m->n_embd : m->n_ff;
    return BM_OK;
}

int bm_run_parse(
    struct bm_span file,
    const uint8_t expected_sha[32],
    uint32_t max_ctx,
    uint32_t expected_vocab,
    struct bm_run * out)
{
    const size_t hdr_size = 56u;
    if (!file.data || file.size < hdr_size || !expected_sha || !out) {
        return BM_ERR_TRUNCATED;
    }
    bm_memset(out, 0, sizeof(*out));
    if (bm_read_le32(file.data) != BM_RUN_MAGIC || bm_read_le32(file.data + 4u) != BM_RUN_VERSION) {
        return BM_ERR_ARG;
    }
    bm_memcpy(out->model_sha256, file.data + 8u, 32u);
    if (bm_memcmp(out->model_sha256, expected_sha, 32u) != 0) {
        return BM_ERR_HASH;
    }
    out->n_ctx = bm_read_le32(file.data + 40u);
    out->n_prompt = bm_read_le32(file.data + 44u);
    out->n_gen = bm_read_le32(file.data + 48u);
    out->n_vocab = bm_read_le32(file.data + 52u);

    if (out->n_ctx == 0u || out->n_ctx > max_ctx) return BM_ERR_CTX;
    if (out->n_vocab == 0u || out->n_vocab != expected_vocab) return BM_ERR_SHAPE;
    if (out->n_prompt == 0u || out->n_gen == 0u) return BM_ERR_ARG;
    if ((uint64_t)out->n_prompt + (uint64_t)out->n_gen - 1ull > out->n_ctx) return BM_ERR_CTX;

    size_t prompt_bytes = 0, eog_bytes = 0, offs_bytes = 0, need = 0;
    if (!bm_checked_mul_sz(out->n_prompt, 4u, &prompt_bytes) ||
        !bm_checked_mul_sz(out->n_vocab, 1u, &eog_bytes) ||
        !bm_checked_mul_sz((size_t)out->n_vocab + 1u, 4u, &offs_bytes)) {
        return BM_ERR_SHAPE;
    }
    if (!bm_checked_add_sz(hdr_size, prompt_bytes, &need) ||
        !bm_checked_add_sz(need, eog_bytes, &need) ||
        !bm_checked_add_sz(need, offs_bytes, &need) || need > file.size) {
        return BM_ERR_TRUNCATED;
    }

    size_t off = hdr_size;
    out->prompt_ids = file.data + off;
    off += prompt_bytes;
    out->eog_table = file.data + off;
    off += eog_bytes;
    out->piece_offsets = file.data + off;
    off += offs_bytes;
    out->piece_bytes = file.data + off;

    for (uint32_t i = 0; i < out->n_prompt; ++i) {
        if (bm_read_le32(out->prompt_ids + (size_t)i * 4u) >= out->n_vocab) return BM_ERR_ARG;
    }
    uint32_t prev_off = bm_read_le32(out->piece_offsets);
    if (prev_off != 0u) return BM_ERR_ARG;
    for (uint32_t i = 1; i <= out->n_vocab; ++i) {
        uint32_t cur_off = bm_read_le32(out->piece_offsets + (size_t)i * 4u);
        if (cur_off < prev_off || cur_off > file.size - off) return BM_ERR_TRUNCATED;
        prev_off = cur_off;
    }
    if (off + prev_off != file.size) return BM_ERR_TRUNCATED;
    out->piece_bytes_len = prev_off;
    return BM_OK;
}
