#include "model.h"

#define GGUF_MAGIC_U32 0x46554747u /* "GGUF" LE */
#define GGUF_VERSION_3 3u

enum {
    GGUF_T_UINT8   = 0,
    GGUF_T_INT8    = 1,
    GGUF_T_UINT16  = 2,
    GGUF_T_INT16   = 3,
    GGUF_T_UINT32  = 4,
    GGUF_T_INT32   = 5,
    GGUF_T_FLOAT32 = 6,
    GGUF_T_BOOL    = 7,
    GGUF_T_STRING  = 8,
    GGUF_T_ARRAY   = 9,
    GGUF_T_UINT64  = 10,
    GGUF_T_INT64   = 11,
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

static int rd_u32(struct cursor * c, uint32_t * out) { return rd_bytes(c, out, 4); }
static int rd_u64(struct cursor * c, uint64_t * out) { return rd_bytes(c, out, 8); }
static int rd_f32(struct cursor * c, float * out) { return rd_bytes(c, out, 4); }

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
    switch (t) {
        case GGUF_T_UINT8:
        case GGUF_T_INT8:
        case GGUF_T_BOOL:
            return rd_bytes(c, NULL, 1);
        case GGUF_T_UINT16:
        case GGUF_T_INT16:
            return rd_bytes(c, NULL, 2);
        case GGUF_T_UINT32:
        case GGUF_T_INT32:
        case GGUF_T_FLOAT32:
            return rd_bytes(c, NULL, 4);
        case GGUF_T_UINT64:
        case GGUF_T_INT64:
        case GGUF_T_FLOAT64:
            return rd_bytes(c, NULL, 8);
        case GGUF_T_STRING: {
            const uint8_t * p = NULL;
            uint32_t n = 0;
            return rd_str(c, &p, &n);
        }
        case GGUF_T_ARRAY: {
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
        default:
            return 0;
    }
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
        if (ne[d] == 0u) {
            return BM_ERR_SHAPE;
        }
        if (d > 0u) {
            if (!bm_checked_mul_u64(n_rows, ne[d], &n_rows)) {
                return BM_ERR_SHAPE;
            }
        }
    }
    uint64_t row_bytes = 0;
    switch (dtype) {
        case BM_TYPE_F32:
            if (!bm_checked_mul_u64(ne[0], 4ull, &row_bytes)) return BM_ERR_SHAPE;
            break;
        case BM_TYPE_F16:
            if (!bm_checked_mul_u64(ne[0], 2ull, &row_bytes)) return BM_ERR_SHAPE;
            break;
        case BM_TYPE_Q4_0:
            if ((ne[0] % BM_QK_32) != 0ull) return BM_ERR_SHAPE;
            if (!bm_checked_mul_u64(ne[0] / BM_QK_32, sizeof(struct bm_block_q4_0), &row_bytes)) return BM_ERR_SHAPE;
            break;
        case BM_TYPE_Q8_0:
            if ((ne[0] % BM_QK_32) != 0ull) return BM_ERR_SHAPE;
            if (!bm_checked_mul_u64(ne[0] / BM_QK_32, sizeof(struct bm_block_q8_0), &row_bytes)) return BM_ERR_SHAPE;
            break;
        case BM_TYPE_Q4_K:
            if ((ne[0] % BM_QK_K) != 0ull) return BM_ERR_SHAPE;
            if (!bm_checked_mul_u64(ne[0] / BM_QK_K, sizeof(struct bm_block_q4_K), &row_bytes)) return BM_ERR_SHAPE;
            break;
        case BM_TYPE_Q6_K:
            if ((ne[0] % BM_QK_K) != 0ull) return BM_ERR_SHAPE;
            if (!bm_checked_mul_u64(ne[0] / BM_QK_K, sizeof(struct bm_block_q6_K), &row_bytes)) return BM_ERR_SHAPE;
            break;
        default:
            return BM_ERR_TYPE;
    }
    uint64_t total = 0;
    if (!bm_checked_mul_u64(n_rows, row_bytes, &total) || total > SIZE_MAX) {
        return BM_ERR_SHAPE;
    }
    *out_bytes = (size_t)total;
    return BM_OK;
}

static int find_raw_tensor(
    const struct raw_tensor * ts,
    uint32_t n_tensors,
    const char * name,
    const struct raw_tensor ** out)
{
    size_t nl = bm_strlen(name);
    for (uint32_t i = 0; i < n_tensors; ++i) {
        if (ts[i].name_len == nl && bm_memcmp(ts[i].name, name, nl) == 0) {
            *out = &ts[i];
            return 1;
        }
    }
    return 0;
}

static int bind_tensor_1d(
    const struct raw_tensor * ts,
    uint32_t n_tensors,
    const uint8_t * data_base,
    const char * name,
    uint64_t d0,
    struct bm_tensor_view * out)
{
    const struct raw_tensor * rt = NULL;
    if (!find_raw_tensor(ts, n_tensors, name, &rt)) {
        return BM_ERR_GGUF;
    }
    if (rt->n_dims != 1u || rt->ne[0] != d0 || rt->dtype != BM_TYPE_F32) {
        return BM_ERR_SHAPE;
    }
    out->data = data_base + rt->offset;
    out->dtype = rt->dtype;
    out->n_dims = rt->n_dims;
    bm_memcpy(out->ne, rt->ne, sizeof(out->ne));
    out->nbytes = rt->nbytes;
    return BM_OK;
}

static int bind_tensor_2d(
    const struct raw_tensor * ts,
    uint32_t n_tensors,
    const uint8_t * data_base,
    const char * name,
    uint64_t d0,
    uint64_t d1,
    struct bm_tensor_view * out)
{
    const struct raw_tensor * rt = NULL;
    if (!find_raw_tensor(ts, n_tensors, name, &rt)) {
        return BM_ERR_GGUF;
    }
    if (rt->n_dims != 2u || rt->ne[0] != d0 || rt->ne[1] != d1) {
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
    if (magic != GGUF_MAGIC_U32 || version != GGUF_VERSION_3) {
        return BM_ERR_GGUF;
    }
    if (n_tensors64 == 0u || n_tensors64 > BM_MAX_TENSORS || n_kv64 > BM_MAX_KV) {
        return BM_ERR_GGUF;
    }

    const uint32_t n_tensors = (uint32_t)n_tensors64;
    const uint32_t n_kv = (uint32_t)n_kv64;

    /* Scratch temporary arrays in arena? Save used and restore after parsing metadata/tensors */
    size_t scratch_mark = a->used;
    struct raw_str * seen_keys = (struct raw_str *)bm_arena_alloc(a, (size_t)n_kv * sizeof(struct raw_str), 8);
    struct raw_tensor * raw_ts = (struct raw_tensor *)bm_arena_alloc(a, (size_t)n_tensors * sizeof(struct raw_tensor), 8);
    if (!seen_keys || !raw_ts) {
        return BM_ERR_OOM;
    }

    uint32_t alignment = 32u;
    int has_arch = 0;
    uint32_t n_vocab_from_tokens = 0;
    m->rms_eps = 1e-5f;
    m->rope_freq_base = 10000.0f;

    for (uint32_t i = 0; i < n_kv; ++i) {
        const uint8_t * kptr = NULL;
        uint32_t klen = 0;
        uint32_t vtype = 0;
        if (!rd_str(&c, &kptr, &klen) || !rd_u32(&c, &vtype)) {
            return BM_ERR_TRUNCATED;
        }
        for (uint32_t prev = 0; prev < i; ++prev) {
            if (seen_keys[prev].len == klen && bm_memcmp(seen_keys[prev].ptr, kptr, klen) == 0) {
                return BM_ERR_GGUF;
            }
        }
        seen_keys[i].ptr = kptr;
        seen_keys[i].len = klen;

        if (str_eq_c(kptr, klen, "general.architecture")) {
            const uint8_t * vp = NULL;
            uint32_t vl = 0;
            if (vtype != GGUF_T_STRING || !rd_str(&c, &vp, &vl)) return BM_ERR_GGUF;
            if (!str_eq_c(vp, vl, "llama")) return BM_ERR_TYPE;
            has_arch = 1;
        } else if (str_eq_c(kptr, klen, "general.alignment")) {
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &alignment)) return BM_ERR_GGUF;
            if (alignment == 0u || (alignment & (alignment - 1u)) != 0u || alignment > 4096u) {
                return BM_ERR_GGUF;
            }
        } else if (str_eq_c(kptr, klen, "tokenizer.ggml.tokens")) {
            if (vtype != GGUF_T_ARRAY) return BM_ERR_GGUF;
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!rd_u32(&c, &et) || !rd_u64(&c, &cnt) || et != GGUF_T_STRING || cnt > BM_MAX_ARRLEN) {
                return BM_ERR_GGUF;
            }
            n_vocab_from_tokens = (uint32_t)cnt;
            for (uint64_t j = 0; j < cnt; ++j) {
                const uint8_t * tp = NULL;
                uint32_t tl = 0;
                if (!rd_str(&c, &tp, &tl)) return BM_ERR_TRUNCATED;
            }
        } else if (str_eq_c(kptr, klen, "llama.vocab_size")) {
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &m->n_vocab)) return BM_ERR_GGUF;
        } else if (str_eq_c(kptr, klen, "llama.context_length")) {
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &m->n_ctx_train)) return BM_ERR_GGUF;
        } else if (str_eq_c(kptr, klen, "llama.embedding_length")) {
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &m->n_embd)) return BM_ERR_GGUF;
        } else if (str_eq_c(kptr, klen, "llama.feed_forward_length")) {
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &m->n_ff)) return BM_ERR_GGUF;
        } else if (str_eq_c(kptr, klen, "llama.attention.head_count")) {
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &m->n_head)) return BM_ERR_GGUF;
        } else if (str_eq_c(kptr, klen, "llama.attention.head_count_kv")) {
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &m->n_head_kv)) return BM_ERR_GGUF;
        } else if (str_eq_c(kptr, klen, "llama.block_count")) {
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &m->n_layer)) return BM_ERR_GGUF;
        } else if (str_eq_c(kptr, klen, "llama.rope.dimension_count")) {
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &m->n_rot)) return BM_ERR_GGUF;
        } else if (str_eq_c(kptr, klen, "llama.attention.layer_norm_rms_epsilon")) {
            if (vtype != GGUF_T_FLOAT32 || !rd_f32(&c, &m->rms_eps)) return BM_ERR_GGUF;
            if (!is_f32_finite(m->rms_eps) || m->rms_eps <= 0.0f) return BM_ERR_GGUF;
        } else if (str_eq_c(kptr, klen, "llama.rope.freq_base")) {
            if (vtype != GGUF_T_FLOAT32 || !rd_f32(&c, &m->rope_freq_base)) return BM_ERR_GGUF;
            if (!is_f32_finite(m->rope_freq_base) || m->rope_freq_base <= 0.0f) return BM_ERR_GGUF;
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
            if (!skip_scalar(&c, vtype, 0)) return BM_ERR_GGUF;
            return BM_ERR_TYPE;
        } else if (str_eq_c(kptr, klen, "llama.attention.key_length") ||
                   str_eq_c(kptr, klen, "llama.attention.value_length")) {
            uint32_t kv_len = 0;
            if (vtype != GGUF_T_UINT32 || !rd_u32(&c, &kv_len)) return BM_ERR_GGUF;
            if (kv_len == 0u) return BM_ERR_SHAPE;
        } else {
            if (!skip_scalar(&c, vtype, 0)) {
                return BM_ERR_GGUF;
            }
        }
    }

    if (!has_arch) {
        return BM_ERR_GGUF;
    }
    if (m->n_vocab == 0u) {
        m->n_vocab = n_vocab_from_tokens;
    }
    if (m->n_vocab == 0u || m->n_embd == 0u || m->n_ff == 0u ||
        m->n_head == 0u || m->n_head_kv == 0u || m->n_layer == 0u || m->n_ctx_train == 0u) {
        return BM_ERR_SHAPE;
    }
    if ((m->n_embd % m->n_head) != 0u || (m->n_head % m->n_head_kv) != 0u) {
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
        for (int d = 0; d < 4; ++d) rt->ne[d] = 1ull;
        if (!rd_str(&c, &rt->name, &rt->name_len) || !rd_u32(&c, &rt->n_dims)) {
            return BM_ERR_TRUNCATED;
        }
        if (rt->n_dims < 1u || rt->n_dims > 4u) {
            return BM_ERR_SHAPE;
        }
        for (uint32_t d = 0; d < rt->n_dims; ++d) {
            if (!rd_u64(&c, &rt->ne[d])) {
                return BM_ERR_TRUNCATED;
            }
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
        uint64_t abs_off = 0;
        if (!bm_checked_add_u64((uint64_t)data_off, raw_ts[i].offset, &abs_off) ||
            (abs_off & (uint64_t)align_mask) != 0ull) {
            return BM_ERR_GGUF;
        }
        uint64_t end_i = 0;
        if (!bm_checked_add_u64(raw_ts[i].offset, raw_ts[i].nbytes, &end_i) || end_i > data_len) {
            return BM_ERR_TRUNCATED;
        }
        for (uint32_t j = 0; j < i; ++j) {
            uint64_t s_i = raw_ts[i].offset;
            uint64_t e_i = s_i + raw_ts[i].nbytes;
            uint64_t s_j = raw_ts[j].offset;
            uint64_t e_j = s_j + raw_ts[j].nbytes;
            if (s_i < e_j && s_j < e_i) {
                return BM_ERR_GGUF;
            }
        }
    }

    const uint8_t * data_base = file.data + data_off;

    /* Copy layer descriptors into permanent arena after freeing scratch */
    /* First duplicate raw_ts? No, keep raw_ts until binding completes, then reset only if needed. */
    /* Actually raw_ts is small (~3 KiB); allocate layers after raw_ts is fine, or bind first. */
    m->layers = (struct bm_layer *)bm_arena_alloc(a, (size_t)m->n_layer * sizeof(struct bm_layer), 8);
    if (!m->layers) {
        a->used = scratch_mark;
        return BM_ERR_OOM;
    }

    int rc = bind_tensor_2d(raw_ts, n_tensors, data_base, "token_embd.weight", m->n_embd, m->n_vocab, &m->tok_embd);
    if (rc != BM_OK) return rc;
    rc = bind_tensor_1d(raw_ts, n_tensors, data_base, "output_norm.weight", m->n_embd, &m->output_norm);
    if (rc != BM_OK) return rc;

    const struct raw_tensor * out_rt = NULL;
    if (find_raw_tensor(raw_ts, n_tensors, "output.weight", &out_rt)) {
        rc = bind_tensor_2d(raw_ts, n_tensors, data_base, "output.weight", m->n_embd, m->n_vocab, &m->output);
        if (rc != BM_OK) return rc;
        m->tied_embeddings = 0u;
    } else {
        m->output = m->tok_embd;
        m->tied_embeddings = 1u;
    }

    const uint64_t kv_dim = (uint64_t)m->n_head_kv * (uint64_t)m->head_dim;
    const uint64_t q_dim  = (uint64_t)m->n_head * (uint64_t)m->head_dim;

    for (uint32_t l = 0; l < m->n_layer; ++l) {
        char name[64];
        struct bm_layer * ly = &m->layers[l];

        fmt_layer_tensor(name, sizeof(name), l, "attn_norm.weight");
        rc = bind_tensor_1d(raw_ts, n_tensors, data_base, name, m->n_embd, &ly->attn_norm);
        if (rc != BM_OK) return rc;

        fmt_layer_tensor(name, sizeof(name), l, "attn_q.weight");
        rc = bind_tensor_2d(raw_ts, n_tensors, data_base, name, m->n_embd, q_dim, &ly->wq);
        if (rc != BM_OK) return rc;

        fmt_layer_tensor(name, sizeof(name), l, "attn_k.weight");
        rc = bind_tensor_2d(raw_ts, n_tensors, data_base, name, m->n_embd, kv_dim, &ly->wk);
        if (rc != BM_OK) return rc;

        fmt_layer_tensor(name, sizeof(name), l, "attn_v.weight");
        rc = bind_tensor_2d(raw_ts, n_tensors, data_base, name, m->n_embd, kv_dim, &ly->wv);
        if (rc != BM_OK) return rc;

        fmt_layer_tensor(name, sizeof(name), l, "attn_output.weight");
        rc = bind_tensor_2d(raw_ts, n_tensors, data_base, name, q_dim, m->n_embd, &ly->wo);
        if (rc != BM_OK) return rc;

        fmt_layer_tensor(name, sizeof(name), l, "ffn_norm.weight");
        rc = bind_tensor_1d(raw_ts, n_tensors, data_base, name, m->n_embd, &ly->ffn_norm);
        if (rc != BM_OK) return rc;

        fmt_layer_tensor(name, sizeof(name), l, "ffn_gate.weight");
        rc = bind_tensor_2d(raw_ts, n_tensors, data_base, name, m->n_embd, m->n_ff, &ly->w_gate);
        if (rc != BM_OK) return rc;

        fmt_layer_tensor(name, sizeof(name), l, "ffn_up.weight");
        rc = bind_tensor_2d(raw_ts, n_tensors, data_base, name, m->n_embd, m->n_ff, &ly->w_up);
        if (rc != BM_OK) return rc;

        fmt_layer_tensor(name, sizeof(name), l, "ffn_down.weight");
        rc = bind_tensor_2d(raw_ts, n_tensors, data_base, name, m->n_ff, m->n_embd, &ly->w_down);
        if (rc != BM_OK) return rc;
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
    const size_t hdr_size = 56u; /* 4 magic + 4 ver + 32 sha + 4 ctx + 4 nprompt + 4 ngen + 4 nvocab */
    if (!file.data || file.size < hdr_size || !expected_sha || !out) {
        return BM_ERR_TRUNCATED;
    }
    bm_memset(out, 0, sizeof(*out));

    uint32_t magic = 0, version = 0;
    bm_memcpy(&magic, file.data + 0, 4);
    bm_memcpy(&version, file.data + 4, 4);
    if (magic != BM_RUN_MAGIC || version != BM_RUN_VERSION) {
        return BM_ERR_ARG;
    }
    bm_memcpy(out->model_sha256, file.data + 8, 32);
    if (bm_memcmp(out->model_sha256, expected_sha, 32) != 0) {
        return BM_ERR_HASH;
    }
    bm_memcpy(&out->n_ctx, file.data + 40, 4);
    bm_memcpy(&out->n_prompt, file.data + 44, 4);
    bm_memcpy(&out->n_gen, file.data + 48, 4);
    bm_memcpy(&out->n_vocab, file.data + 52, 4);

    if (out->n_ctx == 0u || out->n_ctx > max_ctx) {
        return BM_ERR_CTX;
    }
    if (out->n_vocab == 0u || out->n_vocab != expected_vocab) {
        return BM_ERR_SHAPE;
    }
    if (out->n_prompt == 0u || out->n_gen == 0u) {
        return BM_ERR_ARG;
    }
    uint64_t total_steps = (uint64_t)out->n_prompt + (uint64_t)out->n_gen - 1ull;
    if (total_steps > out->n_ctx) {
        return BM_ERR_CTX;
    }

    size_t off = hdr_size;
    size_t prompt_bytes = 0;
    size_t eog_bytes = 0;
    size_t offs_bytes = 0;
    if (!bm_checked_mul_sz(out->n_prompt, 4u, &prompt_bytes) ||
        !bm_checked_mul_sz(out->n_vocab, 1u, &eog_bytes) ||
        !bm_checked_mul_sz((size_t)out->n_vocab + 1u, 4u, &offs_bytes)) {
        return BM_ERR_SHAPE;
    }
    size_t need = 0;
    if (!bm_checked_add_sz(off, prompt_bytes, &need) ||
        !bm_checked_add_sz(need, eog_bytes, &need) ||
        !bm_checked_add_sz(need, offs_bytes, &need) ||
        need > file.size) {
        return BM_ERR_TRUNCATED;
    }

    out->prompt_ids = file.data + off;
    off += prompt_bytes;
    out->eog_table = file.data + off;
    off += eog_bytes;
    out->piece_offsets = file.data + off;
    off += offs_bytes;
    out->piece_bytes = file.data + off;

    for (uint32_t i = 0; i < out->n_prompt; ++i) {
        uint32_t tid = bm_read_le32(out->prompt_ids + (size_t)i * 4u);
        if (tid >= out->n_vocab) {
            return BM_ERR_ARG;
        }
    }

    uint32_t prev_off = bm_read_le32(out->piece_offsets);
    if (prev_off != 0u) {
        return BM_ERR_ARG;
    }
    for (uint32_t i = 1; i <= out->n_vocab; ++i) {
        uint32_t cur_off = bm_read_le32(out->piece_offsets + (size_t)i * 4u);
        if (cur_off < prev_off || cur_off > file.size - off) {
            return BM_ERR_TRUNCATED;
        }
        prev_off = cur_off;
    }
    if (off + prev_off != file.size) {
        return BM_ERR_TRUNCATED;
    }
    out->piece_bytes_len = prev_off;
    return BM_OK;
}
