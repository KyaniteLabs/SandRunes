// Native OECP-1.0 C99 ABI implementation, SHA-256 vocab fingerprint,
// llama_context L1 session engine, and POSIX AF_UNIX binary transport.

#include "oecp.h"
#include "llama-oecp-tokenizer.h"
#include "sandrune-build.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

#ifndef _WIN32
#include <cerrno>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

struct oecp_engine {
    oecp_capability_desc_t caps;
    oecp_engine_ops_t      ops;
    void                 * ctx;
    bool                   owns_ctx;
    void                 (*destroy_ctx)(void *);
};

struct oecp_session {
    oecp_engine_t * eng;
    void          * sess_ctx;
};

namespace {

static const char * const k_status_names[OECP_STATUS_COUNT] = {
    "OECP_OK",
    "OECP_ERR_UNSUPPORTED",
    "OECP_ERR_INVALID_ARG",
    "OECP_ERR_VOCAB_MISMATCH",
    "OECP_ERR_EXACTNESS_LIMIT",
    "OECP_ERR_ROLLBACK_RANGE",
    "OECP_ERR_STATE_FORMAT",
    "OECP_ERR_INTEGRITY",
    "OECP_ERR_CARRIER_MISMATCH",
    "OECP_ERR_CAPACITY",
    "OECP_ERR_BUSY",
    "OECP_ERR_INTERNAL",
};

static void put_u16_le(uint8_t * dst, uint16_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void put_u32_le(uint8_t * dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_u64_le(uint8_t * dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    }
}

static uint16_t get_u16_le(const uint8_t * src) {
    return (uint16_t)((uint16_t)src[0] | ((uint16_t)src[1] << 8));
}

static uint32_t get_u32_le(const uint8_t * src) {
    return (uint32_t)src[0] | ((uint32_t)src[1] << 8) | ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
}

static uint64_t get_u64_le(const uint8_t * src) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= ((uint64_t)src[i]) << (i * 8);
    }
    return v;
}

// Minimal standalone FIPS 180-4 SHA-256 (zero external crypto dependency).
struct sha256_ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  data[64];
    size_t   datalen;
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(sha256_ctx * ctx, const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) | (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + k[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(sha256_ctx * ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(sha256_ctx * ctx, const uint8_t * data, size_t len) {
    if (len == 0) {
        return;
    }
    if (ctx->datalen > 0) {
        const size_t take = std::min(len, 64u - ctx->datalen);
        std::memcpy(ctx->data + ctx->datalen, data, take);
        ctx->datalen += take;
        data += take;
        len -= take;
        if (ctx->datalen == 64u) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512u;
            ctx->datalen = 0;
        }
    }
    while (len >= 64u) {
        sha256_transform(ctx, data);
        ctx->bitlen += 512u;
        data += 64u;
        len -= 64u;
    }
    if (len > 0) {
        std::memcpy(ctx->data, data, len);
        ctx->datalen = len;
    }
}

static void sha256_final(sha256_ctx * ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->data[i++] = 0x80u;
    if (i > 56) {
        while (i < 64) {
            ctx->data[i++] = 0;
        }
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) {
        ctx->data[i++] = 0;
    }
    ctx->bitlen += (uint64_t)ctx->datalen * 8u;
    for (int j = 7; j >= 0; --j) {
        ctx->data[56 + (7 - j)] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xFFu);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xFFu);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xFFu);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xFFu);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xFFu);
    }
}

struct llama_oecp_state {
    llama_model   * model;
    llama_context * ctx;
    uint32_t        max_exact_width;
    uint32_t        n_vocab;
    uint64_t        vocab_fp;
    std::string     tokenizer_json;
    bool            hybrid;
    bool            session_open;
    uint32_t        max_ctx;
    uint32_t        pos;
    int64_t         snap_pos;
    std::vector<uint8_t>  snap_buf;
    size_t                snap_len;
    std::vector<uint32_t> history;
    llama_batch           scratch_batch = {};
    int32_t               scratch_batch_cap = 0;
};

static llama_batch & ensure_scratch_batch(llama_oecp_state * st, int32_t n_tokens) {
    if (st->scratch_batch_cap < n_tokens) {
        if (st->scratch_batch_cap > 0) {
            llama_batch_free(st->scratch_batch);
        }
        st->scratch_batch = llama_batch_init(n_tokens, 0, 1);
        st->scratch_batch_cap = n_tokens;
    }
    st->scratch_batch.n_tokens = n_tokens;
    return st->scratch_batch;
}

static uint32_t compute_row_metrics(const float * logits, uint32_t n_vocab, oecp_step_metrics_t * out_m, uint32_t decode_us) {
    if (!out_m) {
        uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        float m0 = -std::numeric_limits<float>::infinity();
        float m1 = m0, m2 = m0, m3 = m0;
        uint32_t i = 0;
        for (; i + 3 < n_vocab; i += 4) {
            const float v0 = logits[i + 0];
            const float v1 = logits[i + 1];
            const float v2 = logits[i + 2];
            const float v3 = logits[i + 3];
            if (std::isfinite(v0) && v0 > m0) { m0 = v0; b0 = i + 0; }
            if (std::isfinite(v1) && v1 > m1) { m1 = v1; b1 = i + 1; }
            if (std::isfinite(v2) && v2 > m2) { m2 = v2; b2 = i + 2; }
            if (std::isfinite(v3) && v3 > m3) { m3 = v3; b3 = i + 3; }
        }
        uint32_t best = b0;
        float top1 = m0;
        auto merge_lane = [&](float mv, uint32_t bv) {
            if (mv > top1 || (mv == top1 && std::isfinite(mv) && bv < best)) {
                top1 = mv;
                best = bv;
            }
        };
        merge_lane(m1, b1);
        merge_lane(m2, b2);
        merge_lane(m3, b3);
        for (; i < n_vocab; ++i) {
            const float v = logits[i];
            if (std::isfinite(v) && v > top1) {
                top1 = v;
                best = i;
            }
        }
        return best;
    }

    uint32_t best = 0;
    float top1 = -std::numeric_limits<float>::infinity();
    float top2 = -std::numeric_limits<float>::infinity();
    double sum_exp = 0.0;
    double h_acc = 0.0;
    for (uint32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            continue;
        }
        if (v > top1) {
            if (std::isfinite(top1)) {
                const double delta = (double)top1 - (double)v;
                if (delta < -40.0) {
                    sum_exp = 0.0;
                    h_acc = 0.0;
                } else {
                    const double scale = std::exp(delta);
                    h_acc = scale * (h_acc + delta * sum_exp);
                    sum_exp *= scale;
                }
            }
            top2 = top1;
            top1 = v;
            best = i;
            sum_exp += 1.0;
        } else {
            if (v > top2) {
                top2 = v;
            }
            const double diff = (double)v - (double)top1;
            if (diff >= -40.0) {
                const double e = std::exp(diff);
                sum_exp += e;
                h_acc += e * diff;
            }
        }
    }

    std::memset(out_m, 0, sizeof(*out_m));
    if (std::isfinite(top1)) {
        const double p1 = sum_exp > 0.0 ? 1.0 / sum_exp : 0.0;
        const double entropy = sum_exp > 0.0 ? std::log(sum_exp) - (h_acc / sum_exp) : 0.0;
        out_m->logit_margin = std::isfinite(top2) ? (top1 - top2) : 0.0f;
        out_m->top1_prob = (float)p1;
        out_m->entropy_nats = (float)std::max(0.0, entropy);
        out_m->valid_flags = OECP_METRICS_VALID_MARGIN | OECP_METRICS_VALID_PROB | OECP_METRICS_VALID_ENTROPY;
    } else {
        out_m->logit_margin = NAN;
        out_m->top1_prob = NAN;
        out_m->entropy_nats = NAN;
        out_m->valid_flags = 0;
    }
    out_m->decode_us = decode_us;
    return best;
}

static std::string oecp_json_escape(const char * s) {
    std::string out;
    if (!s) {
        return out;
    }
    static const char k_hex[] = "0123456789abcdef";
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(s); *p != '\0'; ++p) {
        const unsigned char c = *p;
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(k_hex[(c >> 4) & 0x0Fu]);
                    out.push_back(k_hex[c & 0x0Fu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

static oecp_status_t llama_oecp_caps_json(void * vctx, char * buf, size_t cap, size_t * out_len) {
    auto * st = static_cast<llama_oecp_state *>(vctx);
    char arch[64] = {};
    llama_model_meta_val_str(st->model, "general.architecture", arch, sizeof(arch));
    const std::string arch_esc = oecp_json_escape(arch[0] ? arch : "unknown");
    const char * rb = st->hybrid ? "checkpoint_replay" : "native_truncate";
    int n = std::snprintf(
        buf, cap,
        "{\"oecp_version\":\"1.0\",\"engine\":{\"name\":\"sandrune\",\"architecture\":\"%s\","
        "\"version\":\"%s\",\"build\":\"%s\",\"build_id\":\"%s\"},"
        "\"supported_levels\":[0,1],\"exactness\":{\"reference_mode\":true,"
        "\"greedy_batched_exact_max_width\":%u,\"rollback_exact\":%s,"
        "\"rollback_strategy\":\"%s\"},\"tokenizer\":%s}",
        arch_esc.c_str(), SANDRUNE_ENGINE_VERSION, oecp_json_escape(SANDRUNE_ENGINE_BUILD).c_str(),
        oecp_json_escape(SANDRUNE_ENGINE_BUILD).c_str(), st->max_exact_width,
        st->hybrid ? "false" : "true", rb, st->tokenizer_json.c_str());
    if (n < 0) {
        return OECP_ERR_INTERNAL;
    }
    if (out_len) {
        *out_len = (size_t)n;
    }
    return ((size_t)n < cap) ? OECP_OK : OECP_ERR_CAPACITY;
}

static oecp_status_t llama_oecp_sess_open(void * vctx, oecp_str_t, uint32_t max_ctx, uint64_t vocab_fp, uint32_t, void ** out_sess_ctx) {
    auto * st = static_cast<llama_oecp_state *>(vctx);
    if (vocab_fp != 0 && vocab_fp != st->vocab_fp) {
        return OECP_ERR_VOCAB_MISMATCH;
    }
    if (max_ctx == 0 || max_ctx > llama_n_ctx(st->ctx)) {
        return OECP_ERR_CAPACITY;
    }
    if (st->session_open) {
        return OECP_ERR_BUSY;
    }
    llama_memory_clear(llama_get_memory(st->ctx), true);
    st->session_open = true;
    st->max_ctx = max_ctx;
    st->pos = 0;
    st->snap_pos = -1;
    st->snap_len = 0;
    st->history.clear();
    *out_sess_ctx = st;
    return OECP_OK;
}

static oecp_status_t llama_oecp_sess_reset(void * vctx) {
    auto * st = static_cast<llama_oecp_state *>(vctx);
    llama_memory_clear(llama_get_memory(st->ctx), true);
    st->pos = 0;
    st->snap_pos = -1;
    st->snap_len = 0;
    st->history.clear();
    return OECP_OK;
}

static void llama_oecp_sess_close(void * vctx) {
    auto * st = static_cast<llama_oecp_state *>(vctx);
    llama_memory_clear(llama_get_memory(st->ctx), true);
    st->session_open = false;
    st->pos = 0;
    st->snap_pos = -1;
    st->snap_len = 0;
    st->history.clear();
}

static oecp_status_t llama_oecp_prefill(
    void * vctx, const uint32_t * tokens, uint32_t n_tokens,
    uint32_t pos0, uint32_t, uint32_t * out_next_token, oecp_step_metrics_t * out_metrics) {
    auto * st = static_cast<llama_oecp_state *>(vctx);
    if (!tokens || n_tokens == 0 || !out_next_token) {
        return OECP_ERR_INVALID_ARG;
    }
    if (pos0 != st->pos || n_tokens > (uint32_t)std::numeric_limits<int32_t>::max()) {
        return OECP_ERR_INVALID_ARG;
    }
    if (n_tokens > st->max_ctx || pos0 > st->max_ctx - n_tokens) {
        return OECP_ERR_CAPACITY;
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] >= st->n_vocab) {
            return OECP_ERR_INVALID_ARG;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    llama_batch & batch = ensure_scratch_batch(st, (int32_t)n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        batch.token[i] = (llama_token)tokens[i];
        batch.pos[i] = (llama_pos)(pos0 + i);
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == n_tokens) ? 1 : 0;
    }
    const int rc = llama_decode(st->ctx, batch);
    if (rc != 0) {
        return OECP_ERR_INTERNAL;
    }
    const uint32_t us = (uint32_t)std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    const float * logits = llama_get_logits_ith(st->ctx, -1);
    if (!logits) {
        return OECP_ERR_INTERNAL;
    }
    *out_next_token = compute_row_metrics(logits, st->n_vocab, out_metrics, us);
    st->pos += n_tokens;
    if (st->hybrid) {
        st->history.insert(st->history.end(), tokens, tokens + n_tokens);
    }
    return OECP_OK;
}

static void maybe_snapshot_hybrid(llama_oecp_state * st) {
    if (!st->hybrid) {
        return;
    }
    const size_t need = llama_state_seq_get_size(st->ctx, 0);
    if (need == 0) {
        return;
    }
    if (st->snap_buf.size() < need) {
        st->snap_buf.resize(need);
    }
    st->snap_len = llama_state_seq_get_data(st->ctx, st->snap_buf.data(), st->snap_buf.size(), 0);
    st->snap_pos = st->snap_len > 0 ? (int64_t)st->pos : -1;
}

static oecp_status_t llama_oecp_verify(void * vctx, const oecp_verify_req_t * req, oecp_verify_resp_t * resp) {
    auto * st = static_cast<llama_oecp_state *>(vctx);
    if (req->n_tokens > (uint32_t)std::numeric_limits<int32_t>::max()) {
        return OECP_ERR_INVALID_ARG;
    }
    if (st->pos > st->max_ctx || req->n_tokens > st->max_ctx - st->pos) {
        return OECP_ERR_CAPACITY;
    }
    for (uint32_t i = 0; i < req->n_tokens; ++i) {
        if (req->tokens[i] >= st->n_vocab) {
            return OECP_ERR_INVALID_ARG;
        }
    }
    maybe_snapshot_hybrid(st);
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t step_w = std::max<uint32_t>(1u, st->max_exact_width);
    const bool early_stop = (req->flags & OECP_VERIFY_FLAG_PREFIX) != 0;
    const llama_vocab * vocab = llama_model_get_vocab(st->model);
    uint32_t evaluated = 0;
    uint16_t eog_ord = 0;

    while (evaluated < req->n_tokens) {
        const uint32_t chunk = std::min<uint32_t>(step_w, req->n_tokens - evaluated);
        llama_batch & batch = ensure_scratch_batch(st, (int32_t)chunk);
        for (uint32_t i = 0; i < chunk; ++i) {
            batch.token[i] = (llama_token)req->tokens[evaluated + i];
            batch.pos[i] = (llama_pos)(st->pos + evaluated + i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        const int rc = llama_decode(st->ctx, batch);
        if (rc != 0) {
            // Reset state after decode failure so ctx and cursor stay consistent.
            llama_memory_clear(llama_get_memory(st->ctx), true);
            st->pos = 0;
            st->history.clear();
            st->snap_len = 0;
            st->snap_pos = -1;
            return OECP_ERR_INTERNAL;
        }
        bool mismatch = false;
        for (uint32_t i = 0; i < chunk; ++i) {
            const float * logits = llama_get_logits_ith(st->ctx, (int32_t)i);
            if (!logits) {
                return OECP_ERR_INTERNAL;
            }
            oecp_step_metrics_t * mptr = resp->metrics ? &resp->metrics[evaluated + i] : nullptr;
            const uint32_t tok = compute_row_metrics(logits, st->n_vocab, mptr, 0);
            resp->argmax_ids[evaluated + i] = tok;
            if (!eog_ord && llama_vocab_is_eog(vocab, (llama_token)tok)) {
                const uint32_t ord = evaluated + i + 1u;
                eog_ord = (uint16_t)(ord < 0xFFFFu ? ord : 0xFFFEu);
            }
            if (early_stop && (evaluated + i + 1u) < req->n_tokens && tok != req->tokens[evaluated + i + 1u]) {
                mismatch = true;
            }
        }
        evaluated += chunk;
        if (mismatch) {
            break;
        }
    }
    st->pos += evaluated;
    if (st->hybrid) {
        st->history.insert(st->history.end(), req->tokens, req->tokens + evaluated);
    }
    resp->rows_evaluated = evaluated;
    resp->eog_ordinal = eog_ord;
    resp->verify_us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    return OECP_OK;
}

static oecp_status_t llama_oecp_rewind(void * vctx, uint32_t keep_pos) {
    auto * st = static_cast<llama_oecp_state *>(vctx);
    if (keep_pos > st->pos) {
        return OECP_ERR_ROLLBACK_RANGE;
    }
    if (keep_pos == st->pos) {
        return OECP_OK;
    }
    if (!st->hybrid) {
        if (!llama_memory_seq_rm(llama_get_memory(st->ctx), 0, (llama_pos)keep_pos, -1)) {
            return OECP_ERR_ROLLBACK_RANGE;
        }
        st->pos = keep_pos;
        if (st->history.size() > keep_pos) {
            st->history.resize(keep_pos);
        }
        return OECP_OK;
    }
    if (st->snap_pos < 0 || st->snap_len == 0 || (int64_t)keep_pos < st->snap_pos) {
        return OECP_ERR_ROLLBACK_RANGE;
    }
    if (llama_state_seq_set_data(st->ctx, st->snap_buf.data(), st->snap_len, 0) == 0) {
        return OECP_ERR_INTERNAL;
    }
    const uint32_t base = (uint32_t)st->snap_pos;
    if (keep_pos > base) {
        const uint32_t replay_n = keep_pos - base;
        if (base + replay_n > st->history.size()) {
            return OECP_ERR_ROLLBACK_RANGE;
        }
        llama_batch & batch = ensure_scratch_batch(st, (int32_t)replay_n);
        for (uint32_t i = 0; i < replay_n; ++i) {
            batch.token[i] = (llama_token)st->history[base + i];
            batch.pos[i] = (llama_pos)(base + i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 0;
        }
        const int rc = llama_decode(st->ctx, batch);
        if (rc != 0) {
            // Reset state after partial snapshot replay failure so ctx and cursor stay consistent.
            llama_memory_clear(llama_get_memory(st->ctx), true);
            st->pos = 0;
            st->history.clear();
            st->snap_len = 0;
            st->snap_pos = -1;
            return OECP_ERR_INTERNAL;
        }
    }
    st->pos = keep_pos;
    st->snap_pos = -1;
    if (st->history.size() > keep_pos) {
        st->history.resize(keep_pos);
    }
    return OECP_OK;
}

static oecp_status_t llama_oecp_managed(void * vctx, const oecp_managed_req_t * req, oecp_managed_resp_t * resp) {
    auto * st = static_cast<llama_oecp_state *>(vctx);
    uint32_t next_tok = 0;
    const auto t0 = std::chrono::steady_clock::now();
    oecp_status_t rc = llama_oecp_prefill(
        vctx, &req->anchor_token, 1, st->pos, 0, &next_tok,
        (req->flags & OECP_MANAGED_FLAG_WANT_METRICS) ? &resp->metrics : nullptr);
    if (rc != OECP_OK) {
        return rc;
    }
    resp->emitted_tokens[0] = next_tok;
    resp->n_emitted = 1;
    resp->offered = 0;
    resp->accepted = 0;
    resp->verify_rows = 1;
    resp->eog_ordinal = llama_vocab_is_eog(llama_model_get_vocab(st->model), (llama_token)next_tok) ? 1u : 0u;
    resp->draft_us = 0;
    resp->verify_us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    resp->commit_us = 0;
    return OECP_OK;
}

static void llama_oecp_destroy_state(void * vctx) {
    auto * st = static_cast<llama_oecp_state *>(vctx);
    if (st) {
        if (st->scratch_batch_cap > 0) {
            llama_batch_free(st->scratch_batch);
        }
        delete st;
    }
}

#ifndef _WIN32
static bool read_all(int fd, uint8_t * dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::recv(fd, dst + got, n - got, 0);
        if (r > 0) {
            got += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

static oecp_status_t send_uds_frame(int fd, uint16_t opcode, uint64_t req_id, uint32_t status, const uint8_t * payload, uint32_t len) {
    oecp_uds_frame_header_t hdr = { OECP_WIRE_MAGIC, OECP_ABI_VERSION, opcode, req_id, status, len };
    uint8_t raw[OECP_UDS_HEADER_SIZE];
    oecp_status_t rc = oecp_uds_header_encode(&hdr, raw);
    if (rc != OECP_OK) {
        return rc;
    }
#ifdef MSG_NOSIGNAL
    const int send_flags = MSG_NOSIGNAL;
#else
    const int send_flags = 0;
#endif
    struct iovec iov[2];
    iov[0].iov_base = raw;
    iov[0].iov_len = sizeof(raw);
    int iov_cnt = 1;
    if (len > 0) {
        iov[1].iov_base = const_cast<uint8_t *>(payload);
        iov[1].iov_len = len;
        iov_cnt = 2;
    }
    int idx = 0;
    while (idx < iov_cnt) {
        struct msghdr msg = {};
        msg.msg_iov = &iov[idx];
        msg.msg_iovlen = (size_t)(iov_cnt - idx);
        const ssize_t w = ::sendmsg(fd, &msg, send_flags);
        if (w > 0) {
            size_t rem = (size_t)w;
            while (idx < iov_cnt && rem >= iov[idx].iov_len) {
                rem -= iov[idx].iov_len;
                ++idx;
            }
            if (idx < iov_cnt && rem > 0) {
                iov[idx].iov_base = static_cast<uint8_t *>(iov[idx].iov_base) + rem;
                iov[idx].iov_len -= rem;
            }
        } else if (w < 0 && errno == EINTR) {
            continue;
        } else {
            return OECP_ERR_INTERNAL;
        }
    }
    return OECP_OK;
}
#endif

} // namespace

uint32_t oecp_abi_version(void) {
    return OECP_ABI_VERSION;
}

bool oecp_status_is_valid(int32_t code) {
    return code >= 0 && code < (int32_t)OECP_STATUS_COUNT;
}

const char * oecp_status_name(oecp_status_t status) {
    return oecp_status_is_valid((int32_t)status) ? k_status_names[(int32_t)status] : "OECP_ERR_UNKNOWN";
}

oecp_status_t oecp_status_from_name(const char * name, oecp_status_t * out_status) {
    if (!name || !out_status) {
        return OECP_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0; i < OECP_STATUS_COUNT; ++i) {
        if (std::strcmp(name, k_status_names[i]) == 0) {
            *out_status = (oecp_status_t)i;
            return OECP_OK;
        }
    }
    return OECP_ERR_INVALID_ARG;
}

oecp_status_t oecp_validate_capability_desc(const oecp_capability_desc_t * caps) {
    if (!caps || caps->size < sizeof(oecp_capability_desc_t)) {
        return OECP_ERR_INVALID_ARG;
    }
    if (caps->abi_version != OECP_ABI_VERSION || caps->greedy_batched_exact_max_width == 0) {
        return OECP_ERR_INVALID_ARG;
    }
    return OECP_OK;
}

oecp_status_t oecp_validate_transport_desc(const oecp_transport_desc_t * desc) {
    if (!desc || desc->size < sizeof(oecp_transport_desc_t)) {
        return OECP_ERR_INVALID_ARG;
    }
    if (desc->supported && desc->max_payload_bytes == 0) {
        return OECP_ERR_INVALID_ARG;
    }
    return OECP_OK;
}

oecp_status_t oecp_validate_verify_req(const oecp_verify_req_t * req, uint32_t max_exact_width) {
    if (!req || req->size < sizeof(oecp_verify_req_t) || !req->tokens || req->n_tokens == 0) {
        return OECP_ERR_INVALID_ARG;
    }
    if (max_exact_width > 0 && req->n_tokens > max_exact_width && !(req->flags & OECP_VERIFY_FLAG_ALLOW_INEXACT)) {
        return OECP_ERR_EXACTNESS_LIMIT;
    }
    return OECP_OK;
}

oecp_status_t oecp_validate_verify_resp(const oecp_verify_resp_t * resp, uint32_t n_tokens) {
    if (!resp || resp->size < sizeof(oecp_verify_resp_t) || !resp->argmax_ids) {
        return OECP_ERR_INVALID_ARG;
    }
    if (resp->rows_evaluated > n_tokens) {
        return OECP_ERR_INTERNAL;
    }
    return OECP_OK;
}

oecp_status_t oecp_validate_managed_req(const oecp_managed_req_t * req) {
    if (!req || req->size < sizeof(oecp_managed_req_t)) {
        return OECP_ERR_INVALID_ARG;
    }
    return OECP_OK;
}

oecp_status_t oecp_validate_managed_resp(const oecp_managed_resp_t * resp, uint32_t max_k) {
    if (!resp || resp->size < sizeof(oecp_managed_resp_t) || !resp->emitted_tokens) {
        return OECP_ERR_INVALID_ARG;
    }
    if (resp->offered > max_k || resp->accepted > resp->offered || resp->n_emitted != resp->accepted + 1u) {
        return OECP_ERR_INTERNAL;
    }
    return OECP_OK;
}

oecp_status_t oecp_uds_header_encode(const oecp_uds_frame_header_t * hdr, uint8_t out_buf[OECP_UDS_HEADER_SIZE]) {
    if (!hdr || !out_buf) {
        return OECP_ERR_INVALID_ARG;
    }
    if (hdr->payload_len > OECP_UDS_MAX_PAYLOAD) {
        return OECP_ERR_CAPACITY;
    }
    put_u32_le(out_buf + 0, hdr->magic);
    put_u16_le(out_buf + 4, hdr->version);
    put_u16_le(out_buf + 6, hdr->opcode);
    put_u64_le(out_buf + 8, hdr->req_id);
    put_u32_le(out_buf + 16, hdr->status_or_flags);
    put_u32_le(out_buf + 20, hdr->payload_len);
    return OECP_OK;
}

oecp_status_t oecp_uds_header_decode(const uint8_t in_buf[OECP_UDS_HEADER_SIZE], uint32_t max_payload, oecp_uds_frame_header_t * out_hdr) {
    if (!in_buf || !out_hdr) {
        return OECP_ERR_INVALID_ARG;
    }
    const uint32_t magic = get_u32_le(in_buf + 0);
    const uint16_t version = get_u16_le(in_buf + 4);
    const uint16_t opcode = get_u16_le(in_buf + 6);
    const uint64_t req_id = get_u64_le(in_buf + 8);
    const uint32_t sof = get_u32_le(in_buf + 16);
    const uint32_t plen = get_u32_le(in_buf + 20);
    if (magic != OECP_WIRE_MAGIC) {
        return OECP_ERR_INTEGRITY;
    }
    if (version != OECP_ABI_VERSION) {
        return OECP_ERR_STATE_FORMAT;
    }
    if (plen > max_payload) {
        return OECP_ERR_CAPACITY;
    }
    out_hdr->magic = magic;
    out_hdr->version = version;
    out_hdr->opcode = opcode;
    out_hdr->req_id = req_id;
    out_hdr->status_or_flags = sof;
    out_hdr->payload_len = plen;
    return OECP_OK;
}

#if !(defined(__aarch64__) && defined(__ARM_FEATURE_CRC32))
constexpr std::array<uint32_t, 256> make_crc32_lut() {
    std::array<uint32_t, 256> lut{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = (uint32_t)-(int32_t)(c & 1u);
            c = (c >> 1) ^ (0xEDB88320u & mask);
        }
        lut[i] = c;
    }
    return lut;
}
#endif

uint32_t oecp_crc32(uint32_t init_crc, const uint8_t * data, size_t len) {
    if (!data || len == 0) {
        return init_crc;
    }
    uint32_t crc = init_crc ^ 0xFFFFFFFFu;
    size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    // Use IEEE 802.3 CRC-32 instructions (__crc32d/__crc32b), not Castagnoli (__crc32c*).
    for (; i + 8u <= len; i += 8u) {
        uint64_t chunk = 0;
        std::memcpy(&chunk, data + i, sizeof(chunk));
        crc = __crc32d(crc, chunk);
    }
    for (; i < len; ++i) {
        crc = __crc32b(crc, data[i]);
    }
#else
    static constexpr auto k_lut = make_crc32_lut();
    for (; i < len; ++i) {
        crc = k_lut[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
#endif
    return crc ^ 0xFFFFFFFFu;
}

uint64_t oecp_vocab_fingerprint_v1(
    uint32_t vocab_size,
    const uint32_t * eos_ids, size_t n_eos,
    const uint32_t * probe_ids, size_t n_probe) {
    std::vector<uint32_t> sorted_eos;
    if (eos_ids && n_eos > 0) {
        sorted_eos.assign(eos_ids, eos_ids + n_eos);
        std::sort(sorted_eos.begin(), sorted_eos.end());
    }
    sha256_ctx ctx;
    sha256_init(&ctx);
    uint8_t tmp[4];
    put_u32_le(tmp, vocab_size);
    sha256_update(&ctx, tmp, 4);
    put_u32_le(tmp, (uint32_t)sorted_eos.size());
    sha256_update(&ctx, tmp, 4);
    for (uint32_t e : sorted_eos) {
        put_u32_le(tmp, e);
        sha256_update(&ctx, tmp, 4);
    }
    put_u32_le(tmp, (uint32_t)(probe_ids ? n_probe : 0));
    sha256_update(&ctx, tmp, 4);
    if (probe_ids) {
        for (size_t i = 0; i < n_probe; ++i) {
            put_u32_le(tmp, probe_ids[i]);
            sha256_update(&ctx, tmp, 4);
        }
    }
    uint8_t digest[32];
    sha256_final(&ctx, digest);
    return get_u64_le(digest);
}

oecp_status_t oecp_engine_create(
    const oecp_capability_desc_t * caps,
    const oecp_engine_ops_t * ops,
    void * ctx,
    oecp_engine_t ** out_eng) {
    if (!caps || !ops || !out_eng || ops->size < sizeof(oecp_engine_ops_t)) {
        return OECP_ERR_INVALID_ARG;
    }
    oecp_status_t rc = oecp_validate_capability_desc(caps);
    if (rc != OECP_OK) {
        return rc;
    }
    auto * eng = new (std::nothrow) oecp_engine();
    if (!eng) {
        return OECP_ERR_CAPACITY;
    }
    eng->caps = *caps;
    eng->ops = *ops;
    eng->ctx = ctx;
    eng->owns_ctx = false;
    eng->destroy_ctx = nullptr;
    *out_eng = eng;
    return OECP_OK;
}

void oecp_engine_destroy(oecp_engine_t * eng) {
    if (!eng) {
        return;
    }
    if (eng->owns_ctx && eng->destroy_ctx && eng->ctx) {
        eng->destroy_ctx(eng->ctx);
    }
    delete eng;
}

oecp_status_t oecp_get_capabilities_json(const oecp_engine_t * eng, char * buf, size_t cap, size_t * out_len) {
    if (!eng || !buf) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!eng->ops.get_capabilities_json) {
        return OECP_ERR_UNSUPPORTED;
    }
    return eng->ops.get_capabilities_json(eng->ctx, buf, cap, out_len);
}

oecp_status_t oecp_session_open(
    oecp_engine_t * eng, oecp_str_t model_id, uint32_t max_ctx,
    uint64_t vocab_fp, uint32_t flags, oecp_session_t ** out_sid) {
    if (!eng || !out_sid) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!eng->ops.session_open) {
        return OECP_ERR_UNSUPPORTED;
    }
    void * sess_ctx = nullptr;
    oecp_status_t rc = eng->ops.session_open(eng->ctx, model_id, max_ctx, vocab_fp, flags, &sess_ctx);
    if (rc != OECP_OK) {
        return rc;
    }
    auto * sid = new (std::nothrow) oecp_session{ eng, sess_ctx };
    if (!sid) {
        if (eng->ops.session_close) {
            eng->ops.session_close(sess_ctx);
        }
        return OECP_ERR_CAPACITY;
    }
    *out_sid = sid;
    return OECP_OK;
}

oecp_status_t oecp_session_reset(oecp_session_t * sid) {
    if (!sid || !sid->eng) {
        return OECP_ERR_INVALID_ARG;
    }
    return sid->eng->ops.session_reset ? sid->eng->ops.session_reset(sid->sess_ctx) : OECP_ERR_UNSUPPORTED;
}

void oecp_session_close(oecp_session_t * sid) {
    if (!sid) {
        return;
    }
    if (sid->eng && sid->eng->ops.session_close) {
        sid->eng->ops.session_close(sid->sess_ctx);
    }
    delete sid;
}

oecp_status_t oecp_prefill(
    oecp_session_t * sid, const uint32_t * tokens, uint32_t n_tokens,
    uint32_t pos0, uint32_t flags, uint32_t * out_next_token, oecp_step_metrics_t * out_metrics) {
    if (!sid || !sid->eng) {
        return OECP_ERR_INVALID_ARG;
    }
    return sid->eng->ops.prefill
        ? sid->eng->ops.prefill(sid->sess_ctx, tokens, n_tokens, pos0, flags, out_next_token, out_metrics)
        : OECP_ERR_UNSUPPORTED;
}

oecp_status_t oecp_verify_batch(oecp_session_t * sid, const oecp_verify_req_t * req, oecp_verify_resp_t * resp) {
    if (!sid || !sid->eng) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!sid->eng->ops.verify_batch) {
        return OECP_ERR_UNSUPPORTED;
    }
    oecp_status_t rc = oecp_validate_verify_req(req, sid->eng->caps.greedy_batched_exact_max_width);
    if (rc != OECP_OK) {
        return rc;
    }
    if (!resp || resp->size < sizeof(oecp_verify_resp_t) || !resp->argmax_ids) {
        return OECP_ERR_INVALID_ARG;
    }
    rc = sid->eng->ops.verify_batch(sid->sess_ctx, req, resp);
    if (rc != OECP_OK) {
        return rc;
    }
    return oecp_validate_verify_resp(resp, req->n_tokens);
}

oecp_status_t oecp_commit_rewind(oecp_session_t * sid, uint32_t keep_pos) {
    if (!sid || !sid->eng) {
        return OECP_ERR_INVALID_ARG;
    }
    return sid->eng->ops.commit_rewind
        ? sid->eng->ops.commit_rewind(sid->sess_ctx, keep_pos)
        : OECP_ERR_UNSUPPORTED;
}

oecp_status_t oecp_managed_round(oecp_session_t * sid, const oecp_managed_req_t * req, oecp_managed_resp_t * resp) {
    if (!sid || !sid->eng) {
        return OECP_ERR_INVALID_ARG;
    }
    if (!sid->eng->ops.managed_round) {
        return OECP_ERR_UNSUPPORTED;
    }
    oecp_status_t rc = oecp_validate_managed_req(req);
    if (rc != OECP_OK) {
        return rc;
    }
    if (!resp || resp->size < sizeof(oecp_managed_resp_t) || !resp->emitted_tokens) {
        return OECP_ERR_INVALID_ARG;
    }
    rc = sid->eng->ops.managed_round(sid->sess_ctx, req, resp);
    if (rc != OECP_OK) {
        return rc;
    }
    return oecp_validate_managed_resp(resp, req->max_k);
}

oecp_status_t llama_oecp_engine_create(
    llama_model * model,
    llama_context * ctx,
    uint32_t max_exact_width,
    oecp_engine_t ** out_eng) {
    if (!model || !ctx || !out_eng || max_exact_width == 0) {
        return OECP_ERR_INVALID_ARG;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!vocab) {
        return OECP_ERR_INVALID_ARG;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        return OECP_ERR_INVALID_ARG;
    }
    llama_oecp_tokenizer tokenizer;
    if (!tokenizer.init(vocab)) {
        return OECP_ERR_INVALID_ARG;
    }
    auto * st = new (std::nothrow) llama_oecp_state();
    if (!st) {
        return OECP_ERR_CAPACITY;
    }
    st->model = model;
    st->ctx = ctx;
    st->max_exact_width = max_exact_width;
    st->n_vocab = (uint32_t)n_vocab;
    st->vocab_fp = tokenizer.fingerprint;
    auto ids = [](const std::vector<uint32_t> & values) {
        std::string result = "[";
        for (auto v : values) {
            if (result.size() > 1) {
                result += ',';
            }
            result += std::to_string(v);
        }
        return result + "]";
    };
    st->tokenizer_json = "{\"probe_version\":1,\"vocab_size\":" + std::to_string(st->n_vocab) +
            ",\"eos_token_ids\":" + ids(tokenizer.eos) + ",\"probe_token_ids\":" + ids(tokenizer.probe) +
            ",\"vocab_fingerprint\":\"" + tokenizer.hex + "\"}";
    st->hybrid = llama_model_is_hybrid(model) || llama_model_is_recurrent(model);
    st->session_open = false;
    st->max_ctx = llama_n_ctx(ctx);
    st->pos = 0;
    st->snap_pos = -1;
    st->snap_len = 0;

    oecp_capability_desc_t caps = {};
    caps.size = sizeof(caps);
    caps.abi_version = OECP_ABI_VERSION;
    caps.supported_levels_mask = OECP_LEVEL_0_BIT | OECP_LEVEL_1_BIT;
    caps.greedy_batched_exact_max_width = max_exact_width;
    caps.rollback_strategy = st->hybrid ? OECP_ROLLBACK_CHECKPOINT_REPLAY : OECP_ROLLBACK_NATIVE_TRUNCATE;
    caps.rollback_max_depth = st->hybrid ? 0 : -1;
    caps.vocab_size = st->n_vocab;
    caps.vocab_fingerprint = st->vocab_fp;
    caps.reference_mode = true;
    caps.rollback_exact = !st->hybrid;

    oecp_engine_ops_t ops = {};
    ops.size = sizeof(ops);
    ops.get_capabilities_json = llama_oecp_caps_json;
    ops.session_open = llama_oecp_sess_open;
    ops.session_reset = llama_oecp_sess_reset;
    ops.session_close = llama_oecp_sess_close;
    ops.prefill = llama_oecp_prefill;
    ops.verify_batch = llama_oecp_verify;
    ops.commit_rewind = llama_oecp_rewind;
    ops.managed_round = llama_oecp_managed;

    oecp_status_t rc = oecp_engine_create(&caps, &ops, st, out_eng);
    if (rc != OECP_OK) {
        delete st;
        return rc;
    }
    (*out_eng)->owns_ctx = true;
    (*out_eng)->destroy_ctx = llama_oecp_destroy_state;
    return OECP_OK;
}

oecp_status_t llama_oecp_uds_handle_client_fd(oecp_engine_t * eng, int client_fd) {
#ifdef _WIN32
    (void)eng;
    (void)client_fd;
    return OECP_ERR_UNSUPPORTED;
#else
    if (!eng || client_fd < 0) {
        return OECP_ERR_INVALID_ARG;
    }
#ifdef SO_NOSIGPIPE
    {
        int one = 1;
        (void)::setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    }
#endif
    oecp_session_t * sess = nullptr;
    std::vector<uint8_t> payload;
    std::vector<uint8_t> reply;
    std::vector<uint32_t> toks;
    std::vector<uint32_t> out_ids;
    for (;;) {
        uint8_t raw_hdr[OECP_UDS_HEADER_SIZE];
        if (!read_all(client_fd, raw_hdr, sizeof(raw_hdr))) {
            break;
        }
        oecp_uds_frame_header_t hdr = {};
        oecp_status_t dec = oecp_uds_header_decode(raw_hdr, OECP_UDS_MAX_PAYLOAD, &hdr);
        if (dec != OECP_OK) {
            (void)send_uds_frame(client_fd, hdr.opcode, hdr.req_id, (uint32_t)dec, nullptr, 0);
            break;
        }
        payload.resize(hdr.payload_len);
        if (hdr.payload_len > 0 && !read_all(client_fd, payload.data(), hdr.payload_len)) {
            break;
        }
        reply.clear();
        oecp_status_t st = OECP_OK;
        switch (hdr.opcode) {
            case OECP_UDS_OP_PING:
                break;
            case OECP_UDS_OP_GET_CAPABILITIES: {
                reply.resize(4096);
                size_t out_n = 0;
                st = oecp_get_capabilities_json(eng, reinterpret_cast<char *>(reply.data()), reply.size(), &out_n);
                reply.resize(st == OECP_OK ? out_n : 0);
                break;
            }
            case OECP_UDS_OP_SESSION_OPEN: {
                if (hdr.payload_len < 16) {
                    st = OECP_ERR_INVALID_ARG;
                    break;
                }
                const uint32_t max_ctx = get_u32_le(payload.data());
                const uint32_t flags = get_u32_le(payload.data() + 4);
                const uint64_t fp = get_u64_le(payload.data() + 8);
                if (sess) {
                    st = OECP_ERR_BUSY;
                    break;
                }
                oecp_str_t mid = { "", 0 };
                st = oecp_session_open(eng, mid, max_ctx, fp, flags, &sess);
                break;
            }
            case OECP_UDS_OP_SESSION_RESET:
                st = sess ? oecp_session_reset(sess) : OECP_ERR_INVALID_ARG;
                break;
            case OECP_UDS_OP_SESSION_CLOSE:
                oecp_session_close(sess);
                sess = nullptr;
                break;
            case OECP_UDS_OP_PREFILL: {
                if (!sess || hdr.payload_len < 8 || ((hdr.payload_len - 8) % 4) != 0) {
                    st = OECP_ERR_INVALID_ARG;
                    break;
                }
                const uint32_t pos0 = get_u32_le(payload.data());
                const uint32_t n_tok = get_u32_le(payload.data() + 4);
                if ((size_t)n_tok * 4u != hdr.payload_len - 8u || n_tok == 0) {
                    st = OECP_ERR_INVALID_ARG;
                    break;
                }
                toks.resize(n_tok);
                for (uint32_t i = 0; i < n_tok; ++i) {
                    toks[i] = get_u32_le(payload.data() + 8u + (size_t)i * 4u);
                }
                uint32_t next_tok = 0;
                st = oecp_prefill(sess, toks.data(), n_tok, pos0, hdr.status_or_flags, &next_tok, nullptr);
                if (st == OECP_OK) {
                    reply.resize(4);
                    put_u32_le(reply.data(), next_tok);
                }
                break;
            }
            case OECP_UDS_OP_VERIFY_BATCH: {
                if (!sess || hdr.payload_len < 4 || ((hdr.payload_len - 4) % 4) != 0) {
                    st = OECP_ERR_INVALID_ARG;
                    break;
                }
                const uint32_t n_tok = get_u32_le(payload.data());
                if ((size_t)n_tok * 4u != hdr.payload_len - 4u || n_tok == 0) {
                    st = OECP_ERR_INVALID_ARG;
                    break;
                }
                constexpr uint32_t k_max_verify_batch_tok = (OECP_UDS_MAX_PAYLOAD - 8u) / 4u;
                if (n_tok > k_max_verify_batch_tok) {
                    st = OECP_ERR_CAPACITY;
                    break;
                }
                toks.resize(n_tok);
                out_ids.resize(n_tok);
                for (uint32_t i = 0; i < n_tok; ++i) {
                    toks[i] = get_u32_le(payload.data() + 4u + (size_t)i * 4u);
                }
                oecp_verify_req_t vreq = { sizeof(vreq), toks.data(), n_tok, hdr.status_or_flags, 0 };
                oecp_verify_resp_t vresp = {};
                vresp.size = sizeof(vresp);
                vresp.argmax_ids = out_ids.data();
                st = oecp_verify_batch(sess, &vreq, &vresp);
                if (st == OECP_OK) {
                    reply.resize(8u + (size_t)vresp.rows_evaluated * 4u);
                    put_u32_le(reply.data(), vresp.rows_evaluated);
                    put_u16_le(reply.data() + 4, vresp.eog_ordinal);
                    put_u16_le(reply.data() + 6, 0);
                    for (uint32_t i = 0; i < vresp.rows_evaluated; ++i) {
                        put_u32_le(reply.data() + 8u + (size_t)i * 4u, out_ids[i]);
                    }
                }
                break;
            }
            case OECP_UDS_OP_COMMIT_REWIND: {
                if (!sess || hdr.payload_len != 4) {
                    st = OECP_ERR_INVALID_ARG;
                    break;
                }
                st = oecp_commit_rewind(sess, get_u32_le(payload.data()));
                break;
            }
            case OECP_UDS_OP_MANAGED_ROUND: {
                if (!sess || hdr.payload_len != 8) {
                    st = OECP_ERR_INVALID_ARG;
                    break;
                }
                const uint32_t anchor = get_u32_le(payload.data());
                const uint32_t max_k = get_u32_le(payload.data() + 4);
                if (max_k > (OECP_UDS_MAX_PAYLOAD / 4u) - 8u) {
                    st = OECP_ERR_CAPACITY;
                    break;
                }
                out_ids.resize((size_t)max_k + 1u);
                oecp_managed_req_t mreq = { sizeof(mreq), anchor, max_k, hdr.status_or_flags };
                oecp_managed_resp_t mresp = {};
                mresp.size = sizeof(mresp);
                mresp.emitted_tokens = out_ids.data();
                st = oecp_managed_round(sess, &mreq, &mresp);
                if (st == OECP_OK) {
                    reply.resize(16u + (size_t)mresp.n_emitted * 4u);
                    put_u32_le(reply.data() + 0, mresp.n_emitted);
                    put_u32_le(reply.data() + 4, mresp.offered);
                    put_u32_le(reply.data() + 8, mresp.accepted);
                    put_u16_le(reply.data() + 12, mresp.eog_ordinal);
                    put_u16_le(reply.data() + 14, 0);
                    for (uint32_t i = 0; i < mresp.n_emitted; ++i) {
                        put_u32_le(reply.data() + 16u + (size_t)i * 4u, out_ids[i]);
                    }
                }
                break;
            }
            default:
                st = OECP_ERR_UNSUPPORTED;
                break;
        }
        if (send_uds_frame(client_fd, hdr.opcode, hdr.req_id, (uint32_t)st, reply.data(), (uint32_t)reply.size()) != OECP_OK) {
            break;
        }
    }
    oecp_session_close(sess);
    return OECP_OK;
#endif
}
