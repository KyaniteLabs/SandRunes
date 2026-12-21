#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

// KV-07: DeepSeek-style Multi-Head Latent Attention (MLA) absorbed projection
// and quantized latent-cache planner.
//
// Header-only C++17, zero external dependencies, strictly ASCII, no runtime assert macros.
//
// Tensor layouts (row-major):
//   q_nope      : [n_heads, d_k]
//   w_uk        : [n_heads, d_k, d_c]   (k_nope[h] = W_UK[h] @ c_kv[t])
//   w_uv        : [n_heads, d_v, d_c]   (v[h]      = W_UV[h] @ c_kv[t])
//   c_kv        : [seq_len, d_c]        (compressed KV latent cache)
//   q_rope      : [n_heads, d_r]        (optional; empty when d_r == 0)
//   k_rope      : [seq_len, d_r]        (optional; shared decoupled RoPE key)
//   q_absorbed  : [n_heads, d_c]        (q_nope[h] @ W_UK[h] == W_UK[h]^T @ q_nope[h])
//   scores      : [n_heads, seq_len]
//   probs       : [n_heads, seq_len]
//   attn_latent : [n_heads, d_c]        (sum_t probs[h, t] * c_kv[t])
//   output      : [n_heads, d_v]        (W_UV[h] @ attn_latent[h])
//
// Memory planner baseline:
//   Standard MHA caches F16 K and V of shape [seq_len, n_heads, d_k + d_v]
//   (conservative baseline excluding decoupled d_r from K).
//   F16 MLA caches F16 c_kv[d_c] + F16 k_rope[d_r] per token.
//   Q8 MLA caches Q8_0 block-quantized c_kv[d_c] (32 values + 2 B fp16 scale
//   per 34 B block) + unquantized F16 k_rope[d_r] per token to protect RoPE phase.

namespace server_mla_latent {

static constexpr size_t MLA_Q8_0_BLOCK_SIZE  = 32;
static constexpr size_t MLA_Q8_0_BLOCK_BYTES = sizeof(uint16_t) + MLA_Q8_0_BLOCK_SIZE * sizeof(int8_t);

struct mla_q8_0_block {
    uint16_t d = 0; // IEEE-754 binary16 scale factor
    int8_t   qs[MLA_Q8_0_BLOCK_SIZE] = {};
};

static_assert(sizeof(mla_q8_0_block) == MLA_Q8_0_BLOCK_BYTES,
              "mla_q8_0_block must be 34 packed bytes");

struct mla_dims {
    size_t n_heads = 0;
    size_t d_k     = 0;
    size_t d_v     = 0;
    size_t d_c     = 0;
    size_t d_r     = 0;
    size_t seq_len = 0;
};

struct mla_kv_plan {
    bool        valid                  = false;
    std::string error;
    uint64_t    mha_bytes_per_token    = 0;
    uint64_t    mla_f16_bytes_per_token = 0;
    uint64_t    mla_q8_bytes_per_token = 0;
    uint64_t    mha_bytes              = 0;
    uint64_t    mla_f16_bytes          = 0;
    uint64_t    mla_q8_bytes           = 0;
    uint64_t    selected_mla_bytes     = 0;
    uint64_t    bytes_saved            = 0;
    int         latent_bits            = 0;
    double      f16_compression_ratio  = 0.0;
    double      q8_compression_ratio   = 0.0;
    double      compression_ratio      = 0.0;
    double      savings_fraction       = 0.0;
};

struct mla_quantized_kv_cache {
    size_t                      seq_len          = 0;
    size_t                      d_c              = 0;
    size_t                      d_r              = 0;
    size_t                      blocks_per_token = 0;
    bool                        rope_is_f32      = false;
    std::vector<mla_q8_0_block> c_kv_q8;    // [seq_len * blocks_per_token]
    std::vector<uint16_t>       k_rope_f16; // [seq_len * d_r] when !rope_is_f32
    std::vector<float>          k_rope_f32; // [seq_len * d_r] when rope_is_f32

    size_t total_bytes() const {
        const size_t c_bytes = c_kv_q8.size() * MLA_Q8_0_BLOCK_BYTES;
        const size_t r_bytes = rope_is_f32
            ? k_rope_f32.size() * sizeof(float)
            : k_rope_f16.size() * sizeof(uint16_t);
        return c_bytes + r_bytes;
    }
};

template <typename T>
struct mla_absorbed_result {
    static_assert(std::is_floating_point<T>::value, "T must be floating-point");
    bool           valid = false;
    std::string    error;
    std::vector<T> q_absorbed;  // [n_heads, d_c]
    std::vector<T> scores;      // [n_heads, seq_len]
    std::vector<T> probs;       // [n_heads, seq_len]
    std::vector<T> attn_latent; // [n_heads, d_c]
    std::vector<T> output;      // [n_heads, d_v]
};

template <typename T>
struct mla_equivalence_report {
    static_assert(std::is_floating_point<T>::value, "T must be floating-point");
    bool        valid              = false;
    std::string error;
    double      max_score_abs_err  = 0.0;
    double      max_output_abs_err = 0.0;
    double      max_abs_err        = 0.0;
    double      relative_mse       = 0.0;
};

namespace detail {

inline void set_err(std::string * err, const char * msg) {
    if (err != nullptr) {
        *err = msg;
    }
}

inline bool checked_mul_size(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool fp16_is_finite(uint16_t h) {
    return ((h >> 10) & 0x1Fu) != 0x1Fu;
}

// IEEE-754 binary32 -> binary16, round-to-nearest-even.
inline uint16_t f32_to_fp16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp  = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u); // Inf
        }
        return static_cast<uint16_t>(sign | 0x7E00u); // quiet NaN
    }

    if (exp > 142u) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> Inf
    }

    if (exp >= 113u) {
        uint32_t exp16  = exp - 112u;
        uint32_t mant16 = mant >> 13;
        const uint32_t round_bit = mant & 0x1000u;
        const uint32_t sticky    = mant & 0x0FFFu;
        if (round_bit != 0u && (sticky != 0u || (mant16 & 1u) != 0u)) {
            ++mant16;
            if (mant16 == 0x0400u) {
                mant16 = 0u;
                ++exp16;
                if (exp16 >= 31u) {
                    return static_cast<uint16_t>(sign | 0x7C00u);
                }
            }
        }
        return static_cast<uint16_t>(sign | (exp16 << 10) | mant16);
    }

    if (exp >= 102u) {
        const uint32_t shift    = 126u - exp; // in [14, 24]
        const uint32_t sig      = mant | 0x00800000u;
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t mask     = (1u << shift) - 1u;
        const uint32_t rem      = sig & mask;
        uint32_t q              = sig >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
            ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }

    return static_cast<uint16_t>(sign);
}

// IEEE-754 binary16 -> binary32.
inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t       mant = static_cast<uint32_t>(h) & 0x03FFu;

    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t e = 113u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            u = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

template <typename T>
inline bool all_finite(const std::vector<T> & v) {
    for (T x : v) {
        if (!std::isfinite(static_cast<double>(x))) {
            return false;
        }
    }
    return true;
}

struct validated_sizes {
    size_t q_nope_n   = 0;
    size_t w_uk_n     = 0;
    size_t w_uv_n     = 0;
    size_t c_kv_n     = 0;
    size_t q_rope_n   = 0;
    size_t k_rope_n   = 0;
    size_t q_abs_n    = 0;
    size_t scores_n   = 0;
    size_t attn_lat_n = 0;
    size_t out_n      = 0;
    double scale      = 0.0;
};

template <typename T>
inline bool validate_mla_inputs(
        const std::vector<T> & q_nope,
        const std::vector<T> & w_uk,
        const std::vector<T> & w_uv,
        const std::vector<T> & q_rope,
        const mla_dims       & dims,
        double                 scale_arg,
        bool                   check_rope_q,
        validated_sizes      & out,
        std::string          & err) {
    if (dims.n_heads == 0 || dims.d_k == 0 || dims.d_v == 0 ||
        dims.d_c == 0 || dims.seq_len == 0) {
        err = "invalid MLA dimensions: n_heads, d_k, d_v, d_c, seq_len must be > 0";
        return false;
    }

    size_t hk = 0;
    size_t hv = 0;
    if (!checked_mul_size(dims.n_heads, dims.d_k, hk) ||
        !checked_mul_size(dims.n_heads, dims.d_v, hv) ||
        !checked_mul_size(hk, dims.d_c, out.w_uk_n) ||
        !checked_mul_size(hv, dims.d_c, out.w_uv_n) ||
        !checked_mul_size(dims.seq_len, dims.d_c, out.c_kv_n) ||
        !checked_mul_size(dims.n_heads, dims.d_r, out.q_rope_n) ||
        !checked_mul_size(dims.seq_len, dims.d_r, out.k_rope_n) ||
        !checked_mul_size(dims.n_heads, dims.d_c, out.q_abs_n) ||
        !checked_mul_size(dims.n_heads, dims.seq_len, out.scores_n)) {
        err = "dimension multiplication overflow";
        return false;
    }
    out.q_nope_n   = hk;
    out.attn_lat_n = out.q_abs_n;
    out.out_n      = hv;

    // Validate d_k + d_r overflow for default attention scale.
    if (dims.d_r > std::numeric_limits<size_t>::max() - dims.d_k) {
        err = "d_k + d_r overflow";
        return false;
    }

    if (scale_arg == 0.0) {
        out.scale = 1.0 / std::sqrt(static_cast<double>(dims.d_k + dims.d_r));
    } else if (!std::isfinite(scale_arg) || scale_arg < 0.0) {
        err = "scale must be finite and >= 0 (0 selects 1/sqrt(d_k + d_r))";
        return false;
    } else {
        out.scale = scale_arg;
    }
    if (!std::isfinite(out.scale) || out.scale <= 0.0) {
        err = "computed attention scale is not finite and positive";
        return false;
    }

    if (q_nope.size() != out.q_nope_n) {
        err = "q_nope size mismatch";
        return false;
    }
    if (w_uk.size() != out.w_uk_n) {
        err = "w_uk size mismatch";
        return false;
    }
    if (w_uv.size() != out.w_uv_n) {
        err = "w_uv size mismatch";
        return false;
    }
    if (check_rope_q && q_rope.size() != out.q_rope_n) {
        err = "q_rope size mismatch";
        return false;
    }
    if (!all_finite(q_nope) || !all_finite(w_uk) || !all_finite(w_uv) ||
        (check_rope_q && !all_finite(q_rope))) {
        err = "non-finite value (NaN/Inf) in MLA query or projection tensors";
        return false;
    }
    return true;
}

template <typename T>
inline bool compute_softmax_inplace(
        std::vector<T> & scores,
        std::vector<T> & probs,
        size_t           n_heads,
        size_t           seq_len,
        std::string    & err) {
    probs.assign(scores.size(), static_cast<T>(0));
    for (size_t h = 0; h < n_heads; ++h) {
        const size_t row = h * seq_len;
        double max_s = -std::numeric_limits<double>::infinity();
        for (size_t t = 0; t < seq_len; ++t) {
            const double s = static_cast<double>(scores[row + t]);
            if (!std::isfinite(s)) {
                err = "non-finite attention score before softmax";
                return false;
            }
            if (s > max_s) {
                max_s = s;
            }
        }
        double denom = 0.0;
        for (size_t t = 0; t < seq_len; ++t) {
            const double e = std::exp(static_cast<double>(scores[row + t]) - max_s);
            probs[row + t] = static_cast<T>(e);
            denom += e;
        }
        if (!std::isfinite(denom) || denom <= 0.0) {
            err = "non-finite or zero softmax denominator";
            return false;
        }
        const double inv_denom = 1.0 / denom;
        for (size_t t = 0; t < seq_len; ++t) {
            const double p = static_cast<double>(probs[row + t]) * inv_denom;
            if (!std::isfinite(p)) {
                err = "non-finite softmax probability";
                return false;
            }
            probs[row + t] = static_cast<T>(p);
        }
    }
    return true;
}

} // namespace detail

// Plan exact KV-cache bytes for standard F16 MHA vs F16 MLA vs Q8_0 MLA.
// Fails closed on zero dimensions, unsupported latent_bits (must be 8 or 16),
// or uint64_t byte overflow.
inline mla_kv_plan plan_mla_kv_savings(
        uint64_t n_heads,
        uint64_t d_k,
        uint64_t d_v,
        uint64_t d_c,
        uint64_t d_r,
        uint64_t seq_len,
        int      latent_bits) {
    mla_kv_plan plan;
    if (n_heads == 0 || d_k == 0 || d_v == 0 || d_c == 0 || seq_len == 0) {
        plan.error = "invalid dims: n_heads, d_k, d_v, d_c, seq_len must be > 0";
        return plan;
    }
    if (latent_bits != 8 && latent_bits != 16) {
        plan.error = "unsupported latent_bits: expected 8 (Q8_0) or 16 (F16)";
        return plan;
    }

    // Standard F16 MHA: n_heads * (d_k + d_v) * 2 bytes/token.
    uint64_t d_kv = 0;
    uint64_t mha_elems_tok = 0;
    uint64_t mha_b_tok = 0;
    if (!detail::checked_add_u64(d_k, d_v, d_kv) ||
        !detail::checked_mul_u64(n_heads, d_kv, mha_elems_tok) ||
        !detail::checked_mul_u64(mha_elems_tok, 2u, mha_b_tok)) {
        plan.error = "overflow computing MHA bytes per token";
        return plan;
    }

    // F16 MLA: (d_c + d_r) * 2 bytes/token.
    uint64_t mla_f16_elems_tok = 0;
    uint64_t mla_f16_b_tok = 0;
    if (!detail::checked_add_u64(d_c, d_r, mla_f16_elems_tok) ||
        !detail::checked_mul_u64(mla_f16_elems_tok, 2u, mla_f16_b_tok)) {
        plan.error = "overflow computing F16 MLA bytes per token";
        return plan;
    }

    // Q8_0 MLA: ceil(d_c / 32) * 34 + d_r * 2 bytes/token (k_rope stays F16).
    const uint64_t q8_blocks = (d_c - 1u) / static_cast<uint64_t>(MLA_Q8_0_BLOCK_SIZE) + 1u;
    uint64_t q8_c_b_tok = 0;
    uint64_t rope_f16_b_tok = 0;
    uint64_t mla_q8_b_tok = 0;
    if (!detail::checked_mul_u64(q8_blocks, static_cast<uint64_t>(MLA_Q8_0_BLOCK_BYTES), q8_c_b_tok) ||
        !detail::checked_mul_u64(d_r, 2u, rope_f16_b_tok) ||
        !detail::checked_add_u64(q8_c_b_tok, rope_f16_b_tok, mla_q8_b_tok)) {
        plan.error = "overflow computing Q8 MLA bytes per token";
        return plan;
    }

    uint64_t mha_total = 0;
    uint64_t mla_f16_total = 0;
    uint64_t mla_q8_total = 0;
    if (!detail::checked_mul_u64(mha_b_tok, seq_len, mha_total) ||
        !detail::checked_mul_u64(mla_f16_b_tok, seq_len, mla_f16_total) ||
        !detail::checked_mul_u64(mla_q8_b_tok, seq_len, mla_q8_total)) {
        plan.error = "overflow computing total KV-cache bytes";
        return plan;
    }

    const uint64_t selected = (latent_bits == 8) ? mla_q8_total : mla_f16_total;
    plan.valid                   = true;
    plan.latent_bits             = latent_bits;
    plan.mha_bytes_per_token     = mha_b_tok;
    plan.mla_f16_bytes_per_token = mla_f16_b_tok;
    plan.mla_q8_bytes_per_token  = mla_q8_b_tok;
    plan.mha_bytes               = mha_total;
    plan.mla_f16_bytes           = mla_f16_total;
    plan.mla_q8_bytes            = mla_q8_total;
    plan.selected_mla_bytes      = selected;
    plan.bytes_saved             = (mha_total > selected) ? (mha_total - selected) : 0u;
    plan.f16_compression_ratio   = static_cast<double>(mha_total) / static_cast<double>(mla_f16_total);
    plan.q8_compression_ratio    = static_cast<double>(mha_total) / static_cast<double>(mla_q8_total);
    plan.compression_ratio       = static_cast<double>(mha_total) / static_cast<double>(selected);
    plan.savings_fraction        = std::max(
        0.0, 1.0 - (static_cast<double>(selected) / static_cast<double>(mha_total)));
    return plan;
}

// Pack compressed latent c_kv [seq_len, d_c] using per-token symmetric Q8_0
// blocks (block size 32, fp16 scale + 32 int8 quants) while keeping decoupled
// k_rope [seq_len, d_r] unquantized (F16 by default, or F32 if keep_rope_f32).
inline bool pack_mla_latent_cache_q8(
        const std::vector<float> & c_kv,
        const std::vector<float> & k_rope,
        size_t                     seq_len,
        size_t                     d_c,
        size_t                     d_r,
        mla_quantized_kv_cache   & out_cache,
        bool                       keep_rope_f32 = false,
        std::string              * err           = nullptr) {
    out_cache = mla_quantized_kv_cache{};
    if (seq_len == 0 || d_c == 0) {
        detail::set_err(err, "invalid dims: seq_len and d_c must be > 0");
        return false;
    }

    size_t c_n = 0;
    size_t r_n = 0;
    const size_t blocks_per_token = (d_c - 1u) / MLA_Q8_0_BLOCK_SIZE + 1u;
    size_t total_blocks = 0;
    if (!detail::checked_mul_size(seq_len, d_c, c_n) ||
        !detail::checked_mul_size(seq_len, d_r, r_n) ||
        !detail::checked_mul_size(seq_len, blocks_per_token, total_blocks)) {
        detail::set_err(err, "dimension multiplication overflow");
        return false;
    }
    if (c_kv.size() != c_n) {
        detail::set_err(err, "c_kv size mismatch");
        return false;
    }
    if (k_rope.size() != r_n) {
        detail::set_err(err, "k_rope size mismatch");
        return false;
    }

    out_cache.seq_len          = seq_len;
    out_cache.d_c              = d_c;
    out_cache.d_r              = d_r;
    out_cache.blocks_per_token = blocks_per_token;
    out_cache.rope_is_f32      = keep_rope_f32;
    out_cache.c_kv_q8.assign(total_blocks, mla_q8_0_block{});

    for (size_t t = 0; t < seq_len; ++t) {
        const size_t c_base = t * d_c;
        const size_t b_base = t * blocks_per_token;
        for (size_t b = 0; b < blocks_per_token; ++b) {
            const size_t col_start = b * MLA_Q8_0_BLOCK_SIZE;
            const size_t count     = std::min(MLA_Q8_0_BLOCK_SIZE, d_c - col_start);

            float amax = 0.0f;
            for (size_t i = 0; i < count; ++i) {
                const float x = c_kv[c_base + col_start + i];
                if (!std::isfinite(x)) {
                    out_cache = mla_quantized_kv_cache{};
                    detail::set_err(err, "non-finite value (NaN/Inf) in c_kv");
                    return false;
                }
                const float ax = std::fabs(x);
                if (ax > amax) {
                    amax = ax;
                }
            }

            mla_q8_0_block blk;
            if (amax > 0.0f) {
                const float d_f32     = amax / 127.0f;
                const uint16_t d_fp16 = detail::f32_to_fp16(d_f32);
                if (!detail::fp16_is_finite(d_fp16)) {
                    out_cache = mla_quantized_kv_cache{};
                    detail::set_err(err, "Q8_0 block scale overflowed fp16 range");
                    return false;
                }
                const float d_eff = detail::fp16_to_f32(d_fp16);
                if (d_eff > 0.0f) {
                    blk.d = d_fp16;
                    const float inv_d = 1.0f / d_eff;
                    for (size_t i = 0; i < count; ++i) {
                        const float x = c_kv[c_base + col_start + i];
                        const long q  = std::lround(static_cast<double>(x) * static_cast<double>(inv_d));
                        const long qc = std::max<long>(-127L, std::min<long>(127L, q));
                        blk.qs[i] = static_cast<int8_t>(qc);
                    }
                }
            }
            out_cache.c_kv_q8[b_base + b] = blk;
        }
    }

    if (keep_rope_f32) {
        out_cache.k_rope_f32.resize(r_n);
        for (size_t i = 0; i < r_n; ++i) {
            if (!std::isfinite(k_rope[i])) {
                out_cache = mla_quantized_kv_cache{};
                detail::set_err(err, "non-finite value (NaN/Inf) in k_rope");
                return false;
            }
            out_cache.k_rope_f32[i] = k_rope[i];
        }
    } else {
        out_cache.k_rope_f16.resize(r_n);
        for (size_t i = 0; i < r_n; ++i) {
            if (!std::isfinite(k_rope[i])) {
                out_cache = mla_quantized_kv_cache{};
                detail::set_err(err, "non-finite value (NaN/Inf) in k_rope");
                return false;
            }
            const uint16_t h = detail::f32_to_fp16(k_rope[i]);
            if (!detail::fp16_is_finite(h)) {
                out_cache = mla_quantized_kv_cache{};
                detail::set_err(err, "k_rope value overflowed fp16 range");
                return false;
            }
            out_cache.k_rope_f16[i] = h;
        }
    }

    return true;
}

// Validate and unpack a Q8_0 MLA latent cache back into dense F32 tensors.
inline bool unpack_mla_latent_cache_q8(
        const mla_quantized_kv_cache & cache,
        std::vector<float>           & out_c_kv,
        std::vector<float>           & out_k_rope,
        std::string                  * err = nullptr) {
    out_c_kv.clear();
    out_k_rope.clear();

    if (cache.seq_len == 0 || cache.d_c == 0) {
        detail::set_err(err, "invalid cache dims: seq_len and d_c must be > 0");
        return false;
    }
    const size_t expected_bpt = (cache.d_c - 1u) / MLA_Q8_0_BLOCK_SIZE + 1u;
    size_t c_n = 0;
    size_t r_n = 0;
    size_t total_blocks = 0;
    if (cache.blocks_per_token != expected_bpt ||
        !detail::checked_mul_size(cache.seq_len, cache.d_c, c_n) ||
        !detail::checked_mul_size(cache.seq_len, cache.d_r, r_n) ||
        !detail::checked_mul_size(cache.seq_len, expected_bpt, total_blocks)) {
        detail::set_err(err, "invalid or overflowing cache layout");
        return false;
    }
    if (cache.c_kv_q8.size() != total_blocks) {
        detail::set_err(err, "cache c_kv_q8 block count mismatch");
        return false;
    }
    if (cache.rope_is_f32 ? (cache.k_rope_f32.size() != r_n) : (cache.k_rope_f16.size() != r_n)) {
        detail::set_err(err, "cache k_rope size mismatch");
        return false;
    }

    out_c_kv.assign(c_n, 0.0f);
    for (size_t t = 0; t < cache.seq_len; ++t) {
        const size_t c_base = t * cache.d_c;
        const size_t b_base = t * expected_bpt;
        for (size_t b = 0; b < expected_bpt; ++b) {
            const mla_q8_0_block & blk = cache.c_kv_q8[b_base + b];
            if (!detail::fp16_is_finite(blk.d)) {
                out_c_kv.clear();
                detail::set_err(err, "non-finite fp16 scale in Q8_0 cache block");
                return false;
            }
            const float d = detail::fp16_to_f32(blk.d);
            const size_t col_start = b * MLA_Q8_0_BLOCK_SIZE;
            const size_t count     = std::min(MLA_Q8_0_BLOCK_SIZE, cache.d_c - col_start);
            for (size_t i = 0; i < count; ++i) {
                out_c_kv[c_base + col_start + i] = d * static_cast<float>(blk.qs[i]);
            }
        }
    }

    out_k_rope.assign(r_n, 0.0f);
    if (cache.rope_is_f32) {
        for (size_t i = 0; i < r_n; ++i) {
            if (!std::isfinite(cache.k_rope_f32[i])) {
                out_c_kv.clear();
                out_k_rope.clear();
                detail::set_err(err, "non-finite value in cache k_rope_f32");
                return false;
            }
            out_k_rope[i] = cache.k_rope_f32[i];
        }
    } else {
        for (size_t i = 0; i < r_n; ++i) {
            if (!detail::fp16_is_finite(cache.k_rope_f16[i])) {
                out_c_kv.clear();
                out_k_rope.clear();
                detail::set_err(err, "non-finite fp16 value in cache k_rope_f16");
                return false;
            }
            out_k_rope[i] = detail::fp16_to_f32(cache.k_rope_f16[i]);
        }
    }

    return true;
}

// Absorbed MLA attention:
//   1. q_absorbed[h] = q_nope[h] @ W_UK[h]   ([n_heads, d_c])
//   2. scores[h, t]  = scale * (dot(q_absorbed[h], c_kv[t]) + dot(q_rope[h], k_rope[t]))
//   3. probs[h]      = softmax(scores[h])
//   4. attn_latent[h] = sum_t probs[h, t] * c_kv[t]
//   5. output[h]      = W_UV[h] @ attn_latent[h]
// Never materializes full [seq_len, n_heads, d_k] keys or [seq_len, n_heads, d_v] values.
template <typename T>
inline mla_absorbed_result<T> mla_absorb_q_and_score(
        const std::vector<T> & q_nope,
        const std::vector<T> & w_uk,
        const std::vector<T> & c_kv,
        const std::vector<T> & w_uv,
        const std::vector<T> & q_rope,
        const std::vector<T> & k_rope,
        const mla_dims       & dims,
        double                 scale = 0.0) {
    mla_absorbed_result<T> res;
    detail::validated_sizes sz;
    if (!detail::validate_mla_inputs(q_nope, w_uk, w_uv, q_rope, dims, scale, true, sz, res.error)) {
        return res;
    }
    if (c_kv.size() != sz.c_kv_n) {
        res.error = "c_kv size mismatch";
        return res;
    }
    if (k_rope.size() != sz.k_rope_n) {
        res.error = "k_rope size mismatch";
        return res;
    }
    if (!detail::all_finite(c_kv) || !detail::all_finite(k_rope)) {
        res.error = "non-finite value (NaN/Inf) in c_kv or k_rope";
        return res;
    }

    const size_t H = dims.n_heads;
    const size_t K = dims.d_k;
    const size_t V = dims.d_v;
    const size_t C = dims.d_c;
    const size_t R = dims.d_r;
    const size_t S = dims.seq_len;

    // 1. Absorb W_UK into q_nope: q_absorbed[h, c] = sum_k q_nope[h, k] * w_uk[h, k, c].
    res.q_absorbed.assign(sz.q_abs_n, static_cast<T>(0));
    for (size_t h = 0; h < H; ++h) {
        const size_t q_off = h * K;
        const size_t w_off = h * K * C;
        const size_t a_off = h * C;
        for (size_t c = 0; c < C; ++c) {
            double acc = 0.0;
            for (size_t k = 0; k < K; ++k) {
                acc += static_cast<double>(q_nope[q_off + k]) *
                       static_cast<double>(w_uk[w_off + k * C + c]);
            }
            const T val = static_cast<T>(acc);
            if (!std::isfinite(acc) || !std::isfinite(static_cast<double>(val))) {
                res = mla_absorbed_result<T>{};
                res.error = "non-finite value in q_absorbed";
                return res;
            }
            res.q_absorbed[a_off + c] = val;
        }
    }

    // 2. Score directly against compressed latent c_kv + decoupled k_rope.
    res.scores.assign(sz.scores_n, static_cast<T>(0));
    for (size_t h = 0; h < H; ++h) {
        const size_t a_off  = h * C;
        const size_t qr_off = h * R;
        const size_t s_off  = h * S;
        for (size_t t = 0; t < S; ++t) {
            const size_t c_off  = t * C;
            const size_t kr_off = t * R;
            double acc = 0.0;
            for (size_t c = 0; c < C; ++c) {
                acc += static_cast<double>(res.q_absorbed[a_off + c]) *
                       static_cast<double>(c_kv[c_off + c]);
            }
            for (size_t r = 0; r < R; ++r) {
                acc += static_cast<double>(q_rope[qr_off + r]) *
                       static_cast<double>(k_rope[kr_off + r]);
            }
            const double scaled = acc * sz.scale;
            const T val = static_cast<T>(scaled);
            if (!std::isfinite(scaled) || !std::isfinite(static_cast<double>(val))) {
                res = mla_absorbed_result<T>{};
                res.error = "non-finite attention score";
                return res;
            }
            res.scores[s_off + t] = val;
        }
    }

    // 3. Softmax per head.
    if (!detail::compute_softmax_inplace(res.scores, res.probs, H, S, res.error)) {
        const std::string err = res.error;
        res = mla_absorbed_result<T>{};
        res.error = err;
        return res;
    }

    // 4. Weighted sum in latent space: attn_latent[h, c] = sum_t probs[h, t] * c_kv[t, c].
    res.attn_latent.assign(sz.attn_lat_n, static_cast<T>(0));
    for (size_t h = 0; h < H; ++h) {
        const size_t p_off = h * S;
        const size_t l_off = h * C;
        for (size_t c = 0; c < C; ++c) {
            double acc = 0.0;
            for (size_t t = 0; t < S; ++t) {
                acc += static_cast<double>(res.probs[p_off + t]) *
                       static_cast<double>(c_kv[t * C + c]);
            }
            const T val = static_cast<T>(acc);
            if (!std::isfinite(acc) || !std::isfinite(static_cast<double>(val))) {
                res = mla_absorbed_result<T>{};
                res.error = "non-finite value in attn_latent";
                return res;
            }
            res.attn_latent[l_off + c] = val;
        }
    }

    // 5. Absorbed output projection: output[h, v] = sum_c W_UV[h, v, c] * attn_latent[h, c].
    res.output.assign(sz.out_n, static_cast<T>(0));
    for (size_t h = 0; h < H; ++h) {
        const size_t w_off = h * V * C;
        const size_t l_off = h * C;
        const size_t o_off = h * V;
        for (size_t v = 0; v < V; ++v) {
            double acc = 0.0;
            for (size_t c = 0; c < C; ++c) {
                acc += static_cast<double>(w_uv[w_off + v * C + c]) *
                       static_cast<double>(res.attn_latent[l_off + c]);
            }
            const T val = static_cast<T>(acc);
            if (!std::isfinite(acc) || !std::isfinite(static_cast<double>(val))) {
                res = mla_absorbed_result<T>{};
                res.error = "non-finite value in MLA output";
                return res;
            }
            res.output[o_off + v] = val;
        }
    }

    res.valid = true;
    return res;
}

// Absorbed MLA attention directly over a packed Q8_0 latent cache + unquantized k_rope.
template <typename T>
inline mla_absorbed_result<T> mla_absorb_q_and_score_q8(
        const std::vector<T>         & q_nope,
        const std::vector<T>         & w_uk,
        const mla_quantized_kv_cache & cache,
        const std::vector<T>         & w_uv,
        const std::vector<T>         & q_rope,
        const mla_dims               & dims,
        double                         scale = 0.0) {
    mla_absorbed_result<T> res;
    if (cache.seq_len != dims.seq_len || cache.d_c != dims.d_c || cache.d_r != dims.d_r) {
        res.error = "quantized cache dimensions do not match mla_dims";
        return res;
    }

    std::vector<float> c_kv_f32;
    std::vector<float> k_rope_f32;
    if (!unpack_mla_latent_cache_q8(cache, c_kv_f32, k_rope_f32, &res.error)) {
        return res;
    }

    std::vector<T> c_kv_t(c_kv_f32.size());
    std::vector<T> k_rope_t(k_rope_f32.size());
    for (size_t i = 0; i < c_kv_f32.size(); ++i) {
        c_kv_t[i] = static_cast<T>(c_kv_f32[i]);
    }
    for (size_t i = 0; i < k_rope_f32.size(); ++i) {
        k_rope_t[i] = static_cast<T>(k_rope_f32[i]);
    }

    return mla_absorb_q_and_score(q_nope, w_uk, c_kv_t, w_uv, q_rope, k_rope_t, dims, scale);
}

// Verify exact algebraic equivalence between materialized MLA and absorbed MLA:
//   dot(q_nope, W_UK @ c_kv)         == dot(W_UK^T @ q_nope, c_kv)
//   sum_t p_t * (W_UV @ c_kv_t)      == W_UV @ (sum_t p_t * c_kv_t)
// Default tolerance: 1e-11 for double, 1e-5 for float.
template <typename T>
inline mla_equivalence_report<T> verify_mla_absorption_equivalence(
        const std::vector<T> & q_nope,
        const std::vector<T> & w_uk,
        const std::vector<T> & c_kv,
        const std::vector<T> & w_uv,
        const std::vector<T> & q_rope,
        const std::vector<T> & k_rope,
        const mla_dims       & dims,
        double                 scale   = 0.0,
        double                 max_tol = -1.0) {
    mla_equivalence_report<T> report;
    const double tol = (max_tol >= 0.0)
        ? max_tol
        : (std::is_same<T, double>::value ? 1e-11 : 1e-5);
    if (!std::isfinite(tol) || tol < 0.0) {
        report.error = "max_tol must be finite and >= 0";
        return report;
    }

    const mla_absorbed_result<T> abs_res =
        mla_absorb_q_and_score(q_nope, w_uk, c_kv, w_uv, q_rope, k_rope, dims, scale);
    if (!abs_res.valid) {
        report.error = abs_res.error;
        return report;
    }

    detail::validated_sizes sz;
    if (!detail::validate_mla_inputs(q_nope, w_uk, w_uv, q_rope, dims, scale, true, sz, report.error)) {
        return report;
    }

    const size_t H = dims.n_heads;
    const size_t K = dims.d_k;
    const size_t V = dims.d_v;
    const size_t C = dims.d_c;
    const size_t R = dims.d_r;
    const size_t S = dims.seq_len;

    // Materialized MLA reference scores: k_nope = W_UK @ c_kv, then dot(q_nope, k_nope).
    std::vector<T> scores_mat(sz.scores_n, static_cast<T>(0));
    std::vector<double> k_nope_tmp(K, 0.0);
    for (size_t h = 0; h < H; ++h) {
        const size_t q_off  = h * K;
        const size_t qr_off = h * R;
        const size_t w_off  = h * K * C;
        const size_t s_off  = h * S;
        for (size_t t = 0; t < S; ++t) {
            const size_t c_off  = t * C;
            const size_t kr_off = t * R;
            for (size_t k = 0; k < K; ++k) {
                double kv = 0.0;
                for (size_t c = 0; c < C; ++c) {
                    kv += static_cast<double>(w_uk[w_off + k * C + c]) *
                          static_cast<double>(c_kv[c_off + c]);
                }
                k_nope_tmp[k] = kv;
            }
            double dot_qk = 0.0;
            for (size_t k = 0; k < K; ++k) {
                dot_qk += static_cast<double>(q_nope[q_off + k]) * k_nope_tmp[k];
            }
            for (size_t r = 0; r < R; ++r) {
                dot_qk += static_cast<double>(q_rope[qr_off + r]) *
                          static_cast<double>(k_rope[kr_off + r]);
            }
            const double scaled = dot_qk * sz.scale;
            const T val = static_cast<T>(scaled);
            if (!std::isfinite(scaled) || !std::isfinite(static_cast<double>(val))) {
                report.error = "non-finite materialized attention score";
                return report;
            }
            scores_mat[s_off + t] = val;
        }
    }

    std::vector<T> probs_mat;
    if (!detail::compute_softmax_inplace(scores_mat, probs_mat, H, S, report.error)) {
        return report;
    }

    // Materialized MLA reference output: sum_t p_t * (W_UV @ c_kv_t).
    std::vector<T> out_mat(sz.out_n, static_cast<T>(0));
    for (size_t h = 0; h < H; ++h) {
        const size_t p_off = h * S;
        const size_t w_off = h * V * C;
        const size_t o_off = h * V;
        for (size_t v = 0; v < V; ++v) {
            double acc = 0.0;
            for (size_t t = 0; t < S; ++t) {
                double vt = 0.0;
                const size_t c_off = t * C;
                for (size_t c = 0; c < C; ++c) {
                    vt += static_cast<double>(w_uv[w_off + v * C + c]) *
                          static_cast<double>(c_kv[c_off + c]);
                }
                acc += static_cast<double>(probs_mat[p_off + t]) * vt;
            }
            const T val = static_cast<T>(acc);
            if (!std::isfinite(acc) || !std::isfinite(static_cast<double>(val))) {
                report.error = "non-finite materialized MLA output";
                return report;
            }
            out_mat[o_off + v] = val;
        }
    }

    double max_s_err = 0.0;
    for (size_t i = 0; i < scores_mat.size(); ++i) {
        const double err = std::fabs(static_cast<double>(scores_mat[i]) -
                                     static_cast<double>(abs_res.scores[i]));
        if (err > max_s_err) {
            max_s_err = err;
        }
    }

    double max_o_err = 0.0;
    double sq_err    = 0.0;
    double sq_ref    = 0.0;
    for (size_t i = 0; i < out_mat.size(); ++i) {
        const double ref = static_cast<double>(out_mat[i]);
        const double got = static_cast<double>(abs_res.output[i]);
        const double d   = ref - got;
        const double ad  = std::fabs(d);
        if (ad > max_o_err) {
            max_o_err = ad;
        }
        sq_err += d * d;
        sq_ref += ref * ref;
    }

    report.max_score_abs_err  = max_s_err;
    report.max_output_abs_err = max_o_err;
    report.max_abs_err        = std::max(max_s_err, max_o_err);
    report.relative_mse       = (sq_ref > 0.0) ? (sq_err / sq_ref) : sq_err;

    if (!std::isfinite(report.max_abs_err) || !std::isfinite(report.relative_mse)) {
        report.error = "non-finite equivalence error metric";
        return report;
    }
    if (report.max_abs_err >= tol) {
        report.error = "MLA absorption error exceeded tolerance";
        return report;
    }

    report.valid = true;
    return report;
}

} // namespace server_mla_latent
