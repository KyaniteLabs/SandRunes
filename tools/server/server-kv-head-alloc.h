#pragma once

// KV-03: Online / calibration-free per-head KV cache dtype allocation.
//
// Header-only C++17 utility with zero external dependencies. Tracks per-head
// K/V channel outlier statistics during prefill using one-pass Welford /
// Terriberry moments (mean, population variance, RMS, absmax, crest factor,
// max channel kurtosis) and optional attention-entropy sensitivity weights.
// Assigns per-head (k_dtype, v_dtype) from {F16, Q8_0, Q4_0, IQ4_NL} while
// protecting sink/outlier heads and failing closed on invalid, missing,
// insufficient, non-finite, overflowing, or infeasible inputs.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace server_kv_head_alloc {

enum class kv_head_dtype : uint8_t {
    F16    = 0,
    Q8_0   = 1,
    Q4_0   = 2,
    IQ4_NL = 3,
};

enum class alloc_status : uint8_t {
    OK                          = 0,
    FALLBACK_EMPTY_STATS        = 1,
    FALLBACK_INSUFFICIENT_DATA  = 2,
    FALLBACK_NON_FINITE_STATS   = 3,
    FALLBACK_INVALID_CONFIG     = 4,
    FALLBACK_UNALIGNED_HEAD_DIM = 5,
    INFEASIBLE_BUDGET           = 6,
    ERROR_INVALID_INPUT         = 7,
    ERROR_OVERFLOW              = 8,
};

inline bool is_valid_dtype(kv_head_dtype dt) {
    const uint8_t v = static_cast<uint8_t>(dt);
    return v <= static_cast<uint8_t>(kv_head_dtype::IQ4_NL);
}

inline const char * dtype_name(kv_head_dtype dt) {
    switch (dt) {
        case kv_head_dtype::F16:    return "F16";
        case kv_head_dtype::Q8_0:   return "Q8_0";
        case kv_head_dtype::Q4_0:   return "Q4_0";
        case kv_head_dtype::IQ4_NL: return "IQ4_NL";
    }
    return "UNKNOWN";
}

inline const char * status_name(alloc_status st) {
    switch (st) {
        case alloc_status::OK:                          return "OK";
        case alloc_status::FALLBACK_EMPTY_STATS:        return "FALLBACK_EMPTY_STATS";
        case alloc_status::FALLBACK_INSUFFICIENT_DATA:  return "FALLBACK_INSUFFICIENT_DATA";
        case alloc_status::FALLBACK_NON_FINITE_STATS:   return "FALLBACK_NON_FINITE_STATS";
        case alloc_status::FALLBACK_INVALID_CONFIG:     return "FALLBACK_INVALID_CONFIG";
        case alloc_status::FALLBACK_UNALIGNED_HEAD_DIM: return "FALLBACK_UNALIGNED_HEAD_DIM";
        case alloc_status::INFEASIBLE_BUDGET:           return "INFEASIBLE_BUDGET";
        case alloc_status::ERROR_INVALID_INPUT:         return "ERROR_INVALID_INPUT";
        case alloc_status::ERROR_OVERFLOW:              return "ERROR_OVERFLOW";
    }
    return "UNKNOWN";
}

inline bool is_fallback_status(alloc_status st) {
    return st == alloc_status::FALLBACK_EMPTY_STATS ||
           st == alloc_status::FALLBACK_INSUFFICIENT_DATA ||
           st == alloc_status::FALLBACK_NON_FINITE_STATS ||
           st == alloc_status::FALLBACK_INVALID_CONFIG ||
           st == alloc_status::FALLBACK_UNALIGNED_HEAD_DIM;
}

// Precision rank ordering: F16 (3) > Q8_0 (2) > IQ4_NL (1) > Q4_0 (0).
// Note: IQ4_NL and Q4_0 have identical byte size (18 B / 32 elements);
// IQ4_NL uses a non-linear codebook and is preferred when stepping down
// from Q8_0 or for moderately structured smooth heads.
inline int dtype_rank(kv_head_dtype dt) {
    switch (dt) {
        case kv_head_dtype::F16:    return 3;
        case kv_head_dtype::Q8_0:   return 2;
        case kv_head_dtype::IQ4_NL: return 1;
        case kv_head_dtype::Q4_0:   return 0;
    }
    return -1;
}

// Exact ggml block geometry (matches ggml/src/ggml-common.h):
//   F16:    1 elem  /  2 bytes
//   Q8_0:  32 elems / 34 bytes (fp16 scale + 32 x int8)
//   Q4_0:  32 elems / 18 bytes (fp16 scale + 16 B nibbles)
//   IQ4_NL:32 elems / 18 bytes (fp16 scale + 16 B non-linear nibbles)
inline uint64_t dtype_block_size(kv_head_dtype dt) {
    switch (dt) {
        case kv_head_dtype::F16:    return 1ULL;
        case kv_head_dtype::Q8_0:   return 32ULL;
        case kv_head_dtype::Q4_0:   return 32ULL;
        case kv_head_dtype::IQ4_NL: return 32ULL;
    }
    return 0ULL;
}

inline uint64_t dtype_block_bytes(kv_head_dtype dt) {
    switch (dt) {
        case kv_head_dtype::F16:    return 2ULL;
        case kv_head_dtype::Q8_0:   return 34ULL;
        case kv_head_dtype::Q4_0:   return 18ULL;
        case kv_head_dtype::IQ4_NL: return 18ULL;
    }
    return 0ULL;
}

inline bool dtype_is_compatible(kv_head_dtype dt, int32_t head_dim) {
    if (!is_valid_dtype(dt) || head_dim <= 0) {
        return false;
    }
    const uint64_t bs = dtype_block_size(dt);
    return bs > 0ULL && (static_cast<uint64_t>(head_dim) % bs) == 0ULL;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool is_safe_double_to_float(double v) {
    if (!std::isfinite(v)) {
        return false;
    }
    const double fmax = static_cast<double>(std::numeric_limits<float>::max());
    return std::fabs(v) <= fmax;
}

inline bool safe_double_to_float(double v, float & out) {
    if (!is_safe_double_to_float(v)) {
        return false;
    }
    out = static_cast<float>(v);
    return std::isfinite(out);
}

inline bool parse_target_kv_bytes_i64(int64_t signed_budget, uint64_t & out) {
    if (signed_budget < 0) {
        return false;
    }
    out = static_cast<uint64_t>(signed_budget);
    return true;
}

// Computes exact byte footprint for a single KV tensor (either K or V) of one
// head across n_tokens tokens with dimension head_dim. Returns false on invalid
// dimensions, incompatible block alignment, or uint64_t overflow.
inline bool checked_head_bytes(
        kv_head_dtype dtype,
        int32_t       head_dim,
        int64_t       n_tokens,
        uint64_t &    out_bytes) {
    if (!dtype_is_compatible(dtype, head_dim) || n_tokens <= 0) {
        return false;
    }
    const uint64_t bs       = dtype_block_size(dtype);
    const uint64_t bb       = dtype_block_bytes(dtype);
    const uint64_t n_blocks = static_cast<uint64_t>(head_dim) / bs;
    uint64_t bytes_per_tok  = 0ULL;
    if (!checked_mul_u64(n_blocks, bb, bytes_per_tok)) {
        return false;
    }
    return checked_mul_u64(bytes_per_tok, static_cast<uint64_t>(n_tokens), out_bytes);
}

struct head_tensor_stats {
    int64_t n_tokens       = 0;
    double  mean           = 0.0;
    double  variance       = 0.0; // population variance across channels and tokens
    double  rms            = 0.0;
    double  absmax         = 0.0;
    double  crest_factor   = 0.0; // absmax / rms (0.0 when rms == 0.0)
    double  kurtosis       = 0.0; // max per-channel raw kurtosis (Gaussian = 3.0)
    bool    has_non_finite = false;
};

struct head_kv_summary {
    int32_t           head_idx         = 0;
    head_tensor_stats k                = {};
    head_tensor_stats v                = {};
    bool              has_sensitivity  = false;
    double            sensitivity      = 0.0; // >= 0.0, higher means more critical
    bool              has_attn_entropy = false;
    double            attn_entropy     = 0.0; // mean attention entropy in nats (>= 0.0)
};

struct kv_prefill_stats {
    int32_t                      n_heads        = 0;
    int32_t                      head_dim       = 0;
    int64_t                      n_tokens       = 0;
    bool                         has_non_finite = false;
    std::vector<head_kv_summary> heads;
};

namespace detail {

struct channel_moments {
    double mean   = 0.0;
    double m2     = 0.0;
    double m3     = 0.0;
    double m4     = 0.0;
    double absmax = 0.0;
};

struct tensor_accumulator {
    int64_t                      n_tokens       = 0;
    bool                         has_non_finite = false;
    std::vector<channel_moments> channels;

    void reset(int32_t head_dim) {
        n_tokens       = 0;
        has_non_finite = false;
        channels.assign(head_dim > 0 ? static_cast<size_t>(head_dim) : 0U, channel_moments{});
    }

    bool update(const float * vec, int32_t len) {
        if (has_non_finite) {
            return false;
        }
        if (vec == nullptr || len <= 0 || static_cast<size_t>(len) != channels.size()) {
            has_non_finite = true;
            return false;
        }
        // Pre-validate the entire vector before mutating accumulators so a
        // rejected token leaves running state consistent and flagged.
        for (int32_t c = 0; c < len; ++c) {
            if (!std::isfinite(vec[c])) {
                has_non_finite = true;
                return false;
            }
        }
        if (n_tokens == std::numeric_limits<int64_t>::max()) {
            has_non_finite = true;
            return false;
        }

        const int64_t next_n   = n_tokens + 1;
        const double  n_d      = static_cast<double>(next_n);
        const double  nm1_d    = static_cast<double>(next_n - 1);
        const double  nm2_d    = static_cast<double>(next_n - 2);
        const double  k_factor = n_d * n_d - 3.0 * n_d + 3.0;

        for (int32_t c = 0; c < len; ++c) {
            channel_moments & ch = channels[static_cast<size_t>(c)];
            const double x       = static_cast<double>(vec[c]);
            const double ax      = std::fabs(x);
            if (ax > ch.absmax) {
                ch.absmax = ax;
            }

            const double delta    = x - ch.mean;
            const double delta_n  = delta / n_d;
            const double delta_n2 = delta_n * delta_n;
            const double term1    = delta * delta_n * nm1_d;

            const double new_mean = ch.mean + delta_n;
            const double new_m4   = ch.m4
                                  + term1 * delta_n2 * k_factor
                                  + 6.0 * delta_n2 * ch.m2
                                  - 4.0 * delta_n * ch.m3;
            const double new_m3   = ch.m3
                                  + term1 * delta_n * nm2_d
                                  - 3.0 * delta_n * ch.m2;
            const double new_m2   = ch.m2 + term1;

            if (!std::isfinite(new_mean) || !std::isfinite(new_m2) ||
                !std::isfinite(new_m3) || !std::isfinite(new_m4)) {
                has_non_finite = true;
                return false;
            }
            ch.mean = new_mean;
            ch.m2   = new_m2 < 0.0 ? 0.0 : new_m2;
            ch.m3   = new_m3;
            ch.m4   = new_m4 < 0.0 ? 0.0 : new_m4;
        }
        n_tokens = next_n;
        return true;
    }

    head_tensor_stats finalize() const {
        head_tensor_stats s;
        s.n_tokens       = n_tokens;
        s.has_non_finite = has_non_finite;
        if (has_non_finite || n_tokens <= 0 || channels.empty()) {
            return s;
        }

        const double d_count = static_cast<double>(channels.size());
        const double n_d     = static_cast<double>(n_tokens);

        double sum_mean   = 0.0;
        double sum_absmax = 0.0;
        double max_kurt   = 0.0;
        double sum_msq    = 0.0;

        for (const channel_moments & ch : channels) {
            if (!std::isfinite(ch.mean) || !std::isfinite(ch.m2) ||
                !std::isfinite(ch.m4) || !std::isfinite(ch.absmax)) {
                s.has_non_finite = true;
                return s;
            }
            sum_mean += ch.mean;
            if (ch.absmax > sum_absmax) {
                sum_absmax = ch.absmax;
            }
            const double var_c = ch.m2 / n_d;
            const double msq_c = var_c + ch.mean * ch.mean;
            sum_msq += msq_c;

            // Raw kurtosis per channel when sample count >= 2 and variance is non-trivial.
            if (n_tokens >= 2 && ch.m2 > 0.0) {
                const double denom = ch.m2 * ch.m2;
                if (denom > 0.0 && std::isfinite(denom)) {
                    const double kurt = (n_d * ch.m4) / denom;
                    if (!std::isfinite(kurt)) {
                        s.has_non_finite = true;
                        return s;
                    }
                    if (kurt > max_kurt) {
                        max_kurt = kurt;
                    }
                }
            }
        }

        const double pooled_mean = sum_mean / d_count;
        double sum_between_var   = 0.0;
        for (const channel_moments & ch : channels) {
            const double var_c = ch.m2 / n_d;
            const double diff  = ch.mean - pooled_mean;
            sum_between_var   += var_c + diff * diff;
        }
        const double pooled_var = std::max(0.0, sum_between_var / d_count);
        const double pooled_msq = std::max(0.0, sum_msq / d_count);
        const double pooled_rms = std::sqrt(pooled_msq);

        if (!std::isfinite(pooled_mean) || !std::isfinite(pooled_var) ||
            !std::isfinite(pooled_rms) || !std::isfinite(sum_absmax)) {
            s.has_non_finite = true;
            return s;
        }

        s.mean     = pooled_mean;
        s.variance = pooled_var;
        s.rms      = pooled_rms;
        s.absmax   = sum_absmax;
        s.kurtosis = max_kurt;
        if (pooled_rms > 0.0) {
            const double crest = sum_absmax / pooled_rms;
            if (!std::isfinite(crest)) {
                s.has_non_finite = true;
                return s;
            }
            s.crest_factor = crest;
        } else {
            s.crest_factor = 0.0;
        }
        return s;
    }
};

inline bool tensor_stats_valid(const head_tensor_stats & s) {
    if (s.has_non_finite || s.n_tokens < 0) {
        return false;
    }
    if (!std::isfinite(s.mean) || !std::isfinite(s.variance) ||
        !std::isfinite(s.rms) || !std::isfinite(s.absmax) ||
        !std::isfinite(s.crest_factor) || !std::isfinite(s.kurtosis)) {
        return false;
    }
    if (s.variance < 0.0 || s.rms < 0.0 || s.absmax < 0.0 ||
        s.crest_factor < 0.0 || s.kurtosis < 0.0) {
        return false;
    }
    return true;
}

} // namespace detail

// Streaming per-head K/V prefill statistics accumulator.
// Zero offline calibration files required.
class online_kv_stats_tracker {
public:
    online_kv_stats_tracker() = default;

    bool init(int32_t n_heads, int32_t head_dim) {
        initialized_    = false;
        n_heads_        = 0;
        head_dim_       = 0;
        has_non_finite_ = false;
        k_acc_.clear();
        v_acc_.clear();
        entropy_sum_.clear();
        entropy_count_.clear();
        sens_override_.clear();
        has_sens_override_.clear();

        if (n_heads <= 0 || head_dim <= 0) {
            return false;
        }
        // Guard absurd allocation sizes via overflow check.
        uint64_t total_elems = 0ULL;
        if (!checked_mul_u64(static_cast<uint64_t>(n_heads), static_cast<uint64_t>(head_dim), total_elems)) {
            return false;
        }
        // 2 * sizeof(channel_moments) (80 B) per elem -> ~229 MiB cap (< 256 MiB).
        static constexpr uint64_t k_max_tracker_elems = 3000000ULL;
        if (total_elems > k_max_tracker_elems) {
            return false;
        }

        const size_t nh = static_cast<size_t>(n_heads);
        k_acc_.resize(nh);
        v_acc_.resize(nh);
        for (size_t h = 0; h < nh; ++h) {
            k_acc_[h].reset(head_dim);
            v_acc_[h].reset(head_dim);
        }
        entropy_sum_.assign(nh, 0.0);
        entropy_count_.assign(nh, 0);
        sens_override_.assign(nh, 0.0);
        has_sens_override_.assign(nh, 0);

        n_heads_     = n_heads;
        head_dim_    = head_dim;
        initialized_ = true;
        return true;
    }

    bool is_initialized() const { return initialized_; }
    int32_t n_heads() const { return n_heads_; }
    int32_t head_dim() const { return head_dim_; }
    bool has_non_finite() const { return has_non_finite_; }

    bool update_k(int32_t head_idx, const float * k_vec, int32_t len) {
        if (!initialized_ || head_idx < 0 || head_idx >= n_heads_ || len != head_dim_) {
            has_non_finite_ = true;
            return false;
        }
        const bool ok = k_acc_[static_cast<size_t>(head_idx)].update(k_vec, len);
        if (!ok) {
            has_non_finite_ = true;
        }
        return ok;
    }

    bool update_v(int32_t head_idx, const float * v_vec, int32_t len) {
        if (!initialized_ || head_idx < 0 || head_idx >= n_heads_ || len != head_dim_) {
            has_non_finite_ = true;
            return false;
        }
        const bool ok = v_acc_[static_cast<size_t>(head_idx)].update(v_vec, len);
        if (!ok) {
            has_non_finite_ = true;
        }
        return ok;
    }

    bool update_kv(int32_t head_idx, const float * k_vec, const float * v_vec, int32_t len) {
        const bool ok_k = update_k(head_idx, k_vec, len);
        const bool ok_v = update_v(head_idx, v_vec, len);
        return ok_k && ok_v;
    }

    // Optional attention entropy (in nats, >= 0.0). Lower entropy corresponds
    // to sharper/sink attention and therefore higher sensitivity 1/(1 + H).
    bool update_attention_entropy(int32_t head_idx, double entropy_nats) {
        if (!initialized_ || head_idx < 0 || head_idx >= n_heads_) {
            has_non_finite_ = true;
            return false;
        }
        if (!std::isfinite(entropy_nats) || entropy_nats < 0.0) {
            has_non_finite_ = true;
            return false;
        }
        const size_t h = static_cast<size_t>(head_idx);
        if (entropy_count_[h] == std::numeric_limits<int64_t>::max()) {
            has_non_finite_ = true;
            return false;
        }
        const double next_sum = entropy_sum_[h] + entropy_nats;
        if (!std::isfinite(next_sum)) {
            has_non_finite_ = true;
            return false;
        }
        entropy_sum_[h]   = next_sum;
        entropy_count_[h] += 1;
        return true;
    }

    // Explicit sensitivity override (>= 0.0, higher = more critical).
    bool set_head_sensitivity(int32_t head_idx, double sensitivity) {
        if (!initialized_ || head_idx < 0 || head_idx >= n_heads_) {
            has_non_finite_ = true;
            return false;
        }
        if (!std::isfinite(sensitivity) || sensitivity < 0.0) {
            has_non_finite_ = true;
            return false;
        }
        const size_t h = static_cast<size_t>(head_idx);
        sens_override_[h]     = sensitivity;
        has_sens_override_[h] = 1;
        return true;
    }

    kv_prefill_stats finalize() const {
        kv_prefill_stats out;
        if (!initialized_) {
            return out;
        }
        out.n_heads        = n_heads_;
        out.head_dim       = head_dim_;
        out.has_non_finite = has_non_finite_;
        out.heads.resize(static_cast<size_t>(n_heads_));

        int64_t min_tokens = std::numeric_limits<int64_t>::max();
        for (int32_t h = 0; h < n_heads_; ++h) {
            const size_t idx   = static_cast<size_t>(h);
            head_kv_summary & s = out.heads[idx];
            s.head_idx = h;
            s.k        = k_acc_[idx].finalize();
            s.v        = v_acc_[idx].finalize();
            if (s.k.has_non_finite || s.v.has_non_finite) {
                out.has_non_finite = true;
            }
            const int64_t h_tokens = std::min(s.k.n_tokens, s.v.n_tokens);
            if (h_tokens < min_tokens) {
                min_tokens = h_tokens;
            }

            if (entropy_count_[idx] > 0) {
                const double mean_h = entropy_sum_[idx] / static_cast<double>(entropy_count_[idx]);
                if (!std::isfinite(mean_h) || mean_h < 0.0) {
                    out.has_non_finite = true;
                } else {
                    s.has_attn_entropy = true;
                    s.attn_entropy     = mean_h;
                    s.has_sensitivity  = true;
                    s.sensitivity      = 1.0 / (1.0 + mean_h);
                }
            }
            if (has_sens_override_[idx]) {
                s.has_sensitivity = true;
                s.sensitivity     = sens_override_[idx];
            }
        }
        out.n_tokens = (min_tokens == std::numeric_limits<int64_t>::max()) ? 0 : min_tokens;
        return out;
    }

private:
    bool                                    initialized_    = false;
    int32_t                                 n_heads_        = 0;
    int32_t                                 head_dim_       = 0;
    bool                                    has_non_finite_ = false;
    std::vector<detail::tensor_accumulator> k_acc_;
    std::vector<detail::tensor_accumulator> v_acc_;
    std::vector<double>                     entropy_sum_;
    std::vector<int64_t>                    entropy_count_;
    std::vector<double>                     sens_override_;
    std::vector<uint8_t>                    has_sens_override_;
};

struct head_kv_alloc_config {
    int32_t       n_heads                    = 0;
    int32_t       head_dim                   = 0;
    int64_t       budget_tokens              = 0;    // 0 => use stats.n_tokens
    int64_t       min_prefill_tokens         = 8;    // fail closed below this threshold
    kv_head_dtype default_dtype              = kv_head_dtype::F16;
    kv_head_dtype critical_min_dtype         = kv_head_dtype::Q8_0;
    double        high_crest_thresh          = 6.0;  // >= keeps F16 (critical/outlier)
    double        mid_crest_thresh           = 3.5;  // >= keeps Q8_0 (moderate outlier)
    double        iq4_crest_thresh           = 2.2;  // >= IQ4_NL, < Q4_0
    double        high_kurtosis_thresh       = 12.0; // >= protects at F16
    double        mid_kurtosis_thresh        = 6.0;  // >= protects at Q8_0
    double        high_sensitivity_thresh    = 0.75; // >= protects at F16
    double        mid_sensitivity_thresh     = 0.40; // >= protects at Q8_0
    int32_t       protect_first_n_heads      = 0;    // sink head protection count
    bool          has_target_budget          = false;
    uint64_t      target_kv_bytes            = 0;    // active if has_target_budget || > 0
    bool          allow_asymmetric_kv        = true;
    bool          strict_critical_protection = true;
};

struct head_kv_assignment {
    int32_t       head_idx   = 0;
    kv_head_dtype k_dtype    = kv_head_dtype::F16;
    kv_head_dtype v_dtype    = kv_head_dtype::F16;
    bool          k_critical = false;
    bool          v_critical = false;
    double        k_score    = 0.0;
    double        v_score    = 0.0;
};

struct head_kv_alloc_result {
    alloc_status                    status              = alloc_status::ERROR_INVALID_INPUT;
    bool                            feasible            = false;
    int32_t                         n_heads             = 0;
    int32_t                         head_dim            = 0;
    int64_t                         n_tokens_budgeted   = 0;
    kv_head_dtype                   fallback_dtype      = kv_head_dtype::F16;
    uint64_t                        kv_bytes_baseline_f16 = 0;
    uint64_t                        kv_bytes_allocated    = 0;
    double                          compression_ratio     = 0.0;
    std::vector<head_kv_assignment> allocations;
};

inline bool validate_config(const head_kv_alloc_config & cfg) {
    if (cfg.n_heads <= 0 || cfg.head_dim <= 0) {
        return false;
    }
    if (cfg.budget_tokens < 0 || cfg.min_prefill_tokens < 1) {
        return false;
    }
    if (!is_valid_dtype(cfg.default_dtype) || !is_valid_dtype(cfg.critical_min_dtype)) {
        return false;
    }
    if (cfg.protect_first_n_heads < 0 || cfg.protect_first_n_heads > cfg.n_heads) {
        return false;
    }
    if (!std::isfinite(cfg.high_crest_thresh) || !std::isfinite(cfg.mid_crest_thresh) ||
        !std::isfinite(cfg.iq4_crest_thresh) ||
        !std::isfinite(cfg.high_kurtosis_thresh) || !std::isfinite(cfg.mid_kurtosis_thresh) ||
        !std::isfinite(cfg.high_sensitivity_thresh) || !std::isfinite(cfg.mid_sensitivity_thresh)) {
        return false;
    }
    if (cfg.iq4_crest_thresh < 0.0 ||
        cfg.mid_crest_thresh < cfg.iq4_crest_thresh ||
        cfg.high_crest_thresh < cfg.mid_crest_thresh) {
        return false;
    }
    if (cfg.mid_kurtosis_thresh < 0.0 || cfg.high_kurtosis_thresh < cfg.mid_kurtosis_thresh) {
        return false;
    }
    if (cfg.mid_sensitivity_thresh < 0.0 ||
        cfg.high_sensitivity_thresh < cfg.mid_sensitivity_thresh) {
        return false;
    }
    return true;
}

inline bool is_budget_active(const head_kv_alloc_config & cfg) {
    return cfg.has_target_budget || cfg.target_kv_bytes > 0ULL;
}

namespace detail {

inline bool compute_total_kv_bytes(
        const std::vector<head_kv_assignment> & allocs,
        int32_t                                 head_dim,
        int64_t                                 n_tokens,
        uint64_t &                              out_f16,
        uint64_t &                              out_alloc) {
    uint64_t f16_per_tensor = 0ULL;
    if (!checked_head_bytes(kv_head_dtype::F16, head_dim, n_tokens, f16_per_tensor)) {
        return false;
    }
    uint64_t total_f16   = 0ULL;
    uint64_t total_alloc = 0ULL;
    for (const head_kv_assignment & a : allocs) {
        uint64_t kb = 0ULL;
        uint64_t vb = 0ULL;
        if (!checked_head_bytes(a.k_dtype, head_dim, n_tokens, kb) ||
            !checked_head_bytes(a.v_dtype, head_dim, n_tokens, vb)) {
            return false;
        }
        if (!checked_add_u64(total_f16, f16_per_tensor, total_f16) ||
            !checked_add_u64(total_f16, f16_per_tensor, total_f16) ||
            !checked_add_u64(total_alloc, kb, total_alloc) ||
            !checked_add_u64(total_alloc, vb, total_alloc)) {
            return false;
        }
    }
    out_f16   = total_f16;
    out_alloc = total_alloc;
    return true;
}

inline bool is_tensor_high_critical(
        const head_tensor_stats &    t,
        const head_kv_summary &      head,
        const head_kv_alloc_config & cfg) {
    return (t.crest_factor >= cfg.high_crest_thresh) ||
           (t.kurtosis >= cfg.high_kurtosis_thresh) ||
           (head.has_sensitivity && head.sensitivity >= cfg.high_sensitivity_thresh);
}

inline bool is_tensor_mid_critical(
        const head_tensor_stats &    t,
        const head_kv_summary &      head,
        const head_kv_alloc_config & cfg) {
    return (t.crest_factor >= cfg.mid_crest_thresh) ||
           (t.kurtosis >= cfg.mid_kurtosis_thresh) ||
           (head.has_sensitivity && head.sensitivity >= cfg.mid_sensitivity_thresh);
}

inline double compute_tensor_score(
        const head_tensor_stats &    t,
        const head_kv_summary &      head,
        const head_kv_alloc_config & cfg) {
    const double crest_scale = cfg.high_crest_thresh > 0.0 ? cfg.high_crest_thresh : 1.0;
    const double kurt_scale  = cfg.high_kurtosis_thresh > 0.0 ? cfg.high_kurtosis_thresh : 1.0;
    const double sens_val    = head.has_sensitivity ? head.sensitivity : 0.0;
    return (t.crest_factor / crest_scale) + 0.5 * (t.kurtosis / kurt_scale) + sens_val;
}

inline kv_head_dtype promote_min_dtype(kv_head_dtype dt, kv_head_dtype min_dt) {
    return dtype_rank(dt) < dtype_rank(min_dt) ? min_dt : dt;
}

inline kv_head_dtype classify_tensor(
        const head_tensor_stats &    t,
        const head_kv_summary &      head,
        const head_kv_alloc_config & cfg,
        bool &                       out_critical) {
    const bool sink_head = head.head_idx < cfg.protect_first_n_heads;
    const bool is_high   = is_tensor_high_critical(t, head, cfg);
    const bool is_mid    = is_tensor_mid_critical(t, head, cfg);

    kv_head_dtype dt = kv_head_dtype::Q4_0;
    if (is_high) {
        dt = kv_head_dtype::F16;
    } else if (is_mid) {
        dt = kv_head_dtype::Q8_0;
    } else if (t.crest_factor >= cfg.iq4_crest_thresh) {
        dt = kv_head_dtype::IQ4_NL;
    }

    out_critical = sink_head || is_high || is_mid;
    if (out_critical) {
        dt = promote_min_dtype(dt, cfg.critical_min_dtype);
    }
    return dt;
}

inline head_kv_alloc_result make_error(alloc_status st) {
    head_kv_alloc_result r;
    r.status   = st;
    r.feasible = false;
    return r;
}

inline head_kv_alloc_result make_fallback(
        alloc_status                 st,
        const head_kv_alloc_config & cfg,
        int64_t                      n_tokens) {
    head_kv_alloc_result r;
    r.status            = st;
    r.n_heads           = cfg.n_heads;
    r.head_dim          = cfg.head_dim;
    r.n_tokens_budgeted = n_tokens;

    const kv_head_dtype fb = dtype_is_compatible(cfg.default_dtype, cfg.head_dim)
        ? cfg.default_dtype
        : kv_head_dtype::F16;
    r.fallback_dtype = fb;

    r.allocations.resize(static_cast<size_t>(cfg.n_heads));
    for (int32_t h = 0; h < cfg.n_heads; ++h) {
        head_kv_assignment & a = r.allocations[static_cast<size_t>(h)];
        const bool sink = h < cfg.protect_first_n_heads;
        const kv_head_dtype dt = (sink && cfg.strict_critical_protection)
            ? detail::promote_min_dtype(fb, cfg.critical_min_dtype)
            : fb;
        a.head_idx   = h;
        a.k_dtype    = dt;
        a.v_dtype    = dt;
        a.k_critical = sink;
        a.v_critical = sink;
        a.k_score    = 0.0;
        a.v_score    = 0.0;
    }

    if (!compute_total_kv_bytes(r.allocations, cfg.head_dim, n_tokens,
                                r.kv_bytes_baseline_f16, r.kv_bytes_allocated)) {
        return make_error(alloc_status::ERROR_OVERFLOW);
    }
    if (r.kv_bytes_allocated == 0ULL) {
        return make_error(alloc_status::ERROR_INVALID_INPUT);
    }
    r.compression_ratio = static_cast<double>(r.kv_bytes_baseline_f16) /
                          static_cast<double>(r.kv_bytes_allocated);
    if (!std::isfinite(r.compression_ratio) || r.compression_ratio < 1.0) {
        return make_error(alloc_status::ERROR_OVERFLOW);
    }
    r.feasible = !is_budget_active(cfg) || (r.kv_bytes_allocated <= cfg.target_kv_bytes);
    return r;
}

struct downgrade_candidate {
    int32_t head_idx = 0;
    bool    is_v     = false;
    bool    both_kv  = false;
    double  score    = 0.0;
    bool    critical = false;
};

} // namespace detail

// Computes per-head (k_dtype, v_dtype) allocation from online prefill stats.
inline head_kv_alloc_result allocate_head_kv_dtypes(
        const kv_prefill_stats &     stats,
        const head_kv_alloc_config & cfg) {
    if (!validate_config(cfg)) {
        return detail::make_error(alloc_status::ERROR_INVALID_INPUT);
    }

    // Determine the token horizon used for byte calculations.
    const int64_t n_tokens_budgeted = cfg.budget_tokens > 0
        ? cfg.budget_tokens
        : (stats.n_tokens > 0 ? stats.n_tokens : 1);

    if (stats.n_tokens < 0) {
        return detail::make_error(alloc_status::ERROR_INVALID_INPUT);
    }
    if (stats.n_heads < 0 || stats.head_dim < 0) {
        return detail::make_error(alloc_status::ERROR_INVALID_INPUT);
    }

    // Reject explicit geometry mismatches fail-closed.
    if (stats.n_heads > 0 && stats.n_heads != cfg.n_heads) {
        return detail::make_error(alloc_status::ERROR_INVALID_INPUT);
    }
    if (stats.head_dim > 0 && stats.head_dim != cfg.head_dim) {
        return detail::make_error(alloc_status::ERROR_INVALID_INPUT);
    }

    // Non-finite flag on summary triggers safe fallback.
    if (stats.has_non_finite) {
        return detail::make_fallback(alloc_status::FALLBACK_NON_FINITE_STATS, cfg, n_tokens_budgeted);
    }

    // Missing/empty prefill stats -> safe baseline fallback.
    if (stats.heads.empty()) {
        return detail::make_fallback(alloc_status::FALLBACK_EMPTY_STATS, cfg, n_tokens_budgeted);
    }

    // Mismatched head vector length -> hard input error.
    if (stats.heads.size() != static_cast<size_t>(cfg.n_heads)) {
        return detail::make_error(alloc_status::ERROR_INVALID_INPUT);
    }

    // Validate per-head integrity before classifying.
    for (int32_t h = 0; h < cfg.n_heads; ++h) {
        const head_kv_summary & hs = stats.heads[static_cast<size_t>(h)];
        if (hs.head_idx != h) {
            return detail::make_error(alloc_status::ERROR_INVALID_INPUT);
        }
        if (hs.k.has_non_finite || hs.v.has_non_finite ||
            !detail::tensor_stats_valid(hs.k) || !detail::tensor_stats_valid(hs.v)) {
            return detail::make_fallback(alloc_status::FALLBACK_NON_FINITE_STATS, cfg, n_tokens_budgeted);
        }
        if (hs.has_sensitivity && (!std::isfinite(hs.sensitivity) || hs.sensitivity < 0.0)) {
            return detail::make_fallback(alloc_status::FALLBACK_NON_FINITE_STATS, cfg, n_tokens_budgeted);
        }
        if (hs.has_attn_entropy && (!std::isfinite(hs.attn_entropy) || hs.attn_entropy < 0.0)) {
            return detail::make_fallback(alloc_status::FALLBACK_NON_FINITE_STATS, cfg, n_tokens_budgeted);
        }
        if (hs.k.n_tokens != stats.n_tokens || hs.v.n_tokens != stats.n_tokens) {
            return detail::make_error(alloc_status::ERROR_INVALID_INPUT);
        }
    }

    // Insufficient prefill tokens -> safe baseline fallback.
    if (stats.n_tokens < cfg.min_prefill_tokens) {
        return detail::make_fallback(alloc_status::FALLBACK_INSUFFICIENT_DATA, cfg, n_tokens_budgeted);
    }

    // Check block alignment for quantized dtypes (32-element blocks).
    if (!dtype_is_compatible(kv_head_dtype::Q8_0, cfg.head_dim) ||
        !dtype_is_compatible(kv_head_dtype::Q4_0, cfg.head_dim) ||
        !dtype_is_compatible(kv_head_dtype::IQ4_NL, cfg.head_dim)) {
        return detail::make_fallback(alloc_status::FALLBACK_UNALIGNED_HEAD_DIM, cfg, n_tokens_budgeted);
    }

    // Verify F16 byte calculation does not overflow.
    uint64_t f16_check = 0ULL;
    if (!checked_head_bytes(kv_head_dtype::F16, cfg.head_dim, n_tokens_budgeted, f16_check)) {
        return detail::make_error(alloc_status::ERROR_OVERFLOW);
    }

    head_kv_alloc_result res;
    res.n_heads           = cfg.n_heads;
    res.head_dim          = cfg.head_dim;
    res.n_tokens_budgeted = n_tokens_budgeted;
    res.fallback_dtype    = cfg.default_dtype;
    res.allocations.resize(static_cast<size_t>(cfg.n_heads));

    // Step 1: initial quality-first per-head classification.
    for (int32_t h = 0; h < cfg.n_heads; ++h) {
        const head_kv_summary & hs = stats.heads[static_cast<size_t>(h)];
        head_kv_assignment &    a  = res.allocations[static_cast<size_t>(h)];
        a.head_idx = h;

        const double sk = detail::compute_tensor_score(hs.k, hs, cfg);
        const double sv = detail::compute_tensor_score(hs.v, hs, cfg);
        if (!std::isfinite(sk) || !std::isfinite(sv)) {
            return detail::make_fallback(alloc_status::FALLBACK_NON_FINITE_STATS, cfg, n_tokens_budgeted);
        }
        a.k_score = sk;
        a.v_score = sv;

        bool k_crit = false;
        bool v_crit = false;
        kv_head_dtype kd = detail::classify_tensor(hs.k, hs, cfg, k_crit);
        kv_head_dtype vd = detail::classify_tensor(hs.v, hs, cfg, v_crit);

        if (!cfg.allow_asymmetric_kv) {
            const kv_head_dtype sym_dt   = dtype_rank(kd) >= dtype_rank(vd) ? kd : vd;
            const bool          sym_crit = k_crit || v_crit;
            kd = sym_dt;
            vd = sym_dt;
            k_crit = sym_crit;
            v_crit = sym_crit;
        }

        a.k_dtype    = kd;
        a.v_dtype    = vd;
        a.k_critical = k_crit;
        a.v_critical = v_crit;
    }

    if (!detail::compute_total_kv_bytes(res.allocations, cfg.head_dim, n_tokens_budgeted,
                                        res.kv_bytes_baseline_f16, res.kv_bytes_allocated)) {
        return detail::make_error(alloc_status::ERROR_OVERFLOW);
    }

    // Step 2: budget-constrained greedy downgrade (lowest score first) while
    // respecting strict critical-head protection floors.
    const bool budget_active = is_budget_active(cfg);
    if (budget_active && res.kv_bytes_allocated > cfg.target_kv_bytes) {
        std::vector<detail::downgrade_candidate> cands;
        if (cfg.allow_asymmetric_kv) {
            cands.reserve(static_cast<size_t>(cfg.n_heads) * 2U);
            for (const head_kv_assignment & a : res.allocations) {
                cands.push_back(detail::downgrade_candidate{a.head_idx, true,  false, a.v_score, a.v_critical});
                cands.push_back(detail::downgrade_candidate{a.head_idx, false, false, a.k_score, a.k_critical});
            }
        } else {
            cands.reserve(static_cast<size_t>(cfg.n_heads));
            for (const head_kv_assignment & a : res.allocations) {
                cands.push_back(detail::downgrade_candidate{
                    a.head_idx, false, true, std::max(a.k_score, a.v_score), a.k_critical || a.v_critical
                });
            }
        }

        std::sort(cands.begin(), cands.end(), [](const detail::downgrade_candidate & x,
                                                 const detail::downgrade_candidate & y) {
            if (x.score != y.score) {
                return x.score < y.score;
            }
            if (x.head_idx != y.head_idx) {
                return x.head_idx < y.head_idx;
            }
            // Prefer stepping V before K on exact ties.
            return x.is_v && !y.is_v;
        });

        auto can_step = [&](const detail::downgrade_candidate & c, kv_head_dtype target_dt) -> bool {
            const head_kv_assignment & a = res.allocations[static_cast<size_t>(c.head_idx)];
            if (cfg.strict_critical_protection && c.critical &&
                dtype_rank(target_dt) < dtype_rank(cfg.critical_min_dtype)) {
                return false;
            }
            if (c.both_kv) {
                return dtype_rank(a.k_dtype) > dtype_rank(target_dt);
            }
            const kv_head_dtype cur = c.is_v ? a.v_dtype : a.k_dtype;
            return dtype_rank(cur) > dtype_rank(target_dt);
        };

        auto apply_step = [&](const detail::downgrade_candidate & c, kv_head_dtype from_dt, kv_head_dtype to_dt) -> bool {
            if (!can_step(c, to_dt)) {
                return true;
            }
            head_kv_assignment & a = res.allocations[static_cast<size_t>(c.head_idx)];
            if (c.both_kv) {
                if (a.k_dtype != from_dt || a.v_dtype != from_dt) {
                    return true;
                }
                a.k_dtype = to_dt;
                a.v_dtype = to_dt;
            } else {
                kv_head_dtype & cur = c.is_v ? a.v_dtype : a.k_dtype;
                if (cur != from_dt) {
                    return true;
                }
                cur = to_dt;
            }
            return detail::compute_total_kv_bytes(res.allocations, cfg.head_dim, n_tokens_budgeted,
                                                  res.kv_bytes_baseline_f16, res.kv_bytes_allocated);
        };

        // Pass A: non-critical F16 -> Q8_0 (largest byte savings with minimal error).
        for (const detail::downgrade_candidate & c : cands) {
            if (res.kv_bytes_allocated <= cfg.target_kv_bytes) {
                break;
            }
            if (!c.critical && !apply_step(c, kv_head_dtype::F16, kv_head_dtype::Q8_0)) {
                return detail::make_error(alloc_status::ERROR_OVERFLOW);
            }
        }
        // Pass B: non-critical Q8_0 -> IQ4_NL.
        for (const detail::downgrade_candidate & c : cands) {
            if (res.kv_bytes_allocated <= cfg.target_kv_bytes) {
                break;
            }
            if (!c.critical && !apply_step(c, kv_head_dtype::Q8_0, kv_head_dtype::IQ4_NL)) {
                return detail::make_error(alloc_status::ERROR_OVERFLOW);
            }
        }
        // Pass C: critical F16 -> Q8_0 only when permitted by critical_min_dtype (or non-strict).
        for (const detail::downgrade_candidate & c : cands) {
            if (res.kv_bytes_allocated <= cfg.target_kv_bytes) {
                break;
            }
            if (c.critical && !apply_step(c, kv_head_dtype::F16, kv_head_dtype::Q8_0)) {
                return detail::make_error(alloc_status::ERROR_OVERFLOW);
            }
        }
        // Pass D: if strict_critical_protection is explicitly disabled, allow Q8_0 -> IQ4_NL on critical.
        if (!cfg.strict_critical_protection) {
            for (const detail::downgrade_candidate & c : cands) {
                if (res.kv_bytes_allocated <= cfg.target_kv_bytes) {
                    break;
                }
                if (c.critical && !apply_step(c, kv_head_dtype::Q8_0, kv_head_dtype::IQ4_NL)) {
                    return detail::make_error(alloc_status::ERROR_OVERFLOW);
                }
            }
        }
    }

    if (res.kv_bytes_allocated == 0ULL) {
        return detail::make_error(alloc_status::ERROR_INVALID_INPUT);
    }
    res.compression_ratio = static_cast<double>(res.kv_bytes_baseline_f16) /
                            static_cast<double>(res.kv_bytes_allocated);
    if (!std::isfinite(res.compression_ratio) || res.compression_ratio < 1.0) {
        return detail::make_error(alloc_status::ERROR_OVERFLOW);
    }

    if (budget_active && res.kv_bytes_allocated > cfg.target_kv_bytes) {
        res.status   = alloc_status::INFEASIBLE_BUDGET;
        res.feasible = false;
    } else {
        res.status   = alloc_status::OK;
        res.feasible = true;
    }
    return res;
}

// Verifies every structural, byte-accounting, budget, and critical-head
// invariant of an allocation result. Optionally cross-checks against the
// originating prefill stats.
inline bool verify_allocation_invariants(
        const head_kv_alloc_result & result,
        const head_kv_alloc_config & cfg,
        const kv_prefill_stats *     stats      = nullptr,
        std::string *                out_reason = nullptr) {
    auto fail_with = [&](const char * msg) -> bool {
        if (out_reason != nullptr) {
            *out_reason = msg;
        }
        return false;
    };

    if (result.status == alloc_status::ERROR_INVALID_INPUT ||
        result.status == alloc_status::ERROR_OVERFLOW) {
        if (result.feasible) {
            return fail_with("error status must not be marked feasible");
        }
        if (!result.allocations.empty()) {
            return fail_with("error status must have empty allocations");
        }
        return true;
    }

    if (!validate_config(cfg)) {
        return fail_with("config is invalid for non-error allocation result");
    }
    if (result.n_heads != cfg.n_heads || result.head_dim != cfg.head_dim) {
        return fail_with("result dimensions do not match config");
    }
    if (result.n_tokens_budgeted <= 0) {
        return fail_with("n_tokens_budgeted must be positive");
    }
    if (result.allocations.size() != static_cast<size_t>(cfg.n_heads)) {
        return fail_with("allocation vector length does not match n_heads");
    }

    for (int32_t h = 0; h < cfg.n_heads; ++h) {
        const head_kv_assignment & a = result.allocations[static_cast<size_t>(h)];
        if (a.head_idx != h) {
            return fail_with("head_idx mismatch in allocation vector");
        }
        if (!dtype_is_compatible(a.k_dtype, cfg.head_dim) ||
            !dtype_is_compatible(a.v_dtype, cfg.head_dim)) {
            return fail_with("assigned dtype is invalid or incompatible with head_dim");
        }
    }

    uint64_t expected_f16   = 0ULL;
    uint64_t expected_alloc = 0ULL;
    if (!detail::compute_total_kv_bytes(result.allocations, cfg.head_dim, result.n_tokens_budgeted,
                                        expected_f16, expected_alloc)) {
        return fail_with("byte accounting overflow in verifier");
    }
    if (result.kv_bytes_baseline_f16 != expected_f16) {
        return fail_with("kv_bytes_baseline_f16 mismatch");
    }
    if (result.kv_bytes_allocated != expected_alloc) {
        return fail_with("kv_bytes_allocated mismatch");
    }
    if (result.kv_bytes_allocated == 0ULL || result.kv_bytes_allocated > result.kv_bytes_baseline_f16) {
        return fail_with("allocated bytes out of valid (0, baseline_f16] range");
    }

    const double expected_ratio = static_cast<double>(expected_f16) /
                                  static_cast<double>(expected_alloc);
    if (!std::isfinite(result.compression_ratio) || result.compression_ratio < 1.0) {
        return fail_with("compression_ratio must be finite and >= 1.0");
    }
    if (std::fabs(result.compression_ratio - expected_ratio) > 1e-9 * expected_ratio) {
        return fail_with("compression_ratio mismatch");
    }

    const bool budget_active = is_budget_active(cfg);
    if (is_fallback_status(result.status)) {
        if (!dtype_is_compatible(result.fallback_dtype, cfg.head_dim)) {
            return fail_with("fallback_dtype incompatible with head_dim");
        }
        for (int32_t h = 0; h < cfg.n_heads; ++h) {
            const head_kv_assignment & a = result.allocations[static_cast<size_t>(h)];
            const bool sink = h < cfg.protect_first_n_heads;
            const kv_head_dtype expected_dt = (sink && cfg.strict_critical_protection)
                ? detail::promote_min_dtype(result.fallback_dtype, cfg.critical_min_dtype)
                : result.fallback_dtype;
            if (sink && cfg.strict_critical_protection) {
                if (dtype_rank(a.k_dtype) < dtype_rank(cfg.critical_min_dtype) ||
                    dtype_rank(a.v_dtype) < dtype_rank(cfg.critical_min_dtype)) {
                    return fail_with("fallback sink head dropped below critical_min_dtype");
                }
                if (!a.k_critical || !a.v_critical) {
                    return fail_with("fallback sink head missing critical flag");
                }
            }
            if (a.k_dtype != expected_dt || a.v_dtype != expected_dt) {
                return fail_with("fallback allocation dtype mismatch");
            }
        }
        const bool expected_feasible = !budget_active || (result.kv_bytes_allocated <= cfg.target_kv_bytes);
        if (result.feasible != expected_feasible) {
            return fail_with("fallback feasible flag mismatch");
        }
        return true;
    }

    if (result.status != alloc_status::OK && result.status != alloc_status::INFEASIBLE_BUDGET) {
        return fail_with("unknown allocation status");
    }

    for (int32_t h = 0; h < cfg.n_heads; ++h) {
        const head_kv_assignment & a = result.allocations[static_cast<size_t>(h)];
        if (!cfg.allow_asymmetric_kv && a.k_dtype != a.v_dtype) {
            return fail_with("asymmetric dtype assigned when allow_asymmetric_kv is false");
        }
        if (cfg.strict_critical_protection) {
            if (a.k_critical && dtype_rank(a.k_dtype) < dtype_rank(cfg.critical_min_dtype)) {
                return fail_with("critical K head dropped below critical_min_dtype");
            }
            if (a.v_critical && dtype_rank(a.v_dtype) < dtype_rank(cfg.critical_min_dtype)) {
                return fail_with("critical V head dropped below critical_min_dtype");
            }
        }
        if (stats != nullptr && stats->heads.size() == static_cast<size_t>(cfg.n_heads)) {
            const head_kv_summary & hs = stats->heads[static_cast<size_t>(h)];
            const bool k_must_protect = (h < cfg.protect_first_n_heads) ||
                                        detail::is_tensor_high_critical(hs.k, hs, cfg) ||
                                        detail::is_tensor_mid_critical(hs.k, hs, cfg);
            const bool v_must_protect = (h < cfg.protect_first_n_heads) ||
                                        detail::is_tensor_high_critical(hs.v, hs, cfg) ||
                                        detail::is_tensor_mid_critical(hs.v, hs, cfg);
            if (k_must_protect && !a.k_critical) {
                return fail_with("critical K head missing k_critical flag");
            }
            if (v_must_protect && !a.v_critical) {
                return fail_with("critical V head missing v_critical flag");
            }
            if (cfg.strict_critical_protection) {
                if (k_must_protect && dtype_rank(a.k_dtype) < dtype_rank(cfg.critical_min_dtype)) {
                    return fail_with("critical K head from stats violated protection floor");
                }
                if (v_must_protect && dtype_rank(a.v_dtype) < dtype_rank(cfg.critical_min_dtype)) {
                    return fail_with("critical V head from stats violated protection floor");
                }
            }
        }
    }

    if (result.status == alloc_status::OK) {
        if (!result.feasible) {
            return fail_with("OK status must be feasible");
        }
        if (budget_active && result.kv_bytes_allocated > cfg.target_kv_bytes) {
            return fail_with("OK allocation exceeds target_kv_bytes");
        }
    } else {
        if (result.feasible) {
            return fail_with("INFEASIBLE_BUDGET status must not be feasible");
        }
        if (!budget_active || result.kv_bytes_allocated <= cfg.target_kv_bytes) {
            return fail_with("INFEASIBLE_BUDGET status returned when budget is inactive or satisfied");
        }
    }
    return true;
}

} // namespace server_kv_head_alloc
