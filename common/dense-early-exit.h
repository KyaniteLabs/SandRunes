#pragma once

// Dependency-free C++17 runtime controller for dense-model early exit / layer
// skipping (CALM / LayerSkip style) with exact per-layer KV-state
// synchronization and rolling quality-floor guarding.
//
// Strictly header-only, ASCII-only, no external dependencies, no environment
// mutation, and fail-closed validation on all configs, inputs, and states.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <vector>

enum class dense_early_exit_status : uint8_t {
    OK = 0,
    INVALID_CONFIG,
    INVALID_INPUT,
    INVALID_STATE,
    POSITION_OVERFLOW,
    LAYER_OUT_OF_RANGE,
    NOT_INITIALIZED,
};

enum class dense_early_exit_kv_sync_mode : uint8_t {
    // Skip KV writes on exited layers and backfill stale positions on next full pass.
    DEFERRED_BATCH_BACKFILL = 0,
    // Copy/project the exit layer hidden state into skipped layers' KV slots.
    COPY_LAST_HIDDEN_KV = 1,
    // Never skip KV writes; always run full depth.
    FORCE_FULL_PASS = 2,
};

enum class dense_early_exit_action : uint8_t {
    CONTINUE = 0,
    EXIT_EARLY = 1,
    FORCE_FULL_PASS = 2,
};

enum class dense_early_exit_kv_plan_kind : uint8_t {
    NONE = 0,
    COPY_LAST_HIDDEN_KV = 1,
    DEFERRED_BATCH_BACKFILL = 2,
    FORCE_FULL_PASS = 3,
};

enum class dense_early_exit_reason : uint8_t {
    NONE = 0,
    CONFIDENCE_MET = 1,
    PREFILL_FORCED_FULL = 2,
    RECURRENT_SSM_FORCED_FULL = 3,
    AUDIT_FORCED_FULL = 4,
    KV_LAG_FORCED_FULL = 5,
    QUALITY_GUARD_DISABLED = 6,
    BELOW_MIN_EXIT_LAYER = 7,
    CONFIDENCE_NOT_MET = 8,
    PATIENCE_NOT_MET = 9,
    LAST_LAYER_REACHED = 10,
    SYNC_MODE_FORCED_FULL = 11,
};

struct dense_early_exit_config {
    int32_t n_layers = 0;       // must be >= 1
    int32_t min_exit_layer = 0; // must satisfy 0 <= min_exit_layer < n_layers
    int32_t check_stride = 1;   // check every N layers from min_exit_layer (>= 1)
    int32_t patience = 1;       // consecutive confident matching check layers (>= 1)

    // Confidence predicate:
    //   (p_top1 - p_top2 >= min_margin && normalized_entropy <= max_entropy)
    // OR (when use_exit_head_conf && observation.has_exit_head_conf):
    //   (exit_head_conf >= min_conf)
    double min_margin = 0.35;
    double max_entropy = 0.45;
    bool   use_exit_head_conf = false;
    double min_conf = 0.85;

    // KV-state synchronization policy.
    dense_early_exit_kv_sync_mode kv_sync_mode = dense_early_exit_kv_sync_mode::DEFERRED_BATCH_BACKFILL;
    // Maximum allowed lag (t - kv_exact_pos[layer]) before forcing a full pass.
    // lag == 0 forbids any stale KV (always forces full pass).
    int32_t max_kv_lag = 4;

    // Optional per-layer recurrent/SSM mask. Empty means all layers are attention/dense.
    // When any layer is recurrent (or has_recurrent_layers is true), every token
    // executes full depth so recurrent state cannot drift.
    std::vector<uint8_t> layer_is_recurrent;
    bool has_recurrent_layers = false;

    // Quality-floor guard via periodic full-pass verification audits.
    int32_t audit_every_n = 16;          // 0 disables periodic audits
    int32_t audit_window = 16;           // rolling window length (>= 1)
    int32_t min_audit_samples = 4;       // samples required before tightening (>= 1)
    double  min_agreement_rate = 0.90;   // [0, 1]
    double  collapse_agreement_rate = 0.60; // [0, min_agreement_rate]
    double  margin_tighten_step = 0.05;  // [0, 1]
    int32_t layer_raise_step = 1;        // >= 0
};

struct dense_early_exit_observation {
    int32_t layer_index = -1;
    int32_t top1_token_id = -1;
    int32_t top2_token_id = -1;       // optional; if >= 0 must differ from top1_token_id
    double  p_top1 = 0.0;             // finite, [0, 1]
    double  p_top2 = 0.0;             // finite, [0, 1], p_top2 <= p_top1
    double  normalized_entropy = 1.0; // finite, [0, 1]
    bool    has_exit_head_conf = false;
    double  exit_head_conf = 0.0;     // finite, [0, 1] when has_exit_head_conf is true
};

struct dense_early_exit_token_decision {
    bool                    force_full_pass = false;
    bool                    is_audit_pass = false;
    dense_early_exit_reason reason = dense_early_exit_reason::NONE;
    int64_t                 current_max_kv_lag = 0;
    int64_t                 current_max_exact_lag = 0;
};

struct dense_early_exit_layer_decision {
    dense_early_exit_action action = dense_early_exit_action::CONTINUE;
    dense_early_exit_reason reason = dense_early_exit_reason::NONE;
    int32_t                 exit_layer = -1;
    int32_t                 consecutive_hits = 0;
    double                  margin = 0.0;
    double                  normalized_entropy = 1.0;
};

struct dense_early_exit_kv_plan {
    dense_early_exit_kv_plan_kind kind = dense_early_exit_kv_plan_kind::NONE;
    int32_t source_layer = -1;
    int32_t first_stale_layer = -1;
    int32_t last_stale_layer = -1;
    int64_t range_start_pos = -1;
    int64_t range_end_pos = -1;
    int64_t max_lag_after = 0;
    int64_t max_exact_lag_after = 0;
    bool    backfill_executed = false;
    int32_t pending_stale_layers = 0;
    int32_t pending_approx_layers = 0;
};

namespace dense_early_exit_detail {

inline bool is_unit_finite(double v) {
    return std::isfinite(v) && v >= 0.0 && v <= 1.0;
}

inline bool is_valid_sync_mode(dense_early_exit_kv_sync_mode m) {
    return m == dense_early_exit_kv_sync_mode::DEFERRED_BATCH_BACKFILL ||
           m == dense_early_exit_kv_sync_mode::COPY_LAST_HIDDEN_KV ||
           m == dense_early_exit_kv_sync_mode::FORCE_FULL_PASS;
}

// Overflow-safe computation of (pos - populated) >= limit for pos >= 0,
// pos < INT64_MAX, populated >= -1, limit >= 0.
inline bool lag_reaches_limit(int64_t pos, int64_t populated, int64_t limit) {
    if (limit <= 0) {
        return true;
    }
    if (populated >= pos) {
        return false;
    }
    const uint64_t upos = static_cast<uint64_t>(pos);
    const uint64_t delta = (populated < 0)
        ? (upos + static_cast<uint64_t>(-populated))
        : (upos - static_cast<uint64_t>(populated));
    return delta >= static_cast<uint64_t>(limit);
}

// Overflow-safe non-negative lag (pos - populated) for pos >= 0, pos < INT64_MAX,
// populated >= -1, populated <= pos.
inline int64_t compute_lag_safe(int64_t pos, int64_t populated) {
    if (pos < 0 || pos == std::numeric_limits<int64_t>::max() || populated >= pos) {
        return 0;
    }
    const uint64_t upos = static_cast<uint64_t>(pos);
    const uint64_t delta = (populated < 0)
        ? (upos + static_cast<uint64_t>(-populated))
        : (upos - static_cast<uint64_t>(populated));
    const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    return static_cast<int64_t>(delta > max_i64 ? max_i64 : delta);
}

inline double compute_norm_entropy(const std::vector<double> & probs) {
    if (probs.size() <= 1u) {
        return 0.0;
    }
    double h = 0.0;
    for (double p : probs) {
        if (p > 0.0) {
            h -= p * std::log(p);
        }
    }
    const double max_h = std::log(static_cast<double>(probs.size()));
    if (!(max_h > 0.0) || !std::isfinite(h)) {
        return 1.0;
    }
    const double norm = h / max_h;
    if (norm < 0.0) {
        return 0.0;
    }
    if (norm > 1.0) {
        return 1.0;
    }
    return norm;
}

} // namespace dense_early_exit_detail

inline dense_early_exit_status dense_early_exit_validate_config(const dense_early_exit_config & cfg) {
    if (cfg.n_layers <= 0) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (cfg.min_exit_layer < 0 || cfg.min_exit_layer >= cfg.n_layers) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (cfg.check_stride <= 0 || cfg.patience <= 0) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (cfg.max_kv_lag < 0) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (!dense_early_exit_detail::is_valid_sync_mode(cfg.kv_sync_mode)) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (!dense_early_exit_detail::is_unit_finite(cfg.min_margin) ||
        !dense_early_exit_detail::is_unit_finite(cfg.max_entropy) ||
        !dense_early_exit_detail::is_unit_finite(cfg.min_conf) ||
        !dense_early_exit_detail::is_unit_finite(cfg.min_agreement_rate) ||
        !dense_early_exit_detail::is_unit_finite(cfg.collapse_agreement_rate) ||
        !dense_early_exit_detail::is_unit_finite(cfg.margin_tighten_step)) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (cfg.collapse_agreement_rate > cfg.min_agreement_rate) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (cfg.audit_every_n < 0 || cfg.audit_window <= 0 || cfg.min_audit_samples <= 0) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (cfg.layer_raise_step < 0) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (!cfg.layer_is_recurrent.empty() &&
        cfg.layer_is_recurrent.size() != static_cast<size_t>(cfg.n_layers)) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    return dense_early_exit_status::OK;
}

inline dense_early_exit_status dense_early_exit_validate_observation(
    const dense_early_exit_observation & obs,
    int32_t                              n_layers) {
    if (n_layers <= 0) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (obs.layer_index < 0 || obs.layer_index >= n_layers) {
        return dense_early_exit_status::LAYER_OUT_OF_RANGE;
    }
    if (obs.top1_token_id < 0) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    if (obs.top2_token_id >= 0 && obs.top2_token_id == obs.top1_token_id) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    if (!dense_early_exit_detail::is_unit_finite(obs.p_top1) ||
        !dense_early_exit_detail::is_unit_finite(obs.p_top2) ||
        !dense_early_exit_detail::is_unit_finite(obs.normalized_entropy)) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    if (obs.p_top2 > obs.p_top1) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    if (obs.p_top1 + obs.p_top2 > 1.0 + 1e-6) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    if (obs.has_exit_head_conf && !dense_early_exit_detail::is_unit_finite(obs.exit_head_conf)) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    return dense_early_exit_status::OK;
}

// Fail-closed validation for pre-sorted descending probability lists.
inline dense_early_exit_status dense_early_exit_validate_sorted_probs(
    const std::vector<double> & probs,
    double                      sum_tol = 1e-3) {
    if (probs.empty() || !std::isfinite(sum_tol) || sum_tol < 0.0) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    double sum = 0.0;
    double prev = 1.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        const double p = probs[i];
        if (!dense_early_exit_detail::is_unit_finite(p)) {
            return dense_early_exit_status::INVALID_INPUT;
        }
        if (i > 0 && p > prev) {
            return dense_early_exit_status::INVALID_INPUT;
        }
        prev = p;
        sum += p;
    }
    if (!std::isfinite(sum) || sum > 1.0 + sum_tol) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    return dense_early_exit_status::OK;
}

// Fail-closed validation for pre-sorted descending logits.
inline dense_early_exit_status dense_early_exit_validate_sorted_logits(
    const std::vector<double> & logits) {
    if (logits.empty()) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) {
            return dense_early_exit_status::INVALID_INPUT;
        }
        if (i > 0 && logits[i] > logits[i - 1]) {
            return dense_early_exit_status::INVALID_INPUT;
        }
    }
    return dense_early_exit_status::OK;
}

// Compute a validated observation directly from raw logits (any finite real values).
inline dense_early_exit_status dense_early_exit_observation_from_logits(
    int32_t                        layer_index,
    int32_t                        n_layers,
    const std::vector<double> &    logits,
    dense_early_exit_observation & out,
    bool                           require_sorted_desc = false) {
    if (n_layers <= 0) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (layer_index < 0 || layer_index >= n_layers) {
        return dense_early_exit_status::LAYER_OUT_OF_RANGE;
    }
    if (logits.empty() || logits.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    if (require_sorted_desc) {
        const dense_early_exit_status s = dense_early_exit_validate_sorted_logits(logits);
        if (s != dense_early_exit_status::OK) {
            return s;
        }
    }
    double max_logit = -std::numeric_limits<double>::infinity();
    int32_t top1_id = 0;
    int32_t top2_id = -1;
    double max2_logit = -std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < logits.size(); ++i) {
        const double v = logits[i];
        if (!std::isfinite(v)) {
            return dense_early_exit_status::INVALID_INPUT;
        }
        if (i == 0 || v > max_logit) {
            if (i > 0) {
                top2_id = top1_id;
                max2_logit = max_logit;
            }
            top1_id = static_cast<int32_t>(i);
            max_logit = v;
        } else if (top2_id < 0 || v > max2_logit) {
            top2_id = static_cast<int32_t>(i);
            max2_logit = v;
        }
    }

    std::vector<double> probs(logits.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const double e = std::exp(logits[i] - max_logit);
        if (!std::isfinite(e) || e < 0.0) {
            return dense_early_exit_status::INVALID_INPUT;
        }
        probs[i] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    for (double & p : probs) {
        p /= sum;
        if (!dense_early_exit_detail::is_unit_finite(p)) {
            return dense_early_exit_status::INVALID_INPUT;
        }
    }

    dense_early_exit_observation obs;
    obs.layer_index = layer_index;
    obs.top1_token_id = top1_id;
    obs.top2_token_id = top2_id;
    obs.p_top1 = probs[static_cast<size_t>(top1_id)];
    obs.p_top2 = (top2_id >= 0) ? probs[static_cast<size_t>(top2_id)] : 0.0;
    if (obs.p_top2 > obs.p_top1) {
        obs.p_top2 = obs.p_top1;
    }
    obs.normalized_entropy = dense_early_exit_detail::compute_norm_entropy(probs);
    obs.has_exit_head_conf = false;
    obs.exit_head_conf = 0.0;

    const dense_early_exit_status vstat = dense_early_exit_validate_observation(obs, n_layers);
    if (vstat != dense_early_exit_status::OK) {
        return vstat;
    }
    out = obs;
    return dense_early_exit_status::OK;
}

// Compute a validated observation directly from a probability distribution.
// Rejects negative, >1, non-finite, unnormalized, or (optionally) unsorted inputs.
inline dense_early_exit_status dense_early_exit_observation_from_probs(
    int32_t                        layer_index,
    int32_t                        n_layers,
    const std::vector<double> &    probs,
    dense_early_exit_observation & out,
    bool                           require_sorted_desc = false,
    double                         sum_tol = 1e-3) {
    if (n_layers <= 0) {
        return dense_early_exit_status::INVALID_CONFIG;
    }
    if (layer_index < 0 || layer_index >= n_layers) {
        return dense_early_exit_status::LAYER_OUT_OF_RANGE;
    }
    if (probs.empty() || probs.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    if (!std::isfinite(sum_tol) || sum_tol < 0.0) {
        return dense_early_exit_status::INVALID_INPUT;
    }
    double sum = 0.0;
    int32_t top1_id = 0;
    int32_t top2_id = -1;
    double p1 = -1.0;
    double p2 = -1.0;

    for (size_t i = 0; i < probs.size(); ++i) {
        const double p = probs[i];
        if (!dense_early_exit_detail::is_unit_finite(p)) {
            return dense_early_exit_status::INVALID_INPUT;
        }
        if (require_sorted_desc && i > 0 && p > probs[i - 1]) {
            return dense_early_exit_status::INVALID_INPUT;
        }
        sum += p;
        if (i == 0 || p > p1) {
            if (i > 0) {
                top2_id = top1_id;
                p2 = p1;
            }
            top1_id = static_cast<int32_t>(i);
            p1 = p;
        } else if (top2_id < 0 || p > p2) {
            top2_id = static_cast<int32_t>(i);
            p2 = p;
        }
    }
    if (!std::isfinite(sum) || std::fabs(sum - 1.0) > sum_tol) {
        return dense_early_exit_status::INVALID_INPUT;
    }

    dense_early_exit_observation obs;
    obs.layer_index = layer_index;
    obs.top1_token_id = top1_id;
    obs.top2_token_id = top2_id;
    obs.p_top1 = p1;
    obs.p_top2 = (top2_id >= 0) ? p2 : 0.0;
    obs.normalized_entropy = dense_early_exit_detail::compute_norm_entropy(probs);
    obs.has_exit_head_conf = false;
    obs.exit_head_conf = 0.0;

    const dense_early_exit_status vstat = dense_early_exit_validate_observation(obs, n_layers);
    if (vstat != dense_early_exit_status::OK) {
        return vstat;
    }
    out = obs;
    return dense_early_exit_status::OK;
}

class dense_early_exit_controller {
public:
    dense_early_exit_controller() = default;

    dense_early_exit_status init(const dense_early_exit_config & cfg) {
        const dense_early_exit_status s = dense_early_exit_validate_config(cfg);
        if (s != dense_early_exit_status::OK) {
            return s;
        }
        cfg_ = cfg;
        any_recurrent_ = cfg_.has_recurrent_layers;
        for (uint8_t r : cfg_.layer_is_recurrent) {
            if (r != 0u) {
                any_recurrent_ = true;
                break;
            }
        }
        initialized_ = true;
        reset();
        return dense_early_exit_status::OK;
    }

    void reset() {
        if (!initialized_) {
            return;
        }
        kv_populated_pos_.assign(static_cast<size_t>(cfg_.n_layers), -1);
        kv_exact_pos_.assign(static_cast<size_t>(cfg_.n_layers), -1);
        last_pos_ = -1;
        total_tokens_ = 0u;
        decode_tokens_ = 0u;
        prefill_tokens_ = 0u;
        early_exit_tokens_ = 0u;
        audit_tokens_ = 0u;
        kv_lag_forced_full_tokens_ = 0u;
        total_layers_executed_ = 0u;
        quality_guard_tightens_ = 0u;
        quality_guard_disables_ = 0u;

        effective_min_exit_layer_ = cfg_.min_exit_layer;
        effective_min_margin_ = cfg_.min_margin;
        effective_min_conf_ = cfg_.min_conf;
        early_exit_disabled_ = false;
        audit_history_.clear();

        clear_active_token();
    }

    bool is_initialized() const { return initialized_; }
    const dense_early_exit_config & config() const { return cfg_; }

    dense_early_exit_status begin_token(
        int64_t                          pos,
        bool                             is_prefill,
        dense_early_exit_token_decision & out) {
        if (!initialized_) {
            return dense_early_exit_status::NOT_INITIALIZED;
        }
        if (in_token_) {
            return dense_early_exit_status::INVALID_STATE;
        }
        if (pos < 0 || pos == std::numeric_limits<int64_t>::max()) {
            return dense_early_exit_status::POSITION_OVERFLOW;
        }
        if (last_pos_ >= 0 && pos <= last_pos_) {
            return dense_early_exit_status::INVALID_INPUT;
        }
        if (total_tokens_ == std::numeric_limits<uint64_t>::max()) {
            return dense_early_exit_status::INVALID_STATE;
        }

        int64_t max_kv_lag = 0;
        int64_t max_exact_lag = 0;
        bool kv_lag_exceeded = false;
        for (int32_t l = 0; l < cfg_.n_layers; ++l) {
            const int64_t lag = dense_early_exit_detail::compute_lag_safe(pos, kv_populated_pos_[static_cast<size_t>(l)]);
            const int64_t exact_lag = dense_early_exit_detail::compute_lag_safe(pos, kv_exact_pos_[static_cast<size_t>(l)]);
            if (lag > max_kv_lag) {
                max_kv_lag = lag;
            }
            if (exact_lag > max_exact_lag) {
                max_exact_lag = exact_lag;
            }
            if (dense_early_exit_detail::lag_reaches_limit(pos, kv_exact_pos_[static_cast<size_t>(l)], cfg_.max_kv_lag)) {
                kv_lag_exceeded = true;
            }
        }

        dense_early_exit_token_decision dec;
        dec.current_max_kv_lag = max_kv_lag;
        dec.current_max_exact_lag = max_exact_lag;

        if (is_prefill) {
            dec.force_full_pass = true;
            dec.reason = dense_early_exit_reason::PREFILL_FORCED_FULL;
        } else if (any_recurrent_) {
            dec.force_full_pass = true;
            dec.reason = dense_early_exit_reason::RECURRENT_SSM_FORCED_FULL;
        } else if (cfg_.kv_sync_mode == dense_early_exit_kv_sync_mode::FORCE_FULL_PASS) {
            dec.force_full_pass = true;
            dec.reason = dense_early_exit_reason::SYNC_MODE_FORCED_FULL;
        } else if (early_exit_disabled_) {
            dec.force_full_pass = true;
            dec.reason = dense_early_exit_reason::QUALITY_GUARD_DISABLED;
        } else if (kv_lag_exceeded) {
            dec.force_full_pass = true;
            dec.reason = dense_early_exit_reason::KV_LAG_FORCED_FULL;
        } else if (cfg_.audit_every_n > 0 &&
                   ((decode_tokens_ + 1u) % static_cast<uint64_t>(cfg_.audit_every_n) == 0u)) {
            dec.force_full_pass = true;
            dec.is_audit_pass = true;
            dec.reason = dense_early_exit_reason::AUDIT_FORCED_FULL;
        } else if (effective_min_exit_layer_ >= cfg_.n_layers - 1) {
            dec.force_full_pass = true;
            dec.reason = dense_early_exit_reason::QUALITY_GUARD_DISABLED;
        }

        in_token_ = true;
        active_pos_ = pos;
        active_is_prefill_ = is_prefill;
        active_force_full_pass_ = dec.force_full_pass;
        active_is_audit_pass_ = dec.is_audit_pass;
        active_reason_ = dec.reason;
        active_last_layer_ = -1;
        active_consecutive_hits_ = 0;
        active_streak_token_id_ = -1;
        active_exit_approved_ = false;
        active_approved_exit_layer_ = -1;
        active_audit_would_exit_ = false;
        active_audit_would_exit_token_id_ = -1;
        active_audit_would_exit_layer_ = -1;

        out = dec;
        return dense_early_exit_status::OK;
    }

    dense_early_exit_status observe_layer(
        const dense_early_exit_observation & obs,
        dense_early_exit_layer_decision &    out) {
        if (!initialized_) {
            return dense_early_exit_status::NOT_INITIALIZED;
        }
        if (!in_token_) {
            return dense_early_exit_status::INVALID_STATE;
        }
        const dense_early_exit_status vstat = dense_early_exit_validate_observation(obs, cfg_.n_layers);
        if (vstat != dense_early_exit_status::OK) {
            return vstat;
        }
        if (obs.layer_index <= active_last_layer_) {
            return dense_early_exit_status::INVALID_INPUT;
        }
        active_last_layer_ = obs.layer_index;

        dense_early_exit_layer_decision dec;
        dec.margin = obs.p_top1 - obs.p_top2;
        dec.normalized_entropy = obs.normalized_entropy;

        if (obs.layer_index >= cfg_.n_layers - 1) {
            dec.action = active_force_full_pass_
                ? dense_early_exit_action::FORCE_FULL_PASS
                : dense_early_exit_action::CONTINUE;
            dec.reason = dense_early_exit_reason::LAST_LAYER_REACHED;
            dec.consecutive_hits = active_consecutive_hits_;
            out = dec;
            return dense_early_exit_status::OK;
        }

        if (active_force_full_pass_ && !active_is_audit_pass_) {
            dec.action = dense_early_exit_action::FORCE_FULL_PASS;
            dec.reason = active_reason_;
            dec.consecutive_hits = 0;
            out = dec;
            return dense_early_exit_status::OK;
        }

        if (obs.layer_index < effective_min_exit_layer_) {
            dec.action = active_is_audit_pass_
                ? dense_early_exit_action::FORCE_FULL_PASS
                : dense_early_exit_action::CONTINUE;
            dec.reason = dense_early_exit_reason::BELOW_MIN_EXIT_LAYER;
            dec.consecutive_hits = 0;
            out = dec;
            return dense_early_exit_status::OK;
        }

        if (!is_check_layer(obs.layer_index)) {
            dec.action = active_is_audit_pass_
                ? dense_early_exit_action::FORCE_FULL_PASS
                : dense_early_exit_action::CONTINUE;
            dec.reason = dense_early_exit_reason::NONE;
            dec.consecutive_hits = active_consecutive_hits_;
            out = dec;
            return dense_early_exit_status::OK;
        }

        const bool conf_ok = meets_confidence(obs);
        if (conf_ok) {
            if (active_consecutive_hits_ > 0 && obs.top1_token_id == active_streak_token_id_) {
                if (active_consecutive_hits_ < cfg_.patience) {
                    ++active_consecutive_hits_;
                }
            } else {
                active_consecutive_hits_ = 1;
                active_streak_token_id_ = obs.top1_token_id;
            }
        } else {
            active_consecutive_hits_ = 0;
            active_streak_token_id_ = -1;
        }

        dec.consecutive_hits = active_consecutive_hits_;
        if (!conf_ok) {
            dec.action = active_is_audit_pass_
                ? dense_early_exit_action::FORCE_FULL_PASS
                : dense_early_exit_action::CONTINUE;
            dec.reason = dense_early_exit_reason::CONFIDENCE_NOT_MET;
            out = dec;
            return dense_early_exit_status::OK;
        }

        if (active_consecutive_hits_ < cfg_.patience) {
            dec.action = active_is_audit_pass_
                ? dense_early_exit_action::FORCE_FULL_PASS
                : dense_early_exit_action::CONTINUE;
            dec.reason = dense_early_exit_reason::PATIENCE_NOT_MET;
            out = dec;
            return dense_early_exit_status::OK;
        }

        if (active_is_audit_pass_) {
            if (!active_audit_would_exit_) {
                active_audit_would_exit_ = true;
                active_audit_would_exit_token_id_ = obs.top1_token_id;
                active_audit_would_exit_layer_ = obs.layer_index;
            }
            dec.action = dense_early_exit_action::FORCE_FULL_PASS;
            dec.reason = dense_early_exit_reason::AUDIT_FORCED_FULL;
            dec.exit_layer = -1;
            out = dec;
            return dense_early_exit_status::OK;
        }

        if (!active_exit_approved_) {
            active_exit_approved_ = true;
            active_approved_exit_layer_ = obs.layer_index;
        }
        dec.action = dense_early_exit_action::EXIT_EARLY;
        dec.reason = dense_early_exit_reason::CONFIDENCE_MET;
        dec.exit_layer = obs.layer_index;
        out = dec;
        return dense_early_exit_status::OK;
    }

    dense_early_exit_status finish_token(
        int32_t                     executed_layers,
        int32_t                     final_top1_token_id,
        dense_early_exit_kv_plan &  plan_out) {
        if (!initialized_) {
            return dense_early_exit_status::NOT_INITIALIZED;
        }
        if (!in_token_) {
            return dense_early_exit_status::INVALID_STATE;
        }
        if (executed_layers < 1 || executed_layers > cfg_.n_layers) {
            return dense_early_exit_status::LAYER_OUT_OF_RANGE;
        }
        if (final_top1_token_id < 0) {
            return dense_early_exit_status::INVALID_INPUT;
        }
        if (active_force_full_pass_ && executed_layers != cfg_.n_layers) {
            return dense_early_exit_status::INVALID_STATE;
        }
        if (executed_layers < cfg_.n_layers) {
            if (!active_exit_approved_ || (executed_layers - 1) < active_approved_exit_layer_) {
                return dense_early_exit_status::INVALID_STATE;
            }
        }
        const uint64_t exec_u64 = static_cast<uint64_t>(executed_layers);
        if (std::numeric_limits<uint64_t>::max() - total_layers_executed_ < exec_u64) {
            return dense_early_exit_status::INVALID_STATE;
        }

        // Snapshot prior staleness before advancing KV positions.
        int32_t prev_first_stale = -1;
        int32_t prev_last_stale = -1;
        int64_t prev_min_exact = active_pos_;
        bool    had_stale_or_approx = false;
        for (int32_t l = 0; l < cfg_.n_layers; ++l) {
            const int64_t ex = kv_exact_pos_[static_cast<size_t>(l)];
            if (ex < active_pos_ && (last_pos_ >= 0 && ex < last_pos_)) {
                had_stale_or_approx = true;
                if (prev_first_stale < 0) {
                    prev_first_stale = l;
                }
                prev_last_stale = l;
                if (ex < prev_min_exact) {
                    prev_min_exact = ex;
                }
            }
        }

        dense_early_exit_kv_plan plan;

        if (executed_layers == cfg_.n_layers) {
            for (int32_t l = 0; l < cfg_.n_layers; ++l) {
                kv_populated_pos_[static_cast<size_t>(l)] = active_pos_;
                kv_exact_pos_[static_cast<size_t>(l)] = active_pos_;
            }
            if (active_reason_ == dense_early_exit_reason::KV_LAG_FORCED_FULL) {
                plan.kind = dense_early_exit_kv_plan_kind::FORCE_FULL_PASS;
                plan.backfill_executed = had_stale_or_approx;
                ++kv_lag_forced_full_tokens_;
            } else if (had_stale_or_approx) {
                plan.kind = dense_early_exit_kv_plan_kind::DEFERRED_BATCH_BACKFILL;
                plan.backfill_executed = true;
            } else {
                plan.kind = dense_early_exit_kv_plan_kind::NONE;
                plan.backfill_executed = false;
            }
            if (had_stale_or_approx) {
                plan.first_stale_layer = prev_first_stale;
                plan.last_stale_layer = prev_last_stale;
                plan.range_start_pos = prev_min_exact + 1;
                plan.range_end_pos = active_pos_;
            }
        } else {
            // Early exit occurred at layer (executed_layers - 1).
            const int32_t exit_layer = executed_layers - 1;
            for (int32_t l = 0; l <= exit_layer; ++l) {
                kv_populated_pos_[static_cast<size_t>(l)] = active_pos_;
                kv_exact_pos_[static_cast<size_t>(l)] = active_pos_;
            }
            if (cfg_.kv_sync_mode == dense_early_exit_kv_sync_mode::COPY_LAST_HIDDEN_KV) {
                for (int32_t l = exit_layer + 1; l < cfg_.n_layers; ++l) {
                    kv_populated_pos_[static_cast<size_t>(l)] = active_pos_;
                    // kv_exact_pos_[l] stays unchanged to bound copied-KV drift.
                }
                plan.kind = dense_early_exit_kv_plan_kind::COPY_LAST_HIDDEN_KV;
                plan.source_layer = exit_layer;
                plan.first_stale_layer = exit_layer + 1;
                plan.last_stale_layer = cfg_.n_layers - 1;
                plan.range_start_pos = active_pos_;
                plan.range_end_pos = active_pos_;
                plan.backfill_executed = false;
            } else {
                // DEFERRED_BATCH_BACKFILL: skipped layers stay unpopulated until next full pass.
                int64_t min_pop = active_pos_;
                for (int32_t l = exit_layer + 1; l < cfg_.n_layers; ++l) {
                    if (kv_populated_pos_[static_cast<size_t>(l)] < min_pop) {
                        min_pop = kv_populated_pos_[static_cast<size_t>(l)];
                    }
                }
                plan.kind = dense_early_exit_kv_plan_kind::DEFERRED_BATCH_BACKFILL;
                plan.source_layer = -1;
                plan.first_stale_layer = exit_layer + 1;
                plan.last_stale_layer = cfg_.n_layers - 1;
                plan.range_start_pos = min_pop + 1;
                plan.range_end_pos = active_pos_;
                plan.backfill_executed = false;
            }
            ++early_exit_tokens_;
        }

        // Update token and layer counters.
        last_pos_ = active_pos_;
        ++total_tokens_;
        if (active_is_prefill_) {
            ++prefill_tokens_;
        } else {
            ++decode_tokens_;
        }
        if (active_is_audit_pass_) {
            ++audit_tokens_;
            if (active_audit_would_exit_) {
                push_audit_outcome(active_audit_would_exit_token_id_ == final_top1_token_id);
            }
        }
        total_layers_executed_ += exec_u64;

        compute_post_token_lag_summary(plan);
        clear_active_token();
        plan_out = plan;
        return dense_early_exit_status::OK;
    }

    void abort_token() {
        clear_active_token();
    }

    // Optional explicit audit feedback hook (e.g. external verifier / offline replay).
    dense_early_exit_status record_audit_result(bool agreed) {
        if (!initialized_) {
            return dense_early_exit_status::NOT_INITIALIZED;
        }
        push_audit_outcome(agreed);
        return dense_early_exit_status::OK;
    }

    // Accessors.
    int64_t kv_populated_pos(int32_t layer) const {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers) {
            return -2;
        }
        return kv_populated_pos_[static_cast<size_t>(layer)];
    }

    int64_t kv_exact_pos(int32_t layer) const {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers) {
            return -2;
        }
        return kv_exact_pos_[static_cast<size_t>(layer)];
    }

    int64_t  last_pos() const { return last_pos_; }
    uint64_t total_tokens() const { return total_tokens_; }
    uint64_t decode_tokens() const { return decode_tokens_; }
    uint64_t prefill_tokens() const { return prefill_tokens_; }
    uint64_t early_exit_tokens() const { return early_exit_tokens_; }
    uint64_t audit_tokens() const { return audit_tokens_; }
    uint64_t kv_lag_forced_full_tokens() const { return kv_lag_forced_full_tokens_; }
    uint64_t total_layers_executed() const { return total_layers_executed_; }
    uint64_t quality_guard_tightens() const { return quality_guard_tightens_; }
    uint64_t quality_guard_disables() const { return quality_guard_disables_; }

    int32_t effective_min_exit_layer() const { return effective_min_exit_layer_; }
    double  effective_min_margin() const { return effective_min_margin_; }
    double  effective_min_conf() const { return effective_min_conf_; }
    bool    early_exit_disabled() const { return early_exit_disabled_; }
    size_t  audit_sample_count() const { return audit_history_.size(); }

    double rolling_agreement_rate() const {
        if (audit_history_.empty()) {
            return 1.0;
        }
        size_t ok_count = 0u;
        for (uint8_t v : audit_history_) {
            ok_count += (v != 0u) ? 1u : 0u;
        }
        return static_cast<double>(ok_count) / static_cast<double>(audit_history_.size());
    }

    double avg_layers_executed() const {
        if (!initialized_ || total_tokens_ == 0u) {
            return initialized_ ? static_cast<double>(cfg_.n_layers) : 0.0;
        }
        return static_cast<double>(total_layers_executed_) / static_cast<double>(total_tokens_);
    }

    double compute_speedup() const {
        if (!initialized_ || total_tokens_ == 0u) {
            return 1.0;
        }
        const double avg = avg_layers_executed();
        if (!(avg > 0.0) || !std::isfinite(avg)) {
            return 1.0;
        }
        const double s = static_cast<double>(cfg_.n_layers) / avg;
        return (s < 1.0 || !std::isfinite(s)) ? 1.0 : s;
    }

    bool verify_invariants() const {
        if (!initialized_) {
            return true;
        }
        if (dense_early_exit_validate_config(cfg_) != dense_early_exit_status::OK) {
            return false;
        }
        const size_t n = static_cast<size_t>(cfg_.n_layers);
        if (kv_populated_pos_.size() != n || kv_exact_pos_.size() != n) {
            return false;
        }
        if (effective_min_exit_layer_ < cfg_.min_exit_layer ||
            effective_min_exit_layer_ >= cfg_.n_layers) {
            return false;
        }
        if (!dense_early_exit_detail::is_unit_finite(effective_min_margin_) ||
            !dense_early_exit_detail::is_unit_finite(effective_min_conf_)) {
            return false;
        }
        if (audit_history_.size() > static_cast<size_t>(cfg_.audit_window)) {
            return false;
        }
        for (uint8_t v : audit_history_) {
            if (v > 1u) {
                return false;
            }
        }
        if (prefill_tokens_ + decode_tokens_ != total_tokens_) {
            return false;
        }
        if (early_exit_tokens_ > decode_tokens_) {
            return false;
        }
        if (audit_tokens_ > decode_tokens_) {
            return false;
        }
        if (total_tokens_ > 0u) {
            if (total_layers_executed_ < total_tokens_) {
                return false;
            }
            const double max_layers = static_cast<double>(total_tokens_) * static_cast<double>(cfg_.n_layers);
            if (static_cast<double>(total_layers_executed_) > max_layers + 1e-6) {
                return false;
            }
            const double avg = avg_layers_executed();
            if (!std::isfinite(avg) || avg < 1.0 - 1e-9 || avg > static_cast<double>(cfg_.n_layers) + 1e-9) {
                return false;
            }
            const double sp = compute_speedup();
            if (!std::isfinite(sp) || sp < 1.0 || sp > static_cast<double>(cfg_.n_layers) + 1e-9) {
                return false;
            }
        } else {
            if (total_layers_executed_ != 0u || last_pos_ != -1) {
                return false;
            }
        }

        if (last_pos_ == std::numeric_limits<int64_t>::max()) {
            return false;
        }
        for (int32_t l = 0; l < cfg_.n_layers; ++l) {
            const int64_t pop = kv_populated_pos_[static_cast<size_t>(l)];
            const int64_t ex = kv_exact_pos_[static_cast<size_t>(l)];
            if (pop < -1 || ex < -1) {
                return false;
            }
            if (ex > pop) {
                return false;
            }
            if (pop > last_pos_) {
                return false;
            }
            if (last_pos_ >= 0) {
                if (cfg_.kv_sync_mode == dense_early_exit_kv_sync_mode::FORCE_FULL_PASS ||
                    any_recurrent_) {
                    if (pop != last_pos_ || ex != last_pos_) {
                        return false;
                    }
                } else if (cfg_.kv_sync_mode == dense_early_exit_kv_sync_mode::DEFERRED_BATCH_BACKFILL) {
                    if (ex != pop) {
                        return false;
                    }
                } else if (cfg_.kv_sync_mode == dense_early_exit_kv_sync_mode::COPY_LAST_HIDDEN_KV) {
                    if (pop != last_pos_) {
                        return false;
                    }
                }
                const int64_t ex_lag = dense_early_exit_detail::compute_lag_safe(last_pos_, ex);
                if (cfg_.max_kv_lag == 0) {
                    if (ex_lag != 0) {
                        return false;
                    }
                } else if (ex_lag >= cfg_.max_kv_lag) {
                    return false;
                }
            } else {
                if (pop != -1 || ex != -1) {
                    return false;
                }
            }
        }

        if (in_token_) {
            if (active_pos_ < 0 || active_pos_ == std::numeric_limits<int64_t>::max()) {
                return false;
            }
            if (active_last_layer_ < -1 || active_last_layer_ >= cfg_.n_layers) {
                return false;
            }
            if (active_consecutive_hits_ < 0 || active_consecutive_hits_ > cfg_.patience) {
                return false;
            }
            if (active_exit_approved_ &&
                (active_approved_exit_layer_ < effective_min_exit_layer_ ||
                 active_approved_exit_layer_ >= cfg_.n_layers - 1)) {
                return false;
            }
        }

        return true;
    }

private:
    bool is_check_layer(int32_t layer_index) const {
        if (layer_index < effective_min_exit_layer_ || layer_index >= cfg_.n_layers - 1) {
            return false;
        }
        return ((layer_index - effective_min_exit_layer_) % cfg_.check_stride) == 0;
    }

    bool meets_confidence(const dense_early_exit_observation & obs) const {
        const double margin = obs.p_top1 - obs.p_top2;
        const bool dist_ok =
            (margin >= effective_min_margin_) && (obs.normalized_entropy <= cfg_.max_entropy);
        if (cfg_.use_exit_head_conf && obs.has_exit_head_conf) {
            return dist_ok || (obs.exit_head_conf >= effective_min_conf_);
        }
        return dist_ok;
    }

    void push_audit_outcome(bool agreed) {
        if (audit_history_.size() == static_cast<size_t>(cfg_.audit_window)) {
            audit_history_.pop_front();
        }
        audit_history_.push_back(agreed ? 1u : 0u);
        update_quality_guard();
    }

    void update_quality_guard() {
        if (static_cast<int32_t>(audit_history_.size()) < cfg_.min_audit_samples) {
            return;
        }
        const double rate = rolling_agreement_rate();
        if (rate < cfg_.collapse_agreement_rate) {
            early_exit_disabled_ = true;
            effective_min_exit_layer_ = cfg_.n_layers - 1;
            effective_min_margin_ = 1.0;
            effective_min_conf_ = 1.0;
            ++quality_guard_disables_;
        } else if (rate < cfg_.min_agreement_rate) {
            ++quality_guard_tightens_;
            if (cfg_.margin_tighten_step > 0.0) {
                effective_min_margin_ = std::min(1.0, effective_min_margin_ + cfg_.margin_tighten_step);
                if (cfg_.use_exit_head_conf) {
                    effective_min_conf_ = std::min(1.0, effective_min_conf_ + cfg_.margin_tighten_step);
                }
            }
            if (cfg_.layer_raise_step > 0) {
                const int64_t raised =
                    static_cast<int64_t>(effective_min_exit_layer_) + static_cast<int64_t>(cfg_.layer_raise_step);
                if (raised >= static_cast<int64_t>(cfg_.n_layers - 1)) {
                    effective_min_exit_layer_ = cfg_.n_layers - 1;
                    early_exit_disabled_ = true;
                    ++quality_guard_disables_;
                } else {
                    effective_min_exit_layer_ = static_cast<int32_t>(raised);
                }
            }
        }
    }

    void compute_post_token_lag_summary(dense_early_exit_kv_plan & plan) const {
        int64_t max_lag = 0;
        int64_t max_exact = 0;
        int32_t pending_stale = 0;
        int32_t pending_approx = 0;
        for (int32_t l = 0; l < cfg_.n_layers; ++l) {
            const int64_t pop = kv_populated_pos_[static_cast<size_t>(l)];
            const int64_t ex = kv_exact_pos_[static_cast<size_t>(l)];
            const int64_t lag = dense_early_exit_detail::compute_lag_safe(last_pos_, pop);
            const int64_t ex_lag = dense_early_exit_detail::compute_lag_safe(last_pos_, ex);
            if (lag > max_lag) {
                max_lag = lag;
            }
            if (ex_lag > max_exact) {
                max_exact = ex_lag;
            }
            if (pop < last_pos_) {
                ++pending_stale;
            }
            if (ex < last_pos_) {
                ++pending_approx;
            }
        }
        plan.max_lag_after = max_lag;
        plan.max_exact_lag_after = max_exact;
        plan.pending_stale_layers = pending_stale;
        plan.pending_approx_layers = pending_approx;
    }

    void clear_active_token() {
        in_token_ = false;
        active_pos_ = -1;
        active_is_prefill_ = false;
        active_force_full_pass_ = false;
        active_is_audit_pass_ = false;
        active_reason_ = dense_early_exit_reason::NONE;
        active_last_layer_ = -1;
        active_consecutive_hits_ = 0;
        active_streak_token_id_ = -1;
        active_exit_approved_ = false;
        active_approved_exit_layer_ = -1;
        active_audit_would_exit_ = false;
        active_audit_would_exit_token_id_ = -1;
        active_audit_would_exit_layer_ = -1;
    }

    dense_early_exit_config cfg_;
    bool                    initialized_ = false;
    bool                    any_recurrent_ = false;

    std::vector<int64_t> kv_populated_pos_;
    std::vector<int64_t> kv_exact_pos_;
    int64_t              last_pos_ = -1;

    uint64_t total_tokens_ = 0u;
    uint64_t decode_tokens_ = 0u;
    uint64_t prefill_tokens_ = 0u;
    uint64_t early_exit_tokens_ = 0u;
    uint64_t audit_tokens_ = 0u;
    uint64_t kv_lag_forced_full_tokens_ = 0u;
    uint64_t total_layers_executed_ = 0u;
    uint64_t quality_guard_tightens_ = 0u;
    uint64_t quality_guard_disables_ = 0u;

    int32_t              effective_min_exit_layer_ = 0;
    double               effective_min_margin_ = 0.0;
    double               effective_min_conf_ = 0.0;
    bool                 early_exit_disabled_ = false;
    std::deque<uint8_t>  audit_history_;

    bool                    in_token_ = false;
    int64_t                 active_pos_ = -1;
    bool                    active_is_prefill_ = false;
    bool                    active_force_full_pass_ = false;
    bool                    active_is_audit_pass_ = false;
    dense_early_exit_reason active_reason_ = dense_early_exit_reason::NONE;
    int32_t                 active_last_layer_ = -1;
    int32_t                 active_consecutive_hits_ = 0;
    int32_t                 active_streak_token_id_ = -1;
    bool                    active_exit_approved_ = false;
    int32_t                 active_approved_exit_layer_ = -1;
    bool                    active_audit_would_exit_ = false;
    int32_t                 active_audit_would_exit_token_id_ = -1;
    int32_t                 active_audit_would_exit_layer_ = -1;
};
