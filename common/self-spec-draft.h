#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

// LayerSkip-style self-speculative early-exit drafting controller and KV
// rollback planner (SP-02). Uses zero separate draft weights: layers
// [0 .. exit_layer - 1] advance speculatively by n_draft tokens while upper
// layers [exit_layer .. n_layers - 1] stay frozen until batched verification.
//
// Invariants:
//   - 2 <= n_layers, 1 <= eff_min_exit <= exit_layer <= eff_max_exit < n_layers
//   - 1 <= draft_len <= k_max_draft_len (32)
//   - Post-commit: layer_kv_len[l] == committed_pos for every l in [0, n_layers)
//   - Pending draft: lower layers [0, pending_exit_layer) equal
//     committed_pos + pending_n_draft; upper layers equal committed_pos
//   - Fail-closed: invalid configs, NaN/Inf, negative lengths, length
//     mismatches, and stale plans return explicit status codes without
//     mutating state.

enum class self_spec_status : int32_t {
    OK = 0,
    INVALID_CONFIG = 1,
    INVALID_FLOAT = 2,
    INVALID_STATE = 3,
    INVALID_LENGTH = 4,
    KV_SKEW_DETECTED = 5,
};

inline const char * self_spec_status_str(self_spec_status s) {
    switch (s) {
        case self_spec_status::OK:               return "OK";
        case self_spec_status::INVALID_CONFIG:   return "INVALID_CONFIG";
        case self_spec_status::INVALID_FLOAT:    return "INVALID_FLOAT";
        case self_spec_status::INVALID_STATE:    return "INVALID_STATE";
        case self_spec_status::INVALID_LENGTH:   return "INVALID_LENGTH";
        case self_spec_status::KV_SKEW_DETECTED: return "KV_SKEW_DETECTED";
    }
    return "UNKNOWN";
}

struct self_spec_config {
    static constexpr int32_t k_max_draft_len = 32;

    int32_t n_layers = 0;            // Total model layers (>= 2)
    int32_t exit_layer = 0;          // Initial early-exit layer (1 <= exit_layer < n_layers)
    int32_t min_exit_layer = 0;      // 0 = default 1
    int32_t max_exit_layer = 0;      // 0 = default n_layers - 1
    int32_t draft_len = 4;           // Max tokens per draft step (1..32)
    int32_t adapt_window = 8;        // Rolling acceptance window in verify steps (>= 1)
    int32_t adapt_min_samples = 0;   // 0 = min(adapt_window, 4)
    int32_t adapt_step = 1;          // Layer step size when adapting exit_layer (>= 1)
    int32_t adapt_cooldown = 0;      // Steps to hold after exit_layer change (>= 0)
    double  min_accept_rate = 0.55;  // Step deeper when rolling accept rate < min_accept_rate
    double  high_accept_rate = 0.85; // Step shallower when rolling accept rate >= high_accept_rate
    int64_t prompt_len = 0;          // Initial committed KV length (>= 0)
};

struct self_spec_draft_plan {
    self_spec_status status = self_spec_status::INVALID_STATE;
    int64_t base_pos = 0;
    int32_t n_draft = 0;
    int32_t draft_layer_begin = 0;   // Inclusive (always 0)
    int32_t draft_layer_end = 0;     // Exclusive (exit_layer)
    int32_t frozen_layer_begin = 0;  // Inclusive (exit_layer)
    int32_t frozen_layer_end = 0;    // Exclusive (n_layers)
    int64_t lower_kv_target = 0;     // base_pos + n_draft
    int64_t upper_kv_target = 0;     // base_pos (frozen during draft)
    double  expected_flops_ratio = 0.0;    // exit_layer / n_layers
    double  draft_equiv_full_passes = 0.0; // n_draft * exit_layer / n_layers
};

struct self_spec_verify_plan {
    self_spec_status status = self_spec_status::INVALID_STATE;
    int64_t base_pos = 0;
    int32_t n_draft = 0;
    int32_t exit_layer = 0;
    int32_t n_accepted = 0;              // Exact matched draft prefix k in [0..n_draft]
    int32_t bonus_token = 0;             // target_tokens[k]
    int32_t n_emitted = 0;               // k + 1 (accepted draft tokens + bonus token)

    // Synchronized final KV watermark for ALL n_layers after commit.
    int64_t kv_rollback_to = 0;          // base_pos + k + 1

    // Lower layers [0 .. exit_layer - 1] were speculatively advanced to
    // base_pos + n_draft. Truncate rejected draft entries back to
    // lower_truncate_to (= base_pos + k), then commit the bonus token at
    // base_pos + k so the resulting watermark matches kv_rollback_to.
    int32_t lower_layer_begin = 0;       // Inclusive (0)
    int32_t lower_layer_end = 0;         // Exclusive (exit_layer)
    int64_t lower_kv_before_verify = 0;  // base_pos + n_draft
    int64_t lower_truncate_to = 0;       // base_pos + k
    int64_t lower_discarded_tokens = 0;  // n_draft - k
    int64_t lower_kv_len_after = 0;      // base_pos + k + 1 == kv_rollback_to

    // Upper layers [exit_layer .. n_layers - 1] were frozen at base_pos and
    // only need prefill/verify over the k + 1 accepted + bonus positions.
    int32_t upper_layer_begin = 0;       // Inclusive (exit_layer)
    int32_t upper_layer_end = 0;         // Exclusive (n_layers)
    int64_t upper_kv_before_verify = 0;  // base_pos
    int64_t upper_prefill_begin = 0;     // base_pos
    int64_t upper_prefill_count = 0;     // k + 1
    int64_t upper_kv_rollback_to = 0;    // base_pos + k + 1 == kv_rollback_to
    int64_t upper_kv_len_after = 0;      // base_pos + k + 1 == kv_rollback_to

    double  step_accept_rate = 0.0;      // k / n_draft
    double  draft_equiv_passes = 0.0;    // n_draft * exit_layer / n_layers
    double  verify_equiv_passes = 0.0;   // (n_layers - exit_layer) / n_layers
    double  step_equiv_passes = 0.0;     // draft_equiv_passes + verify_equiv_passes
};

namespace self_spec_detail {

inline bool is_unit_float(double v) {
    return std::isfinite(v) && v >= 0.0 && v <= 1.0;
}

inline int32_t resolve_min_exit(const self_spec_config & cfg) {
    return cfg.min_exit_layer == 0 ? 1 : cfg.min_exit_layer;
}

inline int32_t resolve_max_exit(const self_spec_config & cfg) {
    return cfg.max_exit_layer == 0 ? (cfg.n_layers - 1) : cfg.max_exit_layer;
}

inline int32_t resolve_min_samples(const self_spec_config & cfg) {
    return cfg.adapt_min_samples == 0 ? std::min(cfg.adapt_window, 4) : cfg.adapt_min_samples;
}

} // namespace self_spec_detail

class self_spec_controller {
public:
    self_spec_controller() = default;

    static self_spec_status validate_config(const self_spec_config & cfg) {
        if (!self_spec_detail::is_unit_float(cfg.min_accept_rate) ||
            !self_spec_detail::is_unit_float(cfg.high_accept_rate)) {
            return self_spec_status::INVALID_FLOAT;
        }
        if (cfg.n_layers < 2) {
            return self_spec_status::INVALID_CONFIG;
        }
        if (cfg.exit_layer < 1 || cfg.exit_layer >= cfg.n_layers) {
            return self_spec_status::INVALID_CONFIG;
        }
        const int32_t eff_min_exit = self_spec_detail::resolve_min_exit(cfg);
        const int32_t eff_max_exit = self_spec_detail::resolve_max_exit(cfg);
        if (eff_min_exit < 1 || eff_min_exit > cfg.exit_layer) {
            return self_spec_status::INVALID_CONFIG;
        }
        if (eff_max_exit < cfg.exit_layer || eff_max_exit >= cfg.n_layers) {
            return self_spec_status::INVALID_CONFIG;
        }
        if (cfg.draft_len < 1 || cfg.draft_len > self_spec_config::k_max_draft_len) {
            return self_spec_status::INVALID_LENGTH;
        }
        if (cfg.prompt_len < 0) {
            return self_spec_status::INVALID_LENGTH;
        }
        if (cfg.adapt_window < 1 || cfg.adapt_step < 1 || cfg.adapt_cooldown < 0) {
            return self_spec_status::INVALID_CONFIG;
        }
        const int32_t eff_min_samples = self_spec_detail::resolve_min_samples(cfg);
        if (eff_min_samples < 1 || eff_min_samples > cfg.adapt_window) {
            return self_spec_status::INVALID_CONFIG;
        }
        if (cfg.min_accept_rate > cfg.high_accept_rate) {
            return self_spec_status::INVALID_CONFIG;
        }
        return self_spec_status::OK;
    }

    self_spec_status init(const self_spec_config & cfg) {
        const self_spec_status st = validate_config(cfg);
        if (st != self_spec_status::OK) {
            return st;
        }

        cfg_ = cfg;
        eff_min_exit_ = self_spec_detail::resolve_min_exit(cfg_);
        eff_max_exit_ = self_spec_detail::resolve_max_exit(cfg_);
        eff_min_samples_ = self_spec_detail::resolve_min_samples(cfg_);
        exit_layer_ = cfg_.exit_layer;
        committed_pos_ = cfg_.prompt_len;
        layer_kv_len_.assign(static_cast<size_t>(cfg_.n_layers), committed_pos_);

        draft_pending_ = false;
        pending_n_draft_ = 0;
        pending_exit_layer_ = 0;

        accept_window_.assign(static_cast<size_t>(cfg_.adapt_window), 0.0);
        window_head_ = 0;
        window_count_ = 0;
        cooldown_remaining_ = 0;

        total_steps_ = 0;
        total_draft_tokens_ = 0;
        total_accepted_draft_tokens_ = 0;
        total_tokens_emitted_ = 0;
        total_equiv_full_passes_ = 0.0;
        n_exit_layer_increases_ = 0;
        n_exit_layer_decreases_ = 0;

        initialized_ = true;
        return self_spec_status::OK;
    }

    self_spec_status reset(int64_t prompt_len) {
        if (!initialized_) {
            return self_spec_status::INVALID_STATE;
        }
        if (prompt_len < 0) {
            return self_spec_status::INVALID_LENGTH;
        }

        exit_layer_ = cfg_.exit_layer;
        committed_pos_ = prompt_len;
        layer_kv_len_.assign(static_cast<size_t>(cfg_.n_layers), committed_pos_);

        draft_pending_ = false;
        pending_n_draft_ = 0;
        pending_exit_layer_ = 0;

        std::fill(accept_window_.begin(), accept_window_.end(), 0.0);
        window_head_ = 0;
        window_count_ = 0;
        cooldown_remaining_ = 0;

        total_steps_ = 0;
        total_draft_tokens_ = 0;
        total_accepted_draft_tokens_ = 0;
        total_tokens_emitted_ = 0;
        total_equiv_full_passes_ = 0.0;
        n_exit_layer_increases_ = 0;
        n_exit_layer_decreases_ = 0;

        return self_spec_status::OK;
    }

    self_spec_draft_plan plan_draft_step(int32_t n_draft) {
        self_spec_draft_plan plan;
        if (!initialized_ || draft_pending_) {
            plan.status = self_spec_status::INVALID_STATE;
            return plan;
        }
        const self_spec_status inv = verify_invariants();
        if (inv != self_spec_status::OK) {
            plan.status = inv;
            return plan;
        }
        if (n_draft < 1 || n_draft > cfg_.draft_len || n_draft > self_spec_config::k_max_draft_len) {
            plan.status = self_spec_status::INVALID_LENGTH;
            return plan;
        }
        // Reserve room for n_draft tokens plus 1 bonus token on commit.
        if (committed_pos_ > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(n_draft) - 1) {
            plan.status = self_spec_status::INVALID_LENGTH;
            return plan;
        }

        const int64_t base = committed_pos_;
        const int32_t ex = exit_layer_;
        const int64_t lower_target = base + static_cast<int64_t>(n_draft);

        for (int32_t l = 0; l < ex; ++l) {
            layer_kv_len_[static_cast<size_t>(l)] = lower_target;
        }
        // Upper layers [ex .. n_layers - 1] remain frozen at base.

        draft_pending_ = true;
        pending_n_draft_ = n_draft;
        pending_exit_layer_ = ex;

        const double flops_ratio = static_cast<double>(ex) / static_cast<double>(cfg_.n_layers);

        plan.status = self_spec_status::OK;
        plan.base_pos = base;
        plan.n_draft = n_draft;
        plan.draft_layer_begin = 0;
        plan.draft_layer_end = ex;
        plan.frozen_layer_begin = ex;
        plan.frozen_layer_end = cfg_.n_layers;
        plan.lower_kv_target = lower_target;
        plan.upper_kv_target = base;
        plan.expected_flops_ratio = flops_ratio;
        plan.draft_equiv_full_passes = static_cast<double>(n_draft) * flops_ratio;
        return plan;
    }

    self_spec_verify_plan plan_verify_and_rollback(
            const std::vector<int32_t> & draft_tokens,
            const std::vector<int32_t> & target_tokens) const {
        self_spec_verify_plan plan;
        if (!initialized_ || !draft_pending_) {
            plan.status = self_spec_status::INVALID_STATE;
            return plan;
        }
        const self_spec_status inv = verify_invariants();
        if (inv != self_spec_status::OK) {
            plan.status = inv;
            return plan;
        }
        if (draft_tokens.empty() ||
            static_cast<int64_t>(draft_tokens.size()) != static_cast<int64_t>(pending_n_draft_)) {
            plan.status = self_spec_status::INVALID_LENGTH;
            return plan;
        }
        if (target_tokens.size() != draft_tokens.size() + 1) {
            plan.status = self_spec_status::INVALID_LENGTH;
            return plan;
        }

        const int32_t n_draft = pending_n_draft_;
        const int32_t ex = pending_exit_layer_;
        const int64_t base = committed_pos_;

        int32_t k = 0;
        while (k < n_draft &&
               draft_tokens[static_cast<size_t>(k)] == target_tokens[static_cast<size_t>(k)]) {
            ++k;
        }

        const int32_t n_emitted = k + 1;
        const int64_t kv_after = base + static_cast<int64_t>(n_emitted);
        const int64_t lower_before = base + static_cast<int64_t>(n_draft);
        const int64_t lower_truncate = base + static_cast<int64_t>(k);
        const int64_t lower_discarded = lower_before - lower_truncate;

        const double n_layers_d = static_cast<double>(cfg_.n_layers);
        const double draft_passes = (static_cast<double>(n_draft) * static_cast<double>(ex)) / n_layers_d;
        const double verify_passes = static_cast<double>(cfg_.n_layers - ex) / n_layers_d;
        const double step_passes = draft_passes + verify_passes;

        plan.status = self_spec_status::OK;
        plan.base_pos = base;
        plan.n_draft = n_draft;
        plan.exit_layer = ex;
        plan.n_accepted = k;
        plan.bonus_token = target_tokens[static_cast<size_t>(k)];
        plan.n_emitted = n_emitted;
        plan.kv_rollback_to = kv_after;

        plan.lower_layer_begin = 0;
        plan.lower_layer_end = ex;
        plan.lower_kv_before_verify = lower_before;
        plan.lower_truncate_to = lower_truncate;
        plan.lower_discarded_tokens = lower_discarded;
        plan.lower_kv_len_after = kv_after;

        plan.upper_layer_begin = ex;
        plan.upper_layer_end = cfg_.n_layers;
        plan.upper_kv_before_verify = base;
        plan.upper_prefill_begin = base;
        plan.upper_prefill_count = static_cast<int64_t>(n_emitted);
        plan.upper_kv_rollback_to = kv_after;
        plan.upper_kv_len_after = kv_after;

        plan.step_accept_rate = static_cast<double>(k) / static_cast<double>(n_draft);
        plan.draft_equiv_passes = draft_passes;
        plan.verify_equiv_passes = verify_passes;
        plan.step_equiv_passes = step_passes;
        return plan;
    }

    self_spec_status commit_verify(const self_spec_verify_plan & plan) {
        if (!initialized_ || !draft_pending_) {
            return self_spec_status::INVALID_STATE;
        }
        if (plan.status != self_spec_status::OK) {
            return plan.status;
        }
        const self_spec_status inv = verify_invariants();
        if (inv != self_spec_status::OK) {
            return inv;
        }
        if (!self_spec_detail::is_unit_float(plan.step_accept_rate) ||
            !std::isfinite(plan.step_equiv_passes) || plan.step_equiv_passes <= 0.0) {
            return self_spec_status::INVALID_FLOAT;
        }
        if (plan.base_pos != committed_pos_ ||
            plan.n_draft != pending_n_draft_ ||
            plan.exit_layer != pending_exit_layer_) {
            return self_spec_status::INVALID_STATE;
        }
        if (plan.n_accepted < 0 || plan.n_accepted > pending_n_draft_ ||
            plan.n_emitted != plan.n_accepted + 1) {
            return self_spec_status::INVALID_LENGTH;
        }
        const int64_t expected_kv_after = committed_pos_ + static_cast<int64_t>(plan.n_emitted);
        if (plan.kv_rollback_to != expected_kv_after ||
            plan.lower_kv_len_after != expected_kv_after ||
            plan.upper_kv_len_after != expected_kv_after ||
            plan.upper_kv_rollback_to != expected_kv_after ||
            plan.upper_prefill_begin != committed_pos_ ||
            plan.upper_prefill_count != static_cast<int64_t>(plan.n_emitted) ||
            plan.lower_truncate_to != committed_pos_ + static_cast<int64_t>(plan.n_accepted) ||
            plan.lower_discarded_tokens != static_cast<int64_t>(pending_n_draft_ - plan.n_accepted)) {
            return self_spec_status::KV_SKEW_DETECTED;
        }

        committed_pos_ = expected_kv_after;
        for (int32_t l = 0; l < cfg_.n_layers; ++l) {
            layer_kv_len_[static_cast<size_t>(l)] = committed_pos_;
        }

        draft_pending_ = false;
        pending_n_draft_ = 0;
        pending_exit_layer_ = 0;

        ++total_steps_;
        total_draft_tokens_ += static_cast<uint64_t>(plan.n_draft);
        total_accepted_draft_tokens_ += static_cast<uint64_t>(plan.n_accepted);
        total_tokens_emitted_ += static_cast<uint64_t>(plan.n_emitted);
        total_equiv_full_passes_ += plan.step_equiv_passes;

        return record_accept_sample(plan.step_accept_rate);
    }

    self_spec_status abort_draft() {
        if (!initialized_ || !draft_pending_) {
            return self_spec_status::INVALID_STATE;
        }
        for (int32_t l = 0; l < cfg_.n_layers; ++l) {
            layer_kv_len_[static_cast<size_t>(l)] = committed_pos_;
        }
        draft_pending_ = false;
        pending_n_draft_ = 0;
        pending_exit_layer_ = 0;
        return verify_invariants();
    }

    // Feed an explicit acceptance ratio in [0.0, 1.0] into the rolling monitor
    // and adapt exit_layer if the window threshold triggers. Fail-closed on
    // NaN/Inf or out-of-range ratios.
    self_spec_status record_accept_sample(double accept_rate) {
        if (!initialized_) {
            return self_spec_status::INVALID_STATE;
        }
        if (!self_spec_detail::is_unit_float(accept_rate)) {
            return self_spec_status::INVALID_FLOAT;
        }
        if (accept_window_.empty()) {
            return self_spec_status::INVALID_STATE;
        }

        accept_window_[window_head_] = accept_rate;
        window_head_ = (window_head_ + 1) % accept_window_.size();
        if (window_count_ < accept_window_.size()) {
            ++window_count_;
        }

        if (cooldown_remaining_ > 0) {
            --cooldown_remaining_;
            return self_spec_status::OK;
        }

        if (static_cast<int32_t>(window_count_) >= eff_min_samples_) {
            const double rate = rolling_accept_rate();
            if (!self_spec_detail::is_unit_float(rate)) {
                return self_spec_status::INVALID_FLOAT;
            }
            if (rate < cfg_.min_accept_rate && exit_layer_ < eff_max_exit_) {
                const int32_t next = std::min(eff_max_exit_, exit_layer_ + cfg_.adapt_step);
                if (next != exit_layer_) {
                    exit_layer_ = next;
                    ++n_exit_layer_increases_;
                    clear_accept_window();
                    cooldown_remaining_ = cfg_.adapt_cooldown;
                }
            } else if (rate >= cfg_.high_accept_rate && exit_layer_ > eff_min_exit_) {
                const int32_t next = std::max(eff_min_exit_, exit_layer_ - cfg_.adapt_step);
                if (next != exit_layer_) {
                    exit_layer_ = next;
                    ++n_exit_layer_decreases_;
                    clear_accept_window();
                    cooldown_remaining_ = cfg_.adapt_cooldown;
                }
            }
        }

        return self_spec_status::OK;
    }

    self_spec_status verify_invariants() const {
        if (!initialized_) {
            return self_spec_status::INVALID_STATE;
        }
        const self_spec_status cfg_st = validate_config(cfg_);
        if (cfg_st != self_spec_status::OK) {
            return cfg_st;
        }
        if (exit_layer_ < eff_min_exit_ || exit_layer_ > eff_max_exit_) {
            return self_spec_status::INVALID_CONFIG;
        }
        if (cfg_.draft_len < 1 || cfg_.draft_len > self_spec_config::k_max_draft_len) {
            return self_spec_status::INVALID_LENGTH;
        }
        if (committed_pos_ < 0) {
            return self_spec_status::INVALID_LENGTH;
        }
        if (layer_kv_len_.size() != static_cast<size_t>(cfg_.n_layers)) {
            return self_spec_status::KV_SKEW_DETECTED;
        }
        if (!std::isfinite(total_equiv_full_passes_) || total_equiv_full_passes_ < 0.0) {
            return self_spec_status::INVALID_FLOAT;
        }
        if (accept_window_.size() != static_cast<size_t>(cfg_.adapt_window) ||
            window_count_ > accept_window_.size() ||
            window_head_ >= accept_window_.size()) {
            return self_spec_status::INVALID_STATE;
        }
        for (size_t i = 0; i < accept_window_.size(); ++i) {
            if (!self_spec_detail::is_unit_float(accept_window_[i])) {
                return self_spec_status::INVALID_FLOAT;
            }
        }

        if (draft_pending_) {
            if (pending_n_draft_ < 1 || pending_n_draft_ > cfg_.draft_len ||
                pending_exit_layer_ < eff_min_exit_ || pending_exit_layer_ > eff_max_exit_) {
                return self_spec_status::INVALID_STATE;
            }
            if (committed_pos_ > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(pending_n_draft_)) {
                return self_spec_status::INVALID_LENGTH;
            }
            const int64_t expected_lower = committed_pos_ + static_cast<int64_t>(pending_n_draft_);
            for (int32_t l = 0; l < pending_exit_layer_; ++l) {
                if (layer_kv_len_[static_cast<size_t>(l)] != expected_lower) {
                    return self_spec_status::KV_SKEW_DETECTED;
                }
            }
            for (int32_t l = pending_exit_layer_; l < cfg_.n_layers; ++l) {
                if (layer_kv_len_[static_cast<size_t>(l)] != committed_pos_) {
                    return self_spec_status::KV_SKEW_DETECTED;
                }
            }
        } else {
            for (int32_t l = 0; l < cfg_.n_layers; ++l) {
                if (layer_kv_len_[static_cast<size_t>(l)] != committed_pos_) {
                    return self_spec_status::KV_SKEW_DETECTED;
                }
            }
        }

        return self_spec_status::OK;
    }

    bool is_initialized() const { return initialized_; }
    bool is_draft_pending() const { return draft_pending_; }

    bool is_kv_synchronized() const {
        if (!initialized_ || draft_pending_ ||
            layer_kv_len_.size() != static_cast<size_t>(cfg_.n_layers)) {
            return false;
        }
        for (int32_t l = 0; l < cfg_.n_layers; ++l) {
            if (layer_kv_len_[static_cast<size_t>(l)] != committed_pos_) {
                return false;
            }
        }
        return true;
    }

    const self_spec_config & config() const { return cfg_; }
    int32_t n_layers() const { return cfg_.n_layers; }
    int32_t exit_layer() const { return exit_layer_; }
    int32_t min_exit_layer() const { return eff_min_exit_; }
    int32_t max_exit_layer() const { return eff_max_exit_; }
    int32_t draft_len() const { return cfg_.draft_len; }
    int64_t committed_pos() const { return committed_pos_; }
    const std::vector<int64_t> & layer_kv_len() const { return layer_kv_len_; }

    int64_t layer_kv_len_at(int32_t layer) const {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers) {
            return -1;
        }
        return layer_kv_len_[static_cast<size_t>(layer)];
    }

    double rolling_accept_rate() const {
        if (window_count_ == 0) {
            return 0.0;
        }
        double sum = 0.0;
        for (size_t i = 0; i < window_count_; ++i) {
            sum += accept_window_[i];
        }
        return sum / static_cast<double>(window_count_);
    }

    double overall_accept_rate() const {
        if (total_draft_tokens_ == 0) {
            return 0.0;
        }
        return static_cast<double>(total_accepted_draft_tokens_) /
               static_cast<double>(total_draft_tokens_);
    }

    double net_speedup() const {
        if (total_equiv_full_passes_ <= 0.0 || !std::isfinite(total_equiv_full_passes_)) {
            return 1.0;
        }
        return static_cast<double>(total_tokens_emitted_) / total_equiv_full_passes_;
    }

    uint64_t total_steps() const { return total_steps_; }
    uint64_t total_draft_tokens() const { return total_draft_tokens_; }
    uint64_t total_accepted_draft_tokens() const { return total_accepted_draft_tokens_; }
    uint64_t total_tokens_emitted() const { return total_tokens_emitted_; }
    double   total_equiv_full_passes() const { return total_equiv_full_passes_; }
    uint64_t exit_layer_increases() const { return n_exit_layer_increases_; }
    uint64_t exit_layer_decreases() const { return n_exit_layer_decreases_; }

private:
    void clear_accept_window() {
        std::fill(accept_window_.begin(), accept_window_.end(), 0.0);
        window_head_ = 0;
        window_count_ = 0;
    }

    bool initialized_ = false;
    self_spec_config cfg_;
    int32_t eff_min_exit_ = 1;
    int32_t eff_max_exit_ = 1;
    int32_t eff_min_samples_ = 1;
    int32_t exit_layer_ = 1;
    int64_t committed_pos_ = 0;
    std::vector<int64_t> layer_kv_len_;

    bool draft_pending_ = false;
    int32_t pending_n_draft_ = 0;
    int32_t pending_exit_layer_ = 0;

    std::vector<double> accept_window_;
    size_t window_head_ = 0;
    size_t window_count_ = 0;
    int32_t cooldown_remaining_ = 0;

    uint64_t total_steps_ = 0;
    uint64_t total_draft_tokens_ = 0;
    uint64_t total_accepted_draft_tokens_ = 0;
    uint64_t total_tokens_emitted_ = 0;
    double   total_equiv_full_passes_ = 0.0;
    uint64_t n_exit_layer_increases_ = 0;
    uint64_t n_exit_layer_decreases_ = 0;
};
