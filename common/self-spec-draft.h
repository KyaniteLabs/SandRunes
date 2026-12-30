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

// Dory 2.0 looped-model self-speculative drafting (loop_draft, SP-02).
// Partitions a looped transformer into:
//   - input_layers     (I): unconditioned block [0, I)
//   - recurrent_layers (R): looped block [I, I + R), executed k times
//   - output_layers    (O): head block [I + R, I + R + O)
//
// Draft phase runs n_draft autoregressive tokens at k_draft loops, advancing
// the shared unconditioned input-block [0, I) KV cache to base_pos + n_draft
// while keeping verify-loop recurrent KV, output KV, and GDP state snapshots
// anchored at base_pos. Batched verify runs k_verify recurrent passes plus the
// output block over [base_pos .. base_pos + n_draft], reusing the drafted
// input-block KV/activations, accepting prefix m in [0..n_draft] plus 1 bonus
// token, truncating rejected input-block entries [base_pos + m .. base_pos + n_draft),
// and committing synchronized KV and recurrent-state watermarks to base_pos + m + 1.

enum class self_spec_loop_kv_mode : int32_t {
    LAST_LOOP = 0, // 1.0x KV slots per recurrent layer (final loop only)
    PER_LOOP  = 1, // k_verify x KV slots per recurrent layer (per-loop cache)
};

inline const char * self_spec_loop_kv_mode_str(self_spec_loop_kv_mode m) {
    switch (m) {
        case self_spec_loop_kv_mode::LAST_LOOP: return "LAST_LOOP";
        case self_spec_loop_kv_mode::PER_LOOP:  return "PER_LOOP";
    }
    return "UNKNOWN";
}

struct self_spec_loop_config {
    static constexpr int32_t k_max_draft_len = 32;
    static constexpr int32_t k_max_loops = 64;

    int32_t input_layers = 0;        // Unconditioned input layers I (>= 0)
    int32_t recurrent_layers = 0;    // Looped recurrent layers R (>= 1)
    int32_t output_layers = 0;       // Output layers O (>= 0)
    int32_t k_draft = 1;             // Loop count during drafting (1 <= k_draft < k_verify)
    int32_t k_verify = 4;            // Loop count during verification (k_draft < k_verify <= k_max_loops)
    self_spec_loop_kv_mode kv_mode = self_spec_loop_kv_mode::LAST_LOOP;

    int32_t draft_len = 4;           // Initial tokens per draft step (1..k_max_draft_len)
    int32_t min_draft_len = 0;       // 0 = default 1
    int32_t max_draft_len = 0;       // 0 = default draft_len
    int32_t adapt_window = 8;        // Rolling acceptance window in verify steps (>= 1)
    int32_t adapt_min_samples = 0;   // 0 = min(adapt_window, 4)
    int32_t adapt_step = 1;          // Draft length step when adapting (>= 1)
    int32_t adapt_cooldown = 0;      // Steps to hold after draft_len change (>= 0)
    double  min_accept_rate = 0.55;  // Shrink draft_len when rolling rate < min_accept_rate
    double  high_accept_rate = 0.85; // Grow draft_len when rolling rate >= high_accept_rate
    int64_t prompt_len = 0;          // Initial committed KV length (>= 0)
};

struct self_spec_loop_draft_plan {
    self_spec_status status = self_spec_status::INVALID_STATE;
    uint64_t plan_id = 0;
    int64_t base_pos = 0;
    int32_t n_draft = 0;
    int32_t k_draft = 0;
    int32_t k_verify = 0;
    self_spec_loop_kv_mode kv_mode = self_spec_loop_kv_mode::LAST_LOOP;

    // Layer partitions.
    int32_t input_layer_begin = 0;       // Inclusive (0)
    int32_t input_layer_end = 0;         // Exclusive (I)
    int32_t recurrent_layer_begin = 0;   // Inclusive (I)
    int32_t recurrent_layer_end = 0;     // Exclusive (I + R)
    int32_t output_layer_begin = 0;      // Inclusive (I + R)
    int32_t output_layer_end = 0;        // Exclusive (I + R + O)

    // Watermarks after draft step.
    int64_t input_kv_target = 0;            // base_pos + n_draft
    int64_t draft_recurrent_kv_target = 0;  // base_pos + n_draft (draft-loop scratch)
    int64_t verify_recurrent_kv_target = 0; // base_pos (frozen during draft)
    int64_t output_kv_target = 0;           // base_pos (frozen during draft)
    int64_t gdp_state_pos_target = 0;       // base_pos (snapshot anchored during draft)

    // KV slot accounting.
    int32_t recurrent_kv_slots_per_token_draft = 0;  // 1 (LAST_LOOP) or k_draft (PER_LOOP)
    int32_t recurrent_kv_slots_per_token_verify = 0; // 1 (LAST_LOOP) or k_verify (PER_LOOP)
    int64_t draft_recurrent_kv_slots_used = 0;       // n_draft * R * draft_slots_per_token (-1 on overflow)

    // FLOPs-equivalent pass accounting relative to a full k_verify pass.
    double  expected_flops_ratio = 0.0;    // (I + k_draft*R + O) / (I + k_verify*R + O)
    double  draft_equiv_full_passes = 0.0; // n_draft * expected_flops_ratio
};

struct self_spec_loop_verify_plan {
    self_spec_status status = self_spec_status::INVALID_STATE;
    uint64_t plan_id = 0;
    int64_t base_pos = 0;
    int32_t n_draft = 0;
    int32_t k_draft = 0;
    int32_t k_verify = 0;
    self_spec_loop_kv_mode kv_mode = self_spec_loop_kv_mode::LAST_LOOP;

    int32_t n_accepted = 0;  // Exact matched draft prefix m in [0..n_draft]
    int32_t bonus_token = 0; // target_tokens[m]
    int32_t n_emitted = 0;   // m + 1

    // Synchronized final KV and GDP state watermark for all blocks after commit.
    int64_t kv_rollback_to = 0;      // base_pos + m + 1
    int64_t gdp_state_pos_before = 0; // base_pos
    int64_t gdp_state_pos_after = 0;  // base_pos + m + 1

    // Batched verify range over [base_pos .. base_pos + n_draft] (inclusive).
    int64_t verify_batch_begin = 0;  // base_pos
    int64_t verify_batch_end = 0;    // base_pos + n_draft (inclusive)
    int64_t verify_batch_tokens = 0; // n_draft + 1

    // Unconditioned input block [0, I): drafted KV entries are reused by verify,
    // rejected entries [base_pos + m .. base_pos + n_draft) are truncated, then
    // bonus token commits at base_pos + m.
    int32_t input_layer_begin = 0;      // 0
    int32_t input_layer_end = 0;        // I
    int64_t input_kv_before_verify = 0; // base_pos + n_draft
    int64_t input_kv_reused_begin = 0;  // base_pos
    int64_t input_kv_reused_count = 0;  // n_draft
    int64_t input_truncate_to = 0;      // base_pos + m
    int64_t input_discarded_tokens = 0; // n_draft - m
    int64_t input_kv_len_after = 0;     // base_pos + m + 1 == kv_rollback_to

    // Recurrent block [I, I + R): verify-loop KV stayed at base_pos and commits m + 1.
    int32_t recurrent_layer_begin = 0;  // I
    int32_t recurrent_layer_end = 0;    // I + R
    int64_t verify_kv_before_verify = 0; // base_pos
    int64_t verify_prefill_begin = 0;    // base_pos
    int64_t verify_prefill_count = 0;    // m + 1
    int64_t verify_kv_len_after = 0;     // base_pos + m + 1 == kv_rollback_to

    // Output block [I + R, I + R + O): stayed at base_pos and commits m + 1.
    int32_t output_layer_begin = 0;      // I + R
    int32_t output_layer_end = 0;        // I + R + O
    int64_t output_kv_before_verify = 0; // base_pos
    int64_t output_kv_len_after = 0;     // base_pos + m + 1 == kv_rollback_to

    // KV slot accounting (-1 on int64 overflow).
    int32_t recurrent_kv_slots_per_token_draft = 0;
    int32_t recurrent_kv_slots_per_token_verify = 0;
    int64_t draft_recurrent_kv_slots_used = 0;
    int64_t verify_recurrent_kv_slots_after = 0;
    int64_t total_kv_slots_after = 0;

    // FLOPs-equivalent pass accounting.
    double  step_accept_rate = 0.0;    // m / n_draft
    double  draft_equiv_passes = 0.0;  // n_draft * (I + k_draft*R + O) / (I + k_verify*R + O)
    double  verify_equiv_passes = 0.0; // (k_verify*R + O) / (I + k_verify*R + O)
    double  step_equiv_passes = 0.0;   // draft_equiv_passes + verify_equiv_passes
};

namespace self_spec_loop_detail {

inline bool is_valid_kv_mode(self_spec_loop_kv_mode m) {
    return m == self_spec_loop_kv_mode::LAST_LOOP ||
           m == self_spec_loop_kv_mode::PER_LOOP;
}

inline int32_t resolve_min_draft_len(const self_spec_loop_config & cfg) {
    return cfg.min_draft_len == 0 ? 1 : cfg.min_draft_len;
}

inline int32_t resolve_max_draft_len(const self_spec_loop_config & cfg) {
    return cfg.max_draft_len == 0 ? cfg.draft_len : cfg.max_draft_len;
}

inline int32_t resolve_min_samples(const self_spec_loop_config & cfg) {
    return cfg.adapt_min_samples == 0 ? std::min(cfg.adapt_window, 4) : cfg.adapt_min_samples;
}

inline int32_t draft_recurrent_slots_per_token(const self_spec_loop_config & cfg) {
    return cfg.kv_mode == self_spec_loop_kv_mode::PER_LOOP ? cfg.k_draft : 1;
}

inline int32_t verify_recurrent_slots_per_token(const self_spec_loop_config & cfg) {
    return cfg.kv_mode == self_spec_loop_kv_mode::PER_LOOP ? cfg.k_verify : 1;
}

inline int64_t checked_mul_i64(int64_t a, int64_t b) {
    if (a < 0 || b < 0) {
        return -1;
    }
    if (a == 0 || b == 0) {
        return 0;
    }
    if (a > std::numeric_limits<int64_t>::max() / b) {
        return -1;
    }
    return a * b;
}

inline int64_t checked_add_i64(int64_t a, int64_t b) {
    if (a < 0 || b < 0) {
        return -1;
    }
    if (a > std::numeric_limits<int64_t>::max() - b) {
        return -1;
    }
    return a + b;
}

inline int64_t compute_total_kv_layers_per_token(const self_spec_loop_config & cfg) {
    const int64_t rec_slots = checked_mul_i64(
        static_cast<int64_t>(cfg.recurrent_layers),
        static_cast<int64_t>(verify_recurrent_slots_per_token(cfg)));
    if (rec_slots < 0) {
        return -1;
    }
    const int64_t io = checked_add_i64(
        static_cast<int64_t>(cfg.input_layers),
        static_cast<int64_t>(cfg.output_layers));
    if (io < 0) {
        return -1;
    }
    return checked_add_i64(io, rec_slots);
}

inline double compute_flops_ratio(const self_spec_loop_config & cfg, int32_t k) {
    const double i = static_cast<double>(cfg.input_layers);
    const double r = static_cast<double>(cfg.recurrent_layers);
    const double o = static_cast<double>(cfg.output_layers);
    const double num = i + static_cast<double>(k) * r + o;
    const double den = i + static_cast<double>(cfg.k_verify) * r + o;
    if (!std::isfinite(num) || !std::isfinite(den) || den <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return num / den;
}

inline double compute_verify_flops_ratio(const self_spec_loop_config & cfg) {
    const double i = static_cast<double>(cfg.input_layers);
    const double r = static_cast<double>(cfg.recurrent_layers);
    const double o = static_cast<double>(cfg.output_layers);
    const double num = static_cast<double>(cfg.k_verify) * r + o;
    const double den = i + static_cast<double>(cfg.k_verify) * r + o;
    if (!std::isfinite(num) || !std::isfinite(den) || den <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return num / den;
}

} // namespace self_spec_loop_detail

class self_spec_loop_controller {
public:
    self_spec_loop_controller() = default;

    static self_spec_status validate_config(const self_spec_loop_config & cfg) {
        if (!self_spec_detail::is_unit_float(cfg.min_accept_rate) ||
            !self_spec_detail::is_unit_float(cfg.high_accept_rate)) {
            return self_spec_status::INVALID_FLOAT;
        }
        if (!self_spec_loop_detail::is_valid_kv_mode(cfg.kv_mode)) {
            return self_spec_status::INVALID_CONFIG;
        }
        if (cfg.input_layers < 0 || cfg.recurrent_layers < 1 || cfg.output_layers < 0) {
            return self_spec_status::INVALID_CONFIG;
        }
        const int64_t total_l =
            static_cast<int64_t>(cfg.input_layers) +
            static_cast<int64_t>(cfg.recurrent_layers) +
            static_cast<int64_t>(cfg.output_layers);
        if (total_l < 1 || total_l > std::numeric_limits<int32_t>::max()) {
            return self_spec_status::INVALID_CONFIG;
        }
        if (cfg.k_draft < 1 || cfg.k_verify <= cfg.k_draft ||
            cfg.k_verify > self_spec_loop_config::k_max_loops) {
            return self_spec_status::INVALID_CONFIG;
        }
        if (self_spec_loop_detail::checked_mul_i64(
                static_cast<int64_t>(cfg.recurrent_layers),
                static_cast<int64_t>(cfg.k_verify)) > std::numeric_limits<int32_t>::max()) {
            return self_spec_status::INVALID_CONFIG;
        }
        if (cfg.draft_len < 1 || cfg.draft_len > self_spec_loop_config::k_max_draft_len) {
            return self_spec_status::INVALID_LENGTH;
        }
        if (cfg.min_draft_len < 0 || cfg.min_draft_len > self_spec_loop_config::k_max_draft_len ||
            cfg.max_draft_len < 0 || cfg.max_draft_len > self_spec_loop_config::k_max_draft_len) {
            return self_spec_status::INVALID_LENGTH;
        }
        const int32_t eff_min_draft = self_spec_loop_detail::resolve_min_draft_len(cfg);
        const int32_t eff_max_draft = self_spec_loop_detail::resolve_max_draft_len(cfg);
        if (eff_min_draft < 1 || eff_min_draft > cfg.draft_len ||
            eff_max_draft < cfg.draft_len || eff_max_draft > self_spec_loop_config::k_max_draft_len) {
            return self_spec_status::INVALID_CONFIG;
        }
        if (cfg.prompt_len < 0) {
            return self_spec_status::INVALID_LENGTH;
        }
        if (cfg.adapt_window < 1 || cfg.adapt_step < 1 || cfg.adapt_cooldown < 0) {
            return self_spec_status::INVALID_CONFIG;
        }
        const int32_t eff_min_samples = self_spec_loop_detail::resolve_min_samples(cfg);
        if (eff_min_samples < 1 || eff_min_samples > cfg.adapt_window) {
            return self_spec_status::INVALID_CONFIG;
        }
        if (cfg.min_accept_rate > cfg.high_accept_rate) {
            return self_spec_status::INVALID_CONFIG;
        }
        return self_spec_status::OK;
    }

    self_spec_status init(const self_spec_loop_config & cfg) {
        const self_spec_status st = validate_config(cfg);
        if (st != self_spec_status::OK) {
            return st;
        }

        cfg_ = cfg;
        eff_min_draft_len_ = self_spec_loop_detail::resolve_min_draft_len(cfg_);
        eff_max_draft_len_ = self_spec_loop_detail::resolve_max_draft_len(cfg_);
        eff_min_samples_ = self_spec_loop_detail::resolve_min_samples(cfg_);
        verify_rec_slots_per_token_ = self_spec_loop_detail::verify_recurrent_slots_per_token(cfg_);
        draft_rec_slots_per_token_ = self_spec_loop_detail::draft_recurrent_slots_per_token(cfg_);
        current_draft_len_ = cfg_.draft_len;
        committed_pos_ = cfg_.prompt_len;
        gdp_state_pos_ = committed_pos_;
        draft_recurrent_kv_len_ = committed_pos_;

        input_kv_len_.assign(static_cast<size_t>(cfg_.input_layers), committed_pos_);
        verify_recurrent_kv_len_.assign(
            static_cast<size_t>(cfg_.recurrent_layers) * static_cast<size_t>(verify_rec_slots_per_token_),
            committed_pos_);
        output_kv_len_.assign(static_cast<size_t>(cfg_.output_layers), committed_pos_);

        draft_pending_ = false;
        pending_n_draft_ = 0;
        pending_k_draft_ = 0;
        pending_plan_id_ = 0;

        accept_window_.assign(static_cast<size_t>(cfg_.adapt_window), 0.0);
        window_head_ = 0;
        window_count_ = 0;
        cooldown_remaining_ = 0;

        total_steps_ = 0;
        total_draft_tokens_ = 0;
        total_accepted_draft_tokens_ = 0;
        total_tokens_emitted_ = 0;
        total_equiv_full_passes_ = 0.0;
        n_draft_len_increases_ = 0;
        n_draft_len_decreases_ = 0;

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

        current_draft_len_ = cfg_.draft_len;
        committed_pos_ = prompt_len;
        gdp_state_pos_ = committed_pos_;
        draft_recurrent_kv_len_ = committed_pos_;

        std::fill(input_kv_len_.begin(), input_kv_len_.end(), committed_pos_);
        std::fill(verify_recurrent_kv_len_.begin(), verify_recurrent_kv_len_.end(), committed_pos_);
        std::fill(output_kv_len_.begin(), output_kv_len_.end(), committed_pos_);

        draft_pending_ = false;
        pending_n_draft_ = 0;
        pending_k_draft_ = 0;
        pending_plan_id_ = 0;
        ++next_plan_id_;

        clear_accept_window();
        cooldown_remaining_ = 0;

        total_steps_ = 0;
        total_draft_tokens_ = 0;
        total_accepted_draft_tokens_ = 0;
        total_tokens_emitted_ = 0;
        total_equiv_full_passes_ = 0.0;
        n_draft_len_increases_ = 0;
        n_draft_len_decreases_ = 0;

        return self_spec_status::OK;
    }

    self_spec_loop_draft_plan plan_draft_step() {
        return plan_draft_step(current_draft_len_);
    }

    self_spec_loop_draft_plan plan_draft_step(int32_t n_draft) {
        self_spec_loop_draft_plan plan;
        if (!initialized_ || draft_pending_) {
            plan.status = self_spec_status::INVALID_STATE;
            return plan;
        }
        const self_spec_status inv = verify_invariants();
        if (inv != self_spec_status::OK) {
            plan.status = inv;
            return plan;
        }
        if (n_draft < 1 || n_draft > eff_max_draft_len_ ||
            n_draft > self_spec_loop_config::k_max_draft_len) {
            plan.status = self_spec_status::INVALID_LENGTH;
            return plan;
        }
        // Reserve room for n_draft tokens plus 1 bonus token on commit.
        if (committed_pos_ > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(n_draft) - 1) {
            plan.status = self_spec_status::INVALID_LENGTH;
            return plan;
        }

        const double flops_ratio = self_spec_loop_detail::compute_flops_ratio(cfg_, cfg_.k_draft);
        if (!std::isfinite(flops_ratio) || flops_ratio <= 0.0) {
            plan.status = self_spec_status::INVALID_FLOAT;
            return plan;
        }

        const int64_t base = committed_pos_;
        const int64_t draft_target = base + static_cast<int64_t>(n_draft);

        for (int32_t l = 0; l < cfg_.input_layers; ++l) {
            input_kv_len_[static_cast<size_t>(l)] = draft_target;
        }
        draft_recurrent_kv_len_ = draft_target;
        // verify_recurrent_kv_len_, output_kv_len_, and gdp_state_pos_ stay anchored at base.

        draft_pending_ = true;
        pending_n_draft_ = n_draft;
        pending_k_draft_ = cfg_.k_draft;
        pending_plan_id_ = ++next_plan_id_;

        const int64_t draft_rec_slots_used = self_spec_loop_detail::checked_mul_i64(
            static_cast<int64_t>(n_draft),
            self_spec_loop_detail::checked_mul_i64(
                static_cast<int64_t>(cfg_.recurrent_layers),
                static_cast<int64_t>(draft_rec_slots_per_token_)));

        plan.status = self_spec_status::OK;
        plan.plan_id = pending_plan_id_;
        plan.base_pos = base;
        plan.n_draft = n_draft;
        plan.k_draft = cfg_.k_draft;
        plan.k_verify = cfg_.k_verify;
        plan.kv_mode = cfg_.kv_mode;

        plan.input_layer_begin = 0;
        plan.input_layer_end = cfg_.input_layers;
        plan.recurrent_layer_begin = cfg_.input_layers;
        plan.recurrent_layer_end = cfg_.input_layers + cfg_.recurrent_layers;
        plan.output_layer_begin = cfg_.input_layers + cfg_.recurrent_layers;
        plan.output_layer_end = cfg_.input_layers + cfg_.recurrent_layers + cfg_.output_layers;

        plan.input_kv_target = draft_target;
        plan.draft_recurrent_kv_target = draft_target;
        plan.verify_recurrent_kv_target = base;
        plan.output_kv_target = base;
        plan.gdp_state_pos_target = base;

        plan.recurrent_kv_slots_per_token_draft = draft_rec_slots_per_token_;
        plan.recurrent_kv_slots_per_token_verify = verify_rec_slots_per_token_;
        plan.draft_recurrent_kv_slots_used = draft_rec_slots_used;

        plan.expected_flops_ratio = flops_ratio;
        plan.draft_equiv_full_passes = static_cast<double>(n_draft) * flops_ratio;
        return plan;
    }

    self_spec_loop_verify_plan plan_verify_and_rollback(
            const std::vector<int32_t> & draft_tokens,
            const std::vector<int32_t> & target_tokens) const {
        self_spec_loop_verify_plan plan;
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

        const double draft_ratio = self_spec_loop_detail::compute_flops_ratio(cfg_, pending_k_draft_);
        const double verify_ratio = self_spec_loop_detail::compute_verify_flops_ratio(cfg_);
        if (!std::isfinite(draft_ratio) || draft_ratio <= 0.0 ||
            !std::isfinite(verify_ratio) || verify_ratio <= 0.0) {
            plan.status = self_spec_status::INVALID_FLOAT;
            return plan;
        }

        const int32_t n_draft = pending_n_draft_;
        const int64_t base = committed_pos_;

        int32_t m = 0;
        while (m < n_draft &&
               draft_tokens[static_cast<size_t>(m)] == target_tokens[static_cast<size_t>(m)]) {
            ++m;
        }

        const int32_t n_emitted = m + 1;
        const int64_t kv_after = base + static_cast<int64_t>(n_emitted);
        const int64_t input_before = base + static_cast<int64_t>(n_draft);
        const int64_t input_truncate = base + static_cast<int64_t>(m);
        const int64_t input_discarded = input_before - input_truncate;

        const double draft_passes = static_cast<double>(n_draft) * draft_ratio;
        const double verify_passes = verify_ratio;
        const double step_passes = draft_passes + verify_passes;

        const int64_t draft_rec_slots_used = self_spec_loop_detail::checked_mul_i64(
            static_cast<int64_t>(n_draft),
            self_spec_loop_detail::checked_mul_i64(
                static_cast<int64_t>(cfg_.recurrent_layers),
                static_cast<int64_t>(draft_rec_slots_per_token_)));
        const int64_t verify_rec_slots_after = self_spec_loop_detail::checked_mul_i64(
            kv_after,
            self_spec_loop_detail::checked_mul_i64(
                static_cast<int64_t>(cfg_.recurrent_layers),
                static_cast<int64_t>(verify_rec_slots_per_token_)));
        const int64_t total_kv_slots_after = self_spec_loop_detail::checked_mul_i64(
            kv_after,
            self_spec_loop_detail::compute_total_kv_layers_per_token(cfg_));

        plan.status = self_spec_status::OK;
        plan.plan_id = pending_plan_id_;
        plan.base_pos = base;
        plan.n_draft = n_draft;
        plan.k_draft = pending_k_draft_;
        plan.k_verify = cfg_.k_verify;
        plan.kv_mode = cfg_.kv_mode;

        plan.n_accepted = m;
        plan.bonus_token = target_tokens[static_cast<size_t>(m)];
        plan.n_emitted = n_emitted;
        plan.kv_rollback_to = kv_after;
        plan.gdp_state_pos_before = base;
        plan.gdp_state_pos_after = kv_after;

        plan.verify_batch_begin = base;
        plan.verify_batch_end = input_before;
        plan.verify_batch_tokens = static_cast<int64_t>(n_draft) + 1;

        plan.input_layer_begin = 0;
        plan.input_layer_end = cfg_.input_layers;
        plan.input_kv_before_verify = input_before;
        plan.input_kv_reused_begin = base;
        plan.input_kv_reused_count = static_cast<int64_t>(n_draft);
        plan.input_truncate_to = input_truncate;
        plan.input_discarded_tokens = input_discarded;
        plan.input_kv_len_after = kv_after;

        plan.recurrent_layer_begin = cfg_.input_layers;
        plan.recurrent_layer_end = cfg_.input_layers + cfg_.recurrent_layers;
        plan.verify_kv_before_verify = base;
        plan.verify_prefill_begin = base;
        plan.verify_prefill_count = static_cast<int64_t>(n_emitted);
        plan.verify_kv_len_after = kv_after;

        plan.output_layer_begin = cfg_.input_layers + cfg_.recurrent_layers;
        plan.output_layer_end = cfg_.input_layers + cfg_.recurrent_layers + cfg_.output_layers;
        plan.output_kv_before_verify = base;
        plan.output_kv_len_after = kv_after;

        plan.recurrent_kv_slots_per_token_draft = draft_rec_slots_per_token_;
        plan.recurrent_kv_slots_per_token_verify = verify_rec_slots_per_token_;
        plan.draft_recurrent_kv_slots_used = draft_rec_slots_used;
        plan.verify_recurrent_kv_slots_after = verify_rec_slots_after;
        plan.total_kv_slots_after = total_kv_slots_after;

        plan.step_accept_rate = static_cast<double>(m) / static_cast<double>(n_draft);
        plan.draft_equiv_passes = draft_passes;
        plan.verify_equiv_passes = verify_passes;
        plan.step_equiv_passes = step_passes;
        return plan;
    }

    self_spec_status commit_verify(const self_spec_loop_verify_plan & plan) {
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
            !std::isfinite(plan.draft_equiv_passes) || plan.draft_equiv_passes <= 0.0 ||
            !std::isfinite(plan.verify_equiv_passes) || plan.verify_equiv_passes <= 0.0 ||
            !std::isfinite(plan.step_equiv_passes) || plan.step_equiv_passes <= 0.0) {
            return self_spec_status::INVALID_FLOAT;
        }
        if (plan.plan_id == 0 ||
            plan.plan_id != pending_plan_id_ ||
            plan.base_pos != committed_pos_ ||
            plan.n_draft != pending_n_draft_ ||
            plan.k_draft != pending_k_draft_ ||
            plan.k_verify != cfg_.k_verify ||
            plan.kv_mode != cfg_.kv_mode) {
            return self_spec_status::INVALID_STATE;
        }
        if (plan.n_accepted < 0 || plan.n_accepted > pending_n_draft_ ||
            plan.n_emitted != plan.n_accepted + 1) {
            return self_spec_status::INVALID_LENGTH;
        }

        const int64_t expected_input_before = committed_pos_ + static_cast<int64_t>(pending_n_draft_);
        const int64_t expected_kv_after = committed_pos_ + static_cast<int64_t>(plan.n_emitted);
        const int64_t expected_verify_rec_slots = self_spec_loop_detail::checked_mul_i64(
            expected_kv_after,
            self_spec_loop_detail::checked_mul_i64(
                static_cast<int64_t>(cfg_.recurrent_layers),
                static_cast<int64_t>(verify_rec_slots_per_token_)));
        const int64_t expected_total_kv_slots = self_spec_loop_detail::checked_mul_i64(
            expected_kv_after,
            self_spec_loop_detail::compute_total_kv_layers_per_token(cfg_));

        if (plan.kv_rollback_to != expected_kv_after ||
            plan.gdp_state_pos_before != committed_pos_ ||
            plan.gdp_state_pos_after != expected_kv_after ||
            plan.verify_batch_begin != committed_pos_ ||
            plan.verify_batch_end != expected_input_before ||
            plan.verify_batch_tokens != static_cast<int64_t>(pending_n_draft_) + 1 ||
            plan.input_layer_begin != 0 ||
            plan.input_layer_end != cfg_.input_layers ||
            plan.input_kv_before_verify != expected_input_before ||
            plan.input_kv_reused_begin != committed_pos_ ||
            plan.input_kv_reused_count != static_cast<int64_t>(pending_n_draft_) ||
            plan.input_truncate_to != committed_pos_ + static_cast<int64_t>(plan.n_accepted) ||
            plan.input_discarded_tokens != static_cast<int64_t>(pending_n_draft_ - plan.n_accepted) ||
            plan.input_kv_len_after != expected_kv_after ||
            plan.recurrent_layer_begin != cfg_.input_layers ||
            plan.recurrent_layer_end != cfg_.input_layers + cfg_.recurrent_layers ||
            plan.verify_kv_before_verify != committed_pos_ ||
            plan.verify_prefill_begin != committed_pos_ ||
            plan.verify_prefill_count != static_cast<int64_t>(plan.n_emitted) ||
            plan.verify_kv_len_after != expected_kv_after ||
            plan.output_layer_begin != cfg_.input_layers + cfg_.recurrent_layers ||
            plan.output_layer_end != cfg_.input_layers + cfg_.recurrent_layers + cfg_.output_layers ||
            plan.output_kv_before_verify != committed_pos_ ||
            plan.output_kv_len_after != expected_kv_after ||
            plan.recurrent_kv_slots_per_token_draft != draft_rec_slots_per_token_ ||
            plan.recurrent_kv_slots_per_token_verify != verify_rec_slots_per_token_ ||
            plan.verify_recurrent_kv_slots_after != expected_verify_rec_slots ||
            plan.total_kv_slots_after != expected_total_kv_slots) {
            return self_spec_status::KV_SKEW_DETECTED;
        }

        committed_pos_ = expected_kv_after;
        gdp_state_pos_ = committed_pos_;
        draft_recurrent_kv_len_ = committed_pos_;
        std::fill(input_kv_len_.begin(), input_kv_len_.end(), committed_pos_);
        std::fill(verify_recurrent_kv_len_.begin(), verify_recurrent_kv_len_.end(), committed_pos_);
        std::fill(output_kv_len_.begin(), output_kv_len_.end(), committed_pos_);

        draft_pending_ = false;
        pending_n_draft_ = 0;
        pending_k_draft_ = 0;
        pending_plan_id_ = 0;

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
        draft_recurrent_kv_len_ = committed_pos_;
        gdp_state_pos_ = committed_pos_;
        std::fill(input_kv_len_.begin(), input_kv_len_.end(), committed_pos_);
        std::fill(verify_recurrent_kv_len_.begin(), verify_recurrent_kv_len_.end(), committed_pos_);
        std::fill(output_kv_len_.begin(), output_kv_len_.end(), committed_pos_);
        draft_pending_ = false;
        pending_n_draft_ = 0;
        pending_k_draft_ = 0;
        pending_plan_id_ = 0;
        return verify_invariants();
    }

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
            if (rate < cfg_.min_accept_rate && current_draft_len_ > eff_min_draft_len_) {
                const int32_t next = std::max(eff_min_draft_len_, current_draft_len_ - cfg_.adapt_step);
                if (next != current_draft_len_) {
                    current_draft_len_ = next;
                    ++n_draft_len_decreases_;
                    clear_accept_window();
                    cooldown_remaining_ = cfg_.adapt_cooldown;
                }
            } else if (rate >= cfg_.high_accept_rate && current_draft_len_ < eff_max_draft_len_) {
                const int32_t next = std::min(eff_max_draft_len_, current_draft_len_ + cfg_.adapt_step);
                if (next != current_draft_len_) {
                    current_draft_len_ = next;
                    ++n_draft_len_increases_;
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
        if (current_draft_len_ < eff_min_draft_len_ || current_draft_len_ > eff_max_draft_len_) {
            return self_spec_status::INVALID_LENGTH;
        }
        if (committed_pos_ < 0 || gdp_state_pos_ != committed_pos_) {
            return self_spec_status::KV_SKEW_DETECTED;
        }
        const size_t expected_verify_rec =
            static_cast<size_t>(cfg_.recurrent_layers) * static_cast<size_t>(verify_rec_slots_per_token_);
        if (input_kv_len_.size() != static_cast<size_t>(cfg_.input_layers) ||
            verify_recurrent_kv_len_.size() != expected_verify_rec ||
            output_kv_len_.size() != static_cast<size_t>(cfg_.output_layers)) {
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
            if (pending_plan_id_ == 0 ||
                pending_n_draft_ < 1 || pending_n_draft_ > eff_max_draft_len_ ||
                pending_k_draft_ != cfg_.k_draft) {
                return self_spec_status::INVALID_STATE;
            }
            if (committed_pos_ > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(pending_n_draft_)) {
                return self_spec_status::INVALID_LENGTH;
            }
            const int64_t expected_draft = committed_pos_ + static_cast<int64_t>(pending_n_draft_);
            for (int64_t len : input_kv_len_) {
                if (len != expected_draft) {
                    return self_spec_status::KV_SKEW_DETECTED;
                }
            }
            if (draft_recurrent_kv_len_ != expected_draft) {
                return self_spec_status::KV_SKEW_DETECTED;
            }
            for (int64_t len : verify_recurrent_kv_len_) {
                if (len != committed_pos_) {
                    return self_spec_status::KV_SKEW_DETECTED;
                }
            }
            for (int64_t len : output_kv_len_) {
                if (len != committed_pos_) {
                    return self_spec_status::KV_SKEW_DETECTED;
                }
            }
        } else {
            if (draft_recurrent_kv_len_ != committed_pos_) {
                return self_spec_status::KV_SKEW_DETECTED;
            }
            for (int64_t len : input_kv_len_) {
                if (len != committed_pos_) {
                    return self_spec_status::KV_SKEW_DETECTED;
                }
            }
            for (int64_t len : verify_recurrent_kv_len_) {
                if (len != committed_pos_) {
                    return self_spec_status::KV_SKEW_DETECTED;
                }
            }
            for (int64_t len : output_kv_len_) {
                if (len != committed_pos_) {
                    return self_spec_status::KV_SKEW_DETECTED;
                }
            }
        }

        return self_spec_status::OK;
    }

    double flops_ratio_for_k(int32_t k) const {
        if (!initialized_ || k < 0 || k > cfg_.k_verify) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return self_spec_loop_detail::compute_flops_ratio(cfg_, k);
    }

    bool is_initialized() const { return initialized_; }
    bool is_draft_pending() const { return draft_pending_; }

    bool is_kv_synchronized() const {
        if (!initialized_ || draft_pending_ || gdp_state_pos_ != committed_pos_ ||
            draft_recurrent_kv_len_ != committed_pos_) {
            return false;
        }
        for (int64_t len : input_kv_len_) {
            if (len != committed_pos_) {
                return false;
            }
        }
        for (int64_t len : verify_recurrent_kv_len_) {
            if (len != committed_pos_) {
                return false;
            }
        }
        for (int64_t len : output_kv_len_) {
            if (len != committed_pos_) {
                return false;
            }
        }
        return true;
    }

    const self_spec_loop_config & config() const { return cfg_; }
    self_spec_loop_kv_mode kv_mode() const { return cfg_.kv_mode; }
    int32_t input_layers() const { return cfg_.input_layers; }
    int32_t recurrent_layers() const { return cfg_.recurrent_layers; }
    int32_t output_layers() const { return cfg_.output_layers; }
    int32_t total_layers() const { return cfg_.input_layers + cfg_.recurrent_layers + cfg_.output_layers; }
    int32_t k_draft() const { return cfg_.k_draft; }
    int32_t k_verify() const { return cfg_.k_verify; }
    int32_t current_draft_len() const { return current_draft_len_; }
    int32_t min_draft_len() const { return eff_min_draft_len_; }
    int32_t max_draft_len() const { return eff_max_draft_len_; }
    int32_t recurrent_kv_slots_per_token_draft() const { return draft_rec_slots_per_token_; }
    int32_t recurrent_kv_slots_per_token_verify() const { return verify_rec_slots_per_token_; }
    int64_t committed_pos() const { return committed_pos_; }
    int64_t gdp_state_pos() const { return gdp_state_pos_; }
    int64_t draft_recurrent_kv_len() const { return draft_recurrent_kv_len_; }
    uint64_t pending_plan_id() const { return pending_plan_id_; }

    int64_t input_kv_len_at(int32_t layer) const {
        if (!initialized_ || layer < 0 || layer >= cfg_.input_layers) {
            return -1;
        }
        return input_kv_len_[static_cast<size_t>(layer)];
    }

    int64_t verify_recurrent_kv_len_at(int32_t layer, int32_t loop_idx = 0) const {
        if (!initialized_ || layer < 0 || layer >= cfg_.recurrent_layers ||
            loop_idx < 0 || loop_idx >= verify_rec_slots_per_token_) {
            return -1;
        }
        const size_t idx =
            static_cast<size_t>(layer) * static_cast<size_t>(verify_rec_slots_per_token_) +
            static_cast<size_t>(loop_idx);
        return verify_recurrent_kv_len_[idx];
    }

    int64_t output_kv_len_at(int32_t layer) const {
        if (!initialized_ || layer < 0 || layer >= cfg_.output_layers) {
            return -1;
        }
        return output_kv_len_[static_cast<size_t>(layer)];
    }

    int64_t committed_kv_slots_total() const {
        if (!initialized_) {
            return -1;
        }
        return self_spec_loop_detail::checked_mul_i64(
            committed_pos_,
            self_spec_loop_detail::compute_total_kv_layers_per_token(cfg_));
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
    uint64_t draft_len_increases() const { return n_draft_len_increases_; }
    uint64_t draft_len_decreases() const { return n_draft_len_decreases_; }

private:
    void clear_accept_window() {
        std::fill(accept_window_.begin(), accept_window_.end(), 0.0);
        window_head_ = 0;
        window_count_ = 0;
    }

    bool initialized_ = false;
    self_spec_loop_config cfg_;
    int32_t eff_min_draft_len_ = 1;
    int32_t eff_max_draft_len_ = 1;
    int32_t eff_min_samples_ = 1;
    int32_t verify_rec_slots_per_token_ = 1;
    int32_t draft_rec_slots_per_token_ = 1;
    int32_t current_draft_len_ = 1;
    int64_t committed_pos_ = 0;
    int64_t gdp_state_pos_ = 0;
    int64_t draft_recurrent_kv_len_ = 0;
    std::vector<int64_t> input_kv_len_;
    std::vector<int64_t> verify_recurrent_kv_len_;
    std::vector<int64_t> output_kv_len_;

    bool draft_pending_ = false;
    int32_t pending_n_draft_ = 0;
    int32_t pending_k_draft_ = 0;
    uint64_t pending_plan_id_ = 0;
    uint64_t next_plan_id_ = 0;

    std::vector<double> accept_window_;
    size_t window_head_ = 0;
    size_t window_count_ = 0;
    int32_t cooldown_remaining_ = 0;

    uint64_t total_steps_ = 0;
    uint64_t total_draft_tokens_ = 0;
    uint64_t total_accepted_draft_tokens_ = 0;
    uint64_t total_tokens_emitted_ = 0;
    double   total_equiv_full_passes_ = 0.0;
    uint64_t n_draft_len_increases_ = 0;
    uint64_t n_draft_len_decreases_ = 0;
};

// CASS Pre/Core/Coda recurrent-loop cost-priced self-speculation planner (arxiv:2612.46493).
//
// Prices the self_spec_loop_controller accounting in exact per-token layer-visits:
//   - target pass : n_pre + target_loops * n_core + n_coda
//   - draft pass  : n_pre + draft_loops  * n_core + n_coda    (r sequential draft steps)
//   - verify pass : target_loops * n_core + n_coda            (one batched pass over the r + 1 draft
//                                                               + bonus tokens; the drafted Pre-block
//                                                               KV is reused, not recomputed)
// With i.i.d. per-token acceptance alpha, a draft of r tokens emits E[r] = sum_{j=0..r} alpha^j
// tokens (accepted prefix plus the bonus token), so the expected speedup over the target is
//   S(r) = E[r] * cost_target / (r * cost_draft + cost_verify).
// The optimal horizon r* maximizes S(r) over [1, r_max] (ties -> smallest r). Self-speculation
// should pause when S(r*) <= pause_threshold; acceptance_alpha_min is the smallest alpha for
// which some r in [1, r_max] beats the threshold (-1 when none does, e.g. when the verify pass
// cannot pay for itself even at alpha = 1).
//
// kv_len is the committed KV length the draft extends. It fixes the exact KV spans
// (verify_kv_span = kv_len + r + 1, draft_kv_span_max = kv_len + r) but not S(r): a batched
// verify reads weights and KV once per layer-visit regardless of the batch size, so the
// layer-visit price is KV-length-invariant by construction.
//
// Fail-closed: invalid geometry, loops or r_max, NaN/Inf or out-of-range alpha, a negative kv_len
// and a non-finite or sub-1.0 pause_threshold return explicit status codes with an empty plan.

struct self_spec_cass_plan {
    self_spec_status status = self_spec_status::INVALID_STATE;

    int32_t n_pre = 0;
    int32_t n_core = 0;
    int32_t n_coda = 0;
    int32_t target_loops = 0;
    int32_t draft_loops = 0;
    double  acceptance_alpha = 0.0;
    int64_t kv_len = 0;
    int32_t r_max = 0;
    double  pause_threshold = 0.0;

    // exact per-token layer-visit costs
    int64_t cost_target_pass = 0;  // n_pre + target_loops * n_core + n_coda
    int64_t cost_draft_pass  = 0;  // n_pre + draft_loops  * n_core + n_coda
    int64_t cost_verify_pass = 0;  // target_loops * n_core + n_coda

    int32_t r_star = 0;                   // argmax S(r) over [1, r_max], ties -> smallest r
    int64_t cost_step_star = 0;           // r_star * cost_draft_pass + cost_verify_pass
    double  expected_tokens_star = 0.0;   // E[r_star]
    double  expected_speedup_star = 0.0;  // S(r_star)

    // pause/fallback gate
    bool    pause = true;                 // expected_speedup_star <= pause_threshold
    double  acceptance_alpha_min = -1.0;  // smallest alpha with max_r S(r, alpha) > pause_threshold

    // exact KV bookkeeping at r_star
    int64_t verify_kv_span_star = 0;      // kv_len + r_star + 1
    int64_t draft_kv_span_max   = 0;      // kv_len + r_star

    // S(r) for r in [1, r_max]
    std::vector<double> speedup_by_r;
};

namespace self_spec_cass_detail {

// E[r] = sum_{j=0..r} alpha^j: the closed form (1 - alpha^(r+1)) / (1 - alpha) evaluated as the
// explicit sum so that alpha = 1 is exact and alpha next to 1 stays stable
inline double expected_tokens(int32_t r, double alpha) {
    double e = 0.0;
    double a = 1.0;
    for (int32_t j = 0; j <= r; ++j) {
        e += a;
        a *= alpha;
    }
    return e;
}

inline double speedup(int32_t r, double alpha, int64_t cost_target, int64_t cost_draft, int64_t cost_verify) {
    const double step = static_cast<double>(r) * static_cast<double>(cost_draft) + static_cast<double>(cost_verify);
    return expected_tokens(r, alpha) * static_cast<double>(cost_target) / step;
}

inline double best_speedup(int32_t r_max, double alpha, int64_t cost_target, int64_t cost_draft, int64_t cost_verify, int32_t * r_star) {
    double best = 0.0;
    int32_t best_r = 1;
    for (int32_t r = 1; r <= r_max; ++r) {
        const double s = speedup(r, alpha, cost_target, cost_draft, cost_verify);
        if (s > best) {
            best = s;
            best_r = r;
        }
    }
    if (r_star) {
        *r_star = best_r;
    }
    return best;
}

} // namespace self_spec_cass_detail

inline self_spec_cass_plan plan_loop_self_spec(
        int32_t n_pre,
        int32_t n_core,
        int32_t n_coda,
        int32_t target_loops,
        int32_t draft_loops,
        double  acceptance_alpha,
        int64_t kv_len,
        int32_t r_max = self_spec_loop_config::k_max_draft_len,
        double  pause_threshold = 1.02) {
    self_spec_cass_plan plan;
    plan.n_pre = n_pre;
    plan.n_core = n_core;
    plan.n_coda = n_coda;
    plan.target_loops = target_loops;
    plan.draft_loops = draft_loops;
    plan.acceptance_alpha = acceptance_alpha;
    plan.kv_len = kv_len;
    plan.r_max = r_max;
    plan.pause_threshold = pause_threshold;

    if (n_pre < 0 || n_core < 1 || n_coda < 0 ||
        target_loops < 1 || target_loops > self_spec_loop_config::k_max_loops ||
        draft_loops < 1 || draft_loops > target_loops) {
        plan.status = self_spec_status::INVALID_CONFIG;
        return plan;
    }
    if (r_max < 1 || r_max > self_spec_loop_config::k_max_draft_len ||
        kv_len < 0 || kv_len > std::numeric_limits<int64_t>::max() - r_max - 1) {
        plan.status = self_spec_status::INVALID_LENGTH;
        return plan;
    }
    if (!self_spec_detail::is_unit_float(acceptance_alpha) ||
        !std::isfinite(pause_threshold) || pause_threshold < 1.0) {
        plan.status = self_spec_status::INVALID_FLOAT;
        return plan;
    }

    const int64_t i = n_pre;
    const int64_t r = n_core;
    const int64_t o = n_coda;
    plan.cost_target_pass = i + static_cast<int64_t>(target_loops) * r + o;
    plan.cost_draft_pass  = i + static_cast<int64_t>(draft_loops)  * r + o;
    plan.cost_verify_pass = static_cast<int64_t>(target_loops) * r + o;

    plan.r_star = 1;
    plan.expected_speedup_star = self_spec_cass_detail::best_speedup(
            r_max, acceptance_alpha, plan.cost_target_pass, plan.cost_draft_pass, plan.cost_verify_pass, &plan.r_star);
    plan.speedup_by_r.resize(static_cast<size_t>(r_max));
    for (int32_t k = 1; k <= r_max; ++k) {
        plan.speedup_by_r[static_cast<size_t>(k - 1)] = self_spec_cass_detail::speedup(
                k, acceptance_alpha, plan.cost_target_pass, plan.cost_draft_pass, plan.cost_verify_pass);
    }

    plan.cost_step_star = static_cast<int64_t>(plan.r_star) * plan.cost_draft_pass + plan.cost_verify_pass;
    plan.expected_tokens_star = self_spec_cass_detail::expected_tokens(plan.r_star, acceptance_alpha);
    plan.pause = !(plan.expected_speedup_star > pause_threshold);
    plan.verify_kv_span_star = kv_len + plan.r_star + 1;
    plan.draft_kv_span_max   = kv_len + plan.r_star;

    // f(alpha) = max_r S(r, alpha) is nondecreasing in alpha while f(0) = cost_target / (cost_draft + cost_verify) < 1
    // (cost_draft + cost_verify - cost_target = draft_loops * n_core + n_coda >= 1): bisect the pause gate on [0, 1]
    const double f1 = self_spec_cass_detail::best_speedup(
            r_max, 1.0, plan.cost_target_pass, plan.cost_draft_pass, plan.cost_verify_pass, nullptr);
    if (f1 > pause_threshold) {
        double lo = 0.0;
        double hi = 1.0;
        for (int it = 0; it < 64; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (self_spec_cass_detail::best_speedup(
                    r_max, mid, plan.cost_target_pass, plan.cost_draft_pass, plan.cost_verify_pass, nullptr) > pause_threshold) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        plan.acceptance_alpha_min = hi;
    }

    plan.status = self_spec_status::OK;
    return plan;
}
