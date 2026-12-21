#pragma once

// KV-04: Attention-aware block-level KV eviction planner.
//
// Combines StreamingLLM-style unconditional prefix sink retention, recent
// sliding-window retention, H2O/SnapKV-style decayed heavy-hitter landmark
// scoring, explicit block pinning, a fail-closed retained-attention-mass
// quality gate, and contiguous RoPE compaction remapping.
//
// Strictly header-only C++17 with zero external dependencies.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace server_kv_evict {

enum class status_code : uint8_t {
    OK = 0,
    INVALID_CONFIG,
    INVALID_BLOCK_ID,
    DUPLICATE_BLOCK_ID,
    INVALID_ATTENTION_MASS,
    ARITHMETIC_OVERFLOW,
    BUDGET_EXCEEDED_BY_PROTECTED,
    QUALITY_GATE_FAILED,
    BLOCK_NOT_FOUND,
    INVARIANT_VIOLATION,
};

inline const char * status_to_string(status_code s) {
    switch (s) {
        case status_code::OK:                           return "OK";
        case status_code::INVALID_CONFIG:               return "INVALID_CONFIG";
        case status_code::INVALID_BLOCK_ID:             return "INVALID_BLOCK_ID";
        case status_code::DUPLICATE_BLOCK_ID:           return "DUPLICATE_BLOCK_ID";
        case status_code::INVALID_ATTENTION_MASS:       return "INVALID_ATTENTION_MASS";
        case status_code::ARITHMETIC_OVERFLOW:          return "ARITHMETIC_OVERFLOW";
        case status_code::BUDGET_EXCEEDED_BY_PROTECTED: return "BUDGET_EXCEEDED_BY_PROTECTED";
        case status_code::QUALITY_GATE_FAILED:          return "QUALITY_GATE_FAILED";
        case status_code::BLOCK_NOT_FOUND:              return "BLOCK_NOT_FOUND";
        case status_code::INVARIANT_VIOLATION:          return "INVARIANT_VIOLATION";
    }
    return "UNKNOWN";
}

struct kv_eviction_config {
    int64_t block_size              = 64;    // tokens per block (> 0)
    int64_t budget_blocks           = 256;   // maximum retained blocks (> 0)
    int64_t n_sink_blocks           = 4;     // unconditional prefix sink blocks (>= 0)
    int64_t n_recent_blocks         = 16;    // unconditional recent window blocks (>= 0)
    double  decay                   = 0.95;  // EMA decay factor in (0.0, 1.0]
    double  min_retained_mass_ratio = 0.85;  // quality gate floor in [0.0, 1.0]
    bool    allow_lossy             = false; // permit eviction below min_retained_mass_ratio
    bool    allow_rope_shift        = true;  // emit contiguous compaction map for RoPE shift
};

struct kv_block_state {
    int64_t  block_id     = 0;     // unique non-negative logical block identifier
    double   score        = 0.0;   // decayed cumulative attention mass (finite, >= 0.0)
    double   last_mass    = 0.0;   // most recent raw attention mass observation
    uint64_t update_count = 0;     // total attention observations recorded
    bool     pinned       = false; // explicit retention flag (needle / tool-call blocks)
};

struct kv_block_remap {
    int64_t src_block_id    = 0; // original logical block id
    int64_t dst_block_slot  = 0; // contiguous compacted slot in [0, total_blocks_after)
    int64_t logical_pos_beg = 0; // dst_block_slot * block_size
    int64_t position_delta  = 0; // src_block_id - dst_block_slot (in blocks)
};

struct kv_eviction_plan {
    status_code status = status_code::OK;
    std::string error;

    std::vector<int64_t>        keep_block_ids;     // sorted ascending
    std::vector<int64_t>        evict_block_ids;    // sorted ascending
    std::vector<int64_t>        sink_block_ids;     // sorted ascending
    std::vector<int64_t>        recent_block_ids;   // sorted ascending
    std::vector<int64_t>        pinned_block_ids;   // sorted ascending
    std::vector<int64_t>        landmark_block_ids; // sorted ascending (kept unprotected middle)
    std::vector<kv_block_remap> compaction_map;     // populated when allow_rope_shift is true

    int64_t total_blocks_before       = 0;
    int64_t total_blocks_after        = 0;
    int64_t total_tokens_before       = 0;
    int64_t total_tokens_after        = 0;
    int64_t protected_blocks          = 0;
    int64_t evictable_candidate_count = 0;

    double total_attention_mass          = 0.0;
    double retained_attention_mass       = 0.0;
    double evicted_attention_mass        = 0.0;
    double retained_attention_mass_ratio = 1.0;
    double kv_reduction_ratio            = 1.0;
    bool   eviction_performed            = false;
    bool   lossy_override_used           = false;

    bool ok() const { return status == status_code::OK; }
};

namespace detail {

inline void set_error(std::string * out, const std::string & msg) {
    if (out != nullptr) {
        *out = msg;
    }
}

inline bool checked_add_i64(int64_t a, int64_t b, int64_t * out) {
    if (b > 0 && a > std::numeric_limits<int64_t>::max() - b) {
        return false;
    }
    if (b < 0 && a < std::numeric_limits<int64_t>::min() - b) {
        return false;
    }
    *out = a + b;
    return true;
}

inline bool checked_sub_i64(int64_t a, int64_t b, int64_t * out) {
    if (b < 0 && a > std::numeric_limits<int64_t>::max() + b) {
        return false;
    }
    if (b > 0 && a < std::numeric_limits<int64_t>::min() + b) {
        return false;
    }
    *out = a - b;
    return true;
}

inline bool checked_mul_nonneg_i64(int64_t a, int64_t b, int64_t * out) {
    if (a < 0 || b < 0) {
        return false;
    }
    if (a == 0 || b == 0) {
        *out = 0;
        return true;
    }
    if (a > std::numeric_limits<int64_t>::max() / b) {
        return false;
    }
    *out = a * b;
    return true;
}

inline bool is_valid_mass(double v) {
    return std::isfinite(v) && v >= 0.0;
}

inline double normalize_zero(double v) {
    return v == 0.0 ? 0.0 : v;
}

// Neumaier compensated accumulator for finite non-negative attention masses.
struct compensated_sum {
    double sum  = 0.0;
    double comp = 0.0;

    bool add(double value) {
        if (!is_valid_mass(value)) {
            return false;
        }
        const double t = sum + value;
        if (!std::isfinite(t)) {
            return false;
        }
        if (std::fabs(sum) >= std::fabs(value)) {
            comp += (sum - t) + value;
        } else {
            comp += (value - t) + sum;
        }
        sum = t;
        return true;
    }

    bool finalize(double * out) const {
        const double total = sum + comp;
        if (!std::isfinite(total) || total < 0.0) {
            return false;
        }
        *out = normalize_zero(total);
        return true;
    }
};

inline bool is_strictly_sorted(const std::vector<int64_t> & ids) {
    for (size_t i = 1; i < ids.size(); ++i) {
        if (ids[i] <= ids[i - 1]) {
            return false;
        }
    }
    return true;
}

inline bool is_sorted_subset(
        const std::vector<int64_t> & sub,
        const std::vector<int64_t> & sup) {
    if (!is_strictly_sorted(sub)) {
        return false;
    }
    return std::includes(sup.begin(), sup.end(), sub.begin(), sub.end());
}

inline kv_eviction_plan make_error_plan(status_code code, const std::string & msg) {
    kv_eviction_plan p;
    p.status = code;
    p.error  = msg;
    return p;
}

inline status_code validate_and_sort_blocks(
        const std::vector<kv_block_state> & input_blocks,
        std::vector<kv_block_state> *       sorted_out,
        std::string *                       error_out) {
    sorted_out->clear();
    sorted_out->reserve(input_blocks.size());
    for (const auto & b : input_blocks) {
        if (b.block_id < 0) {
            set_error(error_out, "block_id must be non-negative");
            return status_code::INVALID_BLOCK_ID;
        }
        if (!is_valid_mass(b.score)) {
            set_error(error_out, "block score must be finite and non-negative");
            return status_code::INVALID_ATTENTION_MASS;
        }
        if (!is_valid_mass(b.last_mass)) {
            set_error(error_out, "block last_mass must be finite and non-negative");
            return status_code::INVALID_ATTENTION_MASS;
        }
        sorted_out->push_back(b);
    }

    std::sort(sorted_out->begin(), sorted_out->end(),
              [](const kv_block_state & a, const kv_block_state & b) {
                  return a.block_id < b.block_id;
              });

    for (size_t i = 1; i < sorted_out->size(); ++i) {
        if ((*sorted_out)[i].block_id == (*sorted_out)[i - 1].block_id) {
            set_error(error_out, "duplicate block_id detected");
            return status_code::DUPLICATE_BLOCK_ID;
        }
    }
    return status_code::OK;
}

inline bool approx_equal(double a, double b, double rel_tol = 1e-9, double abs_tol = 1e-12) {
    const double diff = std::fabs(a - b);
    if (diff <= abs_tol) {
        return true;
    }
    const double scale = std::max(std::fabs(a), std::fabs(b));
    return diff <= rel_tol * scale;
}

} // namespace detail

inline status_code validate_config(
        const kv_eviction_config & cfg,
        std::string *              error_out = nullptr) {
    if (cfg.block_size <= 0) {
        detail::set_error(error_out, "block_size must be > 0");
        return status_code::INVALID_CONFIG;
    }
    if (cfg.budget_blocks <= 0) {
        detail::set_error(error_out, "budget_blocks must be > 0");
        return status_code::INVALID_CONFIG;
    }
    if (cfg.n_sink_blocks < 0) {
        detail::set_error(error_out, "n_sink_blocks must be >= 0");
        return status_code::INVALID_CONFIG;
    }
    if (cfg.n_recent_blocks < 0) {
        detail::set_error(error_out, "n_recent_blocks must be >= 0");
        return status_code::INVALID_CONFIG;
    }
    if (!std::isfinite(cfg.decay) || cfg.decay <= 0.0 || cfg.decay > 1.0) {
        detail::set_error(error_out, "decay must be finite and in (0.0, 1.0]");
        return status_code::INVALID_CONFIG;
    }
    if (!std::isfinite(cfg.min_retained_mass_ratio) ||
        cfg.min_retained_mass_ratio < 0.0 ||
        cfg.min_retained_mass_ratio > 1.0) {
        detail::set_error(error_out, "min_retained_mass_ratio must be finite and in [0.0, 1.0]");
        return status_code::INVALID_CONFIG;
    }
    int64_t sink_plus_recent = 0;
    if (!detail::checked_add_i64(cfg.n_sink_blocks, cfg.n_recent_blocks, &sink_plus_recent)) {
        detail::set_error(error_out, "n_sink_blocks + n_recent_blocks overflows int64_t");
        return status_code::ARITHMETIC_OVERFLOW;
    }
    int64_t budget_tokens = 0;
    if (!detail::checked_mul_nonneg_i64(cfg.budget_blocks, cfg.block_size, &budget_tokens)) {
        detail::set_error(error_out, "budget_blocks * block_size overflows int64_t");
        return status_code::ARITHMETIC_OVERFLOW;
    }
    return status_code::OK;
}

inline bool verify_eviction_invariants(
        const kv_eviction_plan &            plan,
        const std::vector<kv_block_state> & input_blocks,
        const kv_eviction_config &          cfg,
        std::string *                       error_out = nullptr) {
    if (!plan.ok()) {
        detail::set_error(error_out, "plan status is not OK");
        return false;
    }
    std::string local_err;
    if (validate_config(cfg, &local_err) != status_code::OK) {
        detail::set_error(error_out, "invalid config: " + local_err);
        return false;
    }
    std::vector<kv_block_state> sorted;
    if (detail::validate_and_sort_blocks(input_blocks, &sorted, &local_err) != status_code::OK) {
        detail::set_error(error_out, "invalid input blocks: " + local_err);
        return false;
    }

    const int64_t n = static_cast<int64_t>(sorted.size());
    if (n > cfg.budget_blocks && plan.evict_block_ids.empty()) {
        detail::set_error(error_out, "eviction required but evict_block_ids is empty");
        return false;
    }
    if (n <= cfg.budget_blocks && !plan.evict_block_ids.empty()) {
        detail::set_error(error_out, "eviction performed despite fitting within budget");
        return false;
    }

    if (!detail::is_strictly_sorted(plan.keep_block_ids)) {
        detail::set_error(error_out, "keep_block_ids must be strictly sorted ascending");
        return false;
    }
    if (!detail::is_strictly_sorted(plan.evict_block_ids)) {
        detail::set_error(error_out, "evict_block_ids must be strictly sorted ascending");
        return false;
    }
    if (static_cast<int64_t>(plan.keep_block_ids.size()) > cfg.budget_blocks) {
        detail::set_error(error_out, "keep_block_ids exceeds budget_blocks");
        return false;
    }

    // Check disjointness and exact partition over input blocks.
    std::vector<int64_t> all_ids;
    all_ids.reserve(sorted.size());
    std::unordered_map<int64_t, size_t> id_to_idx;
    id_to_idx.reserve(sorted.size());
    for (size_t i = 0; i < sorted.size(); ++i) {
        all_ids.push_back(sorted[i].block_id);
        id_to_idx.emplace(sorted[i].block_id, i);
    }

    size_t ki = 0;
    size_t ei = 0;
    size_t ai = 0;
    while (ki < plan.keep_block_ids.size() && ei < plan.evict_block_ids.size()) {
        if (plan.keep_block_ids[ki] == plan.evict_block_ids[ei]) {
            detail::set_error(error_out, "keep_block_ids and evict_block_ids overlap");
            return false;
        }
        if (ai >= all_ids.size()) {
            detail::set_error(error_out, "plan contains block_id not in input");
            return false;
        }
        const int64_t next_id = plan.keep_block_ids[ki] < plan.evict_block_ids[ei]
                                ? plan.keep_block_ids[ki++]
                                : plan.evict_block_ids[ei++];
        if (next_id != all_ids[ai++]) {
            detail::set_error(error_out, "plan does not form exact partition of input blocks");
            return false;
        }
    }
    while (ki < plan.keep_block_ids.size()) {
        if (ai >= all_ids.size() || plan.keep_block_ids[ki++] != all_ids[ai++]) {
            detail::set_error(error_out, "plan keep tail mismatch against input blocks");
            return false;
        }
    }
    while (ei < plan.evict_block_ids.size()) {
        if (ai >= all_ids.size() || plan.evict_block_ids[ei++] != all_ids[ai++]) {
            detail::set_error(error_out, "plan evict tail mismatch against input blocks");
            return false;
        }
    }
    if (ai != all_ids.size()) {
        detail::set_error(error_out, "plan omits input blocks");
        return false;
    }

    // Check protection subsets and unconditional retention.
    if (!detail::is_sorted_subset(plan.sink_block_ids, plan.keep_block_ids) ||
        !detail::is_sorted_subset(plan.recent_block_ids, plan.keep_block_ids) ||
        !detail::is_sorted_subset(plan.pinned_block_ids, plan.keep_block_ids) ||
        !detail::is_sorted_subset(plan.landmark_block_ids, plan.keep_block_ids)) {
        detail::set_error(error_out, "role block lists must be strictly sorted subsets of keep_block_ids");
        return false;
    }

    const int64_t sink_count   = std::min<int64_t>(n, cfg.n_sink_blocks);
    const int64_t recent_count = std::min<int64_t>(n, cfg.n_recent_blocks);

    std::vector<int64_t> expected_sink;
    std::vector<int64_t> expected_recent;
    std::vector<int64_t> expected_pinned;
    int64_t expected_protected = 0;

    std::vector<uint8_t> is_protected(sorted.size(), 0);
    for (int64_t i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const bool s = i < sink_count;
        const bool r = (n - i) <= recent_count;
        const bool p = sorted[idx].pinned;
        if (s) {
            expected_sink.push_back(sorted[idx].block_id);
        }
        if (r) {
            expected_recent.push_back(sorted[idx].block_id);
        }
        if (p) {
            expected_pinned.push_back(sorted[idx].block_id);
        }
        if (s || r || p) {
            is_protected[idx] = 1;
            ++expected_protected;
        }
    }

    if (plan.sink_block_ids != expected_sink) {
        detail::set_error(error_out, "sink_block_ids mismatch");
        return false;
    }
    if (plan.recent_block_ids != expected_recent) {
        detail::set_error(error_out, "recent_block_ids mismatch");
        return false;
    }
    if (plan.pinned_block_ids != expected_pinned) {
        detail::set_error(error_out, "pinned_block_ids mismatch");
        return false;
    }
    if (plan.protected_blocks != expected_protected) {
        detail::set_error(error_out, "protected_blocks count mismatch");
        return false;
    }

    std::vector<int64_t> expected_landmarks;
    for (int64_t id : plan.keep_block_ids) {
        const size_t idx = id_to_idx[id];
        if (!is_protected[idx]) {
            expected_landmarks.push_back(id);
        }
    }
    if (plan.landmark_block_ids != expected_landmarks) {
        detail::set_error(error_out, "landmark_block_ids mismatch");
        return false;
    }

    // Check deterministic heavy-hitter optimality and ascending block_id tie-break.
    if (!plan.landmark_block_ids.empty() && !plan.evict_block_ids.empty()) {
        int64_t worst_kept_id    = plan.landmark_block_ids[0];
        double  worst_kept_score = sorted[id_to_idx[worst_kept_id]].score;
        for (int64_t id : plan.landmark_block_ids) {
            const double sc = sorted[id_to_idx[id]].score;
            if (sc < worst_kept_score || (sc == worst_kept_score && id > worst_kept_id)) {
                worst_kept_score = sc;
                worst_kept_id    = id;
            }
        }

        int64_t best_evict_id    = plan.evict_block_ids[0];
        double  best_evict_score = sorted[id_to_idx[best_evict_id]].score;
        for (int64_t id : plan.evict_block_ids) {
            const double sc = sorted[id_to_idx[id]].score;
            if (sc > best_evict_score || (sc == best_evict_score && id < best_evict_id)) {
                best_evict_score = sc;
                best_evict_id    = id;
            }
        }

        if (worst_kept_score < best_evict_score ||
            (worst_kept_score == best_evict_score && worst_kept_id > best_evict_id)) {
            detail::set_error(error_out, "landmark selection violates score/tie-break optimality");
            return false;
        }
    }

    // Check block and token accounting.
    const int64_t expected_after = static_cast<int64_t>(plan.keep_block_ids.size());
    int64_t expected_tokens_before = 0;
    int64_t expected_tokens_after  = 0;
    if (!detail::checked_mul_nonneg_i64(n, cfg.block_size, &expected_tokens_before) ||
        !detail::checked_mul_nonneg_i64(expected_after, cfg.block_size, &expected_tokens_after)) {
        detail::set_error(error_out, "token count overflows int64_t");
        return false;
    }
    if (plan.total_blocks_before != n || plan.total_blocks_after != expected_after ||
        plan.total_tokens_before != expected_tokens_before ||
        plan.total_tokens_after != expected_tokens_after) {
        detail::set_error(error_out, "block/token accounting mismatch");
        return false;
    }
    if (plan.evictable_candidate_count != (n - expected_protected)) {
        detail::set_error(error_out, "evictable_candidate_count mismatch");
        return false;
    }

    const bool expected_evicted = !plan.evict_block_ids.empty();
    if (plan.eviction_performed != expected_evicted) {
        detail::set_error(error_out, "eviction_performed flag mismatch");
        return false;
    }

    const double expected_reduction = (expected_after > 0)
                                      ? static_cast<double>(n) / static_cast<double>(expected_after)
                                      : 1.0;
    if (!std::isfinite(plan.kv_reduction_ratio) ||
        !detail::approx_equal(plan.kv_reduction_ratio, expected_reduction)) {
        detail::set_error(error_out, "kv_reduction_ratio mismatch");
        return false;
    }

    // Check attention mass conservation and quality gate.
    detail::compensated_sum total_acc;
    detail::compensated_sum kept_acc;
    detail::compensated_sum evict_acc;
    for (const auto & b : sorted) {
        if (!total_acc.add(b.score)) {
            detail::set_error(error_out, "total attention mass overflow");
            return false;
        }
    }
    for (int64_t id : plan.keep_block_ids) {
        if (!kept_acc.add(sorted[id_to_idx[id]].score)) {
            detail::set_error(error_out, "retained attention mass overflow");
            return false;
        }
    }
    for (int64_t id : plan.evict_block_ids) {
        if (!evict_acc.add(sorted[id_to_idx[id]].score)) {
            detail::set_error(error_out, "evicted attention mass overflow");
            return false;
        }
    }
    double total_m = 0.0;
    double kept_m  = 0.0;
    double evict_m = 0.0;
    if (!total_acc.finalize(&total_m) || !kept_acc.finalize(&kept_m) || !evict_acc.finalize(&evict_m)) {
        detail::set_error(error_out, "attention mass finalize overflow");
        return false;
    }
    if (!detail::approx_equal(plan.total_attention_mass, total_m) ||
        !detail::approx_equal(plan.retained_attention_mass, kept_m) ||
        !detail::approx_equal(plan.evicted_attention_mass, evict_m) ||
        !detail::approx_equal(kept_m + evict_m, total_m)) {
        detail::set_error(error_out, "attention mass conservation mismatch");
        return false;
    }

    double expected_ratio = 1.0;
    if (total_m > 0.0) {
        expected_ratio = kept_m / total_m;
        if (expected_ratio > 1.0) {
            expected_ratio = 1.0;
        } else if (expected_ratio < 0.0) {
            expected_ratio = 0.0;
        }
    }
    if (!std::isfinite(plan.retained_attention_mass_ratio) ||
        !detail::approx_equal(plan.retained_attention_mass_ratio, expected_ratio)) {
        detail::set_error(error_out, "retained_attention_mass_ratio mismatch");
        return false;
    }

    if (plan.lossy_override_used && !cfg.allow_lossy) {
        detail::set_error(error_out, "lossy_override_used set when allow_lossy is false");
        return false;
    }
    if (plan.eviction_performed && !cfg.allow_lossy &&
        plan.retained_attention_mass_ratio < cfg.min_retained_mass_ratio) {
        detail::set_error(error_out, "retained_attention_mass_ratio violates min_retained_mass_ratio");
        return false;
    }

    // Check RoPE shift compaction map.
    if (cfg.allow_rope_shift) {
        if (plan.compaction_map.size() != plan.keep_block_ids.size()) {
            detail::set_error(error_out, "compaction_map size mismatch");
            return false;
        }
        for (size_t i = 0; i < plan.compaction_map.size(); ++i) {
            const int64_t slot = static_cast<int64_t>(i);
            const int64_t src  = plan.keep_block_ids[i];
            int64_t expected_pos   = 0;
            int64_t expected_delta = 0;
            if (!detail::checked_mul_nonneg_i64(slot, cfg.block_size, &expected_pos) ||
                !detail::checked_sub_i64(src, slot, &expected_delta)) {
                detail::set_error(error_out, "compaction_map arithmetic overflow");
                return false;
            }
            const auto & rm = plan.compaction_map[i];
            if (rm.src_block_id != src || rm.dst_block_slot != slot ||
                rm.logical_pos_beg != expected_pos || rm.position_delta != expected_delta) {
                detail::set_error(error_out, "compaction_map entry mismatch");
                return false;
            }
        }
    } else if (!plan.compaction_map.empty()) {
        detail::set_error(error_out, "compaction_map populated when allow_rope_shift is false");
        return false;
    }

    return true;
}

class kv_eviction_planner {
public:
    kv_eviction_planner() = default;

    explicit kv_eviction_planner(const kv_eviction_config & cfg) {
        std::string ignored;
        if (validate_config(cfg, &ignored) == status_code::OK) {
            cfg_       = cfg;
            cfg_valid_ = true;
        } else {
            cfg_       = cfg;
            cfg_valid_ = false;
        }
    }

    status_code configure(const kv_eviction_config & cfg, std::string * error_out = nullptr) {
        const status_code sc = validate_config(cfg, error_out);
        if (sc != status_code::OK) {
            return sc;
        }
        cfg_       = cfg;
        cfg_valid_ = true;
        return status_code::OK;
    }

    const kv_eviction_config & config() const { return cfg_; }
    bool has_valid_config() const { return cfg_valid_; }

    status_code register_block(
            int64_t       block_id,
            bool          pinned        = false,
            double        initial_score = 0.0,
            std::string * error_out     = nullptr) {
        if (block_id < 0) {
            detail::set_error(error_out, "block_id must be non-negative");
            return status_code::INVALID_BLOCK_ID;
        }
        if (!detail::is_valid_mass(initial_score)) {
            detail::set_error(error_out, "initial_score must be finite and non-negative");
            return status_code::INVALID_ATTENTION_MASS;
        }
        if (blocks_.find(block_id) != blocks_.end()) {
            detail::set_error(error_out, "duplicate block_id");
            return status_code::DUPLICATE_BLOCK_ID;
        }
        kv_block_state st;
        st.block_id     = block_id;
        st.score        = detail::normalize_zero(initial_score);
        st.last_mass    = detail::normalize_zero(initial_score);
        st.update_count = initial_score > 0.0 ? 1u : 0u;
        st.pinned       = pinned;
        blocks_.emplace(block_id, st);
        return status_code::OK;
    }

    status_code update_attention(
            int64_t       block_id,
            double        mass,
            std::string * error_out = nullptr) {
        if (!cfg_valid_) {
            return validate_config(cfg_, error_out);
        }
        if (block_id < 0) {
            detail::set_error(error_out, "block_id must be non-negative");
            return status_code::INVALID_BLOCK_ID;
        }
        if (!detail::is_valid_mass(mass)) {
            detail::set_error(error_out, "attention mass must be finite and non-negative");
            return status_code::INVALID_ATTENTION_MASS;
        }
        auto it = blocks_.find(block_id);
        if (it == blocks_.end()) {
            detail::set_error(error_out, "block_id not registered");
            return status_code::BLOCK_NOT_FOUND;
        }
        const double decayed = cfg_.decay * it->second.score;
        const double updated = decayed + mass;
        if (!std::isfinite(decayed) || !std::isfinite(updated) || updated < 0.0) {
            detail::set_error(error_out, "attention score overflow");
            return status_code::ARITHMETIC_OVERFLOW;
        }
        if (it->second.update_count == std::numeric_limits<uint64_t>::max()) {
            detail::set_error(error_out, "update_count overflow");
            return status_code::ARITHMETIC_OVERFLOW;
        }
        it->second.score     = detail::normalize_zero(updated);
        it->second.last_mass = detail::normalize_zero(mass);
        ++it->second.update_count;
        return status_code::OK;
    }

    // Transactional batch update: validates all entries before mutating state.
    status_code update_attention_batch(
            const std::vector<std::pair<int64_t, double>> & updates,
            std::string *                                   error_out = nullptr) {
        if (!cfg_valid_) {
            return validate_config(cfg_, error_out);
        }
        std::unordered_set<int64_t> seen;
        seen.reserve(updates.size());
        std::vector<std::pair<int64_t, double>> staged;
        staged.reserve(updates.size());

        for (const auto & entry : updates) {
            const int64_t id   = entry.first;
            const double  mass = entry.second;
            if (id < 0) {
                detail::set_error(error_out, "block_id must be non-negative");
                return status_code::INVALID_BLOCK_ID;
            }
            if (!seen.insert(id).second) {
                detail::set_error(error_out, "duplicate block_id in batch update");
                return status_code::DUPLICATE_BLOCK_ID;
            }
            if (!detail::is_valid_mass(mass)) {
                detail::set_error(error_out, "attention mass must be finite and non-negative");
                return status_code::INVALID_ATTENTION_MASS;
            }
            auto it = blocks_.find(id);
            if (it == blocks_.end()) {
                detail::set_error(error_out, "block_id not registered");
                return status_code::BLOCK_NOT_FOUND;
            }
            const double decayed = cfg_.decay * it->second.score;
            const double updated = decayed + mass;
            if (!std::isfinite(decayed) || !std::isfinite(updated) || updated < 0.0) {
                detail::set_error(error_out, "attention score overflow");
                return status_code::ARITHMETIC_OVERFLOW;
            }
            if (it->second.update_count == std::numeric_limits<uint64_t>::max()) {
                detail::set_error(error_out, "update_count overflow");
                return status_code::ARITHMETIC_OVERFLOW;
            }
            staged.emplace_back(id, detail::normalize_zero(updated));
        }

        for (size_t i = 0; i < staged.size(); ++i) {
            auto & st = blocks_[staged[i].first];
            st.score     = staged[i].second;
            st.last_mass = detail::normalize_zero(updates[i].second);
            ++st.update_count;
        }
        return status_code::OK;
    }

    status_code set_pinned(int64_t block_id, bool pinned, std::string * error_out = nullptr) {
        if (block_id < 0) {
            detail::set_error(error_out, "block_id must be non-negative");
            return status_code::INVALID_BLOCK_ID;
        }
        auto it = blocks_.find(block_id);
        if (it == blocks_.end()) {
            detail::set_error(error_out, "block_id not registered");
            return status_code::BLOCK_NOT_FOUND;
        }
        it->second.pinned = pinned;
        return status_code::OK;
    }

    status_code remove_block(int64_t block_id, std::string * error_out = nullptr) {
        if (block_id < 0) {
            detail::set_error(error_out, "block_id must be non-negative");
            return status_code::INVALID_BLOCK_ID;
        }
        const auto erased = blocks_.erase(block_id);
        if (erased == 0) {
            detail::set_error(error_out, "block_id not registered");
            return status_code::BLOCK_NOT_FOUND;
        }
        return status_code::OK;
    }

    void clear() { blocks_.clear(); }
    size_t size() const { return blocks_.size(); }

    std::vector<kv_block_state> snapshot_blocks() const {
        std::vector<kv_block_state> out;
        out.reserve(blocks_.size());
        for (const auto & kv : blocks_) {
            out.push_back(kv.second);
        }
        std::sort(out.begin(), out.end(),
                  [](const kv_block_state & a, const kv_block_state & b) {
                      return a.block_id < b.block_id;
                  });
        return out;
    }

    static kv_eviction_plan plan_blocks(
            const std::vector<kv_block_state> & input_blocks,
            const kv_eviction_config &          cfg) {
        std::string err;
        const status_code cfg_sc = validate_config(cfg, &err);
        if (cfg_sc != status_code::OK) {
            return detail::make_error_plan(cfg_sc, err);
        }

        std::vector<kv_block_state> sorted;
        const status_code blk_sc = detail::validate_and_sort_blocks(input_blocks, &sorted, &err);
        if (blk_sc != status_code::OK) {
            return detail::make_error_plan(blk_sc, err);
        }

        kv_eviction_plan p;
        const int64_t n = static_cast<int64_t>(sorted.size());
        p.total_blocks_before = n;
        if (n == 0) {
            return p;
        }

        if (!detail::checked_mul_nonneg_i64(n, cfg.block_size, &p.total_tokens_before)) {
            return detail::make_error_plan(
                status_code::ARITHMETIC_OVERFLOW,
                "total_blocks_before * block_size overflows int64_t");
        }

        const int64_t sink_count   = std::min<int64_t>(n, cfg.n_sink_blocks);
        const int64_t recent_count = std::min<int64_t>(n, cfg.n_recent_blocks);

        std::vector<uint8_t> is_protected(sorted.size(), 0);
        std::vector<uint8_t> is_kept(sorted.size(), 0);
        std::vector<size_t>  candidates;
        candidates.reserve(sorted.size());

        int64_t protected_count = 0;
        for (int64_t i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const bool is_sink   = i < sink_count;
            const bool is_recent = (n - i) <= recent_count;
            const bool is_pinned = sorted[idx].pinned;
            if (is_sink) {
                p.sink_block_ids.push_back(sorted[idx].block_id);
            }
            if (is_recent) {
                p.recent_block_ids.push_back(sorted[idx].block_id);
            }
            if (is_pinned) {
                p.pinned_block_ids.push_back(sorted[idx].block_id);
            }
            if (is_sink || is_recent || is_pinned) {
                is_protected[idx] = 1;
                is_kept[idx]      = 1;
                if (!detail::checked_add_i64(protected_count, 1, &protected_count)) {
                    return detail::make_error_plan(
                        status_code::ARITHMETIC_OVERFLOW,
                        "protected block count overflows int64_t");
                }
            } else {
                candidates.push_back(idx);
            }
        }

        p.protected_blocks          = protected_count;
        p.evictable_candidate_count = static_cast<int64_t>(candidates.size());

        if (protected_count > cfg.budget_blocks) {
            kv_eviction_plan fail_p;
            fail_p.status              = status_code::BUDGET_EXCEEDED_BY_PROTECTED;
            fail_p.error               = "budget_blocks smaller than protected sink+recent+pinned blocks";
            fail_p.total_blocks_before = n;
            fail_p.total_tokens_before = p.total_tokens_before;
            fail_p.protected_blocks    = protected_count;
            return fail_p;
        }

        const int64_t middle_budget = cfg.budget_blocks - protected_count;
        const bool    need_evict    = n > cfg.budget_blocks;

        if (!need_evict) {
            for (size_t idx : candidates) {
                is_kept[idx] = 1;
            }
        } else {
            std::sort(candidates.begin(), candidates.end(),
                      [&sorted](size_t a, size_t b) {
                          if (sorted[a].score != sorted[b].score) {
                              return sorted[a].score > sorted[b].score;
                          }
                          return sorted[a].block_id < sorted[b].block_id;
                      });
            const size_t keep_mid = static_cast<size_t>(
                std::min<int64_t>(middle_budget, static_cast<int64_t>(candidates.size())));
            for (size_t j = 0; j < keep_mid; ++j) {
                is_kept[candidates[j]] = 1;
            }
        }

        detail::compensated_sum total_acc;
        detail::compensated_sum kept_acc;
        detail::compensated_sum evict_acc;
        for (size_t i = 0; i < sorted.size(); ++i) {
            const double sc = sorted[i].score;
            if (!total_acc.add(sc)) {
                return detail::make_error_plan(
                    status_code::ARITHMETIC_OVERFLOW,
                    "total attention mass overflows double");
            }
            if (is_kept[i]) {
                p.keep_block_ids.push_back(sorted[i].block_id);
                if (!is_protected[i]) {
                    p.landmark_block_ids.push_back(sorted[i].block_id);
                }
                if (!kept_acc.add(sc)) {
                    return detail::make_error_plan(
                        status_code::ARITHMETIC_OVERFLOW,
                        "retained attention mass overflows double");
                }
            } else {
                p.evict_block_ids.push_back(sorted[i].block_id);
                if (!evict_acc.add(sc)) {
                    return detail::make_error_plan(
                        status_code::ARITHMETIC_OVERFLOW,
                        "evicted attention mass overflows double");
                }
            }
        }

        if (!total_acc.finalize(&p.total_attention_mass) ||
            !kept_acc.finalize(&p.retained_attention_mass) ||
            !evict_acc.finalize(&p.evicted_attention_mass)) {
            return detail::make_error_plan(
                status_code::ARITHMETIC_OVERFLOW,
                "attention mass finalize overflows double");
        }

        p.eviction_performed = !p.evict_block_ids.empty();
        if (p.total_attention_mass > 0.0) {
            p.retained_attention_mass_ratio = p.retained_attention_mass / p.total_attention_mass;
            if (p.retained_attention_mass_ratio > 1.0) {
                p.retained_attention_mass_ratio = 1.0;
            } else if (p.retained_attention_mass_ratio < 0.0) {
                p.retained_attention_mass_ratio = 0.0;
            }
        } else {
            p.retained_attention_mass_ratio = 1.0;
        }

        if (p.eviction_performed && p.retained_attention_mass_ratio < cfg.min_retained_mass_ratio) {
            if (!cfg.allow_lossy) {
                kv_eviction_plan fail_p;
                fail_p.status                        = status_code::QUALITY_GATE_FAILED;
                fail_p.error                         = "eviction would drop retained attention mass below min_retained_mass_ratio";
                fail_p.total_blocks_before           = n;
                fail_p.total_tokens_before           = p.total_tokens_before;
                fail_p.protected_blocks              = protected_count;
                fail_p.evictable_candidate_count     = p.evictable_candidate_count;
                fail_p.total_attention_mass          = p.total_attention_mass;
                fail_p.retained_attention_mass       = p.retained_attention_mass;
                fail_p.evicted_attention_mass        = p.evicted_attention_mass;
                fail_p.retained_attention_mass_ratio = p.retained_attention_mass_ratio;
                return fail_p;
            }
            p.lossy_override_used = true;
        }

        p.total_blocks_after = static_cast<int64_t>(p.keep_block_ids.size());
        if (!detail::checked_mul_nonneg_i64(p.total_blocks_after, cfg.block_size, &p.total_tokens_after)) {
            return detail::make_error_plan(
                status_code::ARITHMETIC_OVERFLOW,
                "total_blocks_after * block_size overflows int64_t");
        }
        p.kv_reduction_ratio = (p.total_blocks_after > 0)
                               ? static_cast<double>(p.total_blocks_before) /
                                 static_cast<double>(p.total_blocks_after)
                               : 1.0;

        if (cfg.allow_rope_shift) {
            p.compaction_map.reserve(p.keep_block_ids.size());
            for (size_t i = 0; i < p.keep_block_ids.size(); ++i) {
                const int64_t slot = static_cast<int64_t>(i);
                const int64_t src  = p.keep_block_ids[i];
                kv_block_remap rm;
                rm.src_block_id   = src;
                rm.dst_block_slot = slot;
                if (!detail::checked_mul_nonneg_i64(slot, cfg.block_size, &rm.logical_pos_beg) ||
                    !detail::checked_sub_i64(src, slot, &rm.position_delta)) {
                    return detail::make_error_plan(
                        status_code::ARITHMETIC_OVERFLOW,
                        "compaction_map arithmetic overflow");
                }
                p.compaction_map.push_back(rm);
            }
        }

        if (!verify_eviction_invariants(p, sorted, cfg, &err)) {
            return detail::make_error_plan(status_code::INVARIANT_VIOLATION, err);
        }
        return p;
    }

    kv_eviction_plan plan() const {
        return plan_blocks(snapshot_blocks(), cfg_);
    }

    status_code apply_plan(const kv_eviction_plan & p, std::string * error_out = nullptr) {
        if (!p.ok()) {
            detail::set_error(error_out, "cannot apply failed eviction plan");
            return p.status;
        }
        if (!verify_eviction_invariants(p, snapshot_blocks(), cfg_, error_out)) {
            return status_code::INVARIANT_VIOLATION;
        }
        for (int64_t id : p.evict_block_ids) {
            blocks_.erase(id);
        }
        return status_code::OK;
    }

private:
    kv_eviction_config cfg_;
    bool               cfg_valid_ = true;
    std::unordered_map<int64_t, kv_block_state> blocks_;
};

} // namespace server_kv_evict
