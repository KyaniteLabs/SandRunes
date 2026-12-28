#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

// KV-05: Quest-style dense-model block-sparse attention page selector.
//
// Stores per-page per-dimension key envelopes (k_min, k_max) and computes the
// exact upper-bound importance score:
//
//   score(page, q) = sum_d max(q[d] * k_min[d], q[d] * k_max[d])
//
// Because every key k_t in the page satisfies k_min[d] <= k_t[d] <= k_max[d],
// for each dimension d:
//
//   q[d] * k_t[d] <= max(q[d] * k_min[d], q[d] * k_max[d])
//
// Summing across d guarantees score(page, q) >= max_{t in page} dot(q, k_t).
// Products of float inputs are exact in double (48-bit mantissa <= 53-bit).
//
// Policy:
// - Always protects the leading sink_pages (earliest token_start) and trailing
//   local_window_pages (latest token_start).
// - Selects up to top_k_middle remaining pages ranked by Quest upper-bound
//   score descending, breaking ties deterministically by page_id ascending.
// - Fails closed on any NaN/Inf, empty input, dimension mismatch, duplicate
//   page_id, invalid token range, or zero total budget.

namespace server_block_sparse_attn {

enum class status : int32_t {
    ok = 0,
    invalid_config,
    invalid_dimension,
    empty_page,
    dimension_mismatch,
    non_finite_value,
    duplicate_page_id,
    invalid_token_range,
    invalid_budget,
    arithmetic_overflow,
};

inline const char * status_name(status s) {
    switch (s) {
        case status::ok:                  return "ok";
        case status::invalid_config:      return "invalid_config";
        case status::invalid_dimension:   return "invalid_dimension";
        case status::empty_page:          return "empty_page";
        case status::dimension_mismatch:  return "dimension_mismatch";
        case status::non_finite_value:    return "non_finite_value";
        case status::duplicate_page_id:   return "duplicate_page_id";
        case status::invalid_token_range: return "invalid_token_range";
        case status::invalid_budget:      return "invalid_budget";
        case status::arithmetic_overflow: return "arithmetic_overflow";
    }
    return "unknown";
}

struct kv_page_envelope {
    uint32_t           page_id     = 0;
    uint32_t           token_start = 0;
    uint32_t           token_count = 0;
    std::vector<float> k_min;
    std::vector<float> k_max;

    size_t head_dim() const {
        return k_min.size();
    }

    status validate(size_t expected_dim = 0) const {
        if (token_count == 0) {
            return status::empty_page;
        }
        if (static_cast<uint64_t>(token_start) + static_cast<uint64_t>(token_count) >
                static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return status::invalid_token_range;
        }
        if (k_min.empty() || k_max.empty()) {
            return status::invalid_dimension;
        }
        if (k_min.size() != k_max.size()) {
            return status::dimension_mismatch;
        }
        if (expected_dim != 0 && k_min.size() != expected_dim) {
            return status::dimension_mismatch;
        }
        for (size_t d = 0; d < k_min.size(); ++d) {
            const float lo = k_min[d];
            const float hi = k_max[d];
            if (!std::isfinite(lo) || !std::isfinite(hi)) {
                return status::non_finite_value;
            }
            if (lo > hi) {
                return status::invalid_config;
            }
        }
        return status::ok;
    }
};

struct sparse_attn_config {
    uint32_t sink_pages            = 2;
    uint32_t local_window_pages    = 4;
    uint32_t top_k_middle          = 8;
    uint32_t expected_head_dim     = 0;
    bool     dual_channel_midpoint = false;
    uint32_t span_expand_left      = 0;
    uint32_t span_expand_right     = 0;
};

struct sparse_page_selection {
    status                st                   = status::invalid_config;
    std::vector<uint32_t> selected_page_ids;
    std::vector<uint32_t> sink_page_ids;
    std::vector<uint32_t> local_page_ids;
    std::vector<uint32_t> middle_page_ids;
    size_t                total_pages          = 0;
    size_t                total_tokens         = 0;
    size_t                selected_tokens      = 0;
    double                kv_bytes_saved_ratio = 0.0;
};

inline status build_kv_page_envelope(
        uint32_t           page_id,
        uint32_t           token_start,
        const float *      keys,
        size_t             token_count,
        size_t             head_dim,
        kv_page_envelope & out) {
    out = kv_page_envelope{};

    if (token_count == 0) {
        return status::empty_page;
    }
    if (head_dim == 0) {
        return status::invalid_dimension;
    }
    if (keys == nullptr) {
        return status::invalid_config;
    }
    if (token_count > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return status::invalid_token_range;
    }
    if (static_cast<uint64_t>(token_start) + static_cast<uint64_t>(token_count) >
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return status::invalid_token_range;
    }
    if (token_count > std::numeric_limits<size_t>::max() / head_dim) {
        return status::arithmetic_overflow;
    }

    std::vector<float> k_min(head_dim, 0.0f);
    std::vector<float> k_max(head_dim, 0.0f);

    for (size_t d = 0; d < head_dim; ++d) {
        const float v = keys[d];
        if (!std::isfinite(v)) {
            return status::non_finite_value;
        }
        k_min[d] = v;
        k_max[d] = v;
    }

    for (size_t t = 1; t < token_count; ++t) {
        const float * row = keys + t * head_dim;
        for (size_t d = 0; d < head_dim; ++d) {
            const float v = row[d];
            if (!std::isfinite(v)) {
                return status::non_finite_value;
            }
            if (v < k_min[d]) {
                k_min[d] = v;
            }
            if (v > k_max[d]) {
                k_max[d] = v;
            }
        }
    }

    out.page_id     = page_id;
    out.token_start = token_start;
    out.token_count = static_cast<uint32_t>(token_count);
    out.k_min       = std::move(k_min);
    out.k_max       = std::move(k_max);
    return status::ok;
}

inline status build_kv_page_envelope(
        uint32_t                               page_id,
        uint32_t                               token_start,
        const std::vector<std::vector<float>> & page_keys,
        kv_page_envelope &                     out) {
    out = kv_page_envelope{};

    if (page_keys.empty()) {
        return status::empty_page;
    }
    const size_t token_count = page_keys.size();
    const size_t head_dim    = page_keys[0].size();
    if (head_dim == 0) {
        return status::invalid_dimension;
    }
    if (token_count > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return status::invalid_token_range;
    }
    if (static_cast<uint64_t>(token_start) + static_cast<uint64_t>(token_count) >
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return status::invalid_token_range;
    }

    std::vector<float> k_min(head_dim, 0.0f);
    std::vector<float> k_max(head_dim, 0.0f);

    for (size_t d = 0; d < head_dim; ++d) {
        const float v = page_keys[0][d];
        if (!std::isfinite(v)) {
            return status::non_finite_value;
        }
        k_min[d] = v;
        k_max[d] = v;
    }

    for (size_t t = 1; t < token_count; ++t) {
        if (page_keys[t].size() != head_dim) {
            return status::dimension_mismatch;
        }
        for (size_t d = 0; d < head_dim; ++d) {
            const float v = page_keys[t][d];
            if (!std::isfinite(v)) {
                return status::non_finite_value;
            }
            if (v < k_min[d]) {
                k_min[d] = v;
            }
            if (v > k_max[d]) {
                k_max[d] = v;
            }
        }
    }

    out.page_id     = page_id;
    out.token_start = token_start;
    out.token_count = static_cast<uint32_t>(token_count);
    out.k_min       = std::move(k_min);
    out.k_max       = std::move(k_max);
    return status::ok;
}

inline status score_page_quest(
        const float *            q,
        size_t                   q_dim,
        const kv_page_envelope & page,
        double &                 out_score) {
    out_score = 0.0;

    if (q_dim == 0) {
        return status::invalid_dimension;
    }
    if (q == nullptr) {
        return status::invalid_config;
    }
    const status page_st = page.validate(q_dim);
    if (page_st != status::ok) {
        return page_st;
    }

    double sum = 0.0;
    for (size_t d = 0; d < q_dim; ++d) {
        const double qd = static_cast<double>(q[d]);
        if (!std::isfinite(qd)) {
            return status::non_finite_value;
        }
        const double p_lo = qd * static_cast<double>(page.k_min[d]);
        const double p_hi = qd * static_cast<double>(page.k_max[d]);
        const double term = (p_lo >= p_hi) ? p_lo : p_hi;
        if (!std::isfinite(term)) {
            return status::non_finite_value;
        }
        sum += term;
        if (!std::isfinite(sum)) {
            return status::non_finite_value;
        }
    }

    out_score = sum;
    return status::ok;
}

inline status score_page_quest(
        const std::vector<float> & q,
        const kv_page_envelope &   page,
        double &                   out_score) {
    return score_page_quest(q.data(), q.size(), page, out_score);
}

// DC-Box Channel B: midpoint centroid score using zero extra envelope bytes.
// Pairs with Quest upper-bound (Channel A) so coherent low-variance multi-token
// passages outrank zero-mean high-variance distractor boxes.
inline status score_page_midpoint(
        const float *            q,
        size_t                   q_dim,
        const kv_page_envelope & page,
        double &                 out_score) {
    out_score = 0.0;

    if (q_dim == 0) {
        return status::invalid_dimension;
    }
    if (q == nullptr) {
        return status::invalid_config;
    }
    const status page_st = page.validate(q_dim);
    if (page_st != status::ok) {
        return page_st;
    }

    double sum = 0.0;
    for (size_t d = 0; d < q_dim; ++d) {
        const double qd = static_cast<double>(q[d]);
        if (!std::isfinite(qd)) {
            return status::non_finite_value;
        }
        const double mid = 0.5 * (static_cast<double>(page.k_min[d]) + static_cast<double>(page.k_max[d]));
        const double term = qd * mid;
        if (!std::isfinite(term)) {
            return status::non_finite_value;
        }
        sum += term;
        if (!std::isfinite(sum)) {
            return status::non_finite_value;
        }
    }

    out_score = sum;
    return status::ok;
}

inline status score_page_midpoint(
        const std::vector<float> & q,
        const kv_page_envelope &   page,
        double &                   out_score) {
    return score_page_midpoint(q.data(), q.size(), page, out_score);
}

inline bool verify_upper_bound(
        const float *            q,
        size_t                   q_dim,
        const float *            page_keys,
        size_t                   token_count,
        size_t                   key_dim,
        const kv_page_envelope & page_env,
        double                   eps         = 1e-5,
        double *                 out_score   = nullptr,
        double *                 out_max_dot = nullptr,
        status *                 out_status  = nullptr) {
    auto finish = [&](status st, bool ok_val, double score, double max_dot) -> bool {
        if (out_score != nullptr) {
            *out_score = score;
        }
        if (out_max_dot != nullptr) {
            *out_max_dot = max_dot;
        }
        if (out_status != nullptr) {
            *out_status = st;
        }
        return ok_val;
    };

    if (!std::isfinite(eps) || eps < 0.0) {
        return finish(status::invalid_config, false, 0.0, 0.0);
    }
    if (token_count == 0) {
        return finish(status::empty_page, false, 0.0, 0.0);
    }
    if (q_dim == 0 || key_dim == 0) {
        return finish(status::invalid_dimension, false, 0.0, 0.0);
    }
    if (q_dim != key_dim) {
        return finish(status::dimension_mismatch, false, 0.0, 0.0);
    }
    if (q == nullptr || page_keys == nullptr) {
        return finish(status::invalid_config, false, 0.0, 0.0);
    }
    if (token_count > std::numeric_limits<size_t>::max() / key_dim) {
        return finish(status::arithmetic_overflow, false, 0.0, 0.0);
    }

    double score = 0.0;
    const status score_st = score_page_quest(q, q_dim, page_env, score);
    if (score_st != status::ok) {
        return finish(score_st, false, 0.0, 0.0);
    }

    double max_dot = -std::numeric_limits<double>::infinity();
    for (size_t t = 0; t < token_count; ++t) {
        const float * row = page_keys + t * key_dim;
        double dot = 0.0;
        for (size_t d = 0; d < key_dim; ++d) {
            const double kd = static_cast<double>(row[d]);
            if (!std::isfinite(kd)) {
                return finish(status::non_finite_value, false, score, 0.0);
            }
            dot += static_cast<double>(q[d]) * kd;
            if (!std::isfinite(dot)) {
                return finish(status::non_finite_value, false, score, 0.0);
            }
        }
        if (dot > max_dot) {
            max_dot = dot;
        }
    }

    const bool holds = (score + eps) >= max_dot;
    return finish(status::ok, holds, score, max_dot);
}

inline bool verify_upper_bound(
        const std::vector<float> &              q,
        const std::vector<std::vector<float>> & page_keys,
        const kv_page_envelope &                page_env,
        double                                  eps         = 1e-5,
        double *                                out_score   = nullptr,
        double *                                out_max_dot = nullptr,
        status *                                out_status  = nullptr) {
    auto finish = [&](status st, bool ok_val, double score, double max_dot) -> bool {
        if (out_score != nullptr) {
            *out_score = score;
        }
        if (out_max_dot != nullptr) {
            *out_max_dot = max_dot;
        }
        if (out_status != nullptr) {
            *out_status = st;
        }
        return ok_val;
    };

    if (!std::isfinite(eps) || eps < 0.0) {
        return finish(status::invalid_config, false, 0.0, 0.0);
    }
    if (page_keys.empty()) {
        return finish(status::empty_page, false, 0.0, 0.0);
    }
    if (q.empty() || page_keys[0].empty()) {
        return finish(status::invalid_dimension, false, 0.0, 0.0);
    }
    const size_t dim = q.size();
    for (size_t t = 0; t < page_keys.size(); ++t) {
        if (page_keys[t].size() != dim) {
            return finish(status::dimension_mismatch, false, 0.0, 0.0);
        }
    }

    double score = 0.0;
    const status score_st = score_page_quest(q, page_env, score);
    if (score_st != status::ok) {
        return finish(score_st, false, 0.0, 0.0);
    }

    double max_dot = -std::numeric_limits<double>::infinity();
    for (size_t t = 0; t < page_keys.size(); ++t) {
        double dot = 0.0;
        for (size_t d = 0; d < dim; ++d) {
            const double kd = static_cast<double>(page_keys[t][d]);
            if (!std::isfinite(kd)) {
                return finish(status::non_finite_value, false, score, 0.0);
            }
            dot += static_cast<double>(q[d]) * kd;
            if (!std::isfinite(dot)) {
                return finish(status::non_finite_value, false, score, 0.0);
            }
        }
        if (dot > max_dot) {
            max_dot = dot;
        }
    }

    const bool holds = (score + eps) >= max_dot;
    return finish(status::ok, holds, score, max_dot);
}

inline sparse_page_selection select_sparse_pages(
        const float *                         q,
        size_t                                q_dim,
        const std::vector<kv_page_envelope> & pages,
        const sparse_attn_config &            cfg = sparse_attn_config{}) {
    sparse_page_selection res;

    auto fail_with = [&](status st) -> sparse_page_selection {
        res = sparse_page_selection{};
        res.st = st;
        return res;
    };

    if (cfg.sink_pages == 0 && cfg.local_window_pages == 0 && cfg.top_k_middle == 0) {
        return fail_with(status::invalid_budget);
    }
    if (q_dim == 0) {
        return fail_with(status::invalid_dimension);
    }
    if (q == nullptr) {
        return fail_with(status::invalid_config);
    }
    if (cfg.expected_head_dim != 0 && q_dim != static_cast<size_t>(cfg.expected_head_dim)) {
        return fail_with(status::dimension_mismatch);
    }
    for (size_t d = 0; d < q_dim; ++d) {
        if (!std::isfinite(q[d])) {
            return fail_with(status::non_finite_value);
        }
    }
    if (pages.empty()) {
        return fail_with(status::empty_page);
    }

    const size_t n_pages = pages.size();
    std::vector<size_t> order;
    std::vector<uint32_t> seen_ids;
    order.reserve(n_pages);
    seen_ids.reserve(n_pages);

    size_t total_tokens = 0;
    for (size_t i = 0; i < n_pages; ++i) {
        const status page_st = pages[i].validate(q_dim);
        if (page_st != status::ok) {
            return fail_with(page_st);
        }
        if (pages[i].token_count > std::numeric_limits<size_t>::max() - total_tokens) {
            return fail_with(status::arithmetic_overflow);
        }
        total_tokens += static_cast<size_t>(pages[i].token_count);
        order.push_back(i);
        seen_ids.push_back(pages[i].page_id);
    }

    std::sort(seen_ids.begin(), seen_ids.end());
    for (size_t i = 1; i < seen_ids.size(); ++i) {
        if (seen_ids[i] == seen_ids[i - 1]) {
            return fail_with(status::duplicate_page_id);
        }
    }

    // Order pages by token position (tie-breaking by page_id) so leading sinks
    // and trailing local window are independent of caller vector ordering.
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (pages[a].token_start != pages[b].token_start) {
            return pages[a].token_start < pages[b].token_start;
        }
        return pages[a].page_id < pages[b].page_id;
    });

    const size_t sink_count  = std::min<size_t>(cfg.sink_pages, n_pages);
    const size_t local_count = std::min<size_t>(cfg.local_window_pages, n_pages);
    const size_t local_begin = n_pages - local_count;

    std::vector<uint8_t> is_protected(n_pages, 0);
    size_t selected_tokens = 0;

    for (size_t pos = 0; pos < sink_count; ++pos) {
        const kv_page_envelope & page = pages[order[pos]];
        is_protected[pos] = 1;
        res.sink_page_ids.push_back(page.page_id);
        res.selected_page_ids.push_back(page.page_id);
        selected_tokens += static_cast<size_t>(page.token_count);
    }

    for (size_t pos = local_begin; pos < n_pages; ++pos) {
        if (is_protected[pos] != 0) {
            continue;
        }
        const kv_page_envelope & page = pages[order[pos]];
        is_protected[pos] = 1;
        res.local_page_ids.push_back(page.page_id);
        res.selected_page_ids.push_back(page.page_id);
        selected_tokens += static_cast<size_t>(page.token_count);
    }

    struct scored_candidate {
        size_t   sorted_pos;
        double   ub_score;
        double   mid_score;
        uint32_t page_id;
        uint32_t token_count;
    };

    std::vector<scored_candidate> candidates;
    candidates.reserve(n_pages);

    for (size_t pos = 0; pos < n_pages; ++pos) {
        if (is_protected[pos] != 0) {
            continue;
        }
        const kv_page_envelope & page = pages[order[pos]];
        double ub_score = 0.0;
        const status score_st = score_page_quest(q, q_dim, page, ub_score);
        if (score_st != status::ok) {
            return fail_with(score_st);
        }
        double mid_score = 0.0;
        if (cfg.dual_channel_midpoint) {
            const status mid_st = score_page_midpoint(q, q_dim, page, mid_score);
            if (mid_st != status::ok) {
                return fail_with(mid_st);
            }
        }
        candidates.push_back(scored_candidate{pos, ub_score, mid_score, page.page_id, page.token_count});
    }

    std::vector<size_t> ub_order(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        ub_order[i] = i;
    }

    // Channel A: Quest upper-bound descending, deterministic tie-break by page_id ascending.
    std::sort(ub_order.begin(), ub_order.end(),
              [&](size_t ia, size_t ib) {
                  const scored_candidate & a = candidates[ia];
                  const scored_candidate & b = candidates[ib];
                  if (a.ub_score != b.ub_score) {
                      return a.ub_score > b.ub_score;
                  }
                  return a.page_id < b.page_id;
              });

    const size_t pick_count = std::min<size_t>(cfg.top_k_middle, candidates.size());
    std::vector<uint8_t> is_selected_mid(n_pages, 0);
    std::vector<size_t> anchor_positions;
    anchor_positions.reserve(pick_count);
    size_t selected_mid_count = 0;

    auto add_middle_pos = [&](size_t pos, bool is_anchor) {
        if (is_protected[pos] != 0 || is_selected_mid[pos] != 0) {
            return;
        }
        const kv_page_envelope & page = pages[order[pos]];
        is_selected_mid[pos] = 1;
        res.middle_page_ids.push_back(page.page_id);
        res.selected_page_ids.push_back(page.page_id);
        selected_tokens += static_cast<size_t>(page.token_count);
        ++selected_mid_count;
        if (is_anchor) {
            anchor_positions.push_back(pos);
        }
    };

    if (!cfg.dual_channel_midpoint || pick_count == 0) {
        for (size_t i = 0; i < pick_count; ++i) {
            add_middle_pos(candidates[ub_order[i]].sorted_pos, true);
        }
    } else {
        // Channel A fills ceil(pick_count / 2); Channel B (midpoint centroid) fills the remaining
        // distinct slots so coherent multi-token needles survive high-variance distractors.
        const size_t quota_a = (pick_count + 1u) / 2u;
        for (size_t i = 0; i < quota_a; ++i) {
            add_middle_pos(candidates[ub_order[i]].sorted_pos, true);
        }

        std::vector<size_t> mid_order(candidates.size());
        for (size_t i = 0; i < candidates.size(); ++i) {
            mid_order[i] = i;
        }
        std::sort(mid_order.begin(), mid_order.end(),
                  [&](size_t ia, size_t ib) {
                      const scored_candidate & a = candidates[ia];
                      const scored_candidate & b = candidates[ib];
                      if (a.mid_score != b.mid_score) {
                          return a.mid_score > b.mid_score;
                      }
                      return a.page_id < b.page_id;
                  });
        for (size_t i = 0; i < mid_order.size() && selected_mid_count < pick_count; ++i) {
            add_middle_pos(candidates[mid_order[i]].sorted_pos, true);
        }
        for (size_t i = 0; i < ub_order.size() && selected_mid_count < pick_count; ++i) {
            add_middle_pos(candidates[ub_order[i]].sorted_pos, true);
        }
    }

    if (cfg.span_expand_left > 0 || cfg.span_expand_right > 0) {
        for (size_t pos : anchor_positions) {
            const size_t lo = (pos > static_cast<size_t>(cfg.span_expand_left))
                ? (pos - static_cast<size_t>(cfg.span_expand_left))
                : 0u;
            const size_t max_right = (n_pages - 1u) - pos;
            const size_t hi = pos + std::min<size_t>(static_cast<size_t>(cfg.span_expand_right), max_right);
            for (size_t p = lo; p <= hi; ++p) {
                add_middle_pos(p, false);
            }
        }
    }

    std::sort(res.sink_page_ids.begin(), res.sink_page_ids.end());
    std::sort(res.local_page_ids.begin(), res.local_page_ids.end());
    std::sort(res.middle_page_ids.begin(), res.middle_page_ids.end());
    std::sort(res.selected_page_ids.begin(), res.selected_page_ids.end());

    const double saved = (total_tokens > 0)
            ? (1.0 - (static_cast<double>(selected_tokens) / static_cast<double>(total_tokens)))
            : 0.0;

    res.st                   = status::ok;
    res.total_pages          = n_pages;
    res.total_tokens         = total_tokens;
    res.selected_tokens      = selected_tokens;
    res.kv_bytes_saved_ratio = std::max(0.0, std::min(1.0, saved));
    return res;
}

inline sparse_page_selection select_sparse_pages(
        const std::vector<float> &            q,
        const std::vector<kv_page_envelope> & pages,
        const sparse_attn_config &            cfg = sparse_attn_config{}) {
    return select_sparse_pages(q.data(), q.size(), pages, cfg);
}

} // namespace server_block_sparse_attn
