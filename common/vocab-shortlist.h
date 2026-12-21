#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

// KV-11: Output-head (lm_head) vocabulary row-shortlist planner.
//
// Header-only, zero external dependencies, strictly ASCII, zero raw assert calls.
//
// Two modes:
//   1. Grammar-constrained exact lossless mode:
//      Given an allowed token list or bitset from a grammar/JSON-schema mask,
//      builds a deduplicated strictly sorted gather list (active_rows).
//      Evaluating only active_rows of lm_head is bit-exact with full-vocab
//      projection + masking + softmax (zero approximation).
//   2. Frequency/context/cluster shortlist mode with exact fallback guard:
//      Combines a top-frequency shortlist, dynamic context tokens (prompt or
//      recent history), and optional top-k centroid clusters.
//      needs_full_vocab_fallback() compares max(shortlist_logits) against a
//      tail upper bound and fails safe to full-vocab projection whenever the
//      margin falls below min_margin or any input is non-finite or invalid.

enum class vocab_shortlist_mode : uint8_t {
    grammar_exact = 0,
    shortlist     = 1,
    full_vocab    = 2,
};

enum class vocab_shortlist_status : uint8_t {
    ok = 0,
    invalid_vocab_size,
    invalid_token_id,
    empty_grammar_mask,
    invalid_bitset_size,
    invalid_margin,
    invalid_cluster_spec,
    invalid_logit_value,
    empty_shortlist,
    full_eval_required,
};

inline const char * vocab_shortlist_status_str(vocab_shortlist_status status) {
    switch (status) {
        case vocab_shortlist_status::ok:                   return "ok";
        case vocab_shortlist_status::invalid_vocab_size:   return "invalid_vocab_size";
        case vocab_shortlist_status::invalid_token_id:     return "invalid_token_id";
        case vocab_shortlist_status::empty_grammar_mask:   return "empty_grammar_mask";
        case vocab_shortlist_status::invalid_bitset_size:  return "invalid_bitset_size";
        case vocab_shortlist_status::invalid_margin:       return "invalid_margin";
        case vocab_shortlist_status::invalid_cluster_spec: return "invalid_cluster_spec";
        case vocab_shortlist_status::invalid_logit_value:  return "invalid_logit_value";
        case vocab_shortlist_status::empty_shortlist:      return "empty_shortlist";
        case vocab_shortlist_status::full_eval_required:   return "full_eval_required";
    }
    return "unknown";
}

struct vocab_shortlist_plan {
    vocab_shortlist_status status = vocab_shortlist_status::ok;
    vocab_shortlist_mode   mode   = vocab_shortlist_mode::full_vocab;

    // Strictly ascending unique token IDs in [0, full_vocab_size).
    std::vector<int32_t> active_rows;

    // Exact compute accounting.
    int32_t rows_computed       = 0;
    int32_t full_vocab_size     = 0;
    double  compute_saved_ratio = 0.0; // 1.0 - rows_computed / full_vocab_size

    // True when evaluating only active_rows is mathematically lossless
    // under the active decoding constraint (grammar_exact or full_vocab).
    bool is_lossless = false;

    bool ok() const {
        return status == vocab_shortlist_status::ok;
    }
};

struct vocab_shortlist_cluster_data {
    int32_t hidden_dim = 0;
    int32_t n_clusters = 0;

    // Row-major [n_clusters * hidden_dim] cluster centroids.
    std::vector<float> centroids;

    // Per-token cluster assignment [full_vocab_size] in [-1, n_clusters).
    // -1 marks an unassigned token outside all clusters.
    std::vector<int32_t> token_cluster;

    // Optional per-cluster max residual radius r_c = max_{i in c} ||w_i - mu_c||_2.
    // Either empty (unbounded; clustered tail bound fails closed) or size n_clusters.
    std::vector<double> cluster_radius;

    // Optional max row L2 norm among unassigned tokens (token_cluster[t] == -1).
    // Ignored when no unassigned tokens exist. Negative means unavailable.
    double unassigned_max_row_norm = -1.0;
};

struct vocab_shortlist_tail_bound {
    vocab_shortlist_status status      = vocab_shortlist_status::ok;
    bool                   has_tail    = false;
    double                 upper_bound = std::numeric_limits<double>::infinity();

    bool ok() const {
        return status == vocab_shortlist_status::ok;
    }
};

namespace vocab_shortlist_detail {

inline bool mul_size_checked(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline double compute_saved_ratio(int32_t rows_computed, int32_t full_vocab_size) {
    if (full_vocab_size <= 0 || rows_computed < 0) {
        return 0.0;
    }
    const double ratio = 1.0 - (static_cast<double>(rows_computed) /
                                static_cast<double>(full_vocab_size));
    if (ratio < 0.0) {
        return 0.0;
    }
    if (ratio > 1.0) {
        return 1.0;
    }
    return ratio;
}

inline bool compute_f32_gamma(int32_t hidden_dim, double & gamma_out) {
    if (hidden_dim <= 0) {
        return false;
    }
    // Use FLT_EPSILON (2^-23, twice binary32 unit roundoff) so Higham's
    // dot-product error bound covers float32 accumulation conservatively.
    const double u  = static_cast<double>(std::numeric_limits<float>::epsilon());
    const double du = static_cast<double>(hidden_dim) * u;
    if (!std::isfinite(du) || du >= 0.5) {
        return false;
    }
    gamma_out = du / (1.0 - du);
    return std::isfinite(gamma_out);
}

inline vocab_shortlist_status dedup_and_sort_tokens(
        std::vector<int32_t> & tokens,
        int32_t full_vocab_size) {
    if (full_vocab_size <= 0) {
        return vocab_shortlist_status::invalid_vocab_size;
    }
    for (int32_t id : tokens) {
        if (id < 0 || id >= full_vocab_size) {
            return vocab_shortlist_status::invalid_token_id;
        }
    }
    std::sort(tokens.begin(), tokens.end());
    tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
    return vocab_shortlist_status::ok;
}

inline double dot_f64(const float * a, const float * b, int32_t dim) {
    double acc = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
        acc += static_cast<double>(a[d]) * static_cast<double>(b[d]);
    }
    return acc;
}

inline double residual_norm_f64(const float * w, const float * mu, int32_t dim) {
    double sum_sq = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
        const double wv = static_cast<double>(w[d]);
        const double mv = static_cast<double>(mu[d]);
        if (!std::isfinite(wv) || !std::isfinite(mv)) {
            return std::numeric_limits<double>::infinity();
        }
        const double diff = wv - mv;
        sum_sq += diff * diff;
    }
    if (!std::isfinite(sum_sq)) {
        return std::numeric_limits<double>::infinity();
    }
    return sum_sq == 0.0 ? 0.0 : std::sqrt(sum_sq);
}

inline vocab_shortlist_plan make_error_plan(
        vocab_shortlist_status status,
        vocab_shortlist_mode mode,
        int32_t full_vocab_size) {
    vocab_shortlist_plan plan;
    plan.status          = status;
    plan.mode            = mode;
    plan.full_vocab_size = full_vocab_size > 0 ? full_vocab_size : 0;
    plan.rows_computed   = 0;
    plan.compute_saved_ratio = 0.0;
    plan.is_lossless     = false;
    return plan;
}

} // namespace vocab_shortlist_detail

class vocab_shortlist_planner {
public:
    explicit vocab_shortlist_planner(int32_t full_vocab_size = 0) {
        if (full_vocab_size > 0) {
            full_vocab_size_ = full_vocab_size;
        }
    }

    vocab_shortlist_status init(int32_t full_vocab_size) {
        clear_state();
        if (full_vocab_size <= 0) {
            full_vocab_size_ = 0;
            return vocab_shortlist_status::invalid_vocab_size;
        }
        full_vocab_size_ = full_vocab_size;
        return vocab_shortlist_status::ok;
    }

    bool valid() const {
        return full_vocab_size_ > 0;
    }

    int32_t full_vocab_size() const {
        return full_vocab_size_;
    }

    bool has_clusters() const {
        return has_clusters_;
    }

    const std::vector<int32_t> & frequency_shortlist() const {
        return freq_shortlist_;
    }

    vocab_shortlist_status set_frequency_shortlist(const std::vector<int32_t> & tokens) {
        if (full_vocab_size_ <= 0) {
            return vocab_shortlist_status::invalid_vocab_size;
        }
        std::vector<int32_t> clean = tokens;
        const vocab_shortlist_status st =
            vocab_shortlist_detail::dedup_and_sort_tokens(clean, full_vocab_size_);
        if (st != vocab_shortlist_status::ok) {
            return st;
        }
        freq_shortlist_.swap(clean);
        return vocab_shortlist_status::ok;
    }

    void clear_clusters() {
        has_clusters_            = false;
        cluster_hidden_dim_      = 0;
        n_clusters_              = 0;
        has_unassigned_          = false;
        unassigned_max_row_norm_ = -1.0;
        centroids_.clear();
        token_cluster_.clear();
        cluster_members_.clear();
        cluster_radius_.clear();
        cluster_centroid_norm_.clear();
    }

    vocab_shortlist_status set_clusters(const vocab_shortlist_cluster_data & data) {
        if (full_vocab_size_ <= 0) {
            return vocab_shortlist_status::invalid_vocab_size;
        }
        if (data.hidden_dim <= 0 || data.n_clusters <= 0) {
            return vocab_shortlist_status::invalid_cluster_spec;
        }
        size_t expected_centroids = 0;
        if (!vocab_shortlist_detail::mul_size_checked(
                static_cast<size_t>(data.n_clusters),
                static_cast<size_t>(data.hidden_dim),
                expected_centroids)) {
            return vocab_shortlist_status::invalid_cluster_spec;
        }
        if (data.centroids.size() != expected_centroids) {
            return vocab_shortlist_status::invalid_cluster_spec;
        }
        if (data.token_cluster.size() != static_cast<size_t>(full_vocab_size_)) {
            return vocab_shortlist_status::invalid_cluster_spec;
        }
        if (!data.cluster_radius.empty() &&
            data.cluster_radius.size() != static_cast<size_t>(data.n_clusters)) {
            return vocab_shortlist_status::invalid_cluster_spec;
        }

        std::vector<double> centroid_norms(static_cast<size_t>(data.n_clusters), 0.0);
        for (int32_t c = 0; c < data.n_clusters; ++c) {
            const float * mu = data.centroids.data() +
                               static_cast<size_t>(c) * static_cast<size_t>(data.hidden_dim);
            const double norm = compute_row_norm_f64(mu, data.hidden_dim);
            if (!std::isfinite(norm)) {
                return vocab_shortlist_status::invalid_cluster_spec;
            }
            centroid_norms[static_cast<size_t>(c)] = norm;
        }

        if (!data.cluster_radius.empty()) {
            for (double r : data.cluster_radius) {
                if (!std::isfinite(r) || r < 0.0) {
                    return vocab_shortlist_status::invalid_cluster_spec;
                }
            }
        }

        std::vector<std::vector<int32_t>> members(static_cast<size_t>(data.n_clusters));
        bool any_unassigned = false;
        for (int32_t t = 0; t < full_vocab_size_; ++t) {
            const int32_t c = data.token_cluster[static_cast<size_t>(t)];
            if (c == -1) {
                any_unassigned = true;
            } else if (c >= 0 && c < data.n_clusters) {
                members[static_cast<size_t>(c)].push_back(t);
            } else {
                return vocab_shortlist_status::invalid_cluster_spec;
            }
        }

        double unassigned_norm = -1.0;
        if (any_unassigned && data.unassigned_max_row_norm >= 0.0) {
            if (!std::isfinite(data.unassigned_max_row_norm)) {
                return vocab_shortlist_status::invalid_cluster_spec;
            }
            unassigned_norm = data.unassigned_max_row_norm;
        }

        has_clusters_            = true;
        cluster_hidden_dim_      = data.hidden_dim;
        n_clusters_              = data.n_clusters;
        has_unassigned_          = any_unassigned;
        unassigned_max_row_norm_ = unassigned_norm;
        centroids_               = data.centroids;
        token_cluster_           = data.token_cluster;
        cluster_members_.swap(members);
        cluster_radius_          = data.cluster_radius;
        cluster_centroid_norm_.swap(centroid_norms);
        return vocab_shortlist_status::ok;
    }

    // Populates cluster metadata and computes exact per-cluster residual radii
    // (and unassigned max row norm) directly from row-major lm_head [V, D].
    vocab_shortlist_status set_clusters_from_lm_head(
            const float * lm_head,
            int32_t hidden_dim,
            int32_t n_clusters,
            const std::vector<float> & centroids,
            const std::vector<int32_t> & token_cluster) {
        if (full_vocab_size_ <= 0) {
            return vocab_shortlist_status::invalid_vocab_size;
        }
        if (!lm_head || hidden_dim <= 0 || n_clusters <= 0) {
            return vocab_shortlist_status::invalid_cluster_spec;
        }
        size_t expected_lm_head = 0;
        if (!vocab_shortlist_detail::mul_size_checked(
                static_cast<size_t>(full_vocab_size_),
                static_cast<size_t>(hidden_dim),
                expected_lm_head)) {
            return vocab_shortlist_status::invalid_cluster_spec;
        }
        size_t expected_centroids = 0;
        if (!vocab_shortlist_detail::mul_size_checked(
                static_cast<size_t>(n_clusters),
                static_cast<size_t>(hidden_dim),
                expected_centroids)) {
            return vocab_shortlist_status::invalid_cluster_spec;
        }
        if (centroids.size() != expected_centroids ||
            token_cluster.size() != static_cast<size_t>(full_vocab_size_)) {
            return vocab_shortlist_status::invalid_cluster_spec;
        }

        std::vector<double> radii(static_cast<size_t>(n_clusters), 0.0);
        double unassigned_norm = -1.0;

        for (int32_t t = 0; t < full_vocab_size_; ++t) {
            const int32_t c = token_cluster[static_cast<size_t>(t)];
            const float * w = lm_head +
                              static_cast<size_t>(t) * static_cast<size_t>(hidden_dim);
            if (c == -1) {
                const double norm = compute_row_norm_f64(w, hidden_dim);
                if (!std::isfinite(norm)) {
                    return vocab_shortlist_status::invalid_logit_value;
                }
                if (norm > unassigned_norm) {
                    unassigned_norm = norm;
                }
            } else if (c >= 0 && c < n_clusters) {
                const float * mu = centroids.data() +
                                   static_cast<size_t>(c) * static_cast<size_t>(hidden_dim);
                const double r = vocab_shortlist_detail::residual_norm_f64(w, mu, hidden_dim);
                if (!std::isfinite(r)) {
                    return vocab_shortlist_status::invalid_logit_value;
                }
                if (r > radii[static_cast<size_t>(c)]) {
                    radii[static_cast<size_t>(c)] = r;
                }
            } else {
                return vocab_shortlist_status::invalid_cluster_spec;
            }
        }

        vocab_shortlist_cluster_data data;
        data.hidden_dim              = hidden_dim;
        data.n_clusters              = n_clusters;
        data.centroids               = centroids;
        data.token_cluster           = token_cluster;
        data.cluster_radius          = radii;
        data.unassigned_max_row_norm = unassigned_norm;
        return set_clusters(data);
    }

    vocab_shortlist_plan plan_full_vocab() const {
        if (full_vocab_size_ <= 0) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::invalid_vocab_size,
                vocab_shortlist_mode::full_vocab,
                full_vocab_size_);
        }
        vocab_shortlist_plan plan;
        plan.status          = vocab_shortlist_status::ok;
        plan.mode            = vocab_shortlist_mode::full_vocab;
        plan.full_vocab_size = full_vocab_size_;
        plan.active_rows.resize(static_cast<size_t>(full_vocab_size_));
        for (int32_t t = 0; t < full_vocab_size_; ++t) {
            plan.active_rows[static_cast<size_t>(t)] = t;
        }
        plan.rows_computed       = full_vocab_size_;
        plan.compute_saved_ratio = 0.0;
        plan.is_lossless         = true;
        return plan;
    }

    // Mode 1a: Exact lossless grammar-constrained plan from allowed token IDs.
    // Input may be unsorted and contain duplicates; output is strictly sorted
    // and deduplicated. Rejects invalid vocab size, out-of-range IDs, empty list.
    vocab_shortlist_plan plan_from_grammar_tokens(
            const std::vector<int32_t> & allowed_tokens) const {
        if (full_vocab_size_ <= 0) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::invalid_vocab_size,
                vocab_shortlist_mode::grammar_exact,
                full_vocab_size_);
        }
        if (allowed_tokens.empty()) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::empty_grammar_mask,
                vocab_shortlist_mode::grammar_exact,
                full_vocab_size_);
        }

        std::vector<int32_t> rows = allowed_tokens;
        const vocab_shortlist_status st =
            vocab_shortlist_detail::dedup_and_sort_tokens(rows, full_vocab_size_);
        if (st != vocab_shortlist_status::ok) {
            return vocab_shortlist_detail::make_error_plan(
                st, vocab_shortlist_mode::grammar_exact, full_vocab_size_);
        }

        vocab_shortlist_plan plan;
        plan.status              = vocab_shortlist_status::ok;
        plan.mode                = vocab_shortlist_mode::grammar_exact;
        plan.full_vocab_size     = full_vocab_size_;
        plan.rows_computed       = static_cast<int32_t>(rows.size());
        plan.compute_saved_ratio = vocab_shortlist_detail::compute_saved_ratio(
            plan.rows_computed, full_vocab_size_);
        plan.active_rows.swap(rows);
        plan.is_lossless = true;
        return plan;
    }

    // Mode 1b: Exact lossless grammar-constrained plan from a bool bitset.
    vocab_shortlist_plan plan_from_grammar_bitset(
            const std::vector<bool> & allowed_mask) const {
        if (full_vocab_size_ <= 0) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::invalid_vocab_size,
                vocab_shortlist_mode::grammar_exact,
                full_vocab_size_);
        }
        if (allowed_mask.size() != static_cast<size_t>(full_vocab_size_)) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::invalid_bitset_size,
                vocab_shortlist_mode::grammar_exact,
                full_vocab_size_);
        }

        std::vector<int32_t> rows;
        for (int32_t t = 0; t < full_vocab_size_; ++t) {
            if (allowed_mask[static_cast<size_t>(t)]) {
                rows.push_back(t);
            }
        }
        if (rows.empty()) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::empty_grammar_mask,
                vocab_shortlist_mode::grammar_exact,
                full_vocab_size_);
        }

        vocab_shortlist_plan plan;
        plan.status              = vocab_shortlist_status::ok;
        plan.mode                = vocab_shortlist_mode::grammar_exact;
        plan.full_vocab_size     = full_vocab_size_;
        plan.rows_computed       = static_cast<int32_t>(rows.size());
        plan.compute_saved_ratio = vocab_shortlist_detail::compute_saved_ratio(
            plan.rows_computed, full_vocab_size_);
        plan.active_rows.swap(rows);
        plan.is_lossless = true;
        return plan;
    }

    // Mode 1c: Exact lossless grammar-constrained plan from packed 64-bit words.
    // Bit (t & 63) of bitset_words[t >> 6] enables token t.
    // Rejects short arrays, null pointers, non-zero out-of-range bits, empty masks.
    vocab_shortlist_plan plan_from_grammar_mask_words(
            const uint64_t * bitset_words,
            size_t n_words) const {
        if (full_vocab_size_ <= 0) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::invalid_vocab_size,
                vocab_shortlist_mode::grammar_exact,
                full_vocab_size_);
        }
        const size_t required_words =
            (static_cast<size_t>(full_vocab_size_) + 63u) / 64u;
        if (!bitset_words || n_words != required_words) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::invalid_bitset_size,
                vocab_shortlist_mode::grammar_exact,
                full_vocab_size_);
        }

        const uint32_t rem = static_cast<uint32_t>(full_vocab_size_) & 63u;
        if (rem != 0u) {
            const uint64_t valid_mask = (uint64_t{1} << rem) - 1u;
            if ((bitset_words[required_words - 1u] & ~valid_mask) != 0u) {
                return vocab_shortlist_detail::make_error_plan(
                    vocab_shortlist_status::invalid_token_id,
                    vocab_shortlist_mode::grammar_exact,
                    full_vocab_size_);
            }
        }

        std::vector<int32_t> rows;
        for (size_t w = 0; w < required_words; ++w) {
            uint64_t word = bitset_words[w];
            while (word != 0u) {
                uint32_t bit = 0;
                uint64_t lsb = word & (~word + 1u);
                uint64_t tmp = lsb;
                while ((tmp & 1u) == 0u) {
                    tmp >>= 1u;
                    ++bit;
                }
                const int32_t token = static_cast<int32_t>(w * 64u + bit);
                if (token >= full_vocab_size_) {
                    return vocab_shortlist_detail::make_error_plan(
                        vocab_shortlist_status::invalid_token_id,
                        vocab_shortlist_mode::grammar_exact,
                        full_vocab_size_);
                }
                rows.push_back(token);
                word ^= lsb;
            }
        }
        if (rows.empty()) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::empty_grammar_mask,
                vocab_shortlist_mode::grammar_exact,
                full_vocab_size_);
        }

        vocab_shortlist_plan plan;
        plan.status              = vocab_shortlist_status::ok;
        plan.mode                = vocab_shortlist_mode::grammar_exact;
        plan.full_vocab_size     = full_vocab_size_;
        plan.rows_computed       = static_cast<int32_t>(rows.size());
        plan.compute_saved_ratio = vocab_shortlist_detail::compute_saved_ratio(
            plan.rows_computed, full_vocab_size_);
        plan.active_rows.swap(rows);
        plan.is_lossless = true;
        return plan;
    }

    // Mode 2: Frequency + dynamic context + optional top-k cluster shortlist.
    // Callers MUST pair shortlist projection with needs_full_vocab_fallback()
    // unless active_rows covers full_vocab_size.
    vocab_shortlist_plan plan_shortlist(
            const std::vector<int32_t> & context_tokens = {},
            const float * hidden_state = nullptr,
            int32_t hidden_dim = 0,
            int32_t top_k_clusters = 0) const {
        if (full_vocab_size_ <= 0) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::invalid_vocab_size,
                vocab_shortlist_mode::shortlist,
                full_vocab_size_);
        }
        if (top_k_clusters < 0) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::invalid_cluster_spec,
                vocab_shortlist_mode::shortlist,
                full_vocab_size_);
        }

        for (int32_t id : context_tokens) {
            if (id < 0 || id >= full_vocab_size_) {
                return vocab_shortlist_detail::make_error_plan(
                    vocab_shortlist_status::invalid_token_id,
                    vocab_shortlist_mode::shortlist,
                    full_vocab_size_);
            }
        }

        std::vector<int32_t> merged;
        merged.reserve(freq_shortlist_.size() + context_tokens.size());
        merged.insert(merged.end(), freq_shortlist_.begin(), freq_shortlist_.end());
        merged.insert(merged.end(), context_tokens.begin(), context_tokens.end());

        if (top_k_clusters > 0) {
            if (!has_clusters_ || !hidden_state || hidden_dim != cluster_hidden_dim_) {
                return vocab_shortlist_detail::make_error_plan(
                    vocab_shortlist_status::invalid_cluster_spec,
                    vocab_shortlist_mode::shortlist,
                    full_vocab_size_);
            }
            for (int32_t d = 0; d < hidden_dim; ++d) {
                if (!std::isfinite(hidden_state[d])) {
                    return vocab_shortlist_detail::make_error_plan(
                        vocab_shortlist_status::invalid_logit_value,
                        vocab_shortlist_mode::shortlist,
                        full_vocab_size_);
                }
            }

            struct cluster_score {
                double  score;
                int32_t id;
            };
            std::vector<cluster_score> scores;
            scores.reserve(static_cast<size_t>(n_clusters_));
            for (int32_t c = 0; c < n_clusters_; ++c) {
                const float * mu = centroids_.data() +
                                   static_cast<size_t>(c) * static_cast<size_t>(cluster_hidden_dim_);
                const double s = vocab_shortlist_detail::dot_f64(mu, hidden_state, cluster_hidden_dim_);
                if (!std::isfinite(s)) {
                    return vocab_shortlist_detail::make_error_plan(
                        vocab_shortlist_status::invalid_logit_value,
                        vocab_shortlist_mode::shortlist,
                        full_vocab_size_);
                }
                scores.push_back({ s, c });
            }

            std::sort(scores.begin(), scores.end(),
                      [](const cluster_score & a, const cluster_score & b) {
                          if (a.score != b.score) {
                              return a.score > b.score;
                          }
                          return a.id < b.id;
                      });

            const int32_t k = std::min(top_k_clusters, n_clusters_);
            for (int32_t i = 0; i < k; ++i) {
                const auto & members = cluster_members_[static_cast<size_t>(scores[static_cast<size_t>(i)].id)];
                merged.insert(merged.end(), members.begin(), members.end());
            }
        }

        const vocab_shortlist_status st =
            vocab_shortlist_detail::dedup_and_sort_tokens(merged, full_vocab_size_);
        if (st != vocab_shortlist_status::ok) {
            return vocab_shortlist_detail::make_error_plan(
                st, vocab_shortlist_mode::shortlist, full_vocab_size_);
        }
        if (merged.empty()) {
            return vocab_shortlist_detail::make_error_plan(
                vocab_shortlist_status::empty_shortlist,
                vocab_shortlist_mode::shortlist,
                full_vocab_size_);
        }

        vocab_shortlist_plan plan;
        plan.status              = vocab_shortlist_status::ok;
        plan.mode                = vocab_shortlist_mode::shortlist;
        plan.full_vocab_size     = full_vocab_size_;
        plan.rows_computed       = static_cast<int32_t>(merged.size());
        plan.compute_saved_ratio = vocab_shortlist_detail::compute_saved_ratio(
            plan.rows_computed, full_vocab_size_);
        plan.is_lossless = (plan.rows_computed == full_vocab_size_);
        plan.active_rows.swap(merged);
        return plan;
    }

    // Computes an exact cluster-aware upper bound on max_{i not in active_rows} (w_i . h):
    //   w_i . h <= mu_c . h + r_c * ||h||_2 (+ optional float32 dot rounding guard).
    // Fails closed (valid=false, upper_bound=+inf) if cluster radii or unassigned
    // norms are missing for any inactive token, or on any non-finite input.
    vocab_shortlist_tail_bound compute_tail_upper_bound_clustered(
            const std::vector<int32_t> & active_rows,
            const float * hidden_state,
            int32_t hidden_dim,
            bool f32_dot_rounding_guard = true) const {
        vocab_shortlist_tail_bound out;
        if (full_vocab_size_ <= 0) {
            out.status = vocab_shortlist_status::invalid_vocab_size;
            return out;
        }
        if (!has_clusters_ || !hidden_state || hidden_dim != cluster_hidden_dim_) {
            out.status = vocab_shortlist_status::invalid_cluster_spec;
            return out;
        }

        std::vector<uint8_t> is_active(static_cast<size_t>(full_vocab_size_), 0u);
        for (int32_t id : active_rows) {
            if (id < 0 || id >= full_vocab_size_) {
                out.status = vocab_shortlist_status::invalid_token_id;
                return out;
            }
            is_active[static_cast<size_t>(id)] = 1u;
        }

        const double h_norm = compute_row_norm_f64(hidden_state, hidden_dim);
        if (!std::isfinite(h_norm)) {
            out.status = vocab_shortlist_status::invalid_logit_value;
            return out;
        }

        double gamma = 0.0;
        if (f32_dot_rounding_guard && !vocab_shortlist_detail::compute_f32_gamma(hidden_dim, gamma)) {
            out.status = vocab_shortlist_status::invalid_logit_value;
            return out;
        }

        std::vector<uint8_t> cluster_has_inactive(static_cast<size_t>(n_clusters_), 0u);
        bool unassigned_has_inactive = false;
        for (int32_t t = 0; t < full_vocab_size_; ++t) {
            if (is_active[static_cast<size_t>(t)] != 0u) {
                continue;
            }
            const int32_t c = token_cluster_[static_cast<size_t>(t)];
            if (c == -1) {
                unassigned_has_inactive = true;
            } else {
                cluster_has_inactive[static_cast<size_t>(c)] = 1u;
            }
        }

        bool any_tail = false;
        double best_ub = -std::numeric_limits<double>::infinity();

        for (int32_t c = 0; c < n_clusters_; ++c) {
            if (cluster_has_inactive[static_cast<size_t>(c)] == 0u) {
                continue;
            }
            if (cluster_radius_.empty()) {
                out.status = vocab_shortlist_status::invalid_cluster_spec;
                return out;
            }
            const float * mu = centroids_.data() +
                               static_cast<size_t>(c) * static_cast<size_t>(hidden_dim);
            const double dot = vocab_shortlist_detail::dot_f64(mu, hidden_state, hidden_dim);
            const double r_c = cluster_radius_[static_cast<size_t>(c)];
            if (!std::isfinite(dot) || !std::isfinite(r_c)) {
                out.status = vocab_shortlist_status::invalid_logit_value;
                return out;
            }
            double ub = dot + r_c * h_norm;
            if (f32_dot_rounding_guard) {
                const double norm_bound =
                    (cluster_centroid_norm_[static_cast<size_t>(c)] + r_c) * h_norm;
                ub += gamma * norm_bound;
            }
            if (!std::isfinite(ub)) {
                out.status = vocab_shortlist_status::invalid_logit_value;
                return out;
            }
            if (!any_tail || ub > best_ub) {
                best_ub = ub;
            }
            any_tail = true;
        }

        if (unassigned_has_inactive) {
            if (!has_unassigned_ || unassigned_max_row_norm_ < 0.0) {
                out.status = vocab_shortlist_status::invalid_cluster_spec;
                return out;
            }
            const double ub = compute_cauchy_schwarz_upper_bound(
                unassigned_max_row_norm_, hidden_state, hidden_dim, f32_dot_rounding_guard);
            if (!std::isfinite(ub)) {
                out.status = vocab_shortlist_status::invalid_logit_value;
                return out;
            }
            if (!any_tail || ub > best_ub) {
                best_ub = ub;
            }
            any_tail = true;
        }

        out.status      = vocab_shortlist_status::ok;
        out.has_tail    = any_tail;
        out.upper_bound = best_ub;
        return out;
    }

    // Exact Cauchy-Schwarz upper bound computed from the true lm_head tail rows.
    static vocab_shortlist_tail_bound compute_tail_upper_bound_from_lm_head(
            const float * lm_head,
            int32_t vocab_size,
            int32_t hidden_dim,
            const std::vector<int32_t> & active_rows,
            const float * hidden_state,
            bool f32_dot_rounding_guard = true) {
        vocab_shortlist_tail_bound out;
        if (vocab_size <= 0) {
            out.status = vocab_shortlist_status::invalid_vocab_size;
            return out;
        }
        if (!lm_head || !hidden_state || hidden_dim <= 0) {
            out.status = vocab_shortlist_status::invalid_logit_value;
            return out;
        }

        std::vector<uint8_t> is_active(static_cast<size_t>(vocab_size), 0u);
        for (int32_t id : active_rows) {
            if (id < 0 || id >= vocab_size) {
                out.status = vocab_shortlist_status::invalid_token_id;
                return out;
            }
            is_active[static_cast<size_t>(id)] = 1u;
        }

        bool has_tail = false;
        double max_norm = 0.0;
        for (int32_t t = 0; t < vocab_size; ++t) {
            if (is_active[static_cast<size_t>(t)] != 0u) {
                continue;
            }
            const float * row = lm_head +
                                static_cast<size_t>(t) * static_cast<size_t>(hidden_dim);
            const double norm = compute_row_norm_f64(row, hidden_dim);
            if (!std::isfinite(norm)) {
                out.status = vocab_shortlist_status::invalid_logit_value;
                return out;
            }
            if (!has_tail || norm > max_norm) {
                max_norm = norm;
            }
            has_tail = true;
        }

        if (!has_tail) {
            out.status      = vocab_shortlist_status::ok;
            out.has_tail    = false;
            out.upper_bound = -std::numeric_limits<double>::infinity();
            return out;
        }

        const double ub = compute_cauchy_schwarz_upper_bound(
            max_norm, hidden_state, hidden_dim, f32_dot_rounding_guard);
        if (!std::isfinite(ub)) {
            out.status = vocab_shortlist_status::invalid_logit_value;
            return out;
        }

        out.status      = vocab_shortlist_status::ok;
        out.has_tail    = true;
        out.upper_bound = ub;
        return out;
    }

    static double compute_row_norm_f64(const float * row, int32_t hidden_dim) {
        if (!row || hidden_dim <= 0) {
            return std::numeric_limits<double>::infinity();
        }
        double sum_sq = 0.0;
        for (int32_t d = 0; d < hidden_dim; ++d) {
            const double v = static_cast<double>(row[d]);
            if (!std::isfinite(v)) {
                return std::numeric_limits<double>::infinity();
            }
            sum_sq += v * v;
        }
        if (!std::isfinite(sum_sq)) {
            return std::numeric_limits<double>::infinity();
        }
        return sum_sq == 0.0 ? 0.0 : std::sqrt(sum_sq);
    }

    static double compute_cauchy_schwarz_upper_bound(
            double max_tail_row_norm,
            const float * hidden_state,
            int32_t hidden_dim,
            bool f32_dot_rounding_guard = true) {
        if (!std::isfinite(max_tail_row_norm) || max_tail_row_norm < 0.0 ||
            !hidden_state || hidden_dim <= 0) {
            return std::numeric_limits<double>::infinity();
        }
        double gamma = 0.0;
        if (f32_dot_rounding_guard &&
            !vocab_shortlist_detail::compute_f32_gamma(hidden_dim, gamma)) {
            return std::numeric_limits<double>::infinity();
        }
        const double h_norm = compute_row_norm_f64(hidden_state, hidden_dim);
        if (!std::isfinite(h_norm)) {
            return std::numeric_limits<double>::infinity();
        }
        double bound = max_tail_row_norm * h_norm;
        if (!std::isfinite(bound)) {
            return std::numeric_limits<double>::infinity();
        }
        if (f32_dot_rounding_guard && bound > 0.0) {
            bound *= (1.0 + gamma);
            if (!std::isfinite(bound)) {
                return std::numeric_limits<double>::infinity();
            }
        }
        return bound;
    }

    // Exact fallback guard: returns true (must run full-vocab projection) if
    //   - shortlist_logits is empty or contains any NaN/Inf,
    //   - tail_upper_bound is NaN or +/-Inf,
    //   - min_margin is negative, NaN, or +/-Inf, or
    //   - max(shortlist_logits) - tail_upper_bound <= min_margin
    //     (strict lead required so omitted lower-ID tokens cannot win ties).
    static bool needs_full_vocab_fallback(
            const float * shortlist_logits,
            size_t n_logits,
            double tail_upper_bound,
            double min_margin) {
        if (!shortlist_logits || n_logits == 0) {
            return true;
        }
        if (!std::isfinite(tail_upper_bound) ||
            !std::isfinite(min_margin) ||
            min_margin < 0.0) {
            return true;
        }

        double max_logit = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n_logits; ++i) {
            const float v = shortlist_logits[i];
            if (!std::isfinite(v)) {
                return true;
            }
            const double dv = static_cast<double>(v);
            if (dv > max_logit) {
                max_logit = dv;
            }
        }

        const double margin = max_logit - tail_upper_bound;
        if (!std::isfinite(margin)) {
            return true;
        }
        return margin <= min_margin;
    }

    static bool needs_full_vocab_fallback(
            const std::vector<float> & shortlist_logits,
            double tail_upper_bound,
            double min_margin = 0.0) {
        return needs_full_vocab_fallback(
            shortlist_logits.data(), shortlist_logits.size(), tail_upper_bound, min_margin);
    }

    // Reference gather projection computing only plan.active_rows of a row-major
    // lm_head [vocab_size, hidden_dim] against hidden_state [hidden_dim].
    // Output vector has the same length and order as active_rows.
    static vocab_shortlist_status project_active_rows_f32(
            const float * lm_head,
            int32_t vocab_size,
            int32_t hidden_dim,
            const float * hidden_state,
            const std::vector<int32_t> & active_rows,
            std::vector<float> & out_logits) {
        out_logits.clear();
        if (vocab_size <= 0) {
            return vocab_shortlist_status::invalid_vocab_size;
        }
        if (!lm_head || !hidden_state || hidden_dim <= 0) {
            return vocab_shortlist_status::invalid_logit_value;
        }
        if (active_rows.empty()) {
            return vocab_shortlist_status::empty_shortlist;
        }

        size_t total_lm_head = 0;
        if (!vocab_shortlist_detail::mul_size_checked(
                static_cast<size_t>(vocab_size),
                static_cast<size_t>(hidden_dim),
                total_lm_head)) {
            return vocab_shortlist_status::invalid_vocab_size;
        }

        out_logits.reserve(active_rows.size());
        for (int32_t row : active_rows) {
            if (row < 0 || row >= vocab_size) {
                out_logits.clear();
                return vocab_shortlist_status::invalid_token_id;
            }
            const float * w = lm_head +
                              static_cast<size_t>(row) * static_cast<size_t>(hidden_dim);
            float acc = 0.0f;
            for (int32_t d = 0; d < hidden_dim; ++d) {
                acc += w[d] * hidden_state[d];
            }
            out_logits.push_back(acc);
        }
        return vocab_shortlist_status::ok;
    }

private:
    void clear_state() {
        freq_shortlist_.clear();
        clear_clusters();
    }

    int32_t full_vocab_size_ = 0;
    std::vector<int32_t> freq_shortlist_;

    bool has_clusters_            = false;
    int32_t cluster_hidden_dim_   = 0;
    int32_t n_clusters_           = 0;
    bool has_unassigned_          = false;
    double unassigned_max_row_norm_ = -1.0;
    std::vector<float> centroids_;
    std::vector<int32_t> token_cluster_;
    std::vector<std::vector<int32_t>> cluster_members_;
    std::vector<double> cluster_radius_;
    std::vector<double> cluster_centroid_norm_;
};
