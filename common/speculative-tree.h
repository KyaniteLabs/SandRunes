#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

// Header-only, dependency-free tree speculative decoding primitives (SP-03):
//   1. spec_draft_tree: bounded DAG/tree builder rooted at node 0 with
//      fail-closed validation (parent bounds, cycle check, duplicate sibling
//      rejection, capacity/depth limits).
//   2. build_tree_attention_mask: exact flattened N x N causal ancestor mask
//      and RoPE position offsets (base_pos + depth[i]) for single-pass batched
//      FlashAttention verification.
//   3. verify_greedy_tree / verify_prob_tree: single-pass verifier extracting
//      the accepted token path, bonus token, accepted node IDs, and exact
//      KV-row compaction permutation (keep_indices).
//   4. verify_invariants: checks DAG acyclicity, root parent == -1, depth
//      consistency, sibling uniqueness, and mask reflexivity / antisymmetry /
//      transitivity without aborting macros.

enum class spec_tree_status : int32_t {
    OK = 0,
    ERR_EMPTY_TREE,
    ERR_INVALID_CONFIG,
    ERR_INVALID_PARENT,
    ERR_INVALID_TOKEN,
    ERR_INVALID_DISTRIBUTION,
    ERR_MAX_NODES,
    ERR_MAX_DEPTH,
    ERR_DUPLICATE_SIBLING,
    ERR_CYCLE_DETECTED,
    ERR_SIZE_MISMATCH,
    ERR_ALLOC_OVERFLOW,
};

inline const char * spec_tree_status_str(spec_tree_status status) {
    switch (status) {
        case spec_tree_status::OK:                       return "OK";
        case spec_tree_status::ERR_EMPTY_TREE:           return "ERR_EMPTY_TREE";
        case spec_tree_status::ERR_INVALID_CONFIG:       return "ERR_INVALID_CONFIG";
        case spec_tree_status::ERR_INVALID_PARENT:       return "ERR_INVALID_PARENT";
        case spec_tree_status::ERR_INVALID_TOKEN:        return "ERR_INVALID_TOKEN";
        case spec_tree_status::ERR_INVALID_DISTRIBUTION: return "ERR_INVALID_DISTRIBUTION";
        case spec_tree_status::ERR_MAX_NODES:            return "ERR_MAX_NODES";
        case spec_tree_status::ERR_MAX_DEPTH:            return "ERR_MAX_DEPTH";
        case spec_tree_status::ERR_DUPLICATE_SIBLING:    return "ERR_DUPLICATE_SIBLING";
        case spec_tree_status::ERR_CYCLE_DETECTED:       return "ERR_CYCLE_DETECTED";
        case spec_tree_status::ERR_SIZE_MISMATCH:        return "ERR_SIZE_MISMATCH";
        case spec_tree_status::ERR_ALLOC_OVERFLOW:       return "ERR_ALLOC_OVERFLOW";
    }
    return "ERR_UNKNOWN";
}

struct spec_tree_node {
    int32_t              token      = -1;
    int32_t              parent     = -1;
    int32_t              depth      = 0;
    float                draft_prob = 1.0f;
    std::vector<int32_t> children;
};

struct spec_tree_attention_mask {
    size_t               n_nodes  = 0;
    int64_t              base_pos = 0;
    // Row-major N x N mask: mask[i * n_nodes + j] == 1 iff node j is an
    // ancestor of node i (including j == i); 0 otherwise.
    std::vector<uint8_t> mask;
    // Exact RoPE position for each tree node: base_pos + depth[i].
    std::vector<int64_t> positions;

    uint8_t at(size_t query_idx, size_t key_idx) const {
        if (query_idx >= n_nodes || key_idx >= n_nodes) {
            return 0;
        }
        return mask[query_idx * n_nodes + key_idx];
    }

    bool valid_shape() const {
        if (n_nodes == 0) {
            return false;
        }
        if (n_nodes > std::numeric_limits<size_t>::max() / n_nodes) {
            return false;
        }
        return mask.size() == n_nodes * n_nodes && positions.size() == n_nodes;
    }
};

struct spec_tree_verify_result {
    spec_tree_status     status      = spec_tree_status::OK;
    std::vector<int32_t> accepted_node_ids;
    std::vector<int32_t> accepted_tokens;
    int32_t              bonus_token = -1;
    bool                 has_bonus   = false;
    // KV-row compaction permutation mapping new linear slot t -> original tree
    // KV row keep_indices[t]. Always starts at root 0 on OK and is strictly
    // increasing (safe for forward in-place compaction).
    std::vector<int32_t> keep_indices;

    bool ok() const {
        return status == spec_tree_status::OK;
    }

    size_t n_accepted() const {
        return accepted_tokens.size();
    }

    std::vector<int32_t> emitted_tokens() const {
        std::vector<int32_t> out = accepted_tokens;
        if (has_bonus) {
            out.push_back(bonus_token);
        }
        return out;
    }
};

namespace spec_tree_detail {

inline uint64_t splitmix64_next(uint64_t & state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double splitmix64_uniform01(uint64_t & state) {
    // Upper 53 bits scaled onto [0.0, 1.0).
    return static_cast<double>(splitmix64_next(state) >> 11) *
           (1.0 / 9007199254740992.0);
}

inline bool set_err(std::string * err_out, const char * msg) {
    if (err_out != nullptr) {
        *err_out = msg;
    }
    return false;
}

inline bool normalize_distribution(
        const std::vector<float> & raw,
        std::vector<double> &      norm_out) {
    if (raw.empty()) {
        return false;
    }
    double sum = 0.0;
    norm_out.resize(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        const float v = raw[i];
        if (!std::isfinite(v) || v < 0.0f) {
            return false;
        }
        const double d = static_cast<double>(v);
        norm_out[i] = d;
        sum += d;
    }
    if (!std::isfinite(sum) || sum <= 0.0) {
        return false;
    }
    const double inv = 1.0 / sum;
    for (double & d : norm_out) {
        d *= inv;
    }
    return true;
}

inline double vector_sum(const std::vector<double> & vals) {
    double sum = 0.0;
    for (double v : vals) {
        sum += v;
    }
    return sum;
}

inline int32_t sample_categorical(
        const std::vector<double> & unnorm_weights,
        uint64_t &                  rng_state) {
    double total = 0.0;
    for (double w : unnorm_weights) {
        if (w > 0.0) {
            total += w;
        }
    }
    if (!std::isfinite(total) || total <= 0.0) {
        return -1;
    }
    const double target = splitmix64_uniform01(rng_state) * total;
    double acc = 0.0;
    int32_t last_positive = -1;
    for (size_t i = 0; i < unnorm_weights.size(); ++i) {
        const double w = unnorm_weights[i];
        if (w <= 0.0) {
            continue;
        }
        last_positive = static_cast<int32_t>(i);
        acc += w;
        if (target < acc) {
            return last_positive;
        }
    }
    return last_positive;
}

inline bool safe_add_pos(int64_t base_pos, int32_t depth, int64_t & out) {
    if (base_pos < 0 || depth < 0) {
        return false;
    }
    const int64_t d = static_cast<int64_t>(depth);
    if (base_pos > std::numeric_limits<int64_t>::max() - d) {
        return false;
    }
    out = base_pos + d;
    return true;
}

} // namespace spec_tree_detail

// Compact KV-cache rows according to keep_indices (fail-closed validation).
template <typename T>
inline spec_tree_status spec_tree_compact_kv_rows(
        const std::vector<T> &       src_rows,
        const std::vector<int32_t> & keep_indices,
        std::vector<T> &             dst_rows) {
    if (keep_indices.empty()) {
        return spec_tree_status::ERR_EMPTY_TREE;
    }
    std::vector<uint8_t> seen(src_rows.size(), 0);
    std::vector<T> compacted;
    compacted.reserve(keep_indices.size());
    for (int32_t idx : keep_indices) {
        if (idx < 0 || static_cast<size_t>(idx) >= src_rows.size()) {
            return spec_tree_status::ERR_INVALID_PARENT;
        }
        const size_t u = static_cast<size_t>(idx);
        if (seen[u] != 0) {
            return spec_tree_status::ERR_DUPLICATE_SIBLING;
        }
        seen[u] = 1;
        compacted.push_back(src_rows[u]);
    }
    dst_rows = std::move(compacted);
    return spec_tree_status::OK;
}

class spec_draft_tree {
public:
    spec_draft_tree(
            int32_t root_token = 0,
            size_t  max_nodes  = 64,
            size_t  max_depth  = 8) {
        reset(root_token, max_nodes, max_depth);
    }

    spec_tree_status reset(
            int32_t root_token,
            size_t  max_nodes = 64,
            size_t  max_depth = 8) {
        nodes_.clear();
        max_nodes_ = max_nodes;
        max_depth_ = max_depth;

        if (max_nodes_ == 0 ||
            max_nodes_ > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
            max_depth_ > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            init_status_ = spec_tree_status::ERR_INVALID_CONFIG;
            return init_status_;
        }
        if (root_token < 0) {
            init_status_ = spec_tree_status::ERR_INVALID_TOKEN;
            return init_status_;
        }

        spec_tree_node root;
        root.token      = root_token;
        root.parent     = -1;
        root.depth      = 0;
        root.draft_prob = 1.0f;
        nodes_.reserve(std::min<size_t>(max_nodes_, 128));
        nodes_.push_back(std::move(root));
        init_status_ = spec_tree_status::OK;
        return init_status_;
    }

    spec_tree_status init_status() const {
        return init_status_;
    }

    size_t size() const {
        return nodes_.size();
    }

    bool empty() const {
        return nodes_.empty();
    }

    size_t max_nodes() const {
        return max_nodes_;
    }

    size_t max_depth() const {
        return max_depth_;
    }

    const std::vector<spec_tree_node> & nodes() const {
        return nodes_;
    }

    const spec_tree_node * node(int32_t node_id) const {
        if (node_id < 0 || static_cast<size_t>(node_id) >= nodes_.size()) {
            return nullptr;
        }
        return &nodes_[static_cast<size_t>(node_id)];
    }

    spec_tree_status add_child(
            int32_t   parent_id,
            int32_t   token,
            int32_t * out_node_id = nullptr,
            float     draft_prob  = 1.0f) {
        if (init_status_ != spec_tree_status::OK) {
            return init_status_;
        }
        if (nodes_.empty()) {
            return spec_tree_status::ERR_EMPTY_TREE;
        }
        if (parent_id < 0 || static_cast<size_t>(parent_id) >= nodes_.size()) {
            return spec_tree_status::ERR_INVALID_PARENT;
        }
        if (token < 0) {
            return spec_tree_status::ERR_INVALID_TOKEN;
        }
        if (!std::isfinite(draft_prob) || draft_prob < 0.0f || draft_prob > 1.0f) {
            return spec_tree_status::ERR_INVALID_DISTRIBUTION;
        }
        if (nodes_.size() >= max_nodes_) {
            return spec_tree_status::ERR_MAX_NODES;
        }

        const spec_tree_node & parent = nodes_[static_cast<size_t>(parent_id)];
        if (parent.depth < 0 || static_cast<size_t>(parent.depth) >= max_depth_) {
            return spec_tree_status::ERR_MAX_DEPTH;
        }

        // Verify parent chain reaches root without cycling.
        int32_t cur = parent_id;
        size_t steps = 0;
        while (cur >= 0) {
            if (static_cast<size_t>(cur) >= nodes_.size() || steps >= nodes_.size()) {
                return spec_tree_status::ERR_CYCLE_DETECTED;
            }
            cur = nodes_[static_cast<size_t>(cur)].parent;
            ++steps;
        }

        // Reject duplicate sibling token under the same parent.
        for (int32_t child_id : parent.children) {
            if (child_id >= 0 && static_cast<size_t>(child_id) < nodes_.size() &&
                nodes_[static_cast<size_t>(child_id)].token == token) {
                return spec_tree_status::ERR_DUPLICATE_SIBLING;
            }
        }

        const int32_t new_id = static_cast<int32_t>(nodes_.size());
        spec_tree_node child;
        child.token      = token;
        child.parent     = parent_id;
        child.depth      = parent.depth + 1;
        child.draft_prob = draft_prob;

        nodes_[static_cast<size_t>(parent_id)].children.push_back(new_id);
        nodes_.push_back(std::move(child));

        if (out_node_id != nullptr) {
            *out_node_id = new_id;
        }
        return spec_tree_status::OK;
    }

    spec_tree_status set_draft_prob(int32_t node_id, float draft_prob) {
        if (init_status_ != spec_tree_status::OK) {
            return init_status_;
        }
        if (node_id < 0 || static_cast<size_t>(node_id) >= nodes_.size()) {
            return spec_tree_status::ERR_INVALID_PARENT;
        }
        if (!std::isfinite(draft_prob) || draft_prob < 0.0f || draft_prob > 1.0f) {
            return spec_tree_status::ERR_INVALID_DISTRIBUTION;
        }
        nodes_[static_cast<size_t>(node_id)].draft_prob = draft_prob;
        return spec_tree_status::OK;
    }

    // Build flattened N x N causal ancestor mask and RoPE positions.
    // mask[i * N + j] == 1 iff node j is an ancestor of node i (incl. j == i).
    spec_tree_status build_tree_attention_mask(
            int64_t                    base_pos,
            spec_tree_attention_mask & out) const {
        out = {};
        if (init_status_ != spec_tree_status::OK) {
            return init_status_;
        }
        const size_t n = nodes_.size();
        if (n == 0) {
            return spec_tree_status::ERR_EMPTY_TREE;
        }
        if (n > std::numeric_limits<size_t>::max() / n) {
            return spec_tree_status::ERR_ALLOC_OVERFLOW;
        }

        std::vector<uint8_t> mask(n * n, 0);
        std::vector<int64_t> positions(n, 0);

        for (size_t i = 0; i < n; ++i) {
            int64_t pos = 0;
            if (!spec_tree_detail::safe_add_pos(base_pos, nodes_[i].depth, pos)) {
                return spec_tree_status::ERR_ALLOC_OVERFLOW;
            }
            positions[i] = pos;

            int32_t cur = static_cast<int32_t>(i);
            size_t steps = 0;
            while (cur >= 0) {
                if (static_cast<size_t>(cur) >= n || steps >= n) {
                    return spec_tree_status::ERR_CYCLE_DETECTED;
                }
                mask[i * n + static_cast<size_t>(cur)] = 1;
                cur = nodes_[static_cast<size_t>(cur)].parent;
                ++steps;
            }
        }

        out.n_nodes   = n;
        out.base_pos  = base_pos;
        out.mask      = std::move(mask);
        out.positions = std::move(positions);
        return spec_tree_status::OK;
    }

    // Convenience overload returning an empty mask (n_nodes == 0) on error.
    spec_tree_attention_mask build_tree_attention_mask(int64_t base_pos = 0) const {
        spec_tree_attention_mask out;
        if (build_tree_attention_mask(base_pos, out) != spec_tree_status::OK) {
            return {};
        }
        return out;
    }

    // Single-pass greedy verification over the draft tree.
    // target_argmax_tokens[i] is the target model's argmax next-token
    // prediction conditioned on node i's prefix. Because siblings under any
    // parent are strictly unique, the matching walk from root 0 is unique.
    spec_tree_verify_result verify_greedy_tree(
            const std::vector<int32_t> & target_argmax_tokens) const {
        spec_tree_verify_result res;
        if (init_status_ != spec_tree_status::OK) {
            res.status = init_status_;
            return res;
        }
        if (nodes_.empty()) {
            res.status = spec_tree_status::ERR_EMPTY_TREE;
            return res;
        }
        if (target_argmax_tokens.size() != nodes_.size()) {
            res.status = spec_tree_status::ERR_SIZE_MISMATCH;
            return res;
        }
        for (int32_t tok : target_argmax_tokens) {
            if (tok < 0) {
                res.status = spec_tree_status::ERR_INVALID_TOKEN;
                return res;
            }
        }

        int32_t cur = 0;
        res.accepted_node_ids.push_back(0);
        size_t steps = 0;

        while (steps < nodes_.size()) {
            const int32_t pred = target_argmax_tokens[static_cast<size_t>(cur)];
            int32_t matched_child = -1;
            for (int32_t child_id : nodes_[static_cast<size_t>(cur)].children) {
                if (child_id < 0 || static_cast<size_t>(child_id) >= nodes_.size()) {
                    res = {};
                    res.status = spec_tree_status::ERR_INVALID_PARENT;
                    return res;
                }
                if (nodes_[static_cast<size_t>(child_id)].token == pred) {
                    matched_child = child_id;
                    break;
                }
            }
            if (matched_child < 0) {
                res.bonus_token = pred;
                res.has_bonus   = true;
                break;
            }
            res.accepted_node_ids.push_back(matched_child);
            res.accepted_tokens.push_back(pred);
            cur = matched_child;
            ++steps;
        }

        res.keep_indices = res.accepted_node_ids;
        res.status       = spec_tree_status::OK;
        return res;
    }

    // Single-pass probabilistic tree verification with deterministic RNG seed.
    // target_probs[i] holds the unnormalized or normalized non-negative target
    // distribution at node i (all rows must share the same vocab length).
    // When draft_probs is provided (same shape as target_probs), rejection
    // implements SpecInfer Alg. 1 full-vocab residual updates:
    //   r[v] = max(0, r[v] - q[v]), renormalized after each rejected sibling.
    // This yields exact target marginal == p for i.i.d. draft draws from q
    // (note: spec_draft_tree enforces unique siblings, so duplicate draws
    // must be handled at the caller if strict i.i.d. equivalence is required).
    // If sum(r) <= 0 after subtraction, sibling verification stops and the
    // bonus token is sampled from the last valid residual (falling back to p).
    // When draft_probs is null, the scalar-probability fallback uses each
    // child's stored node.draft_prob and decrements only residual[tok].
    spec_tree_verify_result verify_prob_tree(
            const std::vector<std::vector<float>> & target_probs,
            uint64_t                                seed,
            const std::vector<std::vector<float>> * draft_probs = nullptr) const {
        spec_tree_verify_result res;
        if (init_status_ != spec_tree_status::OK) {
            res.status = init_status_;
            return res;
        }
        const size_t n = nodes_.size();
        if (n == 0) {
            res.status = spec_tree_status::ERR_EMPTY_TREE;
            return res;
        }
        if (target_probs.size() != n) {
            res.status = spec_tree_status::ERR_SIZE_MISMATCH;
            return res;
        }
        if (draft_probs != nullptr && draft_probs->size() != n) {
            res.status = spec_tree_status::ERR_SIZE_MISMATCH;
            return res;
        }

        std::vector<std::vector<double>> norm_target(n);
        std::vector<std::vector<double>> norm_draft;
        if (draft_probs != nullptr) {
            norm_draft.resize(n);
        }

        for (size_t i = 0; i < n; ++i) {
            if (i > 0 && target_probs[i].size() != target_probs[0].size()) {
                res.status = spec_tree_status::ERR_SIZE_MISMATCH;
                return res;
            }
            if (!spec_tree_detail::normalize_distribution(target_probs[i], norm_target[i])) {
                res.status = spec_tree_status::ERR_INVALID_DISTRIBUTION;
                return res;
            }
            if (draft_probs != nullptr) {
                if ((*draft_probs)[i].size() != target_probs[i].size() ||
                    !spec_tree_detail::normalize_distribution((*draft_probs)[i], norm_draft[i])) {
                    res.status = spec_tree_status::ERR_INVALID_DISTRIBUTION;
                    return res;
                }
            }
            for (int32_t child_id : nodes_[i].children) {
                if (child_id < 0 || static_cast<size_t>(child_id) >= n) {
                    res.status = spec_tree_status::ERR_INVALID_PARENT;
                    return res;
                }
                const int32_t ctok = nodes_[static_cast<size_t>(child_id)].token;
                if (ctok < 0 || static_cast<size_t>(ctok) >= norm_target[i].size()) {
                    res.status = spec_tree_status::ERR_INVALID_TOKEN;
                    return res;
                }
                if (draft_probs == nullptr) {
                    const float dp = nodes_[static_cast<size_t>(child_id)].draft_prob;
                    if (!std::isfinite(dp) || dp < 0.0f || dp > 1.0f) {
                        res.status = spec_tree_status::ERR_INVALID_DISTRIBUTION;
                        return res;
                    }
                }
            }
        }

        uint64_t rng = seed;
        int32_t cur = 0;
        res.accepted_node_ids.push_back(0);
        size_t steps = 0;

        while (steps < n) {
            const size_t u = static_cast<size_t>(cur);
            const std::vector<double> & p = norm_target[u];
            std::vector<double> residual = p;
            bool accepted_child = false;

            for (int32_t child_id : nodes_[u].children) {
                const spec_tree_node & child = nodes_[static_cast<size_t>(child_id)];
                const size_t tok = static_cast<size_t>(child.token);
                const double q_tok = (draft_probs != nullptr)
                    ? norm_draft[u][tok]
                    : static_cast<double>(child.draft_prob);

                const double alpha = (q_tok > 0.0)
                    ? std::min(1.0, residual[tok] / q_tok)
                    : 0.0;
                const double u_rand = spec_tree_detail::splitmix64_uniform01(rng);

                if (u_rand < alpha) {
                    res.accepted_node_ids.push_back(child_id);
                    res.accepted_tokens.push_back(child.token);
                    cur = child_id;
                    accepted_child = true;
                    break;
                }
                if (draft_probs != nullptr) {
                    const std::vector<double> & q = norm_draft[u];
                    std::vector<double> next_res(residual.size(), 0.0);
                    double next_sum = 0.0;
                    for (size_t t = 0; t < residual.size(); ++t) {
                        const double rv = std::max(0.0, residual[t] - q[t]);
                        next_res[t] = rv;
                        next_sum += rv;
                    }
                    if (!std::isfinite(next_sum) || next_sum <= 0.0) {
                        // Keep the last valid normalized residual and stop trying
                        // further siblings so the bonus sample falls back cleanly.
                        break;
                    }
                    const double inv_sum = 1.0 / next_sum;
                    for (double & rv : next_res) {
                        rv *= inv_sum;
                    }
                    residual = std::move(next_res);
                } else {
                    residual[tok] = std::max(0.0, residual[tok] - q_tok);
                }
            }

            if (!accepted_child) {
                int32_t bonus = -1;
                if (spec_tree_detail::vector_sum(residual) > 0.0) {
                    bonus = spec_tree_detail::sample_categorical(residual, rng);
                }
                if (bonus < 0) {
                    bonus = spec_tree_detail::sample_categorical(p, rng);
                }
                if (bonus < 0) {
                    res = {};
                    res.status = spec_tree_status::ERR_INVALID_DISTRIBUTION;
                    return res;
                }
                res.bonus_token = bonus;
                res.has_bonus   = true;
                break;
            }
            ++steps;
        }

        res.keep_indices = res.accepted_node_ids;
        res.status       = spec_tree_status::OK;
        return res;
    }

    // Verify all structural tree invariants and optional attention mask laws:
    //   - Non-empty, root parent == -1, root depth == 0
    //   - Parent bounds, parent/child bijection, sibling token uniqueness
    //   - DAG acyclicity and exact depth consistency
    //   - Mask binary values, reflexivity, antisymmetry, transitivity,
    //     exact ancestor equivalence, and exact RoPE positions
    bool verify_invariants(
            const spec_tree_attention_mask * mask    = nullptr,
            std::string *                    err_out = nullptr) const {
        if (init_status_ != spec_tree_status::OK) {
            return spec_tree_detail::set_err(err_out, "tree init status is not OK");
        }
        const size_t n = nodes_.size();
        if (n == 0 || n > max_nodes_) {
            return spec_tree_detail::set_err(err_out, "invalid node count");
        }

        const spec_tree_node & root = nodes_[0];
        if (root.parent != -1 || root.depth != 0 || root.token < 0) {
            return spec_tree_detail::set_err(err_out, "invalid root invariants");
        }

        std::vector<uint8_t> referenced_as_child(n, 0);
        size_t total_child_edges = 0;

        for (size_t i = 0; i < n; ++i) {
            const spec_tree_node & node = nodes_[i];
            if (node.token < 0) {
                return spec_tree_detail::set_err(err_out, "negative token id");
            }
            if (!std::isfinite(node.draft_prob) || node.draft_prob < 0.0f || node.draft_prob > 1.0f) {
                return spec_tree_detail::set_err(err_out, "invalid draft probability");
            }
            if (node.depth < 0 || static_cast<size_t>(node.depth) > max_depth_) {
                return spec_tree_detail::set_err(err_out, "depth out of bounds");
            }
            if (i > 0) {
                if (node.parent < 0 || static_cast<size_t>(node.parent) >= n ||
                    static_cast<size_t>(node.parent) == i) {
                    return spec_tree_detail::set_err(err_out, "invalid parent id");
                }
            }

            // Check child linkage, uniqueness, and sibling token uniqueness.
            for (size_t a = 0; a < node.children.size(); ++a) {
                const int32_t cid = node.children[a];
                if (cid <= 0 || static_cast<size_t>(cid) >= n) {
                    return spec_tree_detail::set_err(err_out, "child id out of range");
                }
                const size_t cu = static_cast<size_t>(cid);
                if (nodes_[cu].parent != static_cast<int32_t>(i)) {
                    return spec_tree_detail::set_err(err_out, "parent/child mismatch");
                }
                if (referenced_as_child[cu] != 0) {
                    return spec_tree_detail::set_err(err_out, "node referenced by multiple parents");
                }
                referenced_as_child[cu] = 1;
                ++total_child_edges;

                for (size_t b = a + 1; b < node.children.size(); ++b) {
                    const int32_t oid = node.children[b];
                    if (oid == cid) {
                        return spec_tree_detail::set_err(err_out, "duplicate child id");
                    }
                    if (oid >= 0 && static_cast<size_t>(oid) < n &&
                        nodes_[static_cast<size_t>(oid)].token == nodes_[cu].token) {
                        return spec_tree_detail::set_err(err_out, "duplicate sibling token");
                    }
                }
            }
        }

        if (total_child_edges != n - 1) {
            return spec_tree_detail::set_err(err_out, "child edge count mismatch");
        }
        for (size_t i = 1; i < n; ++i) {
            if (referenced_as_child[i] != 1) {
                return spec_tree_detail::set_err(err_out, "orphan node detected");
            }
        }

        // Acyclicity and depth consistency via bounded parent walk to root.
        for (size_t i = 0; i < n; ++i) {
            int32_t cur = static_cast<int32_t>(i);
            size_t depth_walk = 0;
            while (cur != 0) {
                if (cur < 0 || static_cast<size_t>(cur) >= n || depth_walk >= n) {
                    return spec_tree_detail::set_err(err_out, "cycle or broken ancestor chain");
                }
                const int32_t par = nodes_[static_cast<size_t>(cur)].parent;
                if (par < 0 || static_cast<size_t>(par) >= n) {
                    return spec_tree_detail::set_err(err_out, "invalid ancestor parent");
                }
                if (nodes_[static_cast<size_t>(cur)].depth !=
                    nodes_[static_cast<size_t>(par)].depth + 1) {
                    return spec_tree_detail::set_err(err_out, "depth mismatch with parent");
                }
                cur = par;
                ++depth_walk;
            }
            if (static_cast<size_t>(nodes_[i].depth) != depth_walk) {
                return spec_tree_detail::set_err(err_out, "node depth disagrees with root distance");
            }
        }

        if (mask == nullptr) {
            return true;
        }

        if (mask->n_nodes != n || !mask->valid_shape()) {
            return spec_tree_detail::set_err(err_out, "mask shape mismatch");
        }

        // Check exact RoPE positions and binary mask entries.
        for (size_t i = 0; i < n; ++i) {
            int64_t expected_pos = 0;
            if (!spec_tree_detail::safe_add_pos(mask->base_pos, nodes_[i].depth, expected_pos) ||
                mask->positions[i] != expected_pos) {
                return spec_tree_detail::set_err(err_out, "mask position mismatch");
            }
            for (size_t j = 0; j < n; ++j) {
                const uint8_t v = mask->mask[i * n + j];
                if (v != 0 && v != 1) {
                    return spec_tree_detail::set_err(err_out, "non-binary mask entry");
                }
            }
        }

        // Reflexivity and antisymmetry.
        for (size_t i = 0; i < n; ++i) {
            if (mask->mask[i * n + i] != 1) {
                return spec_tree_detail::set_err(err_out, "mask is not reflexive");
            }
            for (size_t j = i + 1; j < n; ++j) {
                if (mask->mask[i * n + j] == 1 && mask->mask[j * n + i] == 1) {
                    return spec_tree_detail::set_err(err_out, "mask is not antisymmetric");
                }
            }
        }

        // Transitivity: if mask(i, j) == 1 and mask(j, k) == 1, then mask(i, k) == 1.
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                if (mask->mask[i * n + j] == 0) {
                    continue;
                }
                for (size_t k = 0; k < n; ++k) {
                    if (mask->mask[j * n + k] == 1 && mask->mask[i * n + k] != 1) {
                        return spec_tree_detail::set_err(err_out, "mask is not transitive");
                    }
                }
            }
        }

        // Exact equivalence with ancestor relation.
        spec_tree_attention_mask expected;
        if (build_tree_attention_mask(mask->base_pos, expected) != spec_tree_status::OK ||
            expected.mask != mask->mask) {
            return spec_tree_detail::set_err(err_out, "mask does not match ancestor relation");
        }

        return true;
    }

private:
    std::vector<spec_tree_node> nodes_;
    size_t                      max_nodes_   = 0;
    size_t                      max_depth_   = 0;
    spec_tree_status            init_status_ = spec_tree_status::ERR_INVALID_CONFIG;
};
