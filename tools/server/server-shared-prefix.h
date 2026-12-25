#pragma once

// SV-07: Shared-prefix parallel sampling and multi-prompt batch coalescer.
//
// Dependency-free, header-only C++17 planner that groups contiguous eligible
// prompts sharing a common token prefix (>= min_shared_tokens) into bounded
// parent/child groups (size <= max_group_size) so the server evaluates the
// shared prefix once on the parent slot and COW-clones KV state via seq_cp
// to every child slot before independent suffix/decode execution.
//
// Invariants:
//   1. Exact order-preserving partition of [0, N): every input index appears
//      in exactly one group, in monotonically increasing order.
//   2. Group size bound: 1 <= 1 + child_indices.size() <= max(1, max_group_size).
//   3. Strict suffix guarantee: for every coalesced group (child_indices non-empty),
//      min_shared_tokens <= shared_tokens <= min_member_len - 1, so parent and
//      every child retain >= 1 unshared token of their own to evaluate.
//   4. Token equality: prompts[parent][0..shared_tokens) equals
//      prompts[child][0..shared_tokens) element-by-element for every child.
//   5. Exact accounting: saved_prefill_tokens == sum(child_indices.size() * shared_tokens).
//
// Zero raw assert calls, zero setenv/unsetenv, strictly ASCII.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace sandrune {
namespace sv07 {

inline constexpr size_t kDefaultMinSharedTokens = 16u;

struct shared_prefix_group {
    size_t              parent_idx    = 0u;
    std::vector<size_t> child_indices;
    size_t              shared_tokens = 0u;
};

struct shared_prefix_plan {
    std::vector<shared_prefix_group> groups;
    size_t total_tasks          = 0u;
    size_t coalesced_groups     = 0u;
    size_t total_children       = 0u;
    size_t saved_prefill_tokens = 0u;
};

inline bool is_disabled_by_env() noexcept {
    const char * raw = std::getenv("SANDRUNE_DISABLE_SV07_SHARED_PREFIX");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    return !(raw[0] == '0' && raw[1] == '\0');
}

inline size_t common_prefix_len(
    const std::vector<int32_t> & a,
    const std::vector<int32_t> & b) noexcept {
    const size_t limit = std::min(a.size(), b.size());
    size_t k = 0u;
    while (k < limit && a[k] == b[k]) {
        ++k;
    }
    return k;
}

inline shared_prefix_plan plan_shared_prefix_groups(
    const std::vector<std::vector<int32_t>> & prompts,
    const std::vector<bool>                 & eligible,
    size_t                                    max_group_size,
    size_t                                    min_shared_tokens = kDefaultMinSharedTokens) {
    shared_prefix_plan plan;
    const size_t n = prompts.size();
    plan.total_tasks = n;
    if (n == 0u) {
        return plan;
    }

    const size_t cap = std::max<size_t>(1u, max_group_size);
    const size_t min_tok = std::max<size_t>(1u, min_shared_tokens);
    const bool has_elig = (eligible.size() == n);

    auto is_ok = [&](size_t idx) -> bool {
        if (has_elig && !eligible[idx]) {
            return false;
        }
        // Every grouped prompt must keep >= 1 token past shared_tokens.
        return prompts[idx].size() > min_tok;
    };

    size_t i = 0u;
    while (i < n) {
        shared_prefix_group grp;
        grp.parent_idx = i;

        if (cap < 2u || !is_ok(i)) {
            plan.groups.push_back(std::move(grp));
            ++i;
            continue;
        }

        size_t running_shared = prompts[i].size() - 1u;
        size_t j = i + 1u;
        while (j < n && (j - i) < cap && is_ok(j)) {
            const size_t lcp = common_prefix_len(prompts[i], prompts[j]);
            const size_t next_shared = std::min({ running_shared, lcp, prompts[j].size() - 1u });
            if (next_shared < min_tok) {
                break;
            }
            running_shared = next_shared;
            grp.child_indices.push_back(j);
            ++j;
        }

        if (!grp.child_indices.empty()) {
            grp.shared_tokens = running_shared;
            plan.coalesced_groups += 1u;
            plan.total_children += grp.child_indices.size();
            plan.saved_prefill_tokens += grp.child_indices.size() * grp.shared_tokens;
        }
        plan.groups.push_back(std::move(grp));
        i = j;
    }

    return plan;
}

inline bool verify_plan_invariants(
    const std::vector<std::vector<int32_t>> & prompts,
    const std::vector<bool>                 & eligible,
    size_t                                    max_group_size,
    size_t                                    min_shared_tokens,
    const shared_prefix_plan                & plan) noexcept {
    const size_t n = prompts.size();
    if (plan.total_tasks != n) {
        return false;
    }
    const size_t cap = std::max<size_t>(1u, max_group_size);
    const size_t min_tok = std::max<size_t>(1u, min_shared_tokens);
    const bool has_elig = (eligible.size() == n);

    size_t expected_next = 0u;
    size_t sum_coalesced = 0u;
    size_t sum_children  = 0u;
    size_t sum_saved     = 0u;

    for (const auto & g : plan.groups) {
        if (g.parent_idx != expected_next || g.parent_idx >= n) {
            return false;
        }
        ++expected_next;
        const size_t gsz = 1u + g.child_indices.size();
        if (gsz > cap) {
            return false;
        }
        if (g.child_indices.empty()) {
            if (g.shared_tokens != 0u) {
                return false;
            }
            continue;
        }
        if (has_elig && !eligible[g.parent_idx]) {
            return false;
        }
        if (g.shared_tokens < min_tok || g.shared_tokens >= prompts[g.parent_idx].size()) {
            return false;
        }
        for (size_t cid : g.child_indices) {
            if (cid != expected_next || cid >= n) {
                return false;
            }
            ++expected_next;
            if (has_elig && !eligible[cid]) {
                return false;
            }
            if (g.shared_tokens >= prompts[cid].size()) {
                return false;
            }
            for (size_t t = 0u; t < g.shared_tokens; ++t) {
                if (prompts[g.parent_idx][t] != prompts[cid][t]) {
                    return false;
                }
            }
        }
        ++sum_coalesced;
        sum_children += g.child_indices.size();
        sum_saved += g.child_indices.size() * g.shared_tokens;
    }

    return expected_next == n &&
           sum_coalesced == plan.coalesced_groups &&
           sum_children == plan.total_children &&
           sum_saved == plan.saved_prefill_tokens;
}

} // namespace sv07
} // namespace sandrune
