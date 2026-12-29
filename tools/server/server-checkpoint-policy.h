#pragma once

#include "common.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <vector>

// Checkpoint creation and eviction policy for hybrid and recurrent models.
//
// 1. should_create_periodic_anchor(): allows mid-prompt state anchors at
//    checkpoint_min_step boundaries for hybrid/recurrent models without
//    affecting pure-attention models or spamming when checkpoint_min_step <= 0.
// 2. choose_checkpoint_eviction_index(): protects the earliest prefix anchor
//    (index 0) when n_ctx_checkpoints >= 2 and evicts the interior anchor whose
//    removal creates the smallest merged token gap (tie-breaking on the tightest
//    adjacent gap), keeping anchors distributed across the full prefix.

namespace server_checkpoint_policy {

inline bool should_create_periodic_anchor(
        bool    is_hybrid_or_recurrent,
        int32_t n_ctx_checkpoints,
        int32_t checkpoint_min_step,
        bool    has_mtmd,
        int64_t n_tokens_pos,
        int64_t last_checkpoint_n_tokens) {
    if (!is_hybrid_or_recurrent) {
        return false;
    }
    if (n_ctx_checkpoints <= 0 || checkpoint_min_step <= 0 || has_mtmd) {
        return false;
    }
    if (n_tokens_pos <= 0) {
        return false;
    }
    const int64_t anchor_base = last_checkpoint_n_tokens > 0 ? last_checkpoint_n_tokens : 0;
    return n_tokens_pos > anchor_base &&
           (n_tokens_pos - anchor_base) >= static_cast<int64_t>(checkpoint_min_step);
}

inline bool should_break_for_periodic_anchor(
        bool    checkpoints_enabled,
        bool    is_hybrid_or_recurrent,
        int32_t n_ctx_checkpoints,
        int32_t checkpoint_min_step,
        bool    has_mtmd,
        int64_t n_tokens_cur_total,
        int64_t n_task_tokens,
        int32_t tail_guard_tokens,
        int64_t effective_last_checkpoint_n_tokens) {
    if (!checkpoints_enabled) {
        return false;
    }
    const int64_t guard = static_cast<int64_t>(std::max<int32_t>(0, tail_guard_tokens));
    if (n_tokens_cur_total >= n_task_tokens || (n_task_tokens - n_tokens_cur_total) <= guard) {
        return false;
    }
    return should_create_periodic_anchor(
            is_hybrid_or_recurrent,
            n_ctx_checkpoints,
            checkpoint_min_step,
            has_mtmd,
            n_tokens_cur_total,
            effective_last_checkpoint_n_tokens);
}

inline bool periodic_anchor_within_window(
        bool    is_hybrid_or_recurrent,
        int32_t n_ctx_checkpoints,
        int32_t checkpoint_min_step,
        int64_t p_max,
        int32_t window_tokens,
        int64_t last_checkpoint_n_tokens) {
    if (!is_hybrid_or_recurrent || n_ctx_checkpoints <= 0 || checkpoint_min_step <= 0 || window_tokens <= 0) {
        return false;
    }
    const int64_t anchor_base = last_checkpoint_n_tokens > 0 ? last_checkpoint_n_tokens : 0;
    const int64_t next_anchor = anchor_base + static_cast<int64_t>(checkpoint_min_step);
    return next_anchor <= p_max + static_cast<int64_t>(window_tokens);
}

inline bool should_checkpoint_batch_start(
        bool      checkpoints_enabled,
        bool      is_hybrid_or_recurrent,
        int32_t   n_ctx_checkpoints,
        int32_t   checkpoint_min_step,
        bool      has_mtmd,
        bool      is_done_prompt,
        bool      is_user_start,
        bool      is_last_user_message,
        bool      near_prompt_end,
        llama_pos mem_pos_min,
        int64_t   n_tokens_start,
        int64_t   last_checkpoint_n_tokens) {
    if (!checkpoints_enabled || n_ctx_checkpoints <= 0) {
        return false;
    }

    const bool is_periodic_anchor = should_create_periodic_anchor(
            is_hybrid_or_recurrent,
            n_ctx_checkpoints,
            checkpoint_min_step,
            has_mtmd,
            n_tokens_start,
            last_checkpoint_n_tokens);

    if (!is_done_prompt && !is_user_start && !near_prompt_end && !is_periodic_anchor) {
        return false;
    }
    if (mem_pos_min < 0 || has_mtmd) {
        return false;
    }

    const bool checkpoints_empty = last_checkpoint_n_tokens < 0;
    const int64_t min_step = static_cast<int64_t>(checkpoint_min_step);
    const bool beyond_min_step = !checkpoints_empty &&
            n_tokens_start > last_checkpoint_n_tokens &&
            (n_tokens_start - last_checkpoint_n_tokens) > min_step;

    return checkpoints_empty ||
           is_last_user_message ||
           near_prompt_end ||
           is_periodic_anchor ||
           beyond_min_step;
}

inline size_t choose_checkpoint_eviction_index(
        const std::vector<int64_t> & checkpoint_n_tokens,
        int64_t                      next_n_tokens = -1) {
    const size_t n = checkpoint_n_tokens.size();
    if (n <= 1) {
        return 0;
    }
    if (n == 2) {
        return 1;
    }

    const bool   has_right_anchor = next_n_tokens >= 0 && next_n_tokens >= checkpoint_n_tokens.back();
    const size_t candidate_end    = has_right_anchor ? n : (n - 1);

    size_t  best_idx     = 1;
    int64_t best_span    = std::numeric_limits<int64_t>::max();
    int64_t best_min_adj = std::numeric_limits<int64_t>::max();

    for (size_t i = 1; i < candidate_end; ++i) {
        const int64_t left  = checkpoint_n_tokens[i - 1];
        const int64_t cur   = checkpoint_n_tokens[i];
        const int64_t right = (i + 1 < n) ? checkpoint_n_tokens[i + 1] : next_n_tokens;

        const int64_t left_gap  = cur > left ? (cur - left) : 0;
        const int64_t right_gap = right > cur ? (right - cur) : 0;
        const int64_t span      = right > left ? (right - left) : 0;
        const int64_t min_adj   = std::min(left_gap, right_gap);

        if (span < best_span || (span == best_span && min_adj < best_min_adj)) {
            best_span    = span;
            best_min_adj = min_adj;
            best_idx     = i;
        }
    }

    return best_idx;
}

inline size_t choose_checkpoint_eviction_index(
        const std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints,
        int64_t                                                            next_n_tokens = -1) {
    std::vector<int64_t> positions;
    positions.reserve(checkpoints.size());
    for (const auto & ckpt : checkpoints) {
        GGML_ASSERT(ckpt != nullptr);
        positions.push_back(ckpt->n_tokens);
    }
    return choose_checkpoint_eviction_index(positions, next_n_tokens);
}

} // namespace server_checkpoint_policy
