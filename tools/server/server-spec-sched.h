#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

// Speculative-aware continuous batching scheduler (SV-05).
//
// Dependency-free, header-only micro-batch planner for mixed prefill, plain
// decode, and speculative-verify slots under fixed (ubatch_budget, max_slots):
//
//   1. Draft-length grouping: buckets ready speculative-verify slots by
//      similar verify length (draft_len + 1) so target verification emits
//      dense contiguous batches instead of per-request pocket batches.
//   2. Fair preemption and priority: interactive decode/verify slots preempt
//      background prefill under contention, while wait-tick aging promotes
//      waiting batch slots to interactive effective priority so they never
//      starve indefinitely.
//   3. Adaptive per-slot draft budget clamping: when total requested
//      decode+verify tokens exceed remaining budget, non-critical draft
//      budgets are scaled down proportionally (preserving >= 1 verify token
//      per admitted slot) using exact integer largest-remainder allocation.
//   4. Strict fail-closed validation and deterministic tie-breaking on
//      (effective_priority desc, wait_ticks desc, is_prefill asc, slot_id asc).
//
// All code and invariants stay strictly ASCII with zero assertions, zero
// process-env mutations, and zero unguarded numeric conversions.

enum class server_spec_priority : int32_t {
    BATCH       = 0,
    INTERACTIVE = 1,
};

enum class server_spec_slot_kind : int32_t {
    PREFILL     = 0,
    DECODE      = 1,
    SPEC_VERIFY = 2,
};

struct server_spec_sched_config {
    int32_t ubatch_budget       = 64;  // max total tokens per step (> 0)
    int32_t max_slots           = 16;  // max slots scheduled per step (> 0)
    int32_t verify_bucket_width = 2;   // verify-length bucket granularity (> 0)
    int32_t aging_promote_ticks = 8;   // wait ticks to promote BATCH -> INTERACTIVE (> 0)
    int32_t max_prefill_chunk   = 0;   // per-slot prefill cap (0 = uncapped, >= 0)
    int32_t max_draft_len       = 0;   // global draft cap per verify slot (0 = uncapped, >= 0)
};

struct server_spec_slot {
    int32_t               slot_id        = -1;
    server_spec_slot_kind kind           = server_spec_slot_kind::DECODE;
    server_spec_priority  priority       = server_spec_priority::BATCH;
    int32_t               pending_tokens = 0;     // remaining tokens for PREFILL (>= 0)
    int32_t               draft_len      = 0;     // proposed draft tokens for SPEC_VERIFY (>= 0)
    int32_t               wait_ticks     = 0;     // scheduling steps waited without progress (>= 0)
    bool                  is_ready       = true;  // false skips the slot without error
    bool                  is_critical    = false; // protects draft budget ahead of non-critical slots
    bool                  was_running    = false; // marks slot as previously active for preemption reporting
};

struct server_spec_batch_entry {
    int32_t               slot_id          = -1;
    server_spec_slot_kind kind             = server_spec_slot_kind::DECODE;
    server_spec_priority  priority         = server_spec_priority::BATCH;
    server_spec_priority  eff_priority     = server_spec_priority::BATCH;
    int32_t               wait_ticks       = 0;
    int32_t               requested_tokens = 0;
    int32_t               scheduled_tokens = 0;
    int32_t               requested_draft  = 0;
    int32_t               scheduled_draft  = 0;
    int32_t               verify_bucket    = -1; // -1 for non-SPEC_VERIFY entries
    bool                  promoted         = false;
    bool                  clamped          = false;
    bool                  is_chunked       = false;
};

struct server_spec_verify_group {
    int32_t              bucket_id      = -1;
    int32_t              min_verify_len = 0;
    int32_t              max_verify_len = 0;
    int32_t              total_tokens   = 0;
    int32_t              padded_tokens  = 0;
    size_t               entry_offset   = 0;
    size_t               entry_count    = 0;
    std::vector<int32_t> slot_ids;
};

struct server_spec_batch_plan {
    bool        ok    = false;
    std::string error;

    int32_t ubatch_budget           = 0;
    int32_t tokens_scheduled        = 0;
    int32_t verify_tokens_scheduled = 0;
    int32_t decode_tokens_scheduled = 0;
    int32_t prefill_tokens_scheduled = 0;
    int32_t slots_scheduled         = 0;
    double  utilization             = 0.0;

    int32_t fifo_pocket_batches           = 0;
    int32_t grouped_pocket_batches        = 0;
    double  pocket_batch_savings_pct      = 0.0;
    int32_t verify_padding_tokens_fifo    = 0;
    int32_t verify_padding_tokens_grouped = 0;

    std::vector<server_spec_batch_entry>  entries;
    std::vector<server_spec_verify_group> verify_groups;
    std::vector<int32_t>                  preempted_ids;
    std::vector<int32_t>                  deferred_ids;
    std::vector<int32_t>                  clamped_draft_slots;
};

namespace server_spec_sched_detail {

inline bool is_valid_priority(server_spec_priority p) {
    return p == server_spec_priority::BATCH || p == server_spec_priority::INTERACTIVE;
}

inline bool is_valid_kind(server_spec_slot_kind k) {
    return k == server_spec_slot_kind::PREFILL ||
           k == server_spec_slot_kind::DECODE ||
           k == server_spec_slot_kind::SPEC_VERIFY;
}

// Computes floor((a * b) / denom) and (a * b) % denom without 64-bit intermediate
// overflow when a <= denom and b <= INT32_MAX (so every shift carries < 2^32).
inline int64_t mul_div_rem_nonneg(int64_t a, int64_t b, int64_t denom, int64_t & out_rem) {
    if (a <= 0 || b <= 0 || denom <= 0) {
        out_rem = 0;
        return 0;
    }

    const uint64_t d     = static_cast<uint64_t>(denom);
    uint64_t       cur_q = static_cast<uint64_t>(a) / d;
    uint64_t       cur_r = static_cast<uint64_t>(a) % d;
    uint64_t       tot_q = 0;
    uint64_t       tot_r = 0;
    uint64_t       k     = static_cast<uint64_t>(b);

    while (k > 0) {
        if ((k & 1ULL) != 0) {
            tot_q += cur_q;
            if (tot_r >= d - cur_r) {
                ++tot_q;
                tot_r -= (d - cur_r);
            } else {
                tot_r += cur_r;
            }
        }
        k >>= 1ULL;
        if (k > 0) {
            cur_q <<= 1ULL;
            if (cur_r >= d - cur_r) {
                ++cur_q;
                cur_r -= (d - cur_r);
            } else {
                cur_r += cur_r;
            }
        }
    }

    out_rem = static_cast<int64_t>(tot_r);
    return static_cast<int64_t>(tot_q);
}

struct candidate {
    size_t               input_idx     = 0;
    server_spec_slot     slot;
    server_spec_priority eff_priority  = server_spec_priority::BATCH;
    bool                 promoted      = false;
    int32_t              eff_draft_req = 0;
    int64_t              req_tokens    = 0;
    int32_t              alloc_tokens  = 0;
    int32_t              alloc_draft   = 0;
    bool                 scheduled     = false;
};

inline bool candidate_precedes(const candidate & a, const candidate & b) {
    const int32_t pa = static_cast<int32_t>(a.eff_priority);
    const int32_t pb = static_cast<int32_t>(b.eff_priority);
    if (pa != pb) {
        return pa > pb;
    }
    if (a.slot.wait_ticks != b.slot.wait_ticks) {
        return a.slot.wait_ticks > b.slot.wait_ticks;
    }
    const int32_t prefill_a = (a.slot.kind == server_spec_slot_kind::PREFILL) ? 1 : 0;
    const int32_t prefill_b = (b.slot.kind == server_spec_slot_kind::PREFILL) ? 1 : 0;
    if (prefill_a != prefill_b) {
        return prefill_a < prefill_b;
    }
    return a.slot.slot_id < b.slot.slot_id;
}

// Allocate `avail` draft tokens proportionally across `indices` (each a
// SPEC_VERIFY candidate in `cands`) using exact integer largest-remainder.
inline void allocate_draft_proportional(
        std::vector<candidate> &    cands,
        const std::vector<size_t> & indices,
        int64_t                     avail) {
    if (indices.empty() || avail <= 0) {
        return;
    }

    int64_t total_req = 0;
    for (size_t idx : indices) {
        total_req += static_cast<int64_t>(cands[idx].eff_draft_req);
    }
    if (total_req <= 0) {
        return;
    }
    if (avail >= total_req) {
        for (size_t idx : indices) {
            cands[idx].alloc_draft = cands[idx].eff_draft_req;
        }
        return;
    }

    struct rem_item {
        size_t  cand_idx = 0;
        int64_t rem      = 0;
    };

    std::vector<rem_item> rems;
    rems.reserve(indices.size());
    int64_t assigned = 0;

    for (size_t idx : indices) {
        const int64_t req = static_cast<int64_t>(cands[idx].eff_draft_req);
        if (req <= 0) {
            cands[idx].alloc_draft = 0;
            continue;
        }
        int64_t rem   = 0;
        int64_t share = mul_div_rem_nonneg(req, avail, total_req, rem);
        if (share > req) {
            share = req;
            rem   = 0;
        }
        cands[idx].alloc_draft = static_cast<int32_t>(share);
        assigned += share;
        if (share < req) {
            rems.push_back({ idx, rem });
        }
    }

    int64_t leftover = avail - assigned;
    if (leftover > 0 && !rems.empty()) {
        std::sort(rems.begin(), rems.end(), [&](const rem_item & a, const rem_item & b) {
            if (a.rem != b.rem) {
                return a.rem > b.rem;
            }
            return candidate_precedes(cands[a.cand_idx], cands[b.cand_idx]);
        });
        for (size_t i = 0; i < rems.size() && leftover > 0; ++i) {
            candidate & c = cands[rems[i].cand_idx];
            if (c.alloc_draft < c.eff_draft_req) {
                ++c.alloc_draft;
                --leftover;
            }
        }
    }
}

struct run_stats {
    int32_t runs    = 0;
    int32_t padding = 0;
};

inline run_stats compute_verify_run_stats(
        const std::vector<const server_spec_batch_entry *> & ordered_entries) {
    run_stats out;
    if (ordered_entries.empty()) {
        return out;
    }

    size_t i = 0;
    while (i < ordered_entries.size()) {
        const int32_t bucket = ordered_entries[i]->verify_bucket;
        int64_t       max_v  = ordered_entries[i]->scheduled_tokens;
        int64_t       sum_v  = ordered_entries[i]->scheduled_tokens;
        size_t        j      = i + 1;
        while (j < ordered_entries.size() && ordered_entries[j]->verify_bucket == bucket) {
            const int64_t v = ordered_entries[j]->scheduled_tokens;
            if (v > max_v) {
                max_v = v;
            }
            sum_v += v;
            ++j;
        }
        const int64_t count   = static_cast<int64_t>(j - i);
        const int64_t pad     = count * max_v - sum_v;
        const int64_t max_i32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
        ++out.runs;
        if (pad > 0) {
            const int64_t next_pad = static_cast<int64_t>(out.padding) + pad;
            out.padding = static_cast<int32_t>(std::min(next_pad, max_i32));
        }
        i = j;
    }

    return out;
}

} // namespace server_spec_sched_detail

struct server_spec_batch_scheduler {
    server_spec_sched_config config;

    server_spec_batch_scheduler() = default;

    explicit server_spec_batch_scheduler(const server_spec_sched_config & cfg)
        : config(cfg) {}

    static bool validate_config(const server_spec_sched_config & cfg, std::string & error) {
        if (cfg.ubatch_budget <= 0) {
            error = "invalid ubatch_budget: must be > 0";
            return false;
        }
        if (cfg.max_slots <= 0) {
            error = "invalid max_slots: must be > 0";
            return false;
        }
        if (cfg.verify_bucket_width <= 0) {
            error = "invalid verify_bucket_width: must be > 0";
            return false;
        }
        if (cfg.aging_promote_ticks <= 0) {
            error = "invalid aging_promote_ticks: must be > 0";
            return false;
        }
        if (cfg.max_prefill_chunk < 0) {
            error = "invalid max_prefill_chunk: must be >= 0";
            return false;
        }
        if (cfg.max_draft_len < 0) {
            error = "invalid max_draft_len: must be >= 0";
            return false;
        }
        error.clear();
        return true;
    }

    static bool validate_slots(const std::vector<server_spec_slot> & slots, std::string & error) {
        std::unordered_set<int32_t> seen_ids;
        seen_ids.reserve(slots.size());
        for (const auto & s : slots) {
            if (s.slot_id < 0) {
                error = "invalid slot_id: must be >= 0";
                return false;
            }
            if (!seen_ids.insert(s.slot_id).second) {
                error = "duplicate slot_id in batch request";
                return false;
            }
            if (!server_spec_sched_detail::is_valid_kind(s.kind)) {
                error = "invalid slot kind";
                return false;
            }
            if (!server_spec_sched_detail::is_valid_priority(s.priority)) {
                error = "invalid slot priority";
                return false;
            }
            if (s.draft_len < 0) {
                error = "invalid draft_len: must be >= 0";
                return false;
            }
            if (s.pending_tokens < 0) {
                error = "invalid pending_tokens: must be >= 0";
                return false;
            }
            if (s.wait_ticks < 0) {
                error = "invalid wait_ticks: must be >= 0";
                return false;
            }
        }
        error.clear();
        return true;
    }

    static int32_t bucket_for_verify_len(int32_t verify_len, int32_t bucket_width) {
        if (verify_len <= 0 || bucket_width <= 0) {
            return -1;
        }
        return (verify_len - 1) / bucket_width;
    }

    server_spec_batch_plan schedule(const std::vector<server_spec_slot> & slots) const {
        using namespace server_spec_sched_detail;

        server_spec_batch_plan plan;
        plan.ubatch_budget = config.ubatch_budget;

        if (!validate_config(config, plan.error)) {
            plan.ok = false;
            return plan;
        }
        if (!validate_slots(slots, plan.error)) {
            plan.ok = false;
            return plan;
        }

        // Gather ready candidates and compute effective priority with aging.
        std::vector<candidate> cands;
        cands.reserve(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            const server_spec_slot & s = slots[i];
            if (!s.is_ready) {
                continue;
            }
            if (s.kind == server_spec_slot_kind::PREFILL && s.pending_tokens == 0) {
                continue;
            }

            candidate c;
            c.input_idx = i;
            c.slot      = s;
            c.promoted  = (s.priority == server_spec_priority::BATCH &&
                           s.wait_ticks >= config.aging_promote_ticks);
            c.eff_priority = c.promoted ? server_spec_priority::INTERACTIVE : s.priority;

            if (s.kind == server_spec_slot_kind::SPEC_VERIFY) {
                c.eff_draft_req = (config.max_draft_len > 0 && s.draft_len > config.max_draft_len)
                                      ? config.max_draft_len
                                      : s.draft_len;
                c.req_tokens = 1LL + static_cast<int64_t>(c.eff_draft_req);
            } else if (s.kind == server_spec_slot_kind::DECODE) {
                c.eff_draft_req = 0;
                c.req_tokens    = 1LL;
            } else {
                const int64_t pending = static_cast<int64_t>(s.pending_tokens);
                c.req_tokens = (config.max_prefill_chunk > 0 && pending > static_cast<int64_t>(config.max_prefill_chunk))
                                   ? static_cast<int64_t>(config.max_prefill_chunk)
                                   : pending;
            }

            cands.push_back(c);
        }

        if (cands.empty()) {
            plan.ok = true;
            return plan;
        }

        std::sort(cands.begin(), cands.end(), candidate_precedes);

        // Admission pass:
        //   - Reserve tokens immediately for any PREFILL slot that outranks
        //     remaining decode/verify work (e.g., an aged batch prefill slot
        //     whose wait_ticks promoted it past fresh interactive arrivals).
        //   - Admit decode and speculative-verify slots with a 1-token base
        //     reservation each, then proportionally clamp draft budgets if
        //     total requested draft tokens exceed the remaining budget.
        //   - Fill any leftover budget with remaining prefill chunks.
        int64_t budget_left = static_cast<int64_t>(config.ubatch_budget);
        int32_t slots_left  = config.max_slots;

        std::vector<size_t> dv_indices;
        std::vector<size_t> trailing_prefill;
        dv_indices.reserve(cands.size());

        // Pre-scan to detect whether any decode/verify slot sits at or after a prefill slot.
        size_t last_dv_pos = 0;
        bool   any_dv      = false;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (cands[i].slot.kind != server_spec_slot_kind::PREFILL) {
                last_dv_pos = i;
                any_dv      = true;
            }
        }

        for (size_t i = 0; i < cands.size(); ++i) {
            candidate & c = cands[i];
            if (c.slot.kind == server_spec_slot_kind::PREFILL) {
                // Leading prefill slots (aged past fresh decode/verify) receive
                // a guaranteed chunk so anti-starvation holds strictly.
                if (c.promoted && (!any_dv || i < last_dv_pos)) {
                    if (slots_left > 0 && budget_left > 0) {
                        const int64_t grant = std::min(c.req_tokens, budget_left);
                        c.alloc_tokens = static_cast<int32_t>(grant);
                        c.scheduled    = (grant > 0);
                        budget_left -= grant;
                        --slots_left;
                    }
                } else {
                    trailing_prefill.push_back(i);
                }
                continue;
            }

            if (slots_left > 0 && budget_left > 0) {
                c.scheduled    = true;
                c.alloc_tokens = 1; // mandatory target/decode token
                c.alloc_draft  = 0;
                budget_left -= 1;
                --slots_left;
                dv_indices.push_back(i);
            }
        }

        // Allocate optional draft tokens across admitted SPEC_VERIFY slots.
        std::vector<size_t> critical_verify;
        std::vector<size_t> noncritical_verify;
        bool                has_unpromoted_batch_verify = false;

        for (size_t idx : dv_indices) {
            const candidate & c = cands[idx];
            if (c.slot.kind == server_spec_slot_kind::SPEC_VERIFY && c.eff_draft_req > 0) {
                if (c.slot.priority == server_spec_priority::BATCH && !c.promoted) {
                    has_unpromoted_batch_verify = true;
                }
            }
        }

        int64_t critical_req_sum    = 0;
        int64_t noncritical_req_sum = 0;

        for (size_t idx : dv_indices) {
            const candidate & c = cands[idx];
            if (c.slot.kind != server_spec_slot_kind::SPEC_VERIFY || c.eff_draft_req <= 0) {
                continue;
            }
            const bool is_crit = c.slot.is_critical ||
                                 (has_unpromoted_batch_verify &&
                                  c.eff_priority == server_spec_priority::INTERACTIVE);
            if (is_crit) {
                critical_verify.push_back(idx);
                critical_req_sum += static_cast<int64_t>(c.eff_draft_req);
            } else {
                noncritical_verify.push_back(idx);
                noncritical_req_sum += static_cast<int64_t>(c.eff_draft_req);
            }
        }

        const int64_t total_draft_req = critical_req_sum + noncritical_req_sum;
        if (budget_left > 0 && total_draft_req > 0) {
            if (total_draft_req <= budget_left) {
                for (size_t idx : critical_verify) {
                    cands[idx].alloc_draft = cands[idx].eff_draft_req;
                }
                for (size_t idx : noncritical_verify) {
                    cands[idx].alloc_draft = cands[idx].eff_draft_req;
                }
                budget_left -= total_draft_req;
            } else if (critical_req_sum >= budget_left) {
                // Critical slots alone saturate remaining budget; scale them
                // proportionally while non-critical verify slots keep 1 target token.
                allocate_draft_proportional(cands, critical_verify, budget_left);
                budget_left = 0;
            } else {
                for (size_t idx : critical_verify) {
                    cands[idx].alloc_draft = cands[idx].eff_draft_req;
                }
                const int64_t noncrit_budget = budget_left - critical_req_sum;
                allocate_draft_proportional(cands, noncritical_verify, noncrit_budget);
                budget_left = 0;
            }
        }

        for (size_t idx : dv_indices) {
            cands[idx].alloc_tokens = 1 + cands[idx].alloc_draft;
        }

        // Fill remaining slot and token budget with trailing prefill slots.
        for (size_t idx : trailing_prefill) {
            if (slots_left <= 0 || budget_left <= 0) {
                break;
            }
            candidate & c = cands[idx];
            const int64_t grant = std::min(c.req_tokens, budget_left);
            if (grant > 0) {
                c.alloc_tokens = static_cast<int32_t>(grant);
                c.scheduled    = true;
                budget_left -= grant;
                --slots_left;
            }
        }

        // Determine highest effective priority among scheduled slots and whether
        // any latency-sensitive decode/verify slot was scheduled.
        bool    any_dv_scheduled = false;
        int32_t max_sched_prio   = -1;
        for (const candidate & c : cands) {
            if (!c.scheduled) {
                continue;
            }
            const int32_t p = static_cast<int32_t>(c.eff_priority);
            if (p > max_sched_prio) {
                max_sched_prio = p;
            }
            if (c.slot.kind != server_spec_slot_kind::PREFILL) {
                any_dv_scheduled = true;
            }
        }

        // Collect scheduled entries separated by kind so SPEC_VERIFY slots can be
        // emitted in contiguous verify-length buckets.
        struct indexed_entry {
            size_t                  input_idx = 0;
            server_spec_batch_entry entry;
        };

        std::vector<indexed_entry> verify_entries;
        std::vector<server_spec_batch_entry> decode_entries;
        std::vector<server_spec_batch_entry> prefill_entries;

        for (const candidate & c : cands) {
            if (!c.scheduled) {
                plan.deferred_ids.push_back(c.slot.slot_id);
                const bool displaced_by_higher_prio =
                    static_cast<int32_t>(c.eff_priority) < max_sched_prio;
                const bool displaced_prefill_by_dv =
                    (c.slot.kind == server_spec_slot_kind::PREFILL && any_dv_scheduled);
                if (c.slot.was_running || displaced_by_higher_prio || displaced_prefill_by_dv) {
                    plan.preempted_ids.push_back(c.slot.slot_id);
                }
                continue;
            }

            server_spec_batch_entry e;
            e.slot_id          = c.slot.slot_id;
            e.kind             = c.slot.kind;
            e.priority         = c.slot.priority;
            e.eff_priority     = c.eff_priority;
            e.wait_ticks       = c.slot.wait_ticks;
            e.scheduled_tokens = c.alloc_tokens;
            e.promoted         = c.promoted;

            if (c.slot.kind == server_spec_slot_kind::SPEC_VERIFY) {
                e.requested_draft  = c.slot.draft_len;
                e.scheduled_draft  = c.alloc_draft;
                e.requested_tokens = static_cast<int32_t>(std::min<int64_t>(
                    1LL + static_cast<int64_t>(c.slot.draft_len),
                    static_cast<int64_t>(std::numeric_limits<int32_t>::max())));
                e.verify_bucket = bucket_for_verify_len(e.scheduled_tokens, config.verify_bucket_width);
                e.clamped       = (e.scheduled_draft < c.slot.draft_len);
                if (e.clamped) {
                    plan.clamped_draft_slots.push_back(e.slot_id);
                }
                verify_entries.push_back({ c.input_idx, e });
            } else if (c.slot.kind == server_spec_slot_kind::DECODE) {
                e.requested_tokens = 1;
                decode_entries.push_back(e);
            } else {
                e.requested_tokens = c.slot.pending_tokens;
                e.is_chunked       = (e.scheduled_tokens < c.slot.pending_tokens);
                prefill_entries.push_back(e);
            }
        }

        // Group SPEC_VERIFY entries by verify_bucket to eliminate pocket batches.
        // Rank buckets by (max eff_priority desc, max wait_ticks desc, bucket_id asc).
        struct bucket_meta {
            int32_t              bucket_id  = -1;
            server_spec_priority max_prio   = server_spec_priority::BATCH;
            int32_t              max_wait   = 0;
            std::vector<size_t>  entry_idxs;
        };

        std::vector<bucket_meta> buckets;
        for (size_t i = 0; i < verify_entries.size(); ++i) {
            const server_spec_batch_entry & e = verify_entries[i].entry;
            auto it = std::find_if(buckets.begin(), buckets.end(), [&](const bucket_meta & b) {
                return b.bucket_id == e.verify_bucket;
            });
            if (it == buckets.end()) {
                bucket_meta b;
                b.bucket_id = e.verify_bucket;
                b.max_prio  = e.eff_priority;
                b.max_wait  = e.wait_ticks;
                b.entry_idxs.push_back(i);
                buckets.push_back(std::move(b));
            } else {
                if (static_cast<int32_t>(e.eff_priority) > static_cast<int32_t>(it->max_prio)) {
                    it->max_prio = e.eff_priority;
                }
                if (e.wait_ticks > it->max_wait) {
                    it->max_wait = e.wait_ticks;
                }
                it->entry_idxs.push_back(i);
            }
        }

        std::sort(buckets.begin(), buckets.end(), [](const bucket_meta & a, const bucket_meta & b) {
            if (a.max_prio != b.max_prio) {
                return static_cast<int32_t>(a.max_prio) > static_cast<int32_t>(b.max_prio);
            }
            if (a.max_wait != b.max_wait) {
                return a.max_wait > b.max_wait;
            }
            return a.bucket_id < b.bucket_id;
        });

        // Compute FIFO baseline pocket-batch metrics on the exact same scheduled verify slots.
        std::vector<size_t> fifo_order(verify_entries.size());
        for (size_t i = 0; i < verify_entries.size(); ++i) {
            fifo_order[i] = i;
        }
        std::sort(fifo_order.begin(), fifo_order.end(), [&](size_t a, size_t b) {
            return verify_entries[a].input_idx < verify_entries[b].input_idx;
        });
        std::vector<const server_spec_batch_entry *> fifo_ptrs;
        fifo_ptrs.reserve(fifo_order.size());
        for (size_t idx : fifo_order) {
            fifo_ptrs.push_back(&verify_entries[idx].entry);
        }
        const run_stats fifo_stats = compute_verify_run_stats(fifo_ptrs);

        plan.entries.reserve(verify_entries.size() + decode_entries.size() + prefill_entries.size());
        std::vector<const server_spec_batch_entry *> grouped_ptrs;
        grouped_ptrs.reserve(verify_entries.size());

        // Emit grouped SPEC_VERIFY entries and build verify_groups metadata.
        for (bucket_meta & b : buckets) {
            std::sort(b.entry_idxs.begin(), b.entry_idxs.end(), [&](size_t a, size_t c) {
                const server_spec_batch_entry & ea = verify_entries[a].entry;
                const server_spec_batch_entry & ec = verify_entries[c].entry;
                if (ea.eff_priority != ec.eff_priority) {
                    return static_cast<int32_t>(ea.eff_priority) > static_cast<int32_t>(ec.eff_priority);
                }
                if (ea.wait_ticks != ec.wait_ticks) {
                    return ea.wait_ticks > ec.wait_ticks;
                }
                return ea.slot_id < ec.slot_id;
            });

            server_spec_verify_group g;
            g.bucket_id      = b.bucket_id;
            g.entry_offset   = plan.entries.size();
            g.entry_count    = b.entry_idxs.size();
            g.min_verify_len = std::numeric_limits<int32_t>::max();
            g.max_verify_len = 0;

            int64_t g_total = 0;
            for (size_t idx : b.entry_idxs) {
                const server_spec_batch_entry & e = verify_entries[idx].entry;
                plan.entries.push_back(e);
                g.slot_ids.push_back(e.slot_id);
                if (e.scheduled_tokens < g.min_verify_len) {
                    g.min_verify_len = e.scheduled_tokens;
                }
                if (e.scheduled_tokens > g.max_verify_len) {
                    g.max_verify_len = e.scheduled_tokens;
                }
                g_total += static_cast<int64_t>(e.scheduled_tokens);
                plan.verify_tokens_scheduled += e.scheduled_tokens;
            }
            g.total_tokens  = static_cast<int32_t>(g_total);
            g.padded_tokens = static_cast<int32_t>(
                static_cast<int64_t>(g.max_verify_len) * static_cast<int64_t>(g.entry_count));
            plan.verify_groups.push_back(std::move(g));
        }

        for (size_t i = 0; i < plan.entries.size(); ++i) {
            grouped_ptrs.push_back(&plan.entries[i]);
        }
        const run_stats grouped_stats = compute_verify_run_stats(grouped_ptrs);

        for (const server_spec_batch_entry & e : decode_entries) {
            plan.entries.push_back(e);
            plan.decode_tokens_scheduled += e.scheduled_tokens;
        }
        for (const server_spec_batch_entry & e : prefill_entries) {
            plan.entries.push_back(e);
            plan.prefill_tokens_scheduled += e.scheduled_tokens;
        }

        plan.slots_scheduled = static_cast<int32_t>(plan.entries.size());
        plan.tokens_scheduled = plan.verify_tokens_scheduled +
                                plan.decode_tokens_scheduled +
                                plan.prefill_tokens_scheduled;
        plan.utilization = static_cast<double>(plan.tokens_scheduled) /
                           static_cast<double>(config.ubatch_budget);

        plan.fifo_pocket_batches           = fifo_stats.runs;
        plan.grouped_pocket_batches        = grouped_stats.runs;
        plan.verify_padding_tokens_fifo    = fifo_stats.padding;
        plan.verify_padding_tokens_grouped = grouped_stats.padding;
        if (fifo_stats.runs > 0 && fifo_stats.runs > grouped_stats.runs) {
            plan.pocket_batch_savings_pct =
                100.0 * static_cast<double>(fifo_stats.runs - grouped_stats.runs) /
                static_cast<double>(fifo_stats.runs);
        } else {
            plan.pocket_batch_savings_pct = 0.0;
        }

        std::sort(plan.preempted_ids.begin(), plan.preempted_ids.end());
        std::sort(plan.deferred_ids.begin(), plan.deferred_ids.end());
        std::sort(plan.clamped_draft_slots.begin(), plan.clamped_draft_slots.end());

        plan.ok = true;
        return plan;
    }

    // SP-06: Post-draft multi-slot speculative verify batch grouping and ubatch-fit trimming.
    // Groups ready generating slots by aligned verify-length buckets (eliminating interleaved
    // pocket batches) and trims excess draft tokens proportionally when total verify tokens
    // would overflow ubatch_budget into a ragged second weight-load pass.
    struct post_draft_slot {
        int32_t slot_id   = -1;
        int32_t draft_len = 0;
    };

    struct post_draft_verify_plan {
        bool                 ok                    = false;
        std::vector<size_t>  ordered_indices;      // bijection of [0, slots.size())
        std::vector<int32_t> trimmed_draft_lens;   // aligned to original input index
        int32_t              verify_group_count    = 0;
        int32_t              tokens_before         = 0;
        int32_t              tokens_after          = 0;
        int32_t              tokens_trimmed        = 0;
        bool                 ubatch_split_avoided  = false;
    };

    post_draft_verify_plan plan_post_draft_verify_batch(
            const std::vector<post_draft_slot> & slots,
            int32_t                              ubatch_budget_override = 0) const {
        post_draft_verify_plan out;
        const size_t n = slots.size();
        if (n == 0) {
            out.ok = true;
            return out;
        }

        const int32_t budget = ubatch_budget_override > 0 ? ubatch_budget_override : config.ubatch_budget;
        const int32_t width  = std::max<int32_t>(1, config.verify_bucket_width);
        if (budget <= 0) {
            return out;
        }

        out.trimmed_draft_lens.resize(n, 0);
        int64_t total_before = 0;
        int64_t total_draft  = 0;
        for (size_t i = 0; i < n; ++i) {
            const int32_t d = std::max<int32_t>(0, slots[i].draft_len);
            out.trimmed_draft_lens[i] = d;
            total_before += 1 + static_cast<int64_t>(d);
            total_draft  += static_cast<int64_t>(d);
        }
        out.tokens_before = static_cast<int32_t>(
            std::min<int64_t>(total_before, std::numeric_limits<int32_t>::max()));

        // Trim only ragged overflow above the largest exact multiple of ubatch_budget
        // (0 < tail_rem <= ub / 2), eliminating a low-occupancy trailing ubatch weight load
        // without discarding a mostly-full ubatch of accepted draft tokens.
        const int64_t ub        = static_cast<int64_t>(budget);
        const int64_t ubatches  = total_before / ub;
        const int64_t tail_rem  = total_before % ub;
        const int64_t target_ub = ubatches * ub;
        if (total_before > ub &&
            tail_rem > 0 &&
            tail_rem <= (ub / 2) &&
            static_cast<int64_t>(n) <= target_ub &&
            total_draft > 0) {
            const int64_t avail_draft = target_ub - static_cast<int64_t>(n);
            int64_t assigned = 0;
            struct rem_slot {
                size_t  idx;
                int64_t rem;
                int32_t slot_id;
            };
            std::vector<rem_slot> rems;
            rems.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                const int64_t req = static_cast<int64_t>(out.trimmed_draft_lens[i]);
                if (req <= 0) {
                    continue;
                }
                int64_t rem = 0;
                int64_t share = server_spec_sched_detail::mul_div_rem_nonneg(req, avail_draft, total_draft, rem);
                if (share > req) {
                    share = req;
                    rem = 0;
                }
                out.trimmed_draft_lens[i] = static_cast<int32_t>(share);
                assigned += share;
                if (share < req) {
                    rems.push_back({ i, rem, slots[i].slot_id });
                }
            }
            int64_t leftover = avail_draft - assigned;
            if (leftover > 0 && !rems.empty()) {
                std::sort(rems.begin(), rems.end(), [](const rem_slot & a, const rem_slot & b) {
                    if (a.rem != b.rem) {
                        return a.rem > b.rem;
                    }
                    return a.slot_id < b.slot_id;
                });
                for (size_t k = 0; k < rems.size() && leftover > 0; ++k) {
                    out.trimmed_draft_lens[rems[k].idx] += 1;
                    --leftover;
                }
            }
        }

        int64_t total_after = 0;
        for (size_t i = 0; i < n; ++i) {
            total_after += 1 + static_cast<int64_t>(out.trimmed_draft_lens[i]);
        }
        out.tokens_after = static_cast<int32_t>(
            std::min<int64_t>(total_after, std::numeric_limits<int32_t>::max()));
        out.tokens_trimmed = std::max<int32_t>(0, out.tokens_before - out.tokens_after);
        const int64_t ubatches_before = (total_before + ub - 1) / ub;
        const int64_t ubatches_after  = (total_after + ub - 1) / ub;
        out.ubatch_split_avoided      = (ubatches_after < ubatches_before);

        // Group verify slots by aligned verify-length bucket (verify_len = 1 + draft_len).
        out.ordered_indices.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out.ordered_indices[i] = i;
        }
        auto bucket_of = [&](size_t idx) -> int32_t {
            const int32_t d = out.trimmed_draft_lens[idx];
            if (d <= 0) {
                return -1; // plain 1-token decode grouped together after spec-verify buckets
            }
            return d / width; // (1 + d - 1) / width
        };
        std::sort(out.ordered_indices.begin(), out.ordered_indices.end(), [&](size_t a, size_t b) {
            const int32_t ba = bucket_of(a);
            const int32_t bb = bucket_of(b);
            if (ba != bb) {
                return ba > bb; // spec-verify buckets (desc) before plain decode (-1)
            }
            if (out.trimmed_draft_lens[a] != out.trimmed_draft_lens[b]) {
                return out.trimmed_draft_lens[a] > out.trimmed_draft_lens[b];
            }
            return slots[a].slot_id < slots[b].slot_id;
        });

        int32_t prev_bucket = -2;
        for (size_t idx : out.ordered_indices) {
            const int32_t b = bucket_of(idx);
            if (b >= 0 && b != prev_bucket) {
                out.verify_group_count += 1;
                prev_bucket = b;
            }
        }

        out.ok = true;
        return out;
    }
};
