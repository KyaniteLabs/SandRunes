#include "server-spec-sched.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <unordered_set>
#include <vector>

namespace {

int g_checks   = 0;
int g_failures = 0;

void check_impl(bool cond, const char * expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

const server_spec_batch_entry * find_entry(const server_spec_batch_plan & plan, int32_t slot_id) {
    for (const auto & e : plan.entries) {
        if (e.slot_id == slot_id) {
            return &e;
        }
    }
    return nullptr;
}

bool contains_id(const std::vector<int32_t> & ids, int32_t slot_id) {
    return std::find(ids.begin(), ids.end(), slot_id) != ids.end();
}

void verify_plan_invariants(
        const server_spec_sched_config & cfg,
        const server_spec_batch_plan &   plan) {
    CHECK(plan.ok);
    CHECK(plan.error.empty());
    CHECK(plan.ubatch_budget == cfg.ubatch_budget);
    CHECK(plan.slots_scheduled == static_cast<int32_t>(plan.entries.size()));
    CHECK(plan.slots_scheduled <= cfg.max_slots);
    CHECK(plan.tokens_scheduled >= 0);
    CHECK(plan.tokens_scheduled <= cfg.ubatch_budget);
    CHECK(plan.utilization >= 0.0 && plan.utilization <= 1.0 + 1e-12);
    CHECK(plan.pocket_batch_savings_pct >= 0.0 && plan.pocket_batch_savings_pct <= 100.0 + 1e-12);
    CHECK(plan.grouped_pocket_batches <= plan.fifo_pocket_batches);

    int64_t sum_tokens  = 0;
    int64_t sum_verify  = 0;
    int64_t sum_decode  = 0;
    int64_t sum_prefill = 0;
    std::unordered_set<int32_t> seen_slots;

    for (const auto & e : plan.entries) {
        CHECK(seen_slots.insert(e.slot_id).second);
        CHECK(e.scheduled_tokens >= 1);
        sum_tokens += e.scheduled_tokens;
        if (e.kind == server_spec_slot_kind::SPEC_VERIFY) {
            sum_verify += e.scheduled_tokens;
            CHECK(e.scheduled_tokens == 1 + e.scheduled_draft);
            CHECK(e.scheduled_draft >= 0);
            CHECK(e.scheduled_draft <= e.requested_draft);
            CHECK(e.verify_bucket == server_spec_batch_scheduler::bucket_for_verify_len(
                e.scheduled_tokens, cfg.verify_bucket_width));
            CHECK(e.clamped == (e.scheduled_draft < e.requested_draft));
        } else if (e.kind == server_spec_slot_kind::DECODE) {
            sum_decode += e.scheduled_tokens;
            CHECK(e.scheduled_tokens == 1);
            CHECK(e.verify_bucket == -1);
        } else {
            sum_prefill += e.scheduled_tokens;
            CHECK(e.scheduled_tokens <= e.requested_tokens);
            CHECK(e.verify_bucket == -1);
        }
    }

    CHECK(sum_tokens == plan.tokens_scheduled);
    CHECK(sum_verify == plan.verify_tokens_scheduled);
    CHECK(sum_decode == plan.decode_tokens_scheduled);
    CHECK(sum_prefill == plan.prefill_tokens_scheduled);

    // Every verify group must be a contiguous uniform-bucket slice in plan.entries.
    size_t verify_total_in_groups = 0;
    for (const auto & g : plan.verify_groups) {
        CHECK(g.entry_count == g.slot_ids.size());
        CHECK(g.entry_count > 0);
        CHECK(g.entry_offset + g.entry_count <= plan.entries.size());
        int64_t g_sum = 0;
        for (size_t i = 0; i < g.entry_count; ++i) {
            const auto & e = plan.entries[g.entry_offset + i];
            CHECK(e.kind == server_spec_slot_kind::SPEC_VERIFY);
            CHECK(e.verify_bucket == g.bucket_id);
            CHECK(e.slot_id == g.slot_ids[i]);
            g_sum += e.scheduled_tokens;
        }
        CHECK(g_sum == g.total_tokens);
        CHECK(g.padded_tokens >= g.total_tokens);
        verify_total_in_groups += g.entry_count;
    }
    CHECK(plan.grouped_pocket_batches == static_cast<int32_t>(plan.verify_groups.size()));

    size_t verify_count = 0;
    for (const auto & e : plan.entries) {
        if (e.kind == server_spec_slot_kind::SPEC_VERIFY) {
            ++verify_count;
        }
    }
    CHECK(verify_total_in_groups == verify_count);

    // Sorted unique reporting lists.
    CHECK(std::is_sorted(plan.preempted_ids.begin(), plan.preempted_ids.end()));
    CHECK(std::is_sorted(plan.deferred_ids.begin(), plan.deferred_ids.end()));
    CHECK(std::is_sorted(plan.clamped_draft_slots.begin(), plan.clamped_draft_slots.end()));
}

void test_draft_length_grouping_eliminates_pocket_batches() {
    server_spec_sched_config cfg;
    cfg.ubatch_budget       = 64;
    cfg.max_slots           = 16;
    cfg.verify_bucket_width = 2;

    server_spec_batch_scheduler sched(cfg);

    // Alternating short (verify=2) and long (verify=8..9) speculative requests:
    // naive FIFO produces 8 pocket batches of size 1.
    std::vector<server_spec_slot> slots;
    const int32_t drafts[] = { 1, 7, 1, 8, 1, 7, 2, 8 };
    for (int32_t i = 0; i < 8; ++i) {
        server_spec_slot s;
        s.slot_id  = i;
        s.kind     = server_spec_slot_kind::SPEC_VERIFY;
        s.priority = server_spec_priority::INTERACTIVE;
        s.draft_len = drafts[i];
        slots.push_back(s);
    }

    const auto plan = sched.schedule(slots);
    verify_plan_invariants(cfg, plan);

    // Bucket width 2 merges {2,3} into bucket 1? Wait:
    // verify_len = draft+1: {2,2,2,3} -> buckets 0 (len 2) and 1 (len 3);
    // {8,8,9,9} -> buckets 3 (len 8) and 4 (len 9).
    // Still drops strictly below FIFO's 8 pocket batches.
    CHECK(plan.fifo_pocket_batches == 8);
    CHECK(plan.grouped_pocket_batches == 4);
    CHECK(plan.pocket_batch_savings_pct >= 50.0 - 1e-9);
    CHECK(plan.clamped_draft_slots.empty());
    CHECK(plan.preempted_ids.empty());
    CHECK(plan.tokens_scheduled == 43);

    // Adjacent verify lengths merge inside bucket width 2: {3,4} -> bucket 1, {7,8} -> bucket 3.
    std::vector<server_spec_slot> near_bucket;
    const int32_t near_drafts[] = { 2, 6, 3, 7, 2, 6 };
    for (int32_t i = 0; i < 6; ++i) {
        server_spec_slot s;
        s.slot_id   = i;
        s.kind      = server_spec_slot_kind::SPEC_VERIFY;
        s.priority  = server_spec_priority::BATCH;
        s.draft_len = near_drafts[i];
        near_bucket.push_back(s);
    }
    const auto pn = sched.schedule(near_bucket);
    verify_plan_invariants(cfg, pn);
    CHECK(pn.fifo_pocket_batches == 6);
    CHECK(pn.grouped_pocket_batches == 2);
    CHECK(pn.verify_groups[0].min_verify_len == 3 && pn.verify_groups[0].max_verify_len == 4);
    CHECK(pn.verify_groups[1].min_verify_len == 7 && pn.verify_groups[1].max_verify_len == 8);

    // Exact 2-bucket alternating case: verify=2 (draft=1) vs verify=8 (draft=7).
    std::vector<server_spec_slot> two_bucket;
    for (int32_t i = 0; i < 6; ++i) {
        server_spec_slot s;
        s.slot_id   = i;
        s.kind      = server_spec_slot_kind::SPEC_VERIFY;
        s.priority  = server_spec_priority::BATCH;
        s.draft_len = (i % 2 == 0) ? 1 : 7;
        two_bucket.push_back(s);
    }

    const auto p2 = sched.schedule(two_bucket);
    verify_plan_invariants(cfg, p2);
    CHECK(p2.fifo_pocket_batches == 6);
    CHECK(p2.grouped_pocket_batches == 2);
    CHECK(std::fabs(p2.pocket_batch_savings_pct - (400.0 / 6.0)) < 1e-6);
    CHECK(p2.verify_groups[0].entry_count == 3);
    CHECK(p2.verify_groups[1].entry_count == 3);
    CHECK(p2.verify_groups[0].slot_ids == (std::vector<int32_t>{ 0, 2, 4 }));
    CHECK(p2.verify_groups[1].slot_ids == (std::vector<int32_t>{ 1, 3, 5 }));
}

void test_interactive_preemption_and_aging_anti_starvation() {
    server_spec_sched_config cfg;
    cfg.ubatch_budget       = 8;
    cfg.max_slots           = 8;
    cfg.verify_bucket_width = 2;
    cfg.aging_promote_ticks = 4;
    cfg.max_prefill_chunk   = 4;

    server_spec_batch_scheduler sched(cfg);

    // Case 1: Interactive decode/verify preempts unaged background prefill.
    {
        server_spec_slot prefill;
        prefill.slot_id        = 10;
        prefill.kind           = server_spec_slot_kind::PREFILL;
        prefill.priority       = server_spec_priority::BATCH;
        prefill.pending_tokens = 16;
        prefill.wait_ticks     = 0;
        prefill.was_running    = true;

        server_spec_slot iv1;
        iv1.slot_id   = 1;
        iv1.kind      = server_spec_slot_kind::SPEC_VERIFY;
        iv1.priority  = server_spec_priority::INTERACTIVE;
        iv1.draft_len = 3; // 4 tokens

        server_spec_slot iv2;
        iv2.slot_id   = 2;
        iv2.kind      = server_spec_slot_kind::SPEC_VERIFY;
        iv2.priority  = server_spec_priority::INTERACTIVE;
        iv2.draft_len = 3; // 4 tokens

        const auto plan = sched.schedule({ prefill, iv1, iv2 });
        verify_plan_invariants(cfg, plan);
        CHECK(find_entry(plan, 1) != nullptr);
        CHECK(find_entry(plan, 2) != nullptr);
        CHECK(find_entry(plan, 10) == nullptr);
        CHECK(contains_id(plan.preempted_ids, 10));
        CHECK(contains_id(plan.deferred_ids, 10));
        CHECK(plan.tokens_scheduled == 8);
    }

    // Case 2: Aging simulation under sustained interactive flood guarantees
    // the batch prefill slot completes without starving indefinitely.
    {
        server_spec_slot batch_prefill;
        batch_prefill.slot_id        = 99;
        batch_prefill.kind           = server_spec_slot_kind::PREFILL;
        batch_prefill.priority       = server_spec_priority::BATCH;
        batch_prefill.pending_tokens = 8;
        batch_prefill.wait_ticks     = 0;

        int32_t max_consecutive_wait = 0;
        int32_t steps = 0;
        while (batch_prefill.pending_tokens > 0 && steps < 20) {
            server_spec_slot iv1;
            iv1.slot_id   = 1;
            iv1.kind      = server_spec_slot_kind::SPEC_VERIFY;
            iv1.priority  = server_spec_priority::INTERACTIVE;
            iv1.draft_len = 3;

            server_spec_slot iv2;
            iv2.slot_id   = 2;
            iv2.kind      = server_spec_slot_kind::SPEC_VERIFY;
            iv2.priority  = server_spec_priority::INTERACTIVE;
            iv2.draft_len = 3;

            const auto plan = sched.schedule({ batch_prefill, iv1, iv2 });
            verify_plan_invariants(cfg, plan);

            const auto * bp = find_entry(plan, 99);
            if (bp != nullptr) {
                CHECK(bp->promoted);
                batch_prefill.pending_tokens -= bp->scheduled_tokens;
                batch_prefill.wait_ticks = 0;
                // Interactive slots still share the remaining budget (clamped cleanly).
                CHECK(find_entry(plan, 1) != nullptr);
                CHECK(find_entry(plan, 2) != nullptr);
            } else {
                batch_prefill.wait_ticks += 1;
                if (batch_prefill.wait_ticks > max_consecutive_wait) {
                    max_consecutive_wait = batch_prefill.wait_ticks;
                }
            }
            ++steps;
        }

        CHECK(batch_prefill.pending_tokens == 0);
        CHECK(max_consecutive_wait == cfg.aging_promote_ticks);
        CHECK(steps == 10); // 2 chunks of 4 tokens, each promoted after 4 wait ticks
    }

    // Case 3: Tie-breaking by (priority, wait_ticks, slot_id).
    {
        server_spec_sched_config tight = cfg;
        tight.ubatch_budget = 2;
        tight.max_slots     = 2;
        server_spec_batch_scheduler tight_sched(tight);

        server_spec_slot a{ 7, server_spec_slot_kind::DECODE, server_spec_priority::BATCH, 0, 0, 2, true, false, false };
        server_spec_slot b{ 3, server_spec_slot_kind::DECODE, server_spec_priority::BATCH, 0, 0, 2, true, false, false };
        server_spec_slot c{ 5, server_spec_slot_kind::DECODE, server_spec_priority::BATCH, 0, 0, 1, true, false, false };

        const auto plan = tight_sched.schedule({ a, b, c });
        verify_plan_invariants(tight, plan);
        CHECK(plan.entries.size() == 2);
        CHECK(plan.entries[0].slot_id == 3);
        CHECK(plan.entries[1].slot_id == 7);
        CHECK(plan.deferred_ids == (std::vector<int32_t>{ 5 }));
        CHECK(plan.preempted_ids.empty());
    }
}

void test_adaptive_draft_budget_clamping_under_saturation() {
    server_spec_sched_config cfg;
    cfg.ubatch_budget       = 12;
    cfg.max_slots           = 8;
    cfg.verify_bucket_width = 2;

    server_spec_batch_scheduler sched(cfg);

    // 4 non-critical verify slots requesting draft=5 (24 tokens total > budget 12).
    // Mandatory target tokens = 4, leaving 8 draft tokens -> 2 each (verify=3).
    {
        std::vector<server_spec_slot> slots;
        for (int32_t i = 0; i < 4; ++i) {
            server_spec_slot s;
            s.slot_id   = i;
            s.kind      = server_spec_slot_kind::SPEC_VERIFY;
            s.priority  = server_spec_priority::BATCH;
            s.draft_len = 5;
            slots.push_back(s);
        }

        const auto plan = sched.schedule(slots);
        verify_plan_invariants(cfg, plan);
        CHECK(plan.slots_scheduled == 4);
        CHECK(plan.tokens_scheduled == 12);
        CHECK(plan.clamped_draft_slots == (std::vector<int32_t>{ 0, 1, 2, 3 }));
        for (const auto & e : plan.entries) {
            CHECK(e.scheduled_draft == 2);
            CHECK(e.scheduled_tokens == 3);
        }
    }

    // Critical slot protects its draft budget while non-critical slots scale down.
    {
        server_spec_slot crit;
        crit.slot_id     = 1;
        crit.kind        = server_spec_slot_kind::SPEC_VERIFY;
        crit.priority    = server_spec_priority::INTERACTIVE;
        crit.draft_len   = 5; // wants 6 tokens
        crit.is_critical = true;

        server_spec_slot b1;
        b1.slot_id   = 2;
        b1.kind      = server_spec_slot_kind::SPEC_VERIFY;
        b1.priority  = server_spec_priority::BATCH;
        b1.draft_len = 6;

        server_spec_slot b2;
        b2.slot_id   = 3;
        b2.kind      = server_spec_slot_kind::SPEC_VERIFY;
        b2.priority  = server_spec_priority::BATCH;
        b2.draft_len = 2;

        // Mandatory base = 3 tokens, remaining = 9.
        // Critical keeps all 5 draft tokens -> 4 left split proportionally 6:2 -> 3 and 1.
        const auto plan = sched.schedule({ b1, b2, crit });
        verify_plan_invariants(cfg, plan);
        CHECK(plan.tokens_scheduled == 12);
        CHECK(plan.slots_scheduled == 3);
        CHECK(find_entry(plan, 1)->scheduled_draft == 5);
        CHECK(find_entry(plan, 2)->scheduled_draft == 3);
        CHECK(find_entry(plan, 3)->scheduled_draft == 1);
        CHECK(plan.clamped_draft_slots == (std::vector<int32_t>{ 2, 3 }));
    }

    // Extreme saturation: ubatch_budget == number of slots -> every slot still
    // receives 1 target verify token rather than dropping slots.
    {
        server_spec_sched_config tiny = cfg;
        tiny.ubatch_budget = 4;
        server_spec_batch_scheduler tiny_sched(tiny);

        std::vector<server_spec_slot> slots;
        for (int32_t i = 0; i < 4; ++i) {
            slots.push_back({ i, server_spec_slot_kind::SPEC_VERIFY, server_spec_priority::BATCH, 0, 10, 0, true, false, false });
        }
        const auto plan = tiny_sched.schedule(slots);
        verify_plan_invariants(tiny, plan);
        CHECK(plan.slots_scheduled == 4);
        CHECK(plan.tokens_scheduled == 4);
        for (const auto & e : plan.entries) {
            CHECK(e.scheduled_tokens == 1);
            CHECK(e.scheduled_draft == 0);
            CHECK(e.clamped);
        }
    }

    // Large draft_len near INT32_MAX must not overflow proportional math.
    {
        server_spec_sched_config large_cfg = cfg;
        large_cfg.ubatch_budget = 10;
        server_spec_batch_scheduler large_sched(large_cfg);

        const int32_t big = std::numeric_limits<int32_t>::max();
        std::vector<server_spec_slot> slots = {
            { 1, server_spec_slot_kind::SPEC_VERIFY, server_spec_priority::BATCH, 0, big, 0, true, false, false },
            { 2, server_spec_slot_kind::SPEC_VERIFY, server_spec_priority::BATCH, 0, big, 0, true, false, false },
        };
        const auto plan = large_sched.schedule(slots);
        verify_plan_invariants(large_cfg, plan);
        CHECK(plan.tokens_scheduled == 10);
        CHECK(find_entry(plan, 1)->scheduled_draft == 4);
        CHECK(find_entry(plan, 2)->scheduled_draft == 4);
    }
}

void test_invalid_inputs_fail_closed_and_determinism() {
    server_spec_sched_config good;
    good.ubatch_budget = 32;
    good.max_slots     = 8;

    // Invalid configs.
    for (int32_t bad_budget : { 0, -1, -100, std::numeric_limits<int32_t>::min() }) {
        server_spec_sched_config cfg = good;
        cfg.ubatch_budget = bad_budget;
        const auto plan = server_spec_batch_scheduler(cfg).schedule({});
        CHECK(!plan.ok);
        CHECK(!plan.error.empty());
        CHECK(plan.entries.empty());
        CHECK(plan.tokens_scheduled == 0);
    }
    {
        server_spec_sched_config cfg = good;
        cfg.max_slots = 0;
        CHECK(!server_spec_batch_scheduler(cfg).schedule({}).ok);
    }
    {
        server_spec_sched_config cfg = good;
        cfg.verify_bucket_width = 0;
        CHECK(!server_spec_batch_scheduler(cfg).schedule({}).ok);
    }
    {
        server_spec_sched_config cfg = good;
        cfg.aging_promote_ticks = 0;
        CHECK(!server_spec_batch_scheduler(cfg).schedule({}).ok);
    }
    {
        server_spec_sched_config cfg = good;
        cfg.max_prefill_chunk = -1;
        CHECK(!server_spec_batch_scheduler(cfg).schedule({}).ok);
    }
    {
        server_spec_sched_config cfg = good;
        cfg.max_draft_len = -1;
        CHECK(!server_spec_batch_scheduler(cfg).schedule({}).ok);
    }

    // Invalid slots.
    server_spec_batch_scheduler sched(good);
    {
        server_spec_slot neg_draft{ 1, server_spec_slot_kind::SPEC_VERIFY, server_spec_priority::BATCH, 0, -1, 0, true, false, false };
        const auto plan = sched.schedule({ neg_draft });
        CHECK(!plan.ok);
        CHECK(!plan.error.empty());
    }
    {
        server_spec_slot neg_id{ -5, server_spec_slot_kind::DECODE, server_spec_priority::BATCH, 0, 0, 0, true, false, false };
        CHECK(!sched.schedule({ neg_id }).ok);
    }
    {
        server_spec_slot dup1{ 4, server_spec_slot_kind::DECODE, server_spec_priority::BATCH, 0, 0, 0, true, false, false };
        server_spec_slot dup2{ 4, server_spec_slot_kind::SPEC_VERIFY, server_spec_priority::INTERACTIVE, 0, 2, 0, true, false, false };
        CHECK(!sched.schedule({ dup1, dup2 }).ok);
    }
    {
        server_spec_slot neg_pending{ 1, server_spec_slot_kind::PREFILL, server_spec_priority::BATCH, -3, 0, 0, true, false, false };
        CHECK(!sched.schedule({ neg_pending }).ok);
    }
    {
        server_spec_slot neg_wait{ 1, server_spec_slot_kind::DECODE, server_spec_priority::BATCH, 0, 0, -1, true, false, false };
        CHECK(!sched.schedule({ neg_wait }).ok);
    }

    // Determinism across repeated runs and input permutations.
    std::vector<server_spec_slot> base = {
        { 12, server_spec_slot_kind::SPEC_VERIFY, server_spec_priority::BATCH,       0,  4, 1, true, false, false },
        {  3, server_spec_slot_kind::SPEC_VERIFY, server_spec_priority::INTERACTIVE, 0,  6, 0, true, false, false },
        {  7, server_spec_slot_kind::DECODE,      server_spec_priority::BATCH,       0,  0, 3, true, false, false },
        {  9, server_spec_slot_kind::PREFILL,     server_spec_priority::BATCH,      20,  0, 2, true, false, true  },
        {  1, server_spec_slot_kind::SPEC_VERIFY, server_spec_priority::BATCH,       0,  1, 1, true, false, false },
        { 15, server_spec_slot_kind::SPEC_VERIFY, server_spec_priority::INTERACTIVE, 0,  2, 0, true, true,  false },
    };

    const auto ref = sched.schedule(base);
    verify_plan_invariants(good, ref);

    std::vector<server_spec_slot> reversed(base.rbegin(), base.rend());
    const auto alt = sched.schedule(reversed);
    verify_plan_invariants(good, alt);

    CHECK(ref.tokens_scheduled == alt.tokens_scheduled);
    CHECK(ref.slots_scheduled == alt.slots_scheduled);
    CHECK(ref.entries.size() == alt.entries.size());
    for (size_t i = 0; i < ref.entries.size(); ++i) {
        CHECK(ref.entries[i].slot_id == alt.entries[i].slot_id);
        CHECK(ref.entries[i].scheduled_tokens == alt.entries[i].scheduled_tokens);
        CHECK(ref.entries[i].scheduled_draft == alt.entries[i].scheduled_draft);
    }
    CHECK(ref.preempted_ids == alt.preempted_ids);
    CHECK(ref.deferred_ids == alt.deferred_ids);
    CHECK(ref.clamped_draft_slots == alt.clamped_draft_slots);
}

void test_randomized_mixed_workloads() {
    std::mt19937 rng(20261220u);
    std::uniform_int_distribution<int32_t> budget_dist(1, 128);
    std::uniform_int_distribution<int32_t> max_slots_dist(1, 24);
    std::uniform_int_distribution<int32_t> bucket_w_dist(1, 6);
    std::uniform_int_distribution<int32_t> aging_dist(1, 16);
    std::uniform_int_distribution<int32_t> chunk_dist(0, 32);
    std::uniform_int_distribution<int32_t> max_draft_dist(0, 16);
    std::uniform_int_distribution<int32_t> n_slots_dist(0, 30);
    std::uniform_int_distribution<int32_t> kind_dist(0, 2);
    std::uniform_int_distribution<int32_t> prio_dist(0, 1);
    std::uniform_int_distribution<int32_t> pending_dist(0, 64);
    std::uniform_int_distribution<int32_t> draft_dist(0, 20);
    std::uniform_int_distribution<int32_t> wait_dist(0, 20);
    std::uniform_int_distribution<int32_t> bool_dist(0, 1);

    for (int iter = 0; iter < 2000; ++iter) {
        server_spec_sched_config cfg;
        cfg.ubatch_budget       = budget_dist(rng);
        cfg.max_slots           = max_slots_dist(rng);
        cfg.verify_bucket_width = bucket_w_dist(rng);
        cfg.aging_promote_ticks = aging_dist(rng);
        cfg.max_prefill_chunk   = chunk_dist(rng);
        cfg.max_draft_len       = max_draft_dist(rng);

        const int32_t n_slots = n_slots_dist(rng);
        std::vector<server_spec_slot> slots;
        slots.reserve(static_cast<size_t>(n_slots));

        for (int32_t i = 0; i < n_slots; ++i) {
            server_spec_slot s;
            s.slot_id        = i * 3 + 1;
            s.kind           = static_cast<server_spec_slot_kind>(kind_dist(rng));
            s.priority       = static_cast<server_spec_priority>(prio_dist(rng));
            s.pending_tokens = (s.kind == server_spec_slot_kind::PREFILL) ? pending_dist(rng) : 0;
            s.draft_len      = (s.kind == server_spec_slot_kind::SPEC_VERIFY) ? draft_dist(rng) : 0;
            s.wait_ticks     = wait_dist(rng);
            s.is_ready       = (bool_dist(rng) == 1 || i % 3 != 0);
            s.is_critical    = (bool_dist(rng) == 1 && i % 4 == 0);
            s.was_running    = (bool_dist(rng) == 1);
            slots.push_back(s);
        }

        const auto plan = server_spec_batch_scheduler(cfg).schedule(slots);
        verify_plan_invariants(cfg, plan);
    }
}

void test_sp06_post_draft_verify_batch_grouping_and_ubatch_fit() {
    server_spec_sched_config cfg;
    cfg.ubatch_budget       = 32;
    cfg.max_slots           = 8;
    cfg.verify_bucket_width = 2;
    server_spec_batch_scheduler sched(cfg);

    // 4 slots drafting 10 tokens each = 44 tokens at ub=32 (tail_rem=12 <= 16) -> trimmed to 32 (4 * (1 + 7)).
    const std::vector<server_spec_batch_scheduler::post_draft_slot> sat_slots = {
        { 0, 10 }, { 1, 10 }, { 2, 10 }, { 3, 10 }
    };
    const auto p1 = sched.plan_post_draft_verify_batch(sat_slots, 32);
    CHECK(p1.ok);
    CHECK(p1.tokens_before == 44);
    CHECK(p1.tokens_after == 32);
    CHECK(p1.tokens_trimmed == 12);
    CHECK(p1.ubatch_split_avoided);
    CHECK(p1.ordered_indices.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(p1.trimmed_draft_lens[i] == 7);
    }

    // Multi-ubatch ragged tail: 4 slots drafting 16 tokens each = 68 tokens at ub=32 (2*32 + 4) -> trimmed to 64 (not 32!).
    const std::vector<server_spec_batch_scheduler::post_draft_slot> multi_ub = {
        { 0, 16 }, { 1, 16 }, { 2, 16 }, { 3, 16 }
    };
    const auto p_multi = sched.plan_post_draft_verify_batch(multi_ub, 32);
    CHECK(p_multi.ok);
    CHECK(p_multi.tokens_before == 68);
    CHECK(p_multi.tokens_after == 64);
    CHECK(p_multi.tokens_trimmed == 4);
    CHECK(p_multi.ubatch_split_avoided);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(p_multi.trimmed_draft_lens[i] == 15);
    }

    // Mostly-full trailing ubatch (60 tokens at ub=32 -> tail_rem=28 > 16): preserved untouched.
    const std::vector<server_spec_batch_scheduler::post_draft_slot> full_tail = {
        { 0, 14 }, { 1, 14 }, { 2, 14 }, { 3, 14 }
    };
    const auto p_full = sched.plan_post_draft_verify_batch(full_tail, 32);
    CHECK(p_full.ok);
    CHECK(p_full.tokens_before == 60);
    CHECK(p_full.tokens_after == 60);
    CHECK(p_full.tokens_trimmed == 0);
    CHECK(!p_full.ubatch_split_avoided);

    // Interleaved lengths [0, 8, 1, 7, 0, 8] -> grouped contiguously by verify bucket ahead of plain decode.
    const std::vector<server_spec_batch_scheduler::post_draft_slot> mixed = {
        { 10, 0 }, { 11, 8 }, { 12, 1 }, { 13, 7 }, { 14, 0 }, { 15, 8 }
    };
    const auto p2 = sched.plan_post_draft_verify_batch(mixed, 64);
    CHECK(p2.ok);
    CHECK(!p2.ubatch_split_avoided);
    CHECK(p2.tokens_before == 30 && p2.tokens_after == 30);
    // Expected order: bucket 4 (8, 8) -> bucket 3 (7) -> bucket 0 (1) -> plain decode (0, 0)
    CHECK(p2.ordered_indices.size() == 6);
    CHECK(mixed[p2.ordered_indices[0]].draft_len == 8);
    CHECK(mixed[p2.ordered_indices[1]].draft_len == 8);
    CHECK(mixed[p2.ordered_indices[2]].draft_len == 7);
    CHECK(mixed[p2.ordered_indices[3]].draft_len == 1);
    CHECK(mixed[p2.ordered_indices[4]].draft_len == 0);
    CHECK(mixed[p2.ordered_indices[5]].draft_len == 0);

    // 500-case randomized fuzz verifying bijection, ragged-tail ubatch invariant, monotonicity, and non-negativity.
    std::mt19937 rng(0x5B06BEEFu);
    for (int iter = 0; iter < 500; ++iter) {
        const size_t n = 1u + (rng() % 12u);
        const int32_t ub = static_cast<int32_t>(n + (rng() % 48u));
        std::vector<server_spec_batch_scheduler::post_draft_slot> fslots(n);
        for (size_t i = 0; i < n; ++i) {
            fslots[i] = { static_cast<int32_t>(i * 2), static_cast<int32_t>(rng() % 16u) };
        }
        const auto fp = sched.plan_post_draft_verify_batch(fslots, ub);
        CHECK(fp.ok);
        CHECK(fp.ordered_indices.size() == n);
        CHECK(fp.tokens_after <= fp.tokens_before);
        if (fp.ubatch_split_avoided) {
            CHECK(fp.tokens_after % ub == 0);
            CHECK(fp.tokens_trimmed > 0 && fp.tokens_trimmed <= ub / 2);
        }
        std::vector<bool> seen(n, false);
        int32_t sum_tok = 0;
        for (size_t idx : fp.ordered_indices) {
            CHECK(idx < n && !seen[idx]);
            seen[idx] = true;
            CHECK(fp.trimmed_draft_lens[idx] >= 0 && fp.trimmed_draft_lens[idx] <= fslots[idx].draft_len);
            sum_tok += 1 + fp.trimmed_draft_lens[idx];
        }
        CHECK(sum_tok == fp.tokens_after);
    }
}

} // namespace

int main() {
    test_draft_length_grouping_eliminates_pocket_batches();
    test_interactive_preemption_and_aging_anti_starvation();
    test_adaptive_draft_budget_clamping_under_saturation();
    test_invalid_inputs_fail_closed_and_determinism();
    test_randomized_mixed_workloads();
    test_sp06_post_draft_verify_batch_grouping_and_ubatch_fit();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", g_failures, g_checks);
        return 1;
    }

    std::printf("PASS: test-server-spec-sched (%d checks, 2000 randomized workloads)\n", g_checks);
    return 0;
}
