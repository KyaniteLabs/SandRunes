#include "../tools/server/server-kv-evict.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace server_kv_evict;

int g_checks = 0;
int g_fails  = 0;

void check_impl(bool cond, const char * expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_fails;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

bool contains_id(const std::vector<int64_t> & ids, int64_t target) {
    return std::binary_search(ids.begin(), ids.end(), target);
}

void test_unconditional_protection_zero_scores() {
    kv_eviction_config cfg;
    cfg.block_size              = 16;
    cfg.budget_blocks           = 12;
    cfg.n_sink_blocks           = 3;
    cfg.n_recent_blocks         = 4;
    cfg.decay                   = 0.90;
    cfg.min_retained_mass_ratio = 0.95;
    cfg.allow_lossy             = false;
    cfg.allow_rope_shift        = true;

    kv_eviction_planner planner(cfg);
    CHECK(planner.has_valid_config());

    for (int64_t i = 0; i < 40; ++i) {
        const bool pin = (i == 10 || i == 21);
        CHECK(planner.register_block(i, pin, 0.0) == status_code::OK);
    }

    const kv_eviction_plan plan = planner.plan();
    CHECK(plan.ok());
    CHECK(plan.eviction_performed);
    CHECK(plan.total_blocks_before == 40);
    CHECK(plan.total_blocks_after == 12);
    CHECK(plan.total_tokens_before == 640);
    CHECK(plan.total_tokens_after == 192);
    CHECK(plan.protected_blocks == 9); // 3 sink + 4 recent + 2 pinned
    CHECK(plan.landmark_block_ids.size() == 3);
    CHECK(plan.retained_attention_mass_ratio == 1.0);
    CHECK(!plan.lossy_override_used);

    // Sink blocks 0, 1, 2
    for (int64_t s = 0; s < 3; ++s) {
        CHECK(contains_id(plan.keep_block_ids, s));
        CHECK(contains_id(plan.sink_block_ids, s));
    }
    // Recent blocks 36, 37, 38, 39
    for (int64_t r = 36; r < 40; ++r) {
        CHECK(contains_id(plan.keep_block_ids, r));
        CHECK(contains_id(plan.recent_block_ids, r));
    }
    // Pinned needle blocks 10, 21
    CHECK(contains_id(plan.keep_block_ids, 10));
    CHECK(contains_id(plan.keep_block_ids, 21));
    CHECK(contains_id(plan.pinned_block_ids, 10));
    CHECK(contains_id(plan.pinned_block_ids, 21));

    // Deterministic tie-breaking: lowest unprotected block_ids (3, 4, 5) win.
    CHECK(plan.landmark_block_ids.size() == 3);
    CHECK(plan.landmark_block_ids[0] == 3);
    CHECK(plan.landmark_block_ids[1] == 4);
    CHECK(plan.landmark_block_ids[2] == 5);

    std::string err;
    CHECK(verify_eviction_invariants(plan, planner.snapshot_blocks(), cfg, &err));

    // Check compaction map positions.
    CHECK(plan.compaction_map.size() == 12);
    CHECK(plan.compaction_map[0].src_block_id == 0);
    CHECK(plan.compaction_map[0].dst_block_slot == 0);
    CHECK(plan.compaction_map[0].logical_pos_beg == 0);
    CHECK(plan.compaction_map[0].position_delta == 0);
    CHECK(plan.compaction_map[11].src_block_id == 39);
    CHECK(plan.compaction_map[11].dst_block_slot == 11);
    CHECK(plan.compaction_map[11].logical_pos_beg == 11 * 16);
    CHECK(plan.compaction_map[11].position_delta == 28);

    CHECK(planner.apply_plan(plan, &err) == status_code::OK);
    CHECK(planner.size() == 12);
}

void test_64k_planted_landmark_recall() {
    // 64K context: 1024 blocks * 64 tokens = 65536 tokens -> 256 budget = 4.0x reduction.
    kv_eviction_config cfg;
    cfg.block_size              = 64;
    cfg.budget_blocks           = 256;
    cfg.n_sink_blocks           = 4;
    cfg.n_recent_blocks         = 32;
    cfg.decay                   = 0.98;
    cfg.min_retained_mass_ratio = 0.90;
    cfg.allow_lossy             = false;
    cfg.allow_rope_shift        = true;

    kv_eviction_planner planner(cfg);
    for (int64_t i = 0; i < 1024; ++i) {
        CHECK(planner.register_block(i, false, 0.0) == status_code::OK);
    }

    // Plant 200 heavy-hitter landmark blocks across the middle region [4, 992).
    std::unordered_set<int64_t> planted;
    for (int64_t k = 0; k < 200; ++k) {
        const int64_t id = 10 + k * 4; // strictly inside [10, 806]
        planted.insert(id);
    }

    std::vector<std::pair<int64_t, double>> step_updates;
    step_updates.reserve(1024);
    for (int64_t i = 0; i < 1024; ++i) {
        double mass = 0.01;
        if (i < 4) {
            mass = 50.0; // sink
        } else if (i >= 992) {
            mass = 20.0; // recent
        } else if (planted.count(i) != 0) {
            mass = 40.0; // landmark
        }
        step_updates.emplace_back(i, mass);
    }
    for (int step = 0; step < 5; ++step) {
        CHECK(planner.update_attention_batch(step_updates) == status_code::OK);
    }

    const kv_eviction_plan plan = planner.plan();
    CHECK(plan.ok());
    CHECK(plan.eviction_performed);
    CHECK(plan.total_blocks_before == 1024);
    CHECK(plan.total_blocks_after == 256);
    CHECK(plan.total_tokens_before == 65536);
    CHECK(plan.total_tokens_after == 16384);
    CHECK(std::fabs(plan.kv_reduction_ratio - 4.0) < 1e-12);
    CHECK(plan.retained_attention_mass_ratio >= 0.90);

    // 100% sink recall.
    for (int64_t s = 0; s < 4; ++s) {
        CHECK(contains_id(plan.keep_block_ids, s));
    }
    // 100% recent recall.
    for (int64_t r = 992; r < 1024; ++r) {
        CHECK(contains_id(plan.keep_block_ids, r));
    }
    // 100% planted landmark recall (200 planted <= 220 middle slots).
    int64_t recalled = 0;
    for (int64_t id : planted) {
        if (contains_id(plan.keep_block_ids, id)) {
            ++recalled;
        }
    }
    CHECK(recalled == 200);

    std::string err;
    CHECK(verify_eviction_invariants(plan, planner.snapshot_blocks(), cfg, &err));
}

void test_quality_gate_fail_closed_and_lossy_override() {
    kv_eviction_config cfg;
    cfg.block_size              = 64;
    cfg.budget_blocks           = 16;
    cfg.n_sink_blocks           = 2;
    cfg.n_recent_blocks         = 2;
    cfg.decay                   = 1.0;
    cfg.min_retained_mass_ratio = 0.80;
    cfg.allow_lossy             = false;
    cfg.allow_rope_shift        = true;

    kv_eviction_planner planner(cfg);
    for (int64_t i = 0; i < 64; ++i) {
        CHECK(planner.register_block(i, false, 1.0) == status_code::OK);
    }

    // Uniform mass: retaining 16/64 = 0.25 < 0.80 -> must fail closed.
    const kv_eviction_plan fail_plan = planner.plan();
    CHECK(!fail_plan.ok());
    CHECK(fail_plan.status == status_code::QUALITY_GATE_FAILED);
    CHECK(fail_plan.keep_block_ids.empty());
    CHECK(fail_plan.evict_block_ids.empty());
    CHECK(fail_plan.compaction_map.empty());
    CHECK(std::fabs(fail_plan.retained_attention_mass_ratio - 0.25) < 1e-12);

    // apply_plan must refuse failed plan without mutating planner.
    std::string err;
    CHECK(planner.apply_plan(fail_plan, &err) == status_code::QUALITY_GATE_FAILED);
    CHECK(planner.size() == 64);

    // Enabling allow_lossy permits eviction and records lossy_override_used.
    cfg.allow_lossy = true;
    CHECK(planner.configure(cfg, &err) == status_code::OK);
    const kv_eviction_plan lossy_plan = planner.plan();
    CHECK(lossy_plan.ok());
    CHECK(lossy_plan.lossy_override_used);
    CHECK(lossy_plan.eviction_performed);
    CHECK(lossy_plan.total_blocks_after == 16);
    CHECK(verify_eviction_invariants(lossy_plan, planner.snapshot_blocks(), cfg, &err));
}

void test_decay_tiebreak_and_validation_errors() {
    // 1. Decayed cumulative scoring: score = decay * score + mass.
    kv_eviction_config cfg;
    cfg.block_size              = 32;
    cfg.budget_blocks           = 4;
    cfg.n_sink_blocks           = 1;
    cfg.n_recent_blocks         = 1;
    cfg.decay                   = 0.5;
    cfg.min_retained_mass_ratio = 0.0;

    kv_eviction_planner planner(cfg);
    for (int64_t i = 0; i < 6; ++i) {
        CHECK(planner.register_block(i, false, 0.0) == status_code::OK);
    }
    // Block 1: 0 -> 10 -> 5 -> 2.5
    CHECK(planner.update_attention(1, 10.0) == status_code::OK);
    CHECK(planner.update_attention(1, 0.0) == status_code::OK);
    CHECK(planner.update_attention(1, 0.0) == status_code::OK);
    // Block 2: 0 -> 4.0 (newer burst beats decayed old block 1)
    CHECK(planner.update_attention(2, 4.0) == status_code::OK);
    // Block 3 and Block 4 tie at 2.5; ascending block_id picks Block 3 over Block 4.
    CHECK(planner.update_attention(3, 2.5) == status_code::OK);
    CHECK(planner.update_attention(4, 2.5) == status_code::OK);

    const auto snap = planner.snapshot_blocks();
    CHECK(std::fabs(snap[1].score - 2.5) < 1e-12);
    CHECK(snap[1].update_count == 3);
    CHECK(std::fabs(snap[2].score - 4.0) < 1e-12);
    CHECK(std::fabs(snap[3].score - 2.5) < 1e-12);
    CHECK(std::fabs(snap[4].score - 2.5) < 1e-12);

    const kv_eviction_plan p = planner.plan();
    CHECK(p.ok());
    CHECK(p.landmark_block_ids.size() == 2);
    CHECK(p.landmark_block_ids[0] == 1); // tie at 2.5 vs 3,4 -> lowest id 1 wins
    CHECK(p.landmark_block_ids[1] == 2); // highest score 4.0 wins
    CHECK(contains_id(p.evict_block_ids, 3));
    CHECK(contains_id(p.evict_block_ids, 4));

    // 2. Invalid configs.
    auto bad = cfg;
    bad.block_size = 0;
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);
    bad = cfg;
    bad.block_size = -16;
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);
    bad = cfg;
    bad.budget_blocks = 0;
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);
    bad = cfg;
    bad.n_sink_blocks = -1;
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);
    bad = cfg;
    bad.n_recent_blocks = -1;
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);
    bad = cfg;
    bad.decay = 0.0;
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);
    bad = cfg;
    bad.decay = 1.01;
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);
    bad = cfg;
    bad.decay = std::numeric_limits<double>::quiet_NaN();
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);
    bad = cfg;
    bad.decay = std::numeric_limits<double>::infinity();
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);
    bad = cfg;
    bad.min_retained_mass_ratio = -0.01;
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);
    bad = cfg;
    bad.min_retained_mass_ratio = 1.01;
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);
    bad = cfg;
    bad.min_retained_mass_ratio = std::numeric_limits<double>::quiet_NaN();
    CHECK(validate_config(bad) == status_code::INVALID_CONFIG);

    // 3. Integer overflow configs.
    bad = cfg;
    bad.n_sink_blocks   = std::numeric_limits<int64_t>::max();
    bad.n_recent_blocks = 1;
    CHECK(validate_config(bad) == status_code::ARITHMETIC_OVERFLOW);
    bad = cfg;
    bad.budget_blocks = std::numeric_limits<int64_t>::max();
    bad.block_size    = 2;
    CHECK(validate_config(bad) == status_code::ARITHMETIC_OVERFLOW);

    // 4. Block id, duplicate, missing, negative/NaN/Inf attention mass rejections.
    CHECK(planner.register_block(-1) == status_code::INVALID_BLOCK_ID);
    CHECK(planner.register_block(1) == status_code::DUPLICATE_BLOCK_ID);
    CHECK(planner.register_block(99, false, -0.1) == status_code::INVALID_ATTENTION_MASS);
    CHECK(planner.register_block(99, false, std::numeric_limits<double>::quiet_NaN()) == status_code::INVALID_ATTENTION_MASS);
    CHECK(planner.register_block(99, false, std::numeric_limits<double>::infinity()) == status_code::INVALID_ATTENTION_MASS);
    CHECK(planner.update_attention(999, 1.0) == status_code::BLOCK_NOT_FOUND);
    CHECK(planner.update_attention(1, -1.0) == status_code::INVALID_ATTENTION_MASS);
    CHECK(planner.update_attention(1, std::numeric_limits<double>::quiet_NaN()) == status_code::INVALID_ATTENTION_MASS);
    CHECK(planner.update_attention(1, std::numeric_limits<double>::infinity()) == status_code::INVALID_ATTENTION_MASS);

    // Transactional batch rejection leaves existing scores untouched.
    const double score_before = planner.snapshot_blocks()[1].score;
    const std::vector<std::pair<int64_t, double>> bad_batch = {
        { 1, 100.0 },
        { 2, std::numeric_limits<double>::quiet_NaN() },
    };
    CHECK(planner.update_attention_batch(bad_batch) == status_code::INVALID_ATTENTION_MASS);
    CHECK(std::fabs(planner.snapshot_blocks()[1].score - score_before) < 1e-12);

    const std::vector<std::pair<int64_t, double>> dup_batch = {
        { 1, 1.0 },
        { 1, 2.0 },
    };
    CHECK(planner.update_attention_batch(dup_batch) == status_code::DUPLICATE_BLOCK_ID);
    CHECK(std::fabs(planner.snapshot_blocks()[1].score - score_before) < 1e-12);

    // Double overflow on attention update.
    kv_eviction_planner ovf_planner(cfg);
    CHECK(ovf_planner.register_block(0, false, std::numeric_limits<double>::max()) == status_code::OK);
    CHECK(ovf_planner.update_attention(0, std::numeric_limits<double>::max()) == status_code::ARITHMETIC_OVERFLOW);

    // Budget exceeded by protected sink + recent + pinned.
    kv_eviction_config tight = cfg;
    tight.budget_blocks   = 4;
    tight.n_sink_blocks   = 2;
    tight.n_recent_blocks = 2;
    kv_eviction_planner tight_planner(tight);
    for (int64_t i = 0; i < 10; ++i) {
        CHECK(tight_planner.register_block(i, i == 5, 1.0) == status_code::OK);
    }
    const kv_eviction_plan tight_plan = tight_planner.plan();
    CHECK(!tight_plan.ok());
    CHECK(tight_plan.status == status_code::BUDGET_EXCEEDED_BY_PROTECTED);

    // Duplicate block_id in stateless plan_blocks().
    std::vector<kv_block_state> dup_blocks = {
        { 7, 1.0, 1.0, 1, false },
        { 7, 2.0, 2.0, 1, false },
    };
    CHECK(kv_eviction_planner::plan_blocks(dup_blocks, cfg).status == status_code::DUPLICATE_BLOCK_ID);
    // Negative block_id in stateless plan_blocks().
    std::vector<kv_block_state> neg_blocks = {
        { -3, 1.0, 1.0, 1, false },
    };
    CHECK(kv_eviction_planner::plan_blocks(neg_blocks, cfg).status == status_code::INVALID_BLOCK_ID);
}

void test_overlapping_protection_and_no_rope_shift() {
    kv_eviction_config cfg;
    cfg.block_size              = 64;
    cfg.budget_blocks           = 3;
    cfg.n_sink_blocks           = 2;
    cfg.n_recent_blocks         = 2;
    cfg.decay                   = 0.9;
    cfg.min_retained_mass_ratio = 0.0;
    cfg.allow_rope_shift        = false;

    kv_eviction_planner planner(cfg);
    // Only 3 blocks total: sink={0,1}, recent={1,2}, pinned={0}. Union=3 <= budget=3.
    CHECK(planner.register_block(0, true, 1.0) == status_code::OK);
    CHECK(planner.register_block(1, false, 2.0) == status_code::OK);
    CHECK(planner.register_block(2, false, 3.0) == status_code::OK);

    const kv_eviction_plan p = planner.plan();
    CHECK(p.ok());
    CHECK(!p.eviction_performed);
    CHECK(p.protected_blocks == 3);
    CHECK(p.compaction_map.empty());
    CHECK(p.kv_reduction_ratio == 1.0);
    std::string err;
    CHECK(verify_eviction_invariants(p, planner.snapshot_blocks(), cfg, &err));
}

void test_randomized_fuzz_1500_steps() {
    std::mt19937_64 rng(0x4b563034ull);
    std::uniform_int_distribution<int64_t> block_step(1, 3);
    std::uniform_int_distribution<int>     pin_roll(0, 19);
    std::uniform_int_distribution<int>     mass_mode(0, 4);
    std::uniform_real_distribution<double> low_mass(0.0, 0.5);
    std::uniform_real_distribution<double> high_mass(5.0, 50.0);
    std::uniform_int_distribution<int>     budget_dist(16, 48);
    std::uniform_int_distribution<int>     sink_dist(0, 4);
    std::uniform_int_distribution<int>     recent_dist(0, 8);
    std::uniform_real_distribution<double> decay_dist(0.5, 1.0);
    std::uniform_real_distribution<double> ratio_dist(0.0, 0.95);
    std::uniform_int_distribution<int>     bool_dist(0, 1);

    kv_eviction_config cfg;
    cfg.block_size              = 32;
    cfg.budget_blocks           = 32;
    cfg.n_sink_blocks           = 3;
    cfg.n_recent_blocks         = 5;
    cfg.decay                   = 0.95;
    cfg.min_retained_mass_ratio = 0.20;
    cfg.allow_lossy             = true;
    cfg.allow_rope_shift        = true;

    kv_eviction_planner planner(cfg);
    int64_t next_id = 0;
    int64_t evictions_verified = 0;

    for (int step = 0; step < 1500; ++step) {
        // Periodically reconfigure with valid random parameters.
        if (step % 50 == 0) {
            kv_eviction_config next_cfg = cfg;
            next_cfg.budget_blocks           = budget_dist(rng);
            next_cfg.n_sink_blocks           = sink_dist(rng);
            next_cfg.n_recent_blocks         = recent_dist(rng);
            next_cfg.decay                   = decay_dist(rng);
            next_cfg.min_retained_mass_ratio = ratio_dist(rng);
            next_cfg.allow_lossy             = bool_dist(rng) != 0;
            next_cfg.allow_rope_shift        = bool_dist(rng) != 0;
            CHECK(planner.configure(next_cfg) == status_code::OK);
            cfg = next_cfg;
        }

        // Register a new block (possibly sparse IDs to exercise compaction deltas).
        next_id += block_step(rng);
        const bool want_pin = (pin_roll(rng) == 0);
        // Keep pinned count bounded so planner frequently exercises eviction.
        int64_t current_pinned = 0;
        const auto cur_snap = planner.snapshot_blocks();
        for (const auto & b : cur_snap) {
            if (b.pinned) {
                ++current_pinned;
            }
        }
        const bool pin = want_pin && current_pinned < 3;
        CHECK(planner.register_block(next_id, pin, 0.0) == status_code::OK);

        // Apply attention updates to a subset of blocks.
        const auto snap_after_add = planner.snapshot_blocks();
        if (!snap_after_add.empty()) {
            const size_t n_updates = std::min<size_t>(snap_after_add.size(), 6);
            std::unordered_set<int64_t> chosen;
            std::vector<std::pair<int64_t, double>> updates;
            updates.reserve(n_updates);
            std::uniform_int_distribution<size_t> idx_dist(0, snap_after_add.size() - 1);
            for (size_t u = 0; u < n_updates; ++u) {
                const int64_t id = snap_after_add[idx_dist(rng)].block_id;
                if (!chosen.insert(id).second) {
                    continue;
                }
                const int mode = mass_mode(rng);
                const double m = (mode == 0) ? 0.0 : (mode == 1 ? high_mass(rng) : low_mass(rng));
                updates.emplace_back(id, m);
            }
            CHECK(planner.update_attention_batch(updates) == status_code::OK);
        }

        const auto pre_plan_snap = planner.snapshot_blocks();
        const kv_eviction_plan p = planner.plan();
        if (p.ok()) {
            std::string err;
            CHECK(verify_eviction_invariants(p, pre_plan_snap, cfg, &err));
            if (p.eviction_performed) {
                CHECK(planner.apply_plan(p, &err) == status_code::OK);
                CHECK(static_cast<int64_t>(planner.size()) == p.total_blocks_after);
                ++evictions_verified;
            }
        } else {
            CHECK(p.status == status_code::QUALITY_GATE_FAILED ||
                  p.status == status_code::BUDGET_EXCEEDED_BY_PROTECTED);
            CHECK(p.keep_block_ids.empty());
            CHECK(p.evict_block_ids.empty());
            CHECK(p.compaction_map.empty());
            // Unpin oldest pinned block if stuck on protected budget.
            if (p.status == status_code::BUDGET_EXCEEDED_BY_PROTECTED) {
                for (const auto & b : pre_plan_snap) {
                    if (b.pinned) {
                        CHECK(planner.set_pinned(b.block_id, false) == status_code::OK);
                        break;
                    }
                }
            }
        }
    }

    CHECK(evictions_verified > 100);
}

} // namespace

int main() {
    test_unconditional_protection_zero_scores();
    test_64k_planted_landmark_recall();
    test_quality_gate_fail_closed_and_lossy_override();
    test_decay_tiebreak_and_validation_errors();
    test_overlapping_protection_and_no_rope_shift();
    test_randomized_fuzz_1500_steps();

    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", g_fails, g_checks);
        return 1;
    }
    std::printf("PASS: %d / %d checks passed\n", g_checks, g_checks);
    return 0;
}
