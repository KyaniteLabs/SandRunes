#include "self-spec-draft.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;
int g_tests_run = 0;

void check(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

bool near(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

self_spec_config make_default_cfg(int32_t n_layers = 32, int32_t exit_layer = 8, int64_t prompt_len = 16) {
    self_spec_config cfg;
    cfg.n_layers = n_layers;
    cfg.exit_layer = exit_layer;
    cfg.draft_len = 4;
    cfg.adapt_window = 8;
    cfg.adapt_min_samples = 4;
    cfg.adapt_step = 2;
    cfg.adapt_cooldown = 0;
    cfg.min_accept_rate = 0.55;
    cfg.high_accept_rate = 0.85;
    cfg.prompt_len = prompt_len;
    return cfg;
}

void test_draft_verify_rollback_kv_sync() {
    ++g_tests_run;
    self_spec_controller ctrl;
    self_spec_config cfg = make_default_cfg(32, 8, 128);
    CHECK(ctrl.init(cfg) == self_spec_status::OK);
    CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    CHECK(ctrl.is_kv_synchronized());
    CHECK(ctrl.committed_pos() == 128);
    CHECK(ctrl.layer_kv_len().size() == 32);

    // Case 1: Partial acceptance (k = 2 of 4).
    {
        const self_spec_draft_plan dp = ctrl.plan_draft_step(4);
        CHECK(dp.status == self_spec_status::OK);
        CHECK(dp.base_pos == 128);
        CHECK(dp.n_draft == 4);
        CHECK(dp.draft_layer_begin == 0);
        CHECK(dp.draft_layer_end == 8);
        CHECK(dp.frozen_layer_begin == 8);
        CHECK(dp.frozen_layer_end == 32);
        CHECK(dp.lower_kv_target == 132);
        CHECK(dp.upper_kv_target == 128);
        CHECK(near(dp.expected_flops_ratio, 8.0 / 32.0));
        CHECK(near(dp.draft_equiv_full_passes, 4.0 * 8.0 / 32.0));
        CHECK(!ctrl.is_kv_synchronized());
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
        for (int32_t l = 0; l < 8; ++l) {
            CHECK(ctrl.layer_kv_len_at(l) == 132);
        }
        for (int32_t l = 8; l < 32; ++l) {
            CHECK(ctrl.layer_kv_len_at(l) == 128);
        }

        const std::vector<int32_t> draft = { 10, 20, 30, 40 };
        const std::vector<int32_t> target = { 10, 20, 99, 40, 50 };
        const self_spec_verify_plan vp = ctrl.plan_verify_and_rollback(draft, target);
        CHECK(vp.status == self_spec_status::OK);
        CHECK(vp.n_accepted == 2);
        CHECK(vp.bonus_token == 99);
        CHECK(vp.n_emitted == 3);
        CHECK(vp.kv_rollback_to == 131);
        CHECK(vp.lower_kv_before_verify == 132);
        CHECK(vp.lower_truncate_to == 130);
        CHECK(vp.lower_discarded_tokens == 2);
        CHECK(vp.lower_kv_len_after == 131);
        CHECK(vp.upper_kv_before_verify == 128);
        CHECK(vp.upper_prefill_begin == 128);
        CHECK(vp.upper_prefill_count == 3);
        CHECK(vp.upper_kv_rollback_to == 131);
        CHECK(vp.upper_kv_len_after == 131);
        CHECK(near(vp.step_accept_rate, 0.5));

        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.committed_pos() == 131);
        for (int32_t l = 0; l < 32; ++l) {
            CHECK(ctrl.layer_kv_len_at(l) == 131);
        }
    }

    // Case 2: Zero acceptance (k = 0 of 4).
    {
        const int64_t base = ctrl.committed_pos();
        const self_spec_draft_plan dp = ctrl.plan_draft_step(4);
        CHECK(dp.status == self_spec_status::OK);
        const std::vector<int32_t> draft = { 1, 2, 3, 4 };
        const std::vector<int32_t> target = { 999, 2, 3, 4, 5 };
        const self_spec_verify_plan vp = ctrl.plan_verify_and_rollback(draft, target);
        CHECK(vp.status == self_spec_status::OK);
        CHECK(vp.n_accepted == 0);
        CHECK(vp.bonus_token == 999);
        CHECK(vp.n_emitted == 1);
        CHECK(vp.kv_rollback_to == base + 1);
        CHECK(vp.lower_truncate_to == base);
        CHECK(vp.lower_discarded_tokens == 4);
        CHECK(vp.upper_prefill_count == 1);
        CHECK(vp.upper_kv_rollback_to == base + 1);

        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.committed_pos() == base + 1);
        for (int32_t l = 0; l < 32; ++l) {
            CHECK(ctrl.layer_kv_len_at(l) == base + 1);
        }
    }

    // Case 3: Full acceptance (k = 4 of 4).
    {
        const int64_t base = ctrl.committed_pos();
        const self_spec_draft_plan dp = ctrl.plan_draft_step(4);
        CHECK(dp.status == self_spec_status::OK);
        const std::vector<int32_t> draft = { 11, 22, 33, 44 };
        const std::vector<int32_t> target = { 11, 22, 33, 44, 55 };
        const self_spec_verify_plan vp = ctrl.plan_verify_and_rollback(draft, target);
        CHECK(vp.status == self_spec_status::OK);
        CHECK(vp.n_accepted == 4);
        CHECK(vp.bonus_token == 55);
        CHECK(vp.n_emitted == 5);
        CHECK(vp.kv_rollback_to == base + 5);
        CHECK(vp.lower_truncate_to == base + 4);
        CHECK(vp.lower_discarded_tokens == 0);
        CHECK(vp.upper_prefill_count == 5);
        CHECK(vp.upper_kv_rollback_to == base + 5);

        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.committed_pos() == base + 5);
        for (int32_t l = 0; l < 32; ++l) {
            CHECK(ctrl.layer_kv_len_at(l) == base + 5);
        }
    }

    // Case 4: Abort draft restores synchronized KV without advancing committed_pos.
    {
        const int64_t base = ctrl.committed_pos();
        CHECK(ctrl.plan_draft_step(3).status == self_spec_status::OK);
        CHECK(!ctrl.is_kv_synchronized());
        CHECK(ctrl.abort_draft() == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.committed_pos() == base);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
        CHECK(ctrl.abort_draft() == self_spec_status::INVALID_STATE);
    }
}

void test_adaptive_exit_layer() {
    ++g_tests_run;
    self_spec_config cfg = make_default_cfg(32, 8, 0);
    cfg.min_exit_layer = 4;
    cfg.max_exit_layer = 16;
    cfg.adapt_window = 4;
    cfg.adapt_min_samples = 4;
    cfg.adapt_step = 2;
    cfg.min_accept_rate = 0.55;
    cfg.high_accept_rate = 0.85;

    self_spec_controller ctrl;
    CHECK(ctrl.init(cfg) == self_spec_status::OK);
    CHECK(ctrl.exit_layer() == 8);

    // Low acceptance (25%) drives exit_layer deeper: 8 -> 10 -> 12 -> 14 -> 16 (clamped).
    const std::vector<int32_t> draft = { 1, 2, 3, 4 };
    const std::vector<int32_t> low_target = { 1, 90, 91, 92, 93 };
    for (int i = 0; i < 4; ++i) {
        CHECK(ctrl.plan_draft_step(4).status == self_spec_status::OK);
        const auto vp = ctrl.plan_verify_and_rollback(draft, low_target);
        CHECK(vp.status == self_spec_status::OK);
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    }
    CHECK(ctrl.exit_layer() == 10);
    CHECK(ctrl.exit_layer_increases() == 1);

    // Keep driving low acceptance until clamped at max_exit_layer = 16.
    for (int i = 0; i < 20; ++i) {
        CHECK(ctrl.plan_draft_step(4).status == self_spec_status::OK);
        const auto vp = ctrl.plan_verify_and_rollback(draft, low_target);
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    }
    CHECK(ctrl.exit_layer() == 16);
    CHECK(ctrl.exit_layer_increases() == 4);

    // High acceptance (100%) drives exit_layer shallower: 16 -> 14 -> ... -> 4 (clamped).
    const std::vector<int32_t> high_target = { 1, 2, 3, 4, 5 };
    for (int i = 0; i < 4; ++i) {
        CHECK(ctrl.plan_draft_step(4).status == self_spec_status::OK);
        const auto vp = ctrl.plan_verify_and_rollback(draft, high_target);
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    }
    CHECK(ctrl.exit_layer() == 14);
    CHECK(ctrl.exit_layer_decreases() == 1);

    for (int i = 0; i < 32; ++i) {
        CHECK(ctrl.plan_draft_step(4).status == self_spec_status::OK);
        const auto vp = ctrl.plan_verify_and_rollback(draft, high_target);
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    }
    CHECK(ctrl.exit_layer() == 4);
    CHECK(ctrl.exit_layer_decreases() == 6);

    // Mid acceptance (75%) inside hysteresis band [0.55, 0.85) holds exit_layer steady.
    const std::vector<int32_t> mid_target = { 1, 2, 3, 99, 100 };
    const uint64_t inc_before = ctrl.exit_layer_increases();
    const uint64_t dec_before = ctrl.exit_layer_decreases();
    for (int i = 0; i < 8; ++i) {
        CHECK(ctrl.plan_draft_step(4).status == self_spec_status::OK);
        const auto vp = ctrl.plan_verify_and_rollback(draft, mid_target);
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
    }
    CHECK(ctrl.exit_layer() == 4);
    CHECK(ctrl.exit_layer_increases() == inc_before);
    CHECK(ctrl.exit_layer_decreases() == dec_before);
}

void test_net_speedup_realistic() {
    ++g_tests_run;
    // exit_layer = n_layers / 4 = 8 / 32, draft_len = 4, acceptance = 75% (k = 3).
    // Per step:
    //   tokens_emitted = 3 + 1 = 4
    //   draft_passes = 4 * (8 / 32) = 1.0
    //   verify_passes = (32 - 8) / 32 = 0.75
    //   equiv_full_passes = 1.75
    //   expected speedup = 4.0 / 1.75 = 2.285714... > 1.0x
    self_spec_config cfg = make_default_cfg(32, 8, 64);
    cfg.min_accept_rate = 0.50;
    cfg.high_accept_rate = 0.90;
    self_spec_controller ctrl;
    CHECK(ctrl.init(cfg) == self_spec_status::OK);
    CHECK(near(ctrl.net_speedup(), 1.0));

    const std::vector<int32_t> draft = { 10, 20, 30, 40 };
    const std::vector<int32_t> target = { 10, 20, 30, 99, 100 };
    for (int i = 0; i < 20; ++i) {
        const auto dp = ctrl.plan_draft_step(4);
        CHECK(dp.status == self_spec_status::OK);
        CHECK(near(dp.expected_flops_ratio, 0.25));
        const auto vp = ctrl.plan_verify_and_rollback(draft, target);
        CHECK(vp.status == self_spec_status::OK);
        CHECK(near(vp.draft_equiv_passes, 1.0));
        CHECK(near(vp.verify_equiv_passes, 0.75));
        CHECK(near(vp.step_equiv_passes, 1.75));
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
    }

    CHECK(ctrl.exit_layer() == 8);
    CHECK(ctrl.total_steps() == 20);
    CHECK(ctrl.total_draft_tokens() == 80);
    CHECK(ctrl.total_accepted_draft_tokens() == 60);
    CHECK(ctrl.total_tokens_emitted() == 80);
    CHECK(near(ctrl.overall_accept_rate(), 0.75));
    CHECK(near(ctrl.total_equiv_full_passes(), 35.0));
    CHECK(near(ctrl.net_speedup(), 80.0 / 35.0));
    CHECK(ctrl.net_speedup() > 1.0);
    CHECK(ctrl.verify_invariants() == self_spec_status::OK);

    // Zero acceptance case penalizes speedup below 1.0x.
    CHECK(ctrl.reset(64) == self_spec_status::OK);
    CHECK(ctrl.total_steps() == 0);
    CHECK(ctrl.committed_pos() == 64);
    const std::vector<int32_t> miss_target = { 99, 20, 30, 40, 50 };
    CHECK(ctrl.plan_draft_step(4).status == self_spec_status::OK);
    const auto vp_miss = ctrl.plan_verify_and_rollback(draft, miss_target);
    CHECK(ctrl.commit_verify(vp_miss) == self_spec_status::OK);
    CHECK(near(ctrl.net_speedup(), 1.0 / 1.75));
    CHECK(ctrl.net_speedup() < 1.0);
}

void test_fail_closed_validation() {
    ++g_tests_run;
    self_spec_controller uninit;
    CHECK(!uninit.is_initialized());
    CHECK(uninit.verify_invariants() == self_spec_status::INVALID_STATE);
    CHECK(uninit.plan_draft_step(2).status == self_spec_status::INVALID_STATE);
    CHECK(uninit.record_accept_sample(0.5) == self_spec_status::INVALID_STATE);
    CHECK(uninit.reset(0) == self_spec_status::INVALID_STATE);

    // Invalid n_layers.
    {
        auto cfg = make_default_cfg(1, 1);
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.n_layers = 0;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.n_layers = -4;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
    }

    // Invalid exit_layer (must satisfy 1 <= exit_layer < n_layers).
    {
        auto cfg = make_default_cfg(16, 0);
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.exit_layer = -1;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.exit_layer = 16;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.exit_layer = 20;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
    }

    // Invalid min/max exit_layer bounds.
    {
        auto cfg = make_default_cfg(16, 4);
        cfg.min_exit_layer = 5; // > exit_layer
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.min_exit_layer = -2;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.min_exit_layer = 2;
        cfg.max_exit_layer = 3; // < exit_layer
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.max_exit_layer = 16; // >= n_layers
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
    }

    // Invalid draft_len and negative prompt_len.
    {
        auto cfg = make_default_cfg(16, 4);
        cfg.draft_len = 0;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_LENGTH);
        cfg.draft_len = -3;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_LENGTH);
        cfg.draft_len = self_spec_config::k_max_draft_len + 1;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_LENGTH);
        cfg.draft_len = 4;
        cfg.prompt_len = -1;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_LENGTH);
    }

    // Invalid adaptation parameters.
    {
        auto cfg = make_default_cfg(16, 4);
        cfg.adapt_window = 0;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.adapt_window = 4;
        cfg.adapt_min_samples = 5;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.adapt_min_samples = 2;
        cfg.adapt_step = 0;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.adapt_step = 1;
        cfg.adapt_cooldown = -1;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
    }

    // NaN / Inf / out-of-range floats.
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double inf  = std::numeric_limits<double>::infinity();
        const double ninf = -std::numeric_limits<double>::infinity();

        auto cfg = make_default_cfg(16, 4);
        cfg.min_accept_rate = qnan;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_FLOAT);
        cfg.min_accept_rate = inf;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_FLOAT);
        cfg.min_accept_rate = -0.1;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_FLOAT);
        cfg.min_accept_rate = 1.1;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_FLOAT);
        cfg.min_accept_rate = 0.5;
        cfg.high_accept_rate = ninf;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_FLOAT);
        cfg.high_accept_rate = qnan;
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_FLOAT);
        cfg.high_accept_rate = 0.4; // < min_accept_rate
        CHECK(self_spec_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
    }

    // Runtime state and length mismatch errors.
    {
        self_spec_controller ctrl;
        auto cfg = make_default_cfg(16, 4, 10);
        CHECK(ctrl.init(cfg) == self_spec_status::OK);

        // Verify before draft fails.
        CHECK(ctrl.plan_verify_and_rollback({ 1 }, { 1, 2 }).status == self_spec_status::INVALID_STATE);

        // Bad draft lengths do not mutate state.
        CHECK(ctrl.plan_draft_step(0).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.plan_draft_step(-5).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.plan_draft_step(5).status == self_spec_status::INVALID_LENGTH);
        CHECK(!ctrl.is_draft_pending());
        CHECK(ctrl.is_kv_synchronized());

        // Valid draft step.
        CHECK(ctrl.plan_draft_step(3).status == self_spec_status::OK);
        // Double draft fails closed.
        CHECK(ctrl.plan_draft_step(3).status == self_spec_status::INVALID_STATE);
        // Length mismatches fail closed.
        CHECK(ctrl.plan_verify_and_rollback({}, { 1 }).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.plan_verify_and_rollback({ 1, 2 }, { 1, 2, 3 }).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.plan_verify_and_rollback({ 1, 2, 3 }, { 1, 2, 3 }).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.plan_verify_and_rollback({ 1, 2, 3 }, { 1, 2, 3, 4, 5 }).status == self_spec_status::INVALID_LENGTH);

        // NaN/Inf/out-of-range acceptance sample fails closed.
        CHECK(ctrl.record_accept_sample(std::numeric_limits<double>::quiet_NaN()) == self_spec_status::INVALID_FLOAT);
        CHECK(ctrl.record_accept_sample(std::numeric_limits<double>::infinity()) == self_spec_status::INVALID_FLOAT);
        CHECK(ctrl.record_accept_sample(-0.01) == self_spec_status::INVALID_FLOAT);
        CHECK(ctrl.record_accept_sample(1.01) == self_spec_status::INVALID_FLOAT);

        // Forged/tampered verify plan fails closed with KV_SKEW_DETECTED.
        auto vp = ctrl.plan_verify_and_rollback({ 1, 2, 3 }, { 1, 2, 9, 4 });
        CHECK(vp.status == self_spec_status::OK);
        auto tampered = vp;
        tampered.upper_kv_rollback_to += 1;
        CHECK(ctrl.commit_verify(tampered) == self_spec_status::KV_SKEW_DETECTED);
        CHECK(ctrl.is_draft_pending());
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);

        // Reset with negative length fails closed without wiping state.
        const int64_t saved_pos = ctrl.committed_pos();
        CHECK(ctrl.reset(-1) == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.committed_pos() == saved_pos);

        // Failed re-init does not corrupt existing initialized state.
        auto bad_cfg = cfg;
        bad_cfg.exit_layer = 99;
        CHECK(ctrl.init(bad_cfg) == self_spec_status::INVALID_CONFIG);
        CHECK(ctrl.committed_pos() == saved_pos);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);

        // Overflow guard on draft planning near INT64_MAX.
        CHECK(ctrl.reset(std::numeric_limits<int64_t>::max() - 2) == self_spec_status::OK);
        CHECK(ctrl.plan_draft_step(2).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.plan_draft_step(1).status == self_spec_status::OK);
        const auto vp_max = ctrl.plan_verify_and_rollback({ 7 }, { 7, 8 });
        CHECK(vp_max.status == self_spec_status::OK);
        CHECK(ctrl.commit_verify(vp_max) == self_spec_status::OK);
        CHECK(ctrl.committed_pos() == std::numeric_limits<int64_t>::max());
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    }

    CHECK(self_spec_status_str(self_spec_status::OK)[0] == 'O');
    CHECK(self_spec_status_str(self_spec_status::KV_SKEW_DETECTED)[0] == 'K');
}

void test_randomized_fuzz_2000_steps() {
    ++g_tests_run;
    std::mt19937 rng(20261220u);
    std::uniform_int_distribution<int32_t> layers_dist(2, 64);
    std::uniform_int_distribution<int32_t> draft_cap_dist(1, self_spec_config::k_max_draft_len);
    std::uniform_int_distribution<int32_t> window_dist(1, 16);
    std::uniform_int_distribution<int32_t> step_dist(1, 4);
    std::uniform_int_distribution<int32_t> cooldown_dist(0, 3);
    std::uniform_int_distribution<int32_t> prompt_dist(0, 2048);
    std::uniform_int_distribution<int32_t> token_dist(0, 31);
    std::uniform_int_distribution<int32_t> action_dist(0, 9);

    self_spec_config cfg;
    cfg.n_layers = layers_dist(rng);
    cfg.exit_layer = std::uniform_int_distribution<int32_t>(1, cfg.n_layers - 1)(rng);
    cfg.draft_len = draft_cap_dist(rng);
    cfg.adapt_window = window_dist(rng);
    cfg.adapt_min_samples = std::uniform_int_distribution<int32_t>(1, cfg.adapt_window)(rng);
    cfg.adapt_step = step_dist(rng);
    cfg.adapt_cooldown = cooldown_dist(rng);
    cfg.min_accept_rate = 0.45;
    cfg.high_accept_rate = 0.85;
    cfg.prompt_len = prompt_dist(rng);

    self_spec_controller ctrl;
    CHECK(ctrl.init(cfg) == self_spec_status::OK);
    CHECK(ctrl.verify_invariants() == self_spec_status::OK);

    int64_t expected_pos = cfg.prompt_len;
    uint64_t expected_emitted = 0;

    for (int step = 0; step < 2000; ++step) {
        // Periodically re-seed with a fresh random model geometry.
        if (step > 0 && step % 250 == 0) {
            cfg.n_layers = layers_dist(rng);
            cfg.exit_layer = std::uniform_int_distribution<int32_t>(1, cfg.n_layers - 1)(rng);
            cfg.draft_len = draft_cap_dist(rng);
            cfg.adapt_window = window_dist(rng);
            cfg.adapt_min_samples = std::uniform_int_distribution<int32_t>(1, cfg.adapt_window)(rng);
            cfg.adapt_step = step_dist(rng);
            cfg.adapt_cooldown = cooldown_dist(rng);
            cfg.prompt_len = prompt_dist(rng);
            CHECK(ctrl.init(cfg) == self_spec_status::OK);
            CHECK(ctrl.verify_invariants() == self_spec_status::OK);
            CHECK(ctrl.is_kv_synchronized());
            expected_pos = cfg.prompt_len;
            expected_emitted = 0;
        }

        const int32_t n_draft = std::uniform_int_distribution<int32_t>(1, cfg.draft_len)(rng);
        const auto dp = ctrl.plan_draft_step(n_draft);
        CHECK(dp.status == self_spec_status::OK);
        CHECK(dp.base_pos == expected_pos);
        CHECK(dp.draft_layer_end == ctrl.exit_layer());
        CHECK(dp.frozen_layer_begin == ctrl.exit_layer());
        CHECK(dp.lower_kv_target == expected_pos + n_draft);
        CHECK(dp.upper_kv_target == expected_pos);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);

        // 10% chance to abort the draft and verify clean rollback.
        if (action_dist(rng) == 0) {
            CHECK(ctrl.abort_draft() == self_spec_status::OK);
            CHECK(ctrl.is_kv_synchronized());
            CHECK(ctrl.committed_pos() == expected_pos);
            CHECK(ctrl.verify_invariants() == self_spec_status::OK);
            continue;
        }

        std::vector<int32_t> draft(static_cast<size_t>(n_draft));
        std::vector<int32_t> target(static_cast<size_t>(n_draft) + 1);
        const int32_t match_len = std::uniform_int_distribution<int32_t>(0, n_draft)(rng);
        for (int32_t i = 0; i < n_draft; ++i) {
            const int32_t tok = token_dist(rng);
            draft[static_cast<size_t>(i)] = tok;
            if (i < match_len) {
                target[static_cast<size_t>(i)] = tok;
            } else if (i == match_len) {
                target[static_cast<size_t>(i)] = tok + 1;
            } else {
                target[static_cast<size_t>(i)] = token_dist(rng);
            }
        }
        target[static_cast<size_t>(n_draft)] = token_dist(rng);

        const auto vp = ctrl.plan_verify_and_rollback(draft, target);
        CHECK(vp.status == self_spec_status::OK);
        CHECK(vp.n_accepted == match_len);
        CHECK(vp.bonus_token == target[static_cast<size_t>(match_len)]);
        CHECK(vp.n_emitted == match_len + 1);
        CHECK(vp.kv_rollback_to == expected_pos + match_len + 1);
        CHECK(vp.lower_kv_len_after == vp.kv_rollback_to);
        CHECK(vp.upper_kv_len_after == vp.kv_rollback_to);
        CHECK(vp.upper_kv_rollback_to == vp.kv_rollback_to);
        CHECK(vp.lower_truncate_to == expected_pos + match_len);
        CHECK(vp.lower_discarded_tokens == n_draft - match_len);
        CHECK(vp.upper_prefill_count == match_len + 1);

        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        expected_pos += match_len + 1;
        expected_emitted += static_cast<uint64_t>(match_len + 1);

        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.committed_pos() == expected_pos);
        CHECK(ctrl.total_tokens_emitted() == expected_emitted);
        CHECK(ctrl.exit_layer() >= 1 && ctrl.exit_layer() < cfg.n_layers);
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            CHECK(ctrl.layer_kv_len_at(l) == expected_pos);
        }
        CHECK(std::isfinite(ctrl.net_speedup()) && ctrl.net_speedup() > 0.0);
    }
}

} // namespace

namespace {

self_spec_loop_config make_default_loop_cfg(
        int32_t input_layers = 4,
        int32_t recurrent_layers = 16,
        int32_t output_layers = 4,
        int32_t k_draft = 1,
        int32_t k_verify = 4,
        self_spec_loop_kv_mode kv_mode = self_spec_loop_kv_mode::LAST_LOOP,
        int64_t prompt_len = 16) {
    self_spec_loop_config cfg;
    cfg.input_layers = input_layers;
    cfg.recurrent_layers = recurrent_layers;
    cfg.output_layers = output_layers;
    cfg.k_draft = k_draft;
    cfg.k_verify = k_verify;
    cfg.kv_mode = kv_mode;
    cfg.draft_len = 4;
    cfg.min_draft_len = 1;
    cfg.max_draft_len = 8;
    cfg.adapt_window = 8;
    cfg.adapt_min_samples = 4;
    cfg.adapt_step = 1;
    cfg.adapt_cooldown = 0;
    cfg.min_accept_rate = 0.55;
    cfg.high_accept_rate = 0.85;
    cfg.prompt_len = prompt_len;
    return cfg;
}

void test_loop_draft_verify_rollback_kv_sync() {
    ++g_tests_run;
    self_spec_loop_controller ctrl;
    const auto cfg = make_default_loop_cfg(4, 16, 4, 1, 4, self_spec_loop_kv_mode::LAST_LOOP, 128);
    CHECK(ctrl.init(cfg) == self_spec_status::OK);
    CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    CHECK(ctrl.is_kv_synchronized());
    CHECK(ctrl.committed_pos() == 128);
    CHECK(ctrl.gdp_state_pos() == 128);
    CHECK(ctrl.total_layers() == 24);
    CHECK(near(ctrl.flops_ratio_for_k(1), 24.0 / 72.0));
    CHECK(near(ctrl.flops_ratio_for_k(2), 40.0 / 72.0));
    CHECK(near(ctrl.flops_ratio_for_k(4), 1.0));

    // Case 1: Partial acceptance (m = 2 of 4).
    {
        const auto dp = ctrl.plan_draft_step(4);
        CHECK(dp.status == self_spec_status::OK);
        CHECK(dp.plan_id > 0);
        CHECK(dp.base_pos == 128);
        CHECK(dp.n_draft == 4);
        CHECK(dp.k_draft == 1);
        CHECK(dp.k_verify == 4);
        CHECK(dp.input_layer_begin == 0);
        CHECK(dp.input_layer_end == 4);
        CHECK(dp.recurrent_layer_begin == 4);
        CHECK(dp.recurrent_layer_end == 20);
        CHECK(dp.output_layer_begin == 20);
        CHECK(dp.output_layer_end == 24);
        CHECK(dp.input_kv_target == 132);
        CHECK(dp.draft_recurrent_kv_target == 132);
        CHECK(dp.verify_recurrent_kv_target == 128);
        CHECK(dp.output_kv_target == 128);
        CHECK(dp.gdp_state_pos_target == 128);
        CHECK(near(dp.expected_flops_ratio, 24.0 / 72.0));
        CHECK(near(dp.draft_equiv_full_passes, 4.0 * 24.0 / 72.0));
        CHECK(!ctrl.is_kv_synchronized());
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
        for (int32_t l = 0; l < 4; ++l) {
            CHECK(ctrl.input_kv_len_at(l) == 132);
        }
        CHECK(ctrl.draft_recurrent_kv_len() == 132);
        for (int32_t l = 0; l < 16; ++l) {
            CHECK(ctrl.verify_recurrent_kv_len_at(l, 0) == 128);
        }
        for (int32_t l = 0; l < 4; ++l) {
            CHECK(ctrl.output_kv_len_at(l) == 128);
        }
        CHECK(ctrl.gdp_state_pos() == 128);

        const std::vector<int32_t> draft = { 10, 20, 30, 40 };
        const std::vector<int32_t> target = { 10, 20, 99, 40, 50 };
        const auto vp = ctrl.plan_verify_and_rollback(draft, target);
        CHECK(vp.status == self_spec_status::OK);
        CHECK(vp.plan_id == dp.plan_id);
        CHECK(vp.n_accepted == 2);
        CHECK(vp.bonus_token == 99);
        CHECK(vp.n_emitted == 3);
        CHECK(vp.kv_rollback_to == 131);
        CHECK(vp.gdp_state_pos_before == 128);
        CHECK(vp.gdp_state_pos_after == 131);
        CHECK(vp.verify_batch_begin == 128);
        CHECK(vp.verify_batch_end == 132);
        CHECK(vp.verify_batch_tokens == 5);
        CHECK(vp.input_kv_before_verify == 132);
        CHECK(vp.input_kv_reused_begin == 128);
        CHECK(vp.input_kv_reused_count == 4);
        CHECK(vp.input_truncate_to == 130);
        CHECK(vp.input_discarded_tokens == 2);
        CHECK(vp.input_kv_len_after == 131);
        CHECK(vp.verify_kv_before_verify == 128);
        CHECK(vp.verify_prefill_begin == 128);
        CHECK(vp.verify_prefill_count == 3);
        CHECK(vp.verify_kv_len_after == 131);
        CHECK(vp.output_kv_before_verify == 128);
        CHECK(vp.output_kv_len_after == 131);
        CHECK(near(vp.step_accept_rate, 0.5));
        CHECK(near(vp.draft_equiv_passes, 4.0 * 24.0 / 72.0));
        CHECK(near(vp.verify_equiv_passes, 68.0 / 72.0));
        CHECK(near(vp.step_equiv_passes, (4.0 * 24.0 + 68.0) / 72.0));

        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.committed_pos() == 131);
        CHECK(ctrl.gdp_state_pos() == 131);
        CHECK(ctrl.draft_recurrent_kv_len() == 131);
        for (int32_t l = 0; l < 4; ++l) {
            CHECK(ctrl.input_kv_len_at(l) == 131);
            CHECK(ctrl.output_kv_len_at(l) == 131);
        }
        for (int32_t l = 0; l < 16; ++l) {
            CHECK(ctrl.verify_recurrent_kv_len_at(l, 0) == 131);
        }
    }

    // Case 2: Zero acceptance (m = 0 of 4) rollback.
    {
        const int64_t base = ctrl.committed_pos();
        const auto dp = ctrl.plan_draft_step(4);
        CHECK(dp.status == self_spec_status::OK);
        const std::vector<int32_t> draft = { 1, 2, 3, 4 };
        const std::vector<int32_t> target = { 999, 2, 3, 4, 5 };
        const auto vp = ctrl.plan_verify_and_rollback(draft, target);
        CHECK(vp.status == self_spec_status::OK);
        CHECK(vp.n_accepted == 0);
        CHECK(vp.bonus_token == 999);
        CHECK(vp.n_emitted == 1);
        CHECK(vp.kv_rollback_to == base + 1);
        CHECK(vp.input_truncate_to == base);
        CHECK(vp.input_discarded_tokens == 4);
        CHECK(vp.verify_prefill_count == 1);
        CHECK(vp.gdp_state_pos_after == base + 1);

        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.committed_pos() == base + 1);
        CHECK(ctrl.gdp_state_pos() == base + 1);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    }

    // Case 3: Full acceptance (m = 4 of 4) with bonus token commit.
    {
        const int64_t base = ctrl.committed_pos();
        const auto dp = ctrl.plan_draft_step(4);
        CHECK(dp.status == self_spec_status::OK);
        const std::vector<int32_t> draft = { 11, 22, 33, 44 };
        const std::vector<int32_t> target = { 11, 22, 33, 44, 55 };
        const auto vp = ctrl.plan_verify_and_rollback(draft, target);
        CHECK(vp.status == self_spec_status::OK);
        CHECK(vp.n_accepted == 4);
        CHECK(vp.bonus_token == 55);
        CHECK(vp.n_emitted == 5);
        CHECK(vp.kv_rollback_to == base + 5);
        CHECK(vp.input_truncate_to == base + 4);
        CHECK(vp.input_discarded_tokens == 0);
        CHECK(vp.verify_prefill_count == 5);
        CHECK(vp.gdp_state_pos_after == base + 5);

        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.committed_pos() == base + 5);
        CHECK(ctrl.gdp_state_pos() == base + 5);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    }

    // Case 4: Abort draft restores synchronized watermarks without advancing.
    {
        const int64_t base = ctrl.committed_pos();
        CHECK(ctrl.plan_draft_step(3).status == self_spec_status::OK);
        CHECK(!ctrl.is_kv_synchronized());
        CHECK(ctrl.abort_draft() == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.committed_pos() == base);
        CHECK(ctrl.gdp_state_pos() == base);
        CHECK(ctrl.draft_recurrent_kv_len() == base);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
        CHECK(ctrl.abort_draft() == self_spec_status::INVALID_STATE);
    }
}

void test_loop_draft_kv_modes_last_vs_per_loop() {
    ++g_tests_run;
    // LAST_LOOP: 1.0x KV slots per recurrent layer.
    {
        self_spec_loop_controller ctrl;
        const auto cfg = make_default_loop_cfg(4, 16, 4, 2, 4, self_spec_loop_kv_mode::LAST_LOOP, 100);
        CHECK(ctrl.init(cfg) == self_spec_status::OK);
        CHECK(ctrl.kv_mode() == self_spec_loop_kv_mode::LAST_LOOP);
        CHECK(ctrl.recurrent_kv_slots_per_token_draft() == 1);
        CHECK(ctrl.recurrent_kv_slots_per_token_verify() == 1);
        CHECK(ctrl.committed_kv_slots_total() == 100 * (4 + 16 + 4));
        CHECK(ctrl.verify_recurrent_kv_len_at(0, 0) == 100);
        CHECK(ctrl.verify_recurrent_kv_len_at(0, 1) == -1);

        const auto dp = ctrl.plan_draft_step(4);
        CHECK(dp.status == self_spec_status::OK);
        CHECK(dp.recurrent_kv_slots_per_token_draft == 1);
        CHECK(dp.recurrent_kv_slots_per_token_verify == 1);
        CHECK(dp.draft_recurrent_kv_slots_used == 4 * 16 * 1);

        const auto vp = ctrl.plan_verify_and_rollback({ 1, 2, 3, 4 }, { 1, 2, 9, 4, 5 });
        CHECK(vp.status == self_spec_status::OK);
        CHECK(vp.verify_recurrent_kv_slots_after == 103 * 16 * 1);
        CHECK(vp.total_kv_slots_after == 103 * 24);
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.committed_kv_slots_total() == 103 * 24);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    }

    // PER_LOOP: k_draft slots during draft, k_verify slots for committed verify KV.
    {
        self_spec_loop_controller ctrl;
        const auto cfg = make_default_loop_cfg(4, 16, 4, 2, 4, self_spec_loop_kv_mode::PER_LOOP, 100);
        CHECK(ctrl.init(cfg) == self_spec_status::OK);
        CHECK(ctrl.kv_mode() == self_spec_loop_kv_mode::PER_LOOP);
        CHECK(ctrl.recurrent_kv_slots_per_token_draft() == 2);
        CHECK(ctrl.recurrent_kv_slots_per_token_verify() == 4);
        CHECK(ctrl.committed_kv_slots_total() == 100 * (4 + 16 * 4 + 4));
        for (int32_t l = 0; l < 16; ++l) {
            for (int32_t loop_i = 0; loop_i < 4; ++loop_i) {
                CHECK(ctrl.verify_recurrent_kv_len_at(l, loop_i) == 100);
            }
        }
        CHECK(ctrl.verify_recurrent_kv_len_at(0, 4) == -1);

        const auto dp = ctrl.plan_draft_step(4);
        CHECK(dp.status == self_spec_status::OK);
        CHECK(dp.recurrent_kv_slots_per_token_draft == 2);
        CHECK(dp.recurrent_kv_slots_per_token_verify == 4);
        CHECK(dp.draft_recurrent_kv_slots_used == 4 * 16 * 2);
        for (int32_t l = 0; l < 4; ++l) {
            CHECK(ctrl.input_kv_len_at(l) == 104);
        }
        for (int32_t l = 0; l < 16; ++l) {
            for (int32_t loop_i = 0; loop_i < 4; ++loop_i) {
                CHECK(ctrl.verify_recurrent_kv_len_at(l, loop_i) == 100);
            }
        }

        const auto vp = ctrl.plan_verify_and_rollback({ 1, 2, 3, 4 }, { 1, 2, 9, 4, 5 });
        CHECK(vp.status == self_spec_status::OK);
        CHECK(vp.draft_recurrent_kv_slots_used == 4 * 16 * 2);
        CHECK(vp.verify_recurrent_kv_slots_after == 103 * 16 * 4);
        CHECK(vp.total_kv_slots_after == 103 * 72);
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.committed_kv_slots_total() == 103 * 72);
        for (int32_t l = 0; l < 16; ++l) {
            for (int32_t loop_i = 0; loop_i < 4; ++loop_i) {
                CHECK(ctrl.verify_recurrent_kv_len_at(l, loop_i) == 103);
            }
        }
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    }

    // Pure recurrent model (input_layers == 0, output_layers == 0).
    {
        self_spec_loop_controller ctrl;
        const auto cfg = make_default_loop_cfg(0, 8, 0, 1, 4, self_spec_loop_kv_mode::PER_LOOP, 32);
        CHECK(ctrl.init(cfg) == self_spec_status::OK);
        CHECK(ctrl.input_kv_len_at(0) == -1);
        CHECK(ctrl.output_kv_len_at(0) == -1);
        CHECK(ctrl.committed_kv_slots_total() == 32 * 8 * 4);
        const auto dp = ctrl.plan_draft_step(2);
        CHECK(dp.status == self_spec_status::OK);
        CHECK(near(dp.expected_flops_ratio, 0.25));
        const auto vp = ctrl.plan_verify_and_rollback({ 7, 8 }, { 7, 8, 9 });
        CHECK(vp.status == self_spec_status::OK);
        CHECK(near(vp.draft_equiv_passes, 0.5));
        CHECK(near(vp.verify_equiv_passes, 1.0));
        CHECK(near(vp.step_equiv_passes, 1.5));
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    }
}

void test_loop_draft_adaptive_draft_len_and_speedup() {
    ++g_tests_run;
    auto cfg = make_default_loop_cfg(4, 16, 4, 1, 4, self_spec_loop_kv_mode::LAST_LOOP, 64);
    cfg.draft_len = 4;
    cfg.min_draft_len = 1;
    cfg.max_draft_len = 8;
    cfg.adapt_window = 4;
    cfg.adapt_min_samples = 4;
    cfg.adapt_step = 2;
    cfg.adapt_cooldown = 1;
    cfg.min_accept_rate = 0.55;
    cfg.high_accept_rate = 0.85;

    self_spec_loop_controller ctrl;
    CHECK(ctrl.init(cfg) == self_spec_status::OK);
    CHECK(ctrl.current_draft_len() == 4);

    // Low acceptance (25%) shrinks draft_len: 4 -> 2 -> 1 (clamped).
    for (int i = 0; i < 4; ++i) {
        const auto dp = ctrl.plan_draft_step();
        CHECK(dp.status == self_spec_status::OK);
        CHECK(dp.n_draft == 4);
        const auto vp = ctrl.plan_verify_and_rollback({ 1, 2, 3, 4 }, { 1, 90, 91, 92, 93 });
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
    }
    CHECK(ctrl.current_draft_len() == 2);
    CHECK(ctrl.draft_len_decreases() == 1);

    // Cooldown step prevents immediate adjustment on first post-change sample.
    CHECK(ctrl.record_accept_sample(0.0) == self_spec_status::OK);
    CHECK(ctrl.current_draft_len() == 2);
    for (int i = 0; i < 10; ++i) {
        const auto dp = ctrl.plan_draft_step();
        CHECK(dp.status == self_spec_status::OK);
        const std::vector<int32_t> draft(static_cast<size_t>(dp.n_draft), 1);
        std::vector<int32_t> target(static_cast<size_t>(dp.n_draft) + 1, 99);
        const auto vp = ctrl.plan_verify_and_rollback(draft, target);
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
    }
    CHECK(ctrl.current_draft_len() == 1);
    CHECK(ctrl.draft_len_decreases() == 2);

    // High acceptance (100%) grows draft_len: 1 -> 3 -> 5 -> 7 -> 8 (clamped).
    for (int i = 0; i < 40; ++i) {
        const auto dp = ctrl.plan_draft_step();
        CHECK(dp.status == self_spec_status::OK);
        const std::vector<int32_t> draft(static_cast<size_t>(dp.n_draft), 5);
        const std::vector<int32_t> target(static_cast<size_t>(dp.n_draft) + 1, 5);
        const auto vp = ctrl.plan_verify_and_rollback(draft, target);
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
    }
    CHECK(ctrl.current_draft_len() == 8);
    CHECK(ctrl.draft_len_increases() == 4);

    // Hysteresis band (75%) holds draft_len steady.
    const uint64_t inc_before = ctrl.draft_len_increases();
    const uint64_t dec_before = ctrl.draft_len_decreases();
    for (int i = 0; i < 12; ++i) {
        const auto dp = ctrl.plan_draft_step(4);
        CHECK(dp.status == self_spec_status::OK);
        const auto vp = ctrl.plan_verify_and_rollback({ 1, 2, 3, 4 }, { 1, 2, 3, 99, 100 });
        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
    }
    CHECK(ctrl.current_draft_len() == 8);
    CHECK(ctrl.draft_len_increases() == inc_before);
    CHECK(ctrl.draft_len_decreases() == dec_before);

    // Exact FLOPs-equivalent speedup check.
    CHECK(ctrl.reset(64) == self_spec_status::OK);
    CHECK(near(ctrl.net_speedup(), 1.0));
    // I=4, R=16, O=4, k_draft=1, k_verify=4, n_draft=4, m=3:
    //   draft_passes  = 4 * (24 / 72) = 4 / 3
    //   verify_passes = 68 / 72 = 17 / 18
    //   step_passes   = 41 / 18
    //   emitted       = 4
    //   speedup       = 4 / (41 / 18) = 72 / 41 > 1.0
    const auto dp_sp = ctrl.plan_draft_step(4);
    CHECK(dp_sp.status == self_spec_status::OK);
    const auto vp_sp = ctrl.plan_verify_and_rollback({ 1, 2, 3, 4 }, { 1, 2, 3, 99, 100 });
    CHECK(ctrl.commit_verify(vp_sp) == self_spec_status::OK);
    CHECK(near(ctrl.total_equiv_full_passes(), 41.0 / 18.0));
    CHECK(near(ctrl.net_speedup(), 72.0 / 41.0));
    CHECK(ctrl.net_speedup() > 1.0);

    // Zero acceptance gives speedup < 1.0.
    CHECK(ctrl.reset(64) == self_spec_status::OK);
    CHECK(ctrl.plan_draft_step(4).status == self_spec_status::OK);
    const auto vp_miss = ctrl.plan_verify_and_rollback({ 1, 2, 3, 4 }, { 99, 2, 3, 4, 5 });
    CHECK(ctrl.commit_verify(vp_miss) == self_spec_status::OK);
    CHECK(near(ctrl.net_speedup(), 18.0 / 41.0));
    CHECK(ctrl.net_speedup() < 1.0);
}

void test_loop_draft_fail_closed_validation() {
    ++g_tests_run;
    self_spec_loop_controller uninit;
    CHECK(!uninit.is_initialized());
    CHECK(uninit.verify_invariants() == self_spec_status::INVALID_STATE);
    CHECK(uninit.plan_draft_step().status == self_spec_status::INVALID_STATE);
    CHECK(uninit.plan_draft_step(2).status == self_spec_status::INVALID_STATE);
    CHECK(uninit.record_accept_sample(0.5) == self_spec_status::INVALID_STATE);
    CHECK(uninit.reset(0) == self_spec_status::INVALID_STATE);
    CHECK(std::isnan(uninit.flops_ratio_for_k(1)));
    CHECK(uninit.committed_kv_slots_total() == -1);

    // Invalid partitions.
    {
        auto cfg = make_default_loop_cfg();
        cfg.input_layers = -1;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg = make_default_loop_cfg();
        cfg.recurrent_layers = 0;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg = make_default_loop_cfg();
        cfg.output_layers = -1;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg = make_default_loop_cfg();
        cfg.input_layers = std::numeric_limits<int32_t>::max();
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
    }

    // Invalid loop budgets and kv_mode.
    {
        auto cfg = make_default_loop_cfg();
        cfg.k_draft = 0;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.k_draft = 4;
        cfg.k_verify = 4;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.k_verify = 3;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg = make_default_loop_cfg();
        cfg.k_verify = self_spec_loop_config::k_max_loops + 1;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg = make_default_loop_cfg();
        cfg.kv_mode = static_cast<self_spec_loop_kv_mode>(99);
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
    }

    // Invalid draft length bounds and adaptation parameters.
    {
        auto cfg = make_default_loop_cfg();
        cfg.draft_len = 0;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_LENGTH);
        cfg.draft_len = self_spec_loop_config::k_max_draft_len + 1;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_LENGTH);
        cfg = make_default_loop_cfg();
        cfg.draft_len = 4;
        cfg.min_draft_len = 5;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.min_draft_len = 1;
        cfg.max_draft_len = 3;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg.max_draft_len = self_spec_loop_config::k_max_draft_len + 1;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_LENGTH);
        cfg = make_default_loop_cfg();
        cfg.prompt_len = -1;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_LENGTH);
        cfg = make_default_loop_cfg();
        cfg.adapt_window = 0;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg = make_default_loop_cfg();
        cfg.adapt_min_samples = cfg.adapt_window + 1;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg = make_default_loop_cfg();
        cfg.adapt_step = 0;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
        cfg = make_default_loop_cfg();
        cfg.adapt_cooldown = -1;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
    }

    // NaN / Inf / out-of-range floats.
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double inf  = std::numeric_limits<double>::infinity();
        const double ninf = -std::numeric_limits<double>::infinity();

        auto cfg = make_default_loop_cfg();
        cfg.min_accept_rate = qnan;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_FLOAT);
        cfg.min_accept_rate = inf;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_FLOAT);
        cfg.min_accept_rate = -0.1;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_FLOAT);
        cfg.min_accept_rate = 0.5;
        cfg.high_accept_rate = ninf;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_FLOAT);
        cfg.high_accept_rate = 1.1;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_FLOAT);
        cfg.high_accept_rate = 0.4;
        CHECK(self_spec_loop_controller::validate_config(cfg) == self_spec_status::INVALID_CONFIG);
    }

    // Runtime errors, KV skew, tampered floats, stale plans, and INT64_MAX guard.
    {
        self_spec_loop_controller ctrl;
        const auto cfg = make_default_loop_cfg(4, 16, 4, 1, 4, self_spec_loop_kv_mode::PER_LOOP, 10);
        CHECK(ctrl.init(cfg) == self_spec_status::OK);
        CHECK(std::isnan(ctrl.flops_ratio_for_k(-1)));
        CHECK(std::isnan(ctrl.flops_ratio_for_k(5)));

        // Verify before draft fails.
        CHECK(ctrl.plan_verify_and_rollback({ 1 }, { 1, 2 }).status == self_spec_status::INVALID_STATE);

        // Bad draft lengths do not mutate state.
        CHECK(ctrl.plan_draft_step(0).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.plan_draft_step(-2).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.plan_draft_step(cfg.max_draft_len + 1).status == self_spec_status::INVALID_LENGTH);
        CHECK(!ctrl.is_draft_pending());
        CHECK(ctrl.is_kv_synchronized());

        // Valid draft step.
        const auto dp1 = ctrl.plan_draft_step(3);
        CHECK(dp1.status == self_spec_status::OK);
        // Double draft fails closed.
        CHECK(ctrl.plan_draft_step(3).status == self_spec_status::INVALID_STATE);
        // Token length mismatches fail closed.
        CHECK(ctrl.plan_verify_and_rollback({}, { 1 }).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.plan_verify_and_rollback({ 1, 2 }, { 1, 2, 3 }).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.plan_verify_and_rollback({ 1, 2, 3 }, { 1, 2, 3 }).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.plan_verify_and_rollback({ 1, 2, 3 }, { 1, 2, 3, 4, 5 }).status == self_spec_status::INVALID_LENGTH);

        // NaN/Inf/out-of-range acceptance sample fails closed.
        CHECK(ctrl.record_accept_sample(std::numeric_limits<double>::quiet_NaN()) == self_spec_status::INVALID_FLOAT);
        CHECK(ctrl.record_accept_sample(std::numeric_limits<double>::infinity()) == self_spec_status::INVALID_FLOAT);
        CHECK(ctrl.record_accept_sample(-0.01) == self_spec_status::INVALID_FLOAT);
        CHECK(ctrl.record_accept_sample(1.01) == self_spec_status::INVALID_FLOAT);

        const auto vp1 = ctrl.plan_verify_and_rollback({ 1, 2, 3 }, { 1, 2, 9, 4 });
        CHECK(vp1.status == self_spec_status::OK);

        // Tampered float fields fail closed with INVALID_FLOAT.
        {
            auto t = vp1;
            t.step_accept_rate = std::numeric_limits<double>::quiet_NaN();
            CHECK(ctrl.commit_verify(t) == self_spec_status::INVALID_FLOAT);
            t = vp1;
            t.step_equiv_passes = std::numeric_limits<double>::infinity();
            CHECK(ctrl.commit_verify(t) == self_spec_status::INVALID_FLOAT);
            t = vp1;
            t.draft_equiv_passes = -1.0;
            CHECK(ctrl.commit_verify(t) == self_spec_status::INVALID_FLOAT);
        }

        // Tampered KV watermark fields fail closed with KV_SKEW_DETECTED.
        {
            auto t = vp1;
            t.input_kv_len_after += 1;
            CHECK(ctrl.commit_verify(t) == self_spec_status::KV_SKEW_DETECTED);
            t = vp1;
            t.input_truncate_to += 1;
            CHECK(ctrl.commit_verify(t) == self_spec_status::KV_SKEW_DETECTED);
            t = vp1;
            t.input_discarded_tokens += 1;
            CHECK(ctrl.commit_verify(t) == self_spec_status::KV_SKEW_DETECTED);
            t = vp1;
            t.verify_prefill_count += 1;
            CHECK(ctrl.commit_verify(t) == self_spec_status::KV_SKEW_DETECTED);
            t = vp1;
            t.verify_batch_end += 1;
            CHECK(ctrl.commit_verify(t) == self_spec_status::KV_SKEW_DETECTED);
            t = vp1;
            t.gdp_state_pos_after += 1;
            CHECK(ctrl.commit_verify(t) == self_spec_status::KV_SKEW_DETECTED);
            t = vp1;
            t.output_kv_len_after += 1;
            CHECK(ctrl.commit_verify(t) == self_spec_status::KV_SKEW_DETECTED);
            t = vp1;
            t.verify_recurrent_kv_slots_after += 1;
            CHECK(ctrl.commit_verify(t) == self_spec_status::KV_SKEW_DETECTED);
            t = vp1;
            t.total_kv_slots_after += 1;
            CHECK(ctrl.commit_verify(t) == self_spec_status::KV_SKEW_DETECTED);
        }
        CHECK(ctrl.is_draft_pending());

        // Stale plan after abort + identical new draft is rejected by plan_id.
        CHECK(ctrl.abort_draft() == self_spec_status::OK);
        const auto dp2 = ctrl.plan_draft_step(3);
        CHECK(dp2.status == self_spec_status::OK);
        CHECK(dp2.base_pos == dp1.base_pos);
        CHECK(dp2.plan_id != dp1.plan_id);
        CHECK(ctrl.commit_verify(vp1) == self_spec_status::INVALID_STATE);

        auto vp_zero_id = ctrl.plan_verify_and_rollback({ 1, 2, 3 }, { 1, 2, 9, 4 });
        CHECK(vp_zero_id.status == self_spec_status::OK);
        auto vp2 = vp_zero_id;
        vp_zero_id.plan_id = 0;
        CHECK(ctrl.commit_verify(vp_zero_id) == self_spec_status::INVALID_STATE);

        // Stale plan after reset to same prompt_len is rejected.
        CHECK(ctrl.reset(10) == self_spec_status::OK);
        CHECK(ctrl.plan_draft_step(3).status == self_spec_status::OK);
        CHECK(ctrl.commit_verify(vp2) == self_spec_status::INVALID_STATE);
        const auto vp3 = ctrl.plan_verify_and_rollback({ 1, 2, 3 }, { 1, 2, 9, 4 });
        CHECK(ctrl.commit_verify(vp3) == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);

        // Negative reset and failed re-init do not corrupt existing state.
        const int64_t saved_pos = ctrl.committed_pos();
        CHECK(ctrl.reset(-1) == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.committed_pos() == saved_pos);
        auto bad_cfg = cfg;
        bad_cfg.k_draft = 8;
        CHECK(ctrl.init(bad_cfg) == self_spec_status::INVALID_CONFIG);
        CHECK(ctrl.committed_pos() == saved_pos);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);

        // INT64_MAX overflow guard on draft planning and slot accounting.
        CHECK(ctrl.reset(std::numeric_limits<int64_t>::max() - 2) == self_spec_status::OK);
        CHECK(ctrl.committed_kv_slots_total() == -1);
        CHECK(ctrl.plan_draft_step(2).status == self_spec_status::INVALID_LENGTH);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.plan_draft_step(1).status == self_spec_status::OK);
        const auto vp_max = ctrl.plan_verify_and_rollback({ 7 }, { 7, 8 });
        CHECK(vp_max.status == self_spec_status::OK);
        CHECK(vp_max.total_kv_slots_after == -1);
        CHECK(ctrl.commit_verify(vp_max) == self_spec_status::OK);
        CHECK(ctrl.committed_pos() == std::numeric_limits<int64_t>::max());
        CHECK(ctrl.gdp_state_pos() == std::numeric_limits<int64_t>::max());
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
    }

    CHECK(self_spec_loop_kv_mode_str(self_spec_loop_kv_mode::LAST_LOOP)[0] == 'L');
    CHECK(self_spec_loop_kv_mode_str(self_spec_loop_kv_mode::PER_LOOP)[0] == 'P');
}

void test_loop_draft_randomized_fuzz_2000_steps() {
    ++g_tests_run;
    std::mt19937 rng(20261223u);
    std::uniform_int_distribution<int32_t> io_dist(0, 8);
    std::uniform_int_distribution<int32_t> rec_dist(1, 16);
    std::uniform_int_distribution<int32_t> kd_dist(1, 4);
    std::uniform_int_distribution<int32_t> mode_dist(0, 1);
    std::uniform_int_distribution<int32_t> draft_dist(1, 8);
    std::uniform_int_distribution<int32_t> window_dist(1, 16);
    std::uniform_int_distribution<int32_t> step_dist(1, 3);
    std::uniform_int_distribution<int32_t> cooldown_dist(0, 3);
    std::uniform_int_distribution<int32_t> prompt_dist(0, 1024);
    std::uniform_int_distribution<int32_t> token_dist(0, 31);
    std::uniform_int_distribution<int32_t> action_dist(0, 9);

    auto random_cfg = [&]() {
        self_spec_loop_config cfg;
        cfg.input_layers = io_dist(rng);
        cfg.recurrent_layers = rec_dist(rng);
        cfg.output_layers = io_dist(rng);
        cfg.k_draft = kd_dist(rng);
        cfg.k_verify = cfg.k_draft + std::uniform_int_distribution<int32_t>(1, 4)(rng);
        cfg.kv_mode = mode_dist(rng) == 0 ? self_spec_loop_kv_mode::LAST_LOOP : self_spec_loop_kv_mode::PER_LOOP;
        cfg.draft_len = draft_dist(rng);
        cfg.min_draft_len = std::uniform_int_distribution<int32_t>(1, cfg.draft_len)(rng);
        cfg.max_draft_len = std::uniform_int_distribution<int32_t>(cfg.draft_len, 16)(rng);
        cfg.adapt_window = window_dist(rng);
        cfg.adapt_min_samples = std::uniform_int_distribution<int32_t>(1, cfg.adapt_window)(rng);
        cfg.adapt_step = step_dist(rng);
        cfg.adapt_cooldown = cooldown_dist(rng);
        cfg.min_accept_rate = 0.45;
        cfg.high_accept_rate = 0.85;
        cfg.prompt_len = prompt_dist(rng);
        return cfg;
    };

    self_spec_loop_config cfg = random_cfg();
    self_spec_loop_controller ctrl;
    CHECK(ctrl.init(cfg) == self_spec_status::OK);
    CHECK(ctrl.verify_invariants() == self_spec_status::OK);

    int64_t expected_pos = cfg.prompt_len;
    uint64_t expected_emitted = 0;

    for (int step = 0; step < 2000; ++step) {
        if (step > 0 && step % 250 == 0) {
            cfg = random_cfg();
            CHECK(ctrl.init(cfg) == self_spec_status::OK);
            CHECK(ctrl.verify_invariants() == self_spec_status::OK);
            CHECK(ctrl.is_kv_synchronized());
            expected_pos = cfg.prompt_len;
            expected_emitted = 0;
        }

        const int32_t n_draft = (step % 2 == 0)
            ? ctrl.current_draft_len()
            : std::uniform_int_distribution<int32_t>(1, cfg.max_draft_len)(rng);
        const auto dp = ctrl.plan_draft_step(n_draft);
        CHECK(dp.status == self_spec_status::OK);
        CHECK(dp.base_pos == expected_pos);
        CHECK(dp.input_kv_target == expected_pos + n_draft);
        CHECK(dp.verify_recurrent_kv_target == expected_pos);
        CHECK(dp.output_kv_target == expected_pos);
        CHECK(dp.gdp_state_pos_target == expected_pos);
        CHECK(ctrl.verify_invariants() == self_spec_status::OK);

        if (action_dist(rng) == 0) {
            CHECK(ctrl.abort_draft() == self_spec_status::OK);
            CHECK(ctrl.is_kv_synchronized());
            CHECK(ctrl.committed_pos() == expected_pos);
            CHECK(ctrl.gdp_state_pos() == expected_pos);
            CHECK(ctrl.verify_invariants() == self_spec_status::OK);
            continue;
        }

        std::vector<int32_t> draft(static_cast<size_t>(n_draft));
        std::vector<int32_t> target(static_cast<size_t>(n_draft) + 1);
        const int32_t match_len = std::uniform_int_distribution<int32_t>(0, n_draft)(rng);
        for (int32_t i = 0; i < n_draft; ++i) {
            const int32_t tok = token_dist(rng);
            draft[static_cast<size_t>(i)] = tok;
            if (i < match_len) {
                target[static_cast<size_t>(i)] = tok;
            } else if (i == match_len) {
                target[static_cast<size_t>(i)] = tok + 1;
            } else {
                target[static_cast<size_t>(i)] = token_dist(rng);
            }
        }
        target[static_cast<size_t>(n_draft)] = token_dist(rng);

        const auto vp = ctrl.plan_verify_and_rollback(draft, target);
        CHECK(vp.status == self_spec_status::OK);
        CHECK(vp.n_accepted == match_len);
        CHECK(vp.n_emitted == match_len + 1);
        CHECK(vp.kv_rollback_to == expected_pos + match_len + 1);
        CHECK(vp.gdp_state_pos_after == vp.kv_rollback_to);
        CHECK(vp.input_truncate_to == expected_pos + match_len);
        CHECK(vp.input_discarded_tokens == n_draft - match_len);
        CHECK(vp.verify_prefill_count == match_len + 1);

        CHECK(ctrl.commit_verify(vp) == self_spec_status::OK);
        expected_pos += match_len + 1;
        expected_emitted += static_cast<uint64_t>(match_len + 1);

        CHECK(ctrl.verify_invariants() == self_spec_status::OK);
        CHECK(ctrl.is_kv_synchronized());
        CHECK(ctrl.committed_pos() == expected_pos);
        CHECK(ctrl.gdp_state_pos() == expected_pos);
        CHECK(ctrl.total_tokens_emitted() == expected_emitted);
        CHECK(ctrl.current_draft_len() >= cfg.min_draft_len &&
              ctrl.current_draft_len() <= cfg.max_draft_len);
        CHECK(std::isfinite(ctrl.net_speedup()) && ctrl.net_speedup() > 0.0);
    }
}

// closed-form reference for the CASS planner: E[r] = (1 - alpha^(r+1)) / (1 - alpha)
double cass_ref_tokens(int32_t r, double alpha) {
    if (alpha >= 1.0) {
        return static_cast<double>(r + 1);
    }
    return (1.0 - std::pow(alpha, static_cast<double>(r + 1))) / (1.0 - alpha);
}

double cass_ref_speedup(int32_t r, double alpha, double c_target, double c_draft, double c_verify) {
    return cass_ref_tokens(r, alpha) * c_target / (static_cast<double>(r) * c_draft + c_verify);
}

int32_t cass_ref_r_star(int32_t r_max, double alpha, double c_target, double c_draft, double c_verify, double * best_out) {
    double best = 0.0;
    int32_t best_r = 1;
    for (int32_t r = 1; r <= r_max; ++r) {
        const double s = cass_ref_speedup(r, alpha, c_target, c_draft, c_verify);
        if (s > best) {
            best = s;
            best_r = r;
        }
    }
    if (best_out) {
        *best_out = best;
    }
    return best_r;
}

void test_cass_dory2_cost_pricing_and_r_star() {
    ++g_tests_run;
    // Dory 2.0: 14 Pre / 24 Core (4 loops) / 14 Coda, loop_draft at 1 loop
    const int32_t n_pre = 14, n_core = 24, n_coda = 14, target = 4, draft = 1;
    for (const double alpha : { 0.0, 0.3, 0.55, 0.7, 0.85, 0.99, 1.0 }) {
        const int64_t kv_len = 4096;
        const int32_t r_max = 16;
        const auto p = plan_loop_self_spec(n_pre, n_core, n_coda, target, draft, alpha, kv_len, r_max, 1.02);
        CHECK(p.status == self_spec_status::OK);
        CHECK(p.cost_target_pass == 14 + 4 * 24 + 14);
        CHECK(p.cost_draft_pass == 14 + 1 * 24 + 14);
        CHECK(p.cost_verify_pass == 4 * 24 + 14);
        CHECK(p.speedup_by_r.size() == static_cast<size_t>(r_max));

        double best = 0.0;
        const int32_t r_ref = cass_ref_r_star(r_max, alpha, 124.0, 52.0, 110.0, &best);
        CHECK(p.r_star == r_ref);
        CHECK(near(p.expected_speedup_star, best, 1e-12));
        CHECK(near(p.expected_tokens_star, cass_ref_tokens(r_ref, alpha), 1e-12));
        CHECK(p.cost_step_star == static_cast<int64_t>(r_ref) * 52 + 110);
        CHECK(p.verify_kv_span_star == kv_len + r_ref + 1);
        CHECK(p.draft_kv_span_max == kv_len + r_ref);
        for (int32_t r = 1; r <= r_max; ++r) {
            CHECK(near(p.speedup_by_r[static_cast<size_t>(r - 1)], cass_ref_speedup(r, alpha, 124.0, 52.0, 110.0), 1e-12));
            CHECK(p.speedup_by_r[static_cast<size_t>(r - 1)] <= p.expected_speedup_star + 1e-12);
        }
        // the argmax is the first maximum: a tie never selects a larger horizon
        for (int32_t r = 1; r < p.r_star; ++r) {
            CHECK(p.speedup_by_r[static_cast<size_t>(r - 1)] < p.expected_speedup_star - 1e-12);
        }
    }

    // hand-checked values: alpha = 0.7 -> E[r] = (1 - 0.7^(r+1)) / 0.3
    {
        const auto p = plan_loop_self_spec(n_pre, n_core, n_coda, target, draft, 0.7, 1000, 32, 1.02);
        CHECK(p.status == self_spec_status::OK);
        CHECK(near(p.speedup_by_r[0], 1.7 * 124.0 / 162.0, 1e-12));
        CHECK(near(p.speedup_by_r[1], 2.19 * 124.0 / 214.0, 1e-12));
        CHECK(near(p.speedup_by_r[2], 2.533 * 124.0 / 266.0, 1e-12));
        CHECK(!p.pause);
        CHECK(p.acceptance_alpha_min >= 0.0 && p.acceptance_alpha_min <= 1.0);
    }

    // alpha = 1 accepts every draft token: E[r] = r + 1 exactly, so the horizon grows to r_max
    {
        const auto p = plan_loop_self_spec(n_pre, n_core, n_coda, target, draft, 1.0, 0, 8, 1.02);
        CHECK(p.status == self_spec_status::OK);
        CHECK(p.r_star == 8);
        CHECK(near(p.expected_tokens_star, 9.0, 0.0));
        CHECK(near(p.expected_speedup_star, 9.0 * 124.0 / (8 * 52.0 + 110.0), 0.0));
        CHECK(!p.pause);
        CHECK(p.acceptance_alpha_min > 0.0 && p.acceptance_alpha_min < 1.0);
    }
}

void test_cass_kv_length_invariance() {
    ++g_tests_run;
    self_spec_cass_plan ref;
    bool have_ref = false;
    for (const int64_t kv_len : { int64_t(0), int64_t(1), int64_t(511), int64_t(4096), int64_t(1) << 20 }) {
        const auto p = plan_loop_self_spec(14, 24, 14, 4, 1, 0.7, kv_len, 16, 1.02);
        CHECK(p.status == self_spec_status::OK);
        if (!have_ref) {
            ref = p;
            have_ref = true;
        } else {
            // a batched verify reads weights and KV once per layer-visit: the price is KV-length-invariant
            CHECK(p.r_star == ref.r_star);
            CHECK(p.pause == ref.pause);
            CHECK(near(p.expected_speedup_star, ref.expected_speedup_star, 0.0));
            CHECK(p.acceptance_alpha_min == ref.acceptance_alpha_min);
            CHECK(p.speedup_by_r == ref.speedup_by_r);
        }
        CHECK(p.verify_kv_span_star == kv_len + p.r_star + 1);
        CHECK(p.draft_kv_span_max == kv_len + p.r_star);
    }
    CHECK(have_ref);
}

void test_cass_pause_gate_and_alpha_min() {
    ++g_tests_run;
    // Dory 2.0 pricing: S(1) = (1 + alpha) * 124 / 162 beats 1.02 above alpha = 1.02 * 162 / 124 - 1
    {
        const double alpha_min = 1.02 * 162.0 / 124.0 - 1.0;
        const auto p = plan_loop_self_spec(14, 24, 14, 4, 1, alpha_min + 1e-6, 512, 16, 1.02);
        CHECK(p.status == self_spec_status::OK);
        CHECK(!p.pause);
        CHECK(near(p.acceptance_alpha_min, alpha_min, 1e-9));
        const auto q = plan_loop_self_spec(14, 24, 14, 4, 1, alpha_min - 1e-6, 512, 16, 1.02);
        CHECK(q.status == self_spec_status::OK);
        CHECK(q.pause);
        CHECK(near(q.expected_speedup_star, q.speedup_by_r[0], 1e-12));
    }

    // alpha = 0 never accepts: only the bonus token is emitted, which never pays for the verify pass
    {
        const auto p = plan_loop_self_spec(14, 24, 14, 4, 1, 0.0, 512, 16, 1.02);
        CHECK(p.status == self_spec_status::OK);
        CHECK(p.pause);
        CHECK(p.r_star == 1);
        CHECK(near(p.expected_tokens_star, 1.0, 0.0));
        CHECK(near(p.expected_speedup_star, 124.0 / 162.0, 1e-12));
    }

    // no Pre block and a draft at the target depth: the draft is the target, so even alpha = 1 stays at 1.0x
    {
        const auto p = plan_loop_self_spec(0, 24, 14, 4, 4, 1.0, 512, 16, 1.02);
        CHECK(p.status == self_spec_status::OK);
        CHECK(p.pause);
        CHECK(near(p.expected_speedup_star, 1.0, 1e-12));
        CHECK(p.acceptance_alpha_min == -1.0);
        for (double s : p.speedup_by_r) {
            CHECK(near(s, 1.0, 1e-12));
        }
    }

    // alpha = 0 never pays for any geometry: cost_draft + cost_verify exceeds cost_target by
    // draft_loops * n_core + n_coda, so the bonus-only speedup is structurally below 1.0x
    {
        const auto p = plan_loop_self_spec(0, 1, 0, 1, 1, 0.0, 512, 16, 1.0 + 1e-9);
        CHECK(p.status == self_spec_status::OK);
        CHECK(p.pause);
        CHECK(near(p.expected_speedup_star, 1.0 / 2.0, 0.0));
        CHECK(p.acceptance_alpha_min == -1.0);
    }

    // the pause gate is a strict threshold: S(r*) == pause_threshold pauses, strictly below unpauses
    {
        const double exact_s = 2.0 * 124.0 / 162.0;
        const auto p = plan_loop_self_spec(14, 24, 14, 4, 1, 1.0, 512, 1, exact_s);
        CHECK(p.status == self_spec_status::OK);
        CHECK(p.pause);
        const auto q = plan_loop_self_spec(14, 24, 14, 4, 1, 1.0, 512, 1, exact_s - 1e-12);
        CHECK(q.status == self_spec_status::OK);
        CHECK(!q.pause);
    }
}

void test_cass_matches_loop_controller_accounting() {
    ++g_tests_run;
    // the planner's per-step cost equals self_spec_loop_controller's equiv-pass accounting for every (r, k)
    for (const int32_t r : { 1, 2, 3, 4, 6, 8 }) {
        auto cfg = make_default_loop_cfg(14, 24, 14, 1, 4, self_spec_loop_kv_mode::LAST_LOOP, 64);
        cfg.draft_len = 8;
        cfg.max_draft_len = 8;
        self_spec_loop_controller ctrl;
        CHECK(ctrl.init(cfg) == self_spec_status::OK);
        for (int32_t k = 0; k <= r; ++k) {
            self_spec_loop_controller c = ctrl;
            const auto dp = c.plan_draft_step(r);
            CHECK(dp.status == self_spec_status::OK);
            std::vector<int32_t> draft(static_cast<size_t>(r), 0);
            std::vector<int32_t> target(static_cast<size_t>(r) + 1, 0);
            for (int32_t i = 0; i < r; ++i) {
                draft[static_cast<size_t>(i)] = 10 + i;
                target[static_cast<size_t>(i)] = (i < k) ? (10 + i) : (10 + i + 1);
            }
            const auto vp = c.plan_verify_and_rollback(draft, target);
            CHECK(vp.status == self_spec_status::OK);
            CHECK(vp.n_accepted == k);

            const auto p = plan_loop_self_spec(14, 24, 14, 4, 1, 0.5, 64, 8, 1.02);
            const double step = (static_cast<double>(r) * p.cost_draft_pass + p.cost_verify_pass) / static_cast<double>(p.cost_target_pass);
            CHECK(near(vp.step_equiv_passes, step, 1e-12));
            CHECK(near(vp.draft_equiv_passes, static_cast<double>(r) * p.cost_draft_pass / p.cost_target_pass, 1e-12));
            CHECK(near(vp.verify_equiv_passes, static_cast<double>(p.cost_verify_pass) / p.cost_target_pass, 1e-12));
            // realized speedup with k accepted tokens == planner speedup with E[r] replaced by k + 1
            CHECK(near(static_cast<double>(k + 1) / vp.step_equiv_passes,
                       static_cast<double>(k + 1) * static_cast<double>(p.cost_target_pass) /
                           (static_cast<double>(r) * static_cast<double>(p.cost_draft_pass) + static_cast<double>(p.cost_verify_pass)),
                       1e-12));
        }
    }
}

void test_cass_fail_closed() {
    ++g_tests_run;
    const auto ok = plan_loop_self_spec(14, 24, 14, 4, 1, 0.7, 128, 8, 1.02);
    CHECK(ok.status == self_spec_status::OK);

    struct Case {
        self_spec_status want;
        int32_t n_pre, n_core, n_coda, target, draft;
        double alpha;
        int64_t kv_len;
        int32_t r_max;
        double thr;
    };
    const Case cases[] = {
        { self_spec_status::INVALID_CONFIG,  -1, 24, 14, 4, 1, 0.7, 128, 8, 1.02 },
        { self_spec_status::INVALID_CONFIG,  14,  0, 14, 4, 1, 0.7, 128, 8, 1.02 },
        { self_spec_status::INVALID_CONFIG,  14, 24, -1, 4, 1, 0.7, 128, 8, 1.02 },
        { self_spec_status::INVALID_CONFIG,  14, 24, 14, 0, 1, 0.7, 128, 8, 1.02 },
        { self_spec_status::INVALID_CONFIG,  14, 24, 14, 4, 0, 0.7, 128, 8, 1.02 },
        { self_spec_status::INVALID_CONFIG,  14, 24, 14, 4, 5, 0.7, 128, 8, 1.02 },
        { self_spec_status::INVALID_CONFIG,  14, 24, 14, 65, 1, 0.7, 128, 8, 1.02 },
        { self_spec_status::INVALID_LENGTH,  14, 24, 14, 4, 1, 0.7,  -1, 8, 1.02 },
        { self_spec_status::INVALID_LENGTH,  14, 24, 14, 4, 1, 0.7, 128, 0, 1.02 },
        { self_spec_status::INVALID_LENGTH,  14, 24, 14, 4, 1, 0.7, 128, 33, 1.02 },
        { self_spec_status::INVALID_LENGTH,  14, 24, 14, 4, 1, 0.7, std::numeric_limits<int64_t>::max(), 8, 1.02 },
        { self_spec_status::INVALID_FLOAT,   14, 24, 14, 4, 1, -0.01, 128, 8, 1.02 },
        { self_spec_status::INVALID_FLOAT,   14, 24, 14, 4, 1, 1.01, 128, 8, 1.02 },
        { self_spec_status::INVALID_FLOAT,   14, 24, 14, 4, 1, std::numeric_limits<double>::quiet_NaN(), 128, 8, 1.02 },
        { self_spec_status::INVALID_FLOAT,   14, 24, 14, 4, 1, 0.7, 128, 8, 0.99 },
        { self_spec_status::INVALID_FLOAT,   14, 24, 14, 4, 1, 0.7, 128, 8, std::numeric_limits<double>::infinity() },
    };
    for (const auto & c : cases) {
        const auto p = plan_loop_self_spec(c.n_pre, c.n_core, c.n_coda, c.target, c.draft, c.alpha, c.kv_len, c.r_max, c.thr);
        CHECK(p.status == c.want);
        CHECK(p.r_star == 0 && p.speedup_by_r.empty());
        CHECK(p.cost_target_pass == 0 && p.cost_step_star == 0 && p.pause);
    }
}

void test_cass_randomized_parity_with_closed_form() {
    ++g_tests_run;
    std::mt19937 rng(261246493u);
    auto geom = std::uniform_int_distribution<int32_t>(0, 64);
    auto loops = std::uniform_int_distribution<int32_t>(1, 16);
    auto alpha_dist = std::uniform_real_distribution<double>(0.0, 1.0);
    for (int iter = 0; iter < 500; ++iter) {
        const int32_t n_pre = geom(rng), n_core = 1 + geom(rng), n_coda = geom(rng);
        const int32_t target = loops(rng);
        const int32_t draft = std::uniform_int_distribution<int32_t>(1, target)(rng);
        const double alpha = alpha_dist(rng);
        const int32_t r_max = std::uniform_int_distribution<int32_t>(1, 32)(rng);
        const auto p = plan_loop_self_spec(n_pre, n_core, n_coda, target, draft, alpha, 0, r_max, 1.02);
        CHECK(p.status == self_spec_status::OK);
        const double c_t = static_cast<double>(p.cost_target_pass);
        const double c_d = static_cast<double>(p.cost_draft_pass);
        const double c_v = static_cast<double>(p.cost_verify_pass);
        CHECK(p.cost_target_pass == n_pre + static_cast<int64_t>(target) * n_core + n_coda);
        CHECK(p.cost_draft_pass == n_pre + static_cast<int64_t>(draft) * n_core + n_coda);
        CHECK(p.cost_verify_pass == static_cast<int64_t>(target) * n_core + n_coda);
        double best = 0.0;
        const int32_t r_ref = cass_ref_r_star(r_max, alpha, c_t, c_d, c_v, &best);
        CHECK(p.r_star == r_ref);
        CHECK(near(p.expected_speedup_star, best, 1e-9));
        CHECK(p.pause == !(best > 1.02));
        if (p.acceptance_alpha_min >= 0.0) {
            double s_above = 0.0;
            cass_ref_r_star(r_max, std::min(1.0, p.acceptance_alpha_min + 1e-9), c_t, c_d, c_v, &s_above);
            CHECK(s_above > 1.02);
            if (p.acceptance_alpha_min > 1e-9) {
                double s_below = 0.0;
                cass_ref_r_star(r_max, p.acceptance_alpha_min - 1e-9, c_t, c_d, c_v, &s_below);
                CHECK(s_below <= 1.02);
            }
        } else {
            double s_one = 0.0;
            cass_ref_r_star(r_max, 1.0, c_t, c_d, c_v, &s_one);
            CHECK(s_one <= 1.02);
        }
    }
}

} // namespace

int main() {
    test_draft_verify_rollback_kv_sync();
    test_adaptive_exit_layer();
    test_net_speedup_realistic();
    test_fail_closed_validation();
    test_randomized_fuzz_2000_steps();

    test_loop_draft_verify_rollback_kv_sync();
    test_loop_draft_kv_modes_last_vs_per_loop();
    test_loop_draft_adaptive_draft_len_and_speedup();
    test_loop_draft_fail_closed_validation();
    test_loop_draft_randomized_fuzz_2000_steps();

    test_cass_dory2_cost_pricing_and_r_star();
    test_cass_kv_length_invariance();
    test_cass_pause_gate_and_alpha_min();
    test_cass_matches_loop_controller_accounting();
    test_cass_fail_closed();
    test_cass_randomized_parity_with_closed_form();

    if (g_failures != 0) {
        std::fprintf(stderr, "test-self-spec-draft: %d failure(s) across %d test groups\n", g_failures, g_tests_run);
        return 1;
    }
    std::printf("test-self-spec-draft: ALL %d test groups passed (0 failures)\n", g_tests_run);
    return 0;
}
