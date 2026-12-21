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

int main() {
    test_draft_verify_rollback_kv_sync();
    test_adaptive_exit_layer();
    test_net_speedup_realistic();
    test_fail_closed_validation();
    test_randomized_fuzz_2000_steps();

    if (g_failures != 0) {
        std::fprintf(stderr, "test-self-spec-draft: %d failure(s) across %d test groups\n", g_failures, g_tests_run);
        return 1;
    }
    std::printf("test-self-spec-draft: ALL %d test groups passed (0 failures)\n", g_tests_run);
    return 0;
}
