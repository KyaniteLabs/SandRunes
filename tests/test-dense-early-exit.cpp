// Standalone ASan/UBSan unit tests for common/dense-early-exit.h (MO-11).

#include "../common/dense-early-exit.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_tests_run = 0;
int g_tests_failed = 0;

void check_impl(bool cond, const char * expr, int line) {
    ++g_tests_run;
    if (!cond) {
        ++g_tests_failed;
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

dense_early_exit_observation make_confident_obs(int32_t layer, int32_t tok = 42) {
    dense_early_exit_observation obs;
    obs.layer_index = layer;
    obs.top1_token_id = tok;
    obs.top2_token_id = tok + 1;
    obs.p_top1 = 0.88;
    obs.p_top2 = 0.05;
    obs.normalized_entropy = 0.12;
    return obs;
}

dense_early_exit_observation make_ambiguous_obs(int32_t layer, int32_t tok = 42) {
    dense_early_exit_observation obs;
    obs.layer_index = layer;
    obs.top1_token_id = tok;
    obs.top2_token_id = tok + 1;
    obs.p_top1 = 0.32;
    obs.p_top2 = 0.28;
    obs.normalized_entropy = 0.85;
    return obs;
}

void test_confident_exit_vs_ambiguous_and_prefill() {
    dense_early_exit_config cfg;
    cfg.n_layers = 32;
    cfg.min_exit_layer = 12;
    cfg.check_stride = 2;
    cfg.patience = 2;
    cfg.min_margin = 0.35;
    cfg.max_entropy = 0.40;
    cfg.max_kv_lag = 8;
    cfg.audit_every_n = 0;
    cfg.kv_sync_mode = dense_early_exit_kv_sync_mode::DEFERRED_BATCH_BACKFILL;

    dense_early_exit_controller ctrl;
    CHECK(ctrl.init(cfg) == dense_early_exit_status::OK);
    CHECK(ctrl.verify_invariants());

    // 1. Prefill tokens must ALWAYS force full depth even when confident.
    for (int64_t pos = 0; pos < 4; ++pos) {
        dense_early_exit_token_decision tdec;
        CHECK(ctrl.begin_token(pos, true, tdec) == dense_early_exit_status::OK);
        CHECK(tdec.force_full_pass);
        CHECK(tdec.reason == dense_early_exit_reason::PREFILL_FORCED_FULL);

        dense_early_exit_layer_decision ldec;
        CHECK(ctrl.observe_layer(make_confident_obs(12), ldec) == dense_early_exit_status::OK);
        CHECK(ldec.action == dense_early_exit_action::FORCE_FULL_PASS);

        dense_early_exit_kv_plan plan;
        CHECK(ctrl.finish_token(15, 42, plan) == dense_early_exit_status::INVALID_STATE);
        CHECK(ctrl.finish_token(cfg.n_layers, 42, plan) == dense_early_exit_status::OK);
        CHECK(plan.kind == dense_early_exit_kv_plan_kind::NONE);
        CHECK(ctrl.verify_invariants());
    }

    // 2. Confident decode tokens exit at layer 14 (15 executed layers) after patience=2 (layers 12, 14).
    for (int64_t pos = 4; pos < 10; ++pos) {
        dense_early_exit_token_decision tdec;
        CHECK(ctrl.begin_token(pos, false, tdec) == dense_early_exit_status::OK);
        CHECK(!tdec.force_full_pass);

        dense_early_exit_layer_decision ldec;
        CHECK(ctrl.observe_layer(make_confident_obs(10), ldec) == dense_early_exit_status::OK);
        CHECK(ldec.action == dense_early_exit_action::CONTINUE);
        CHECK(ldec.reason == dense_early_exit_reason::BELOW_MIN_EXIT_LAYER);

        CHECK(ctrl.observe_layer(make_confident_obs(12, 77), ldec) == dense_early_exit_status::OK);
        CHECK(ldec.action == dense_early_exit_action::CONTINUE);
        CHECK(ldec.reason == dense_early_exit_reason::PATIENCE_NOT_MET);
        CHECK(ldec.consecutive_hits == 1);

        CHECK(ctrl.observe_layer(make_confident_obs(14, 77), ldec) == dense_early_exit_status::OK);
        CHECK(ldec.action == dense_early_exit_action::EXIT_EARLY);
        CHECK(ldec.reason == dense_early_exit_reason::CONFIDENCE_MET);
        CHECK(ldec.exit_layer == 14);
        CHECK(ldec.consecutive_hits == 2);

        dense_early_exit_kv_plan plan;
        CHECK(ctrl.finish_token(15, 77, plan) == dense_early_exit_status::OK);
        CHECK(plan.kind == dense_early_exit_kv_plan_kind::DEFERRED_BATCH_BACKFILL);
        CHECK(!plan.backfill_executed);
        CHECK(plan.first_stale_layer == 15);
        CHECK(plan.last_stale_layer == 31);
        CHECK(plan.range_start_pos == 4);
        CHECK(plan.range_end_pos == pos);
        CHECK(ctrl.kv_populated_pos(14) == pos);
        CHECK(ctrl.kv_populated_pos(15) == 3);
        CHECK(ctrl.verify_invariants());
    }

    // 3. Ambiguous decode token executes full depth and backfills stale KV [4..10].
    {
        dense_early_exit_token_decision tdec;
        CHECK(ctrl.begin_token(10, false, tdec) == dense_early_exit_status::OK);
        CHECK(!tdec.force_full_pass);

        for (int32_t l = 12; l < 32; l += 2) {
            dense_early_exit_layer_decision ldec;
            CHECK(ctrl.observe_layer(make_ambiguous_obs(l, 77), ldec) == dense_early_exit_status::OK);
            CHECK(ldec.action == dense_early_exit_action::CONTINUE);
        }
        dense_early_exit_kv_plan plan;
        CHECK(ctrl.finish_token(cfg.n_layers, 99, plan) == dense_early_exit_status::OK);
        CHECK(plan.kind == dense_early_exit_kv_plan_kind::DEFERRED_BATCH_BACKFILL);
        CHECK(plan.backfill_executed);
        CHECK(plan.range_start_pos == 4);
        CHECK(plan.range_end_pos == 10);
        CHECK(plan.max_lag_after == 0);
        CHECK(plan.pending_stale_layers == 0);
        CHECK(ctrl.verify_invariants());
    }

    // 4. Confident decode-only controller achieves 1.3x - 2.2x layer speedup.
    dense_early_exit_controller fast_ctrl;
    CHECK(fast_ctrl.init(cfg) == dense_early_exit_status::OK);
    for (int64_t pos = 0; pos < 6; ++pos) {
        dense_early_exit_token_decision tdec;
        CHECK(fast_ctrl.begin_token(pos, false, tdec) == dense_early_exit_status::OK);
        dense_early_exit_layer_decision ldec;
        CHECK(fast_ctrl.observe_layer(make_confident_obs(12, 5), ldec) == dense_early_exit_status::OK);
        CHECK(fast_ctrl.observe_layer(make_confident_obs(14, 5), ldec) == dense_early_exit_status::OK);
        CHECK(ldec.action == dense_early_exit_action::EXIT_EARLY);
        dense_early_exit_kv_plan plan;
        CHECK(fast_ctrl.finish_token(15, 5, plan) == dense_early_exit_status::OK);
        CHECK(fast_ctrl.verify_invariants());
    }
    const double speedup = fast_ctrl.compute_speedup();
    CHECK(speedup >= 1.3 && speedup <= 2.2);
    CHECK(std::fabs(speedup - (32.0 / 15.0)) < 1e-9);

    // 5. Token-ID mismatch resets patience streak.
    {
        dense_early_exit_token_decision tdec;
        CHECK(ctrl.begin_token(11, false, tdec) == dense_early_exit_status::OK);
        dense_early_exit_layer_decision ldec;
        CHECK(ctrl.observe_layer(make_confident_obs(12, 10), ldec) == dense_early_exit_status::OK);
        CHECK(ldec.consecutive_hits == 1);
        CHECK(ctrl.observe_layer(make_confident_obs(14, 11), ldec) == dense_early_exit_status::OK);
        CHECK(ldec.action == dense_early_exit_action::CONTINUE);
        CHECK(ldec.reason == dense_early_exit_reason::PATIENCE_NOT_MET);
        CHECK(ldec.consecutive_hits == 1);
        CHECK(ctrl.observe_layer(make_confident_obs(16, 11), ldec) == dense_early_exit_status::OK);
        CHECK(ldec.action == dense_early_exit_action::EXIT_EARLY);
        CHECK(ldec.exit_layer == 16);
        dense_early_exit_kv_plan plan;
        CHECK(ctrl.finish_token(17, 11, plan) == dense_early_exit_status::OK);
        CHECK(ctrl.verify_invariants());
    }

    // 6. Calibrated exit-head probability satisfies confidence gate when enabled.
    {
        dense_early_exit_config ecfg = cfg;
        ecfg.use_exit_head_conf = true;
        ecfg.min_conf = 0.85;
        ecfg.patience = 1;
        dense_early_exit_controller ectrl;
        CHECK(ectrl.init(ecfg) == dense_early_exit_status::OK);
        dense_early_exit_token_decision tdec;
        CHECK(ectrl.begin_token(0, false, tdec) == dense_early_exit_status::OK);
        dense_early_exit_observation obs = make_ambiguous_obs(12, 19);
        obs.has_exit_head_conf = true;
        obs.exit_head_conf = 0.91;
        dense_early_exit_layer_decision ldec;
        CHECK(ectrl.observe_layer(obs, ldec) == dense_early_exit_status::OK);
        CHECK(ldec.action == dense_early_exit_action::EXIT_EARLY);
        dense_early_exit_kv_plan plan;
        CHECK(ectrl.finish_token(13, 19, plan) == dense_early_exit_status::OK);
        CHECK(ectrl.verify_invariants());
    }
}

void test_kv_lag_boundary_and_recurrent_sync() {
    // 1. Exact max_kv_lag boundary with DEFERRED_BATCH_BACKFILL.
    dense_early_exit_config cfg;
    cfg.n_layers = 16;
    cfg.min_exit_layer = 6;
    cfg.patience = 1;
    cfg.max_kv_lag = 4;
    cfg.audit_every_n = 0;
    cfg.kv_sync_mode = dense_early_exit_kv_sync_mode::DEFERRED_BATCH_BACKFILL;

    dense_early_exit_controller ctrl;
    CHECK(ctrl.init(cfg) == dense_early_exit_status::OK);

    // Seed exact KV at pos=0 with prefill.
    {
        dense_early_exit_token_decision tdec;
        CHECK(ctrl.begin_token(0, true, tdec) == dense_early_exit_status::OK);
        dense_early_exit_kv_plan plan;
        CHECK(ctrl.finish_token(cfg.n_layers, 1, plan) == dense_early_exit_status::OK);
        CHECK(ctrl.verify_invariants());
    }

    // Positions 1, 2, 3 have lag 1, 2, 3 < 4 -> early exit allowed.
    for (int64_t pos = 1; pos <= 3; ++pos) {
        dense_early_exit_token_decision tdec;
        CHECK(ctrl.begin_token(pos, false, tdec) == dense_early_exit_status::OK);
        CHECK(!tdec.force_full_pass);
        CHECK(tdec.current_max_kv_lag == pos);
        dense_early_exit_layer_decision ldec;
        CHECK(ctrl.observe_layer(make_confident_obs(6, 3), ldec) == dense_early_exit_status::OK);
        CHECK(ldec.action == dense_early_exit_action::EXIT_EARLY);
        dense_early_exit_kv_plan plan;
        CHECK(ctrl.finish_token(7, 3, plan) == dense_early_exit_status::OK);
        CHECK(plan.max_lag_after == pos);
        CHECK(ctrl.kv_populated_pos(7) == 0);
        CHECK(ctrl.verify_invariants());
    }

    // Position 4 has lag 4 - 0 == 4 == max_kv_lag -> MUST force full pass & backfill [1..4].
    {
        dense_early_exit_token_decision tdec;
        CHECK(ctrl.begin_token(4, false, tdec) == dense_early_exit_status::OK);
        CHECK(tdec.force_full_pass);
        CHECK(tdec.reason == dense_early_exit_reason::KV_LAG_FORCED_FULL);
        CHECK(tdec.current_max_kv_lag == 4);

        dense_early_exit_kv_plan plan;
        CHECK(ctrl.finish_token(7, 3, plan) == dense_early_exit_status::INVALID_STATE);
        CHECK(ctrl.finish_token(cfg.n_layers, 3, plan) == dense_early_exit_status::OK);
        CHECK(plan.kind == dense_early_exit_kv_plan_kind::FORCE_FULL_PASS);
        CHECK(plan.backfill_executed);
        CHECK(plan.first_stale_layer == 7);
        CHECK(plan.last_stale_layer == 15);
        CHECK(plan.range_start_pos == 1);
        CHECK(plan.range_end_pos == 4);
        CHECK(plan.max_lag_after == 0);
        CHECK(plan.pending_stale_layers == 0);
        CHECK(ctrl.kv_lag_forced_full_tokens() == 1u);
        CHECK(ctrl.verify_invariants());
    }

    // 2. COPY_LAST_HIDDEN_KV populates physical KV immediately while bounding exact-KV lag.
    {
        dense_early_exit_config ccfg = cfg;
        ccfg.kv_sync_mode = dense_early_exit_kv_sync_mode::COPY_LAST_HIDDEN_KV;
        ccfg.max_kv_lag = 3;
        dense_early_exit_controller cctrl;
        CHECK(cctrl.init(ccfg) == dense_early_exit_status::OK);

        dense_early_exit_token_decision tdec;
        dense_early_exit_layer_decision ldec;
        dense_early_exit_kv_plan plan;
        CHECK(cctrl.begin_token(0, true, tdec) == dense_early_exit_status::OK);
        CHECK(cctrl.finish_token(ccfg.n_layers, 1, plan) == dense_early_exit_status::OK);

        for (int64_t pos = 1; pos <= 2; ++pos) {
            CHECK(cctrl.begin_token(pos, false, tdec) == dense_early_exit_status::OK);
            CHECK(!tdec.force_full_pass);
            CHECK(cctrl.observe_layer(make_confident_obs(6, 5), ldec) == dense_early_exit_status::OK);
            CHECK(ldec.action == dense_early_exit_action::EXIT_EARLY);
            CHECK(cctrl.finish_token(7, 5, plan) == dense_early_exit_status::OK);
            CHECK(plan.kind == dense_early_exit_kv_plan_kind::COPY_LAST_HIDDEN_KV);
            CHECK(plan.source_layer == 6);
            CHECK(plan.max_lag_after == 0);
            CHECK(plan.max_exact_lag_after == pos);
            CHECK(plan.pending_stale_layers == 0);
            CHECK(plan.pending_approx_layers == 9);
            CHECK(cctrl.verify_invariants());
        }
        CHECK(cctrl.begin_token(3, false, tdec) == dense_early_exit_status::OK);
        CHECK(tdec.force_full_pass);
        CHECK(tdec.reason == dense_early_exit_reason::KV_LAG_FORCED_FULL);
        CHECK(cctrl.finish_token(ccfg.n_layers, 5, plan) == dense_early_exit_status::OK);
        CHECK(plan.kind == dense_early_exit_kv_plan_kind::FORCE_FULL_PASS);
        CHECK(plan.backfill_executed);
        CHECK(plan.max_exact_lag_after == 0);
        CHECK(cctrl.verify_invariants());
    }

    // 3. max_kv_lag == 0 always forces full pass.
    {
        dense_early_exit_config zcfg = cfg;
        zcfg.max_kv_lag = 0;
        dense_early_exit_controller zctrl;
        CHECK(zctrl.init(zcfg) == dense_early_exit_status::OK);
        dense_early_exit_token_decision tdec;
        dense_early_exit_kv_plan plan;
        CHECK(zctrl.begin_token(0, false, tdec) == dense_early_exit_status::OK);
        CHECK(tdec.force_full_pass);
        CHECK(tdec.reason == dense_early_exit_reason::KV_LAG_FORCED_FULL);
        CHECK(zctrl.finish_token(zcfg.n_layers, 2, plan) == dense_early_exit_status::OK);
        CHECK(zctrl.verify_invariants());
    }

    // 4. Recurrent/SSM layers always force full pass.
    {
        dense_early_exit_config rcfg = cfg;
        rcfg.layer_is_recurrent.assign(static_cast<size_t>(rcfg.n_layers), 0u);
        rcfg.layer_is_recurrent[3] = 1u;
        dense_early_exit_controller rctrl;
        CHECK(rctrl.init(rcfg) == dense_early_exit_status::OK);
        dense_early_exit_token_decision tdec;
        dense_early_exit_kv_plan plan;
        CHECK(rctrl.begin_token(0, false, tdec) == dense_early_exit_status::OK);
        CHECK(tdec.force_full_pass);
        CHECK(tdec.reason == dense_early_exit_reason::RECURRENT_SSM_FORCED_FULL);
        CHECK(rctrl.finish_token(rcfg.n_layers, 2, plan) == dense_early_exit_status::OK);
        CHECK(rctrl.verify_invariants());
    }

    // 5. FORCE_FULL_PASS sync mode and single-layer model always run full depth.
    {
        dense_early_exit_config fcfg = cfg;
        fcfg.kv_sync_mode = dense_early_exit_kv_sync_mode::FORCE_FULL_PASS;
        dense_early_exit_controller fctrl;
        CHECK(fctrl.init(fcfg) == dense_early_exit_status::OK);
        dense_early_exit_token_decision tdec;
        dense_early_exit_kv_plan plan;
        CHECK(fctrl.begin_token(0, false, tdec) == dense_early_exit_status::OK);
        CHECK(tdec.force_full_pass);
        CHECK(tdec.reason == dense_early_exit_reason::SYNC_MODE_FORCED_FULL);
        CHECK(fctrl.finish_token(fcfg.n_layers, 2, plan) == dense_early_exit_status::OK);
        CHECK(fctrl.verify_invariants());
        CHECK(fctrl.compute_speedup() == 1.0);

        dense_early_exit_config scfg;
        scfg.n_layers = 1;
        scfg.min_exit_layer = 0;
        scfg.audit_every_n = 0;
        dense_early_exit_controller sctrl;
        CHECK(sctrl.init(scfg) == dense_early_exit_status::OK);
        CHECK(sctrl.begin_token(0, false, tdec) == dense_early_exit_status::OK);
        dense_early_exit_layer_decision ldec;
        CHECK(sctrl.observe_layer(make_confident_obs(0, 1), ldec) == dense_early_exit_status::OK);
        CHECK(ldec.reason == dense_early_exit_reason::LAST_LAYER_REACHED ||
              ldec.action != dense_early_exit_action::EXIT_EARLY);
        sctrl.abort_token();
        CHECK(sctrl.total_tokens() == 0u);
        CHECK(sctrl.verify_invariants());
    }
}

void test_audit_quality_floor_self_healing() {
    dense_early_exit_config cfg;
    cfg.n_layers = 24;
    cfg.min_exit_layer = 8;
    cfg.patience = 1;
    cfg.min_margin = 0.30;
    cfg.max_entropy = 0.50;
    cfg.max_kv_lag = 16;
    cfg.audit_every_n = 2;
    cfg.audit_window = 6;
    cfg.min_audit_samples = 4;
    cfg.min_agreement_rate = 0.90;
    cfg.collapse_agreement_rate = 0.50;
    cfg.margin_tighten_step = 0.05;
    cfg.layer_raise_step = 2;

    dense_early_exit_controller ctrl;
    CHECK(ctrl.init(cfg) == dense_early_exit_status::OK);

    // Run 8 decode tokens; tokens 2, 4, 6, 8 are audit passes.
    // On audit pass 8, inject a disagreement (would exit token 7 vs full pass token 99) -> 3/4 = 0.75 < 0.90.
    for (int64_t pos = 0; pos < 8; ++pos) {
        dense_early_exit_token_decision tdec;
        CHECK(ctrl.begin_token(pos, false, tdec) == dense_early_exit_status::OK);
        const bool expected_audit = ((pos + 1) % 2 == 0);
        CHECK(tdec.is_audit_pass == expected_audit);
        if (expected_audit) {
            CHECK(tdec.force_full_pass);
            CHECK(tdec.reason == dense_early_exit_reason::AUDIT_FORCED_FULL);
        }

        dense_early_exit_layer_decision ldec;
        CHECK(ctrl.observe_layer(make_confident_obs(8, 7), ldec) == dense_early_exit_status::OK);
        dense_early_exit_kv_plan plan;
        if (expected_audit) {
            CHECK(ldec.action == dense_early_exit_action::FORCE_FULL_PASS);
            const int32_t final_tok = (pos == 7) ? 99 : 7;
            CHECK(ctrl.finish_token(cfg.n_layers, final_tok, plan) == dense_early_exit_status::OK);
        } else {
            CHECK(ldec.action == dense_early_exit_action::EXIT_EARLY);
            CHECK(ctrl.finish_token(9, 7, plan) == dense_early_exit_status::OK);
        }
        CHECK(ctrl.verify_invariants());
    }

    CHECK(ctrl.audit_sample_count() == 4u);
    CHECK(std::fabs(ctrl.rolling_agreement_rate() - 0.75) < 1e-9);
    CHECK(ctrl.effective_min_exit_layer() == 10);
    CHECK(std::fabs(ctrl.effective_min_margin() - 0.35) < 1e-9);
    CHECK(ctrl.quality_guard_tightens() == 1u);
    CHECK(!ctrl.early_exit_disabled());

    // Continued collapse drives agreement below collapse_agreement_rate -> fail-closed disable.
    CHECK(ctrl.record_audit_result(false) == dense_early_exit_status::OK);
    CHECK(ctrl.record_audit_result(false) == dense_early_exit_status::OK);
    CHECK(ctrl.record_audit_result(false) == dense_early_exit_status::OK);
    CHECK(ctrl.early_exit_disabled());
    CHECK(ctrl.quality_guard_disables() >= 1u);
    CHECK(ctrl.verify_invariants());

    dense_early_exit_token_decision tdec;
    CHECK(ctrl.begin_token(8, false, tdec) == dense_early_exit_status::OK);
    CHECK(tdec.force_full_pass);
    CHECK(tdec.reason == dense_early_exit_reason::QUALITY_GUARD_DISABLED);
    dense_early_exit_kv_plan plan;
    CHECK(ctrl.finish_token(cfg.n_layers, 7, plan) == dense_early_exit_status::OK);
    CHECK(ctrl.verify_invariants());
}

void test_fail_closed_validation() {
    dense_early_exit_config bad;
    bad.n_layers = 0;
    CHECK(dense_early_exit_validate_config(bad) == dense_early_exit_status::INVALID_CONFIG);

    bad = dense_early_exit_config{};
    bad.n_layers = 8;
    bad.min_exit_layer = 8;
    CHECK(dense_early_exit_validate_config(bad) == dense_early_exit_status::INVALID_CONFIG);

    bad.min_exit_layer = -1;
    CHECK(dense_early_exit_validate_config(bad) == dense_early_exit_status::INVALID_CONFIG);

    bad.min_exit_layer = 2;
    bad.max_kv_lag = -1;
    CHECK(dense_early_exit_validate_config(bad) == dense_early_exit_status::INVALID_CONFIG);

    bad.max_kv_lag = 4;
    bad.patience = 0;
    CHECK(dense_early_exit_validate_config(bad) == dense_early_exit_status::INVALID_CONFIG);

    bad.patience = 1;
    bad.min_margin = std::numeric_limits<double>::quiet_NaN();
    CHECK(dense_early_exit_validate_config(bad) == dense_early_exit_status::INVALID_CONFIG);

    bad.min_margin = std::numeric_limits<double>::infinity();
    CHECK(dense_early_exit_validate_config(bad) == dense_early_exit_status::INVALID_CONFIG);

    bad.min_margin = 1.2;
    CHECK(dense_early_exit_validate_config(bad) == dense_early_exit_status::INVALID_CONFIG);

    bad.min_margin = 0.3;
    bad.collapse_agreement_rate = 0.95;
    bad.min_agreement_rate = 0.90;
    CHECK(dense_early_exit_validate_config(bad) == dense_early_exit_status::INVALID_CONFIG);

    // Uninitialized controller rejects calls.
    dense_early_exit_controller uninit;
    dense_early_exit_token_decision tdec;
    CHECK(uninit.begin_token(0, false, tdec) == dense_early_exit_status::NOT_INITIALIZED);

    // Valid config for input validation checks.
    dense_early_exit_config cfg;
    cfg.n_layers = 8;
    cfg.min_exit_layer = 2;
    dense_early_exit_controller ctrl;
    CHECK(ctrl.init(cfg) == dense_early_exit_status::OK);

    // INT64_MAX and negative positions rejected.
    CHECK(ctrl.begin_token(-1, false, tdec) == dense_early_exit_status::POSITION_OVERFLOW);
    CHECK(ctrl.begin_token(std::numeric_limits<int64_t>::max(), false, tdec) == dense_early_exit_status::POSITION_OVERFLOW);

    // Unsorted / negative / NaN / Inf observations, probs, and logits rejected.
    dense_early_exit_observation obs = make_confident_obs(2, 1);
    obs.p_top1 = 0.2;
    obs.p_top2 = 0.5; // unsorted
    CHECK(dense_early_exit_validate_observation(obs, 8) == dense_early_exit_status::INVALID_INPUT);

    obs = make_confident_obs(2, 1);
    obs.p_top2 = -0.01;
    CHECK(dense_early_exit_validate_observation(obs, 8) == dense_early_exit_status::INVALID_INPUT);

    obs = make_confident_obs(2, 1);
    obs.normalized_entropy = std::numeric_limits<double>::quiet_NaN();
    CHECK(dense_early_exit_validate_observation(obs, 8) == dense_early_exit_status::INVALID_INPUT);

    obs = make_confident_obs(2, 1);
    obs.top2_token_id = obs.top1_token_id;
    CHECK(dense_early_exit_validate_observation(obs, 8) == dense_early_exit_status::INVALID_INPUT);

    CHECK(dense_early_exit_validate_sorted_probs({0.2, 0.8}) == dense_early_exit_status::INVALID_INPUT);
    CHECK(dense_early_exit_validate_sorted_probs({0.8, -0.1}) == dense_early_exit_status::INVALID_INPUT);
    CHECK(dense_early_exit_validate_sorted_probs({std::numeric_limits<double>::infinity()}) == dense_early_exit_status::INVALID_INPUT);
    CHECK(dense_early_exit_validate_sorted_probs({0.7, 0.2, 0.1}) == dense_early_exit_status::OK);

    CHECK(dense_early_exit_validate_sorted_logits({1.0, 2.0}) == dense_early_exit_status::INVALID_INPUT);
    CHECK(dense_early_exit_validate_sorted_logits({2.0, std::numeric_limits<double>::quiet_NaN()}) == dense_early_exit_status::INVALID_INPUT);

    dense_early_exit_observation derived;
    CHECK(dense_early_exit_observation_from_logits(2, 8, {5.0, 0.0, -1.0}, derived, true) == dense_early_exit_status::OK);
    CHECK(derived.top1_token_id == 0);
    CHECK(derived.p_top1 > derived.p_top2);
    CHECK(dense_early_exit_observation_from_logits(2, 8, {0.0, 5.0}, derived, true) == dense_early_exit_status::INVALID_INPUT);
    CHECK(dense_early_exit_observation_from_logits(2, 8, {0.0, std::numeric_limits<double>::quiet_NaN()}, derived, false) == dense_early_exit_status::INVALID_INPUT);

    CHECK(dense_early_exit_observation_from_probs(2, 8, {0.8, 0.15, 0.05}, derived, true) == dense_early_exit_status::OK);
    CHECK(dense_early_exit_observation_from_probs(2, 8, {0.2, 0.7, 0.1}, derived, true) == dense_early_exit_status::INVALID_INPUT);
    CHECK(dense_early_exit_observation_from_probs(2, 8, {1.1, -0.1}, derived, false) == dense_early_exit_status::INVALID_INPUT);
    CHECK(dense_early_exit_observation_from_probs(2, 8, {0.5, 0.1}, derived, false) == dense_early_exit_status::INVALID_INPUT);
}

void test_randomized_fuzz_1500_steps() {
    std::mt19937_64 rng(0xC0FFEE11ULL);
    std::uniform_int_distribution<int> sync_dist(0, 2);
    std::uniform_int_distribution<int> conf_dist(0, 100);
    std::uniform_int_distribution<int> tok_dist(0, 3);
    std::uniform_int_distribution<int> prefill_dist(0, 19);
    std::uniform_int_distribution<int> audit_agree_dist(0, 9);

    for (int trial = 0; trial < 3; ++trial) {
        dense_early_exit_config cfg;
        cfg.n_layers = 12 + trial * 4;
        cfg.min_exit_layer = 3 + trial;
        cfg.check_stride = 1 + (trial % 2);
        cfg.patience = 1 + (trial % 2);
        cfg.min_margin = 0.30;
        cfg.max_entropy = 0.45;
        cfg.max_kv_lag = (trial == 2) ? 0 : (3 + trial);
        cfg.audit_every_n = 11;
        cfg.audit_window = 12;
        cfg.min_audit_samples = 4;
        cfg.min_agreement_rate = 0.80;
        cfg.collapse_agreement_rate = 0.40;
        cfg.kv_sync_mode = static_cast<dense_early_exit_kv_sync_mode>(sync_dist(rng));

        dense_early_exit_controller ctrl;
        CHECK(ctrl.init(cfg) == dense_early_exit_status::OK);
        CHECK(ctrl.verify_invariants());

        for (int64_t step = 0; step < 500; ++step) {
            const bool is_prefill = (prefill_dist(rng) == 0);
            dense_early_exit_token_decision tdec;
            CHECK(ctrl.begin_token(step, is_prefill, tdec) == dense_early_exit_status::OK);
            CHECK(ctrl.verify_invariants());

            int32_t executed = cfg.n_layers;
            int32_t pred_tok = tok_dist(rng);

            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                dense_early_exit_observation obs;
                if (conf_dist(rng) < 65) {
                    obs = make_confident_obs(l, 1);
                } else {
                    obs = make_ambiguous_obs(l, tok_dist(rng));
                }
                dense_early_exit_layer_decision ldec;
                CHECK(ctrl.observe_layer(obs, ldec) == dense_early_exit_status::OK);
                if (ldec.action == dense_early_exit_action::EXIT_EARLY) {
                    executed = ldec.exit_layer + 1;
                    pred_tok = obs.top1_token_id;
                    break;
                }
            }

            if (tdec.is_audit_pass) {
                pred_tok = (audit_agree_dist(rng) < 9) ? 1 : 2;
            }

            dense_early_exit_kv_plan plan;
            CHECK(ctrl.finish_token(executed, pred_tok, plan) == dense_early_exit_status::OK);
            CHECK(ctrl.verify_invariants());
        }
    }
}

} // namespace

int main() {
    test_confident_exit_vs_ambiguous_and_prefill();
    test_kv_lag_boundary_and_recurrent_sync();
    test_audit_quality_floor_self_healing();
    test_fail_closed_validation();
    test_randomized_fuzz_1500_steps();

    std::cout << "test-dense-early-exit: " << (g_tests_run - g_tests_failed)
              << "/" << g_tests_run << " checks passed\n";
    return (g_tests_failed == 0) ? 0 : 1;
}
