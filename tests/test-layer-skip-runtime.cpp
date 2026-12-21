// Focused runtime tests for Wave 3 Lane 3A:
//   1. llm_graph_context::parse_early_exit_layers() boundaries and fail-closed errors.
//   2. common_speculative draft-loop wiring for SP-02 (self-spec) and MO-11 (dense early-exit)
//      using deterministic getenv callbacks (zero setenv, zero raw assert).

#include "llama-graph.h"
#include "speculative.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

const char * getenv_all_off(const char * /*key*/) {
    return nullptr;
}

const char * getenv_layer_skip_on(const char * key) {
    if (key == nullptr) {
        return nullptr;
    }
    if (std::strcmp(key, "SANDRUNE_SELF_SPEC") == 0) {
        return "1";
    }
    if (std::strcmp(key, "SANDRUNE_DENSE_EARLY_EXIT") == 0) {
        return "1";
    }
    return nullptr;
}

const char * getenv_bad_self_spec(const char * key) {
    if (key != nullptr && std::strcmp(key, "SANDRUNE_SELF_SPEC") == 0) {
        return "2";
    }
    return nullptr;
}

void test_parse_early_exit_layers() {
    bool invalid = false;

    // Default OFF when unset, empty, or whitespace-only.
    CHECK(llm_graph_context::parse_early_exit_layers(nullptr, 36, &invalid) == 36);
    CHECK(!invalid);
    CHECK(llm_graph_context::parse_early_exit_layers("", 36, &invalid) == 36);
    CHECK(!invalid);
    CHECK(llm_graph_context::parse_early_exit_layers("  \t\n ", 36, &invalid) == 36);
    CHECK(!invalid);

    // Valid values inside [1, n_layer).
    CHECK(llm_graph_context::parse_early_exit_layers("1", 36, &invalid) == 1);
    CHECK(!invalid);
    CHECK(llm_graph_context::parse_early_exit_layers("18", 36, &invalid) == 18);
    CHECK(!invalid);
    CHECK(llm_graph_context::parse_early_exit_layers("35", 36, &invalid) == 35);
    CHECK(!invalid);
    CHECK(llm_graph_context::parse_early_exit_layers(" 12 ", 36, &invalid) == 12);
    CHECK(!invalid);
    CHECK(llm_graph_context::parse_early_exit_layers("1", 2, &invalid) == 1);
    CHECK(!invalid);

    // Invalid / malformed / out-of-range / overflow inputs fail closed to n_layer.
    const char * bad_inputs[] = {
        "0",
        "-1",
        "-18",
        "+18",
        "36",
        "37",
        "abc",
        "18abc",
        "12.5",
        "0x10",
        "99999999999999999999999999",
    };
    for (const char * raw : bad_inputs) {
        invalid = false;
        const int32_t res = llm_graph_context::parse_early_exit_layers(raw, 36, &invalid);
        CHECK(res == 36);
        CHECK(invalid);
    }

    // Degenerate model depths cannot early-exit.
    invalid = false;
    CHECK(llm_graph_context::parse_early_exit_layers("1", 1, &invalid) == 1);
    CHECK(invalid);
    invalid = false;
    CHECK(llm_graph_context::parse_early_exit_layers("1", 0, &invalid) == 0);
    CHECK(invalid);
}

void test_draft_loop_default_off() {
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
    params.ngram_simple.size_n   = 2;
    params.ngram_simple.size_m   = 4;
    params.ngram_simple.min_hits = 1;

    common_speculative_ptr spec(common_speculative_init_with_getenv(params, 1, getenv_all_off));
    CHECK(spec != nullptr);
    if (!spec) {
        return;
    }

    common_speculative_tier23_config cfg;
    CHECK(common_speculative_get_tier23_config(spec.get(), cfg));
    CHECK(!cfg.self_spec);
    CHECK(!cfg.dense_early_exit);

    const llama_tokens prompt = { 99, 10, 20, 30, 40, 50, 60, 70, 10 };
    llama_tokens result;
    std::vector<std::vector<llama_token_data>> result_q = {
        { { 30, 5.0f, 0.96f }, { 31, 1.0f, 0.02f }, { 32, 0.5f, 0.02f } }
    };

    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
    dp.drafting = true;
    dp.n_max    = 4;
    dp.pos0     = 8;
    dp.id_last  = 20;
    dp.prompt   = &prompt;
    dp.result   = &result;
    dp.result_q = &result_q;

    common_speculative_draft(spec.get());

    CHECK(result == llama_tokens({ 30, 40, 50, 60 }));

    common_speculative_tier23_stats st;
    CHECK(common_speculative_get_tier23_stats(spec.get(), st));
    CHECK(st.self_spec_draft_plans == 0);
    CHECK(st.self_spec_commits == 0);
    CHECK(st.early_exit_calls == 0);
    CHECK(st.early_exit_taken == 0);
    CHECK(st.dense_exit_decisions == 0);
    CHECK(st.dense_exit_accepted == 0);

    self_spec_draft_plan plan;
    CHECK(!common_speculative_get_self_spec_plan(spec.get(), 0, plan));
}

void test_draft_loop_self_spec_and_early_exit_on() {
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
    params.ngram_simple.size_n   = 2;
    params.ngram_simple.size_m   = 4;
    params.ngram_simple.min_hits = 1;

    // Invalid flag string must fail closed.
    bool threw = false;
    try {
        common_speculative_ptr bad(common_speculative_init_with_getenv(params, 1, getenv_bad_self_spec));
        (void) bad;
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);

    common_speculative_ptr spec(common_speculative_init_with_getenv(params, 1, getenv_layer_skip_on));
    CHECK(spec != nullptr);
    if (!spec) {
        return;
    }

    common_speculative_tier23_config cfg;
    CHECK(common_speculative_get_tier23_config(spec.get(), cfg));
    CHECK(cfg.self_spec);
    CHECK(cfg.dense_early_exit);

    self_spec_config ss_cfg;
    ss_cfg.n_layers   = 36;
    ss_cfg.exit_layer = 18;
    ss_cfg.draft_len  = 4;
    ss_cfg.prompt_len = 6;
    CHECK(common_speculative_init_self_spec(spec.get(), ss_cfg) == self_spec_status::OK);

    dense_early_exit_config ee_cfg;
    ee_cfg.n_layers       = 36;
    ee_cfg.min_exit_layer = 18;
    ee_cfg.patience       = 1;
    ee_cfg.min_margin     = 0.35;
    ee_cfg.max_entropy    = 0.45;
    ee_cfg.max_kv_lag     = 4;
    ee_cfg.audit_every_n  = 0;
    CHECK(common_speculative_init_dense_early_exit(spec.get(), ee_cfg) == dense_early_exit_status::OK);

    // Sync KV exact watermarks via a prefill full pass at pos=5 so decode Round 1 starts with lag=1.
    {
        common_speculative_dense_early_exit_request pre_req;
        pre_req.pos                   = 5;
        pre_req.is_prefill            = true;
        pre_req.final_token_id        = 20;
        pre_req.final_layer_completed = true;
        common_speculative_tier23_stats pre_stats;
        const auto pre_res = common_speculative_eval_dense_early_exit(spec.get(), pre_req, nullptr, &pre_stats);
        CHECK(pre_res.ok());
        CHECK(pre_res.token_decision.force_full_pass);
    }

    const llama_tokens prompt = { 99, 10, 20, 30, 40, 50, 60, 70, 10 };

    // Round 1: high-confidence candidate distribution triggers early-exit acceptance.
    {
        llama_tokens result;
        std::vector<std::vector<llama_token_data>> result_q = {
            { { 30, 5.0f, 0.96f }, { 31, 1.0f, 0.02f }, { 32, 0.5f, 0.02f } }
        };
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max    = 4;
        dp.pos0     = 6;
        dp.id_last  = 20;
        dp.prompt   = &prompt;
        dp.result   = &result;
        dp.result_q = &result_q;

        common_speculative_draft(spec.get());

        // Tokens are never mutated by tier23 draft hooks.
        CHECK(result == llama_tokens({ 30, 40, 50, 60 }));

        self_spec_draft_plan plan;
        CHECK(common_speculative_get_self_spec_plan(spec.get(), 0, plan));
        CHECK(plan.status == self_spec_status::OK);
        CHECK(plan.base_pos == 6);
        CHECK(plan.n_draft == 4);
        CHECK(plan.draft_layer_begin == 0);
        CHECK(plan.draft_layer_end == 18);
        CHECK(plan.frozen_layer_begin == 18);
        CHECK(plan.frozen_layer_end == 36);
        CHECK(plan.lower_kv_target == 10);
        CHECK(plan.upper_kv_target == 6);

        common_speculative_tier23_stats st;
        CHECK(common_speculative_get_tier23_stats(spec.get(), st));
        CHECK(st.self_spec_draft_plans == 1);
        CHECK(st.self_spec_skew_rejects == 0);
        CHECK(st.early_exit_calls == 2);
        CHECK(st.early_exit_taken == 1);
        CHECK(st.early_exit_forced_full == 1);
        CHECK(st.dense_exit_decisions == 2);
        CHECK(st.dense_exit_accepted == 1);
    }

    // Round 2: low-confidence distribution records decision but does not early-exit.
    {
        llama_tokens result;
        std::vector<std::vector<llama_token_data>> result_q = {
            { { 30, 1.0f, 0.35f }, { 31, 0.9f, 0.33f }, { 32, 0.8f, 0.32f } }
        };
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max    = 4;
        dp.pos0     = 8;
        dp.id_last  = 20;
        dp.prompt   = &prompt;
        dp.result   = &result;
        dp.result_q = &result_q;

        common_speculative_draft(spec.get());

        CHECK(result == llama_tokens({ 30, 40, 50, 60 }));

        self_spec_draft_plan plan;
        CHECK(common_speculative_get_self_spec_plan(spec.get(), 0, plan));
        CHECK(plan.status == self_spec_status::OK);
        CHECK(plan.base_pos == 8);
        CHECK(plan.lower_kv_target == 12);
        CHECK(plan.upper_kv_target == 8);

        common_speculative_tier23_stats st;
        CHECK(common_speculative_get_tier23_stats(spec.get(), st));
        CHECK(st.self_spec_draft_plans == 2);
        CHECK(st.early_exit_calls == 3);
        CHECK(st.early_exit_taken == 1);
        CHECK(st.early_exit_forced_full == 1);
        CHECK(st.dense_exit_decisions == 3);
        CHECK(st.dense_exit_accepted == 1);
    }

    // Round 3: malformed NaN candidate probability fails closed for early-exit.
    {
        llama_tokens result;
        std::vector<std::vector<llama_token_data>> result_q = {
            { { 30, 5.0f, std::numeric_limits<float>::quiet_NaN() }, { 31, 1.0f, 0.02f } }
        };
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max    = 4;
        dp.pos0     = 10;
        dp.id_last  = 20;
        dp.prompt   = &prompt;
        dp.result   = &result;
        dp.result_q = &result_q;

        common_speculative_draft(spec.get());

        CHECK(result == llama_tokens({ 30, 40, 50, 60 }));

        common_speculative_tier23_stats st;
        CHECK(common_speculative_get_tier23_stats(spec.get(), st));
        CHECK(st.self_spec_draft_plans == 3);
        CHECK(st.early_exit_calls == 3);
        CHECK(st.early_exit_taken == 1);
        CHECK(st.dense_exit_decisions == 3);
        CHECK(st.dense_exit_accepted == 1);
    }

    // Out-of-range seq_id safely returns false.
    self_spec_draft_plan bad_plan;
    CHECK(!common_speculative_get_self_spec_plan(spec.get(), -1, bad_plan));
    CHECK(!common_speculative_get_self_spec_plan(spec.get(), 99, bad_plan));
    CHECK(!common_speculative_get_self_spec_plan(nullptr, 0, bad_plan));
}

} // namespace

int main() {
    test_parse_early_exit_layers();
    test_draft_loop_default_off();
    test_draft_loop_self_spec_and_early_exit_on();

    if (g_failures != 0) {
        std::fprintf(stderr, "test-layer-skip-runtime: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-layer-skip-runtime: ALL CHECKS PASSED\n");
    return 0;
}
