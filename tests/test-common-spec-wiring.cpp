#include "speculative.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

int g_failures     = 0;
int g_tests        = 0;
int g_tests_passed = 0;

void check(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void run_test(const char * name, void (*fn)()) {
    const int before = g_failures;
    fn();
    ++g_tests;
    if (g_failures == before) {
        ++g_tests_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s (%d failures)\n", name, g_failures - before);
    }
}

const std::map<std::string, std::string> * g_mock_env = nullptr;

const char * mock_getenv(const char * key) {
    if (g_mock_env == nullptr || key == nullptr) {
        return nullptr;
    }
    const auto it = g_mock_env->find(key);
    return it == g_mock_env->end() ? nullptr : it->second.c_str();
}

void test_tier23_config_defaults_and_fail_closed() {
    std::map<std::string, std::string> env;
    g_mock_env = &env;

    common_speculative_tier23_config cfg;
    std::string err;

    // Unset env vars default to all false (zero behavior change).
    CHECK(common_speculative_load_tier23_config_with_getenv(cfg, err, mock_getenv));
    CHECK(err.empty());
    CHECK(!cfg.spec_tree);
    CHECK(!cfg.self_spec);
    CHECK(!cfg.vocab_shortlist);
    CHECK(!cfg.dense_early_exit);
    CHECK(!cfg.any_enabled());

    // Exact "1" and "0" parse cleanly.
    env["SANDRUNE_SPEC_TREE"]        = "1";
    env["SANDRUNE_SELF_SPEC"]        = "0";
    env["SANDRUNE_VOCAB_SHORTLIST"]  = "1";
    env["SANDRUNE_DENSE_EARLY_EXIT"] = "1";
    CHECK(common_speculative_load_tier23_config_with_getenv(cfg, err, mock_getenv));
    CHECK(err.empty());
    CHECK(cfg.spec_tree);
    CHECK(!cfg.self_spec);
    CHECK(cfg.vocab_shortlist);
    CHECK(cfg.dense_early_exit);
    CHECK(cfg.any_enabled());

    // Invalid strings must fail closed and clear output struct.
    const std::vector<std::string> bad_values = {
        "", " ", "2", "-1", "true", "false", "yes", "on", "01", "1 ", " 1", "0x1",
    };
    const std::vector<std::string> keys = {
        "SANDRUNE_SPEC_TREE",
        "SANDRUNE_SELF_SPEC",
        "SANDRUNE_VOCAB_SHORTLIST",
        "SANDRUNE_DENSE_EARLY_EXIT",
    };
    for (const auto & key : keys) {
        for (const auto & bad : bad_values) {
            env.clear();
            env["SANDRUNE_SPEC_TREE"] = "1";
            env[key] = bad;
            CHECK(!common_speculative_load_tier23_config_with_getenv(cfg, err, mock_getenv));
            CHECK(!err.empty());
            CHECK(!cfg.any_enabled());
            CHECK(!cfg.spec_tree);
            CHECK(!cfg.self_spec);
            CHECK(!cfg.vocab_shortlist);
            CHECK(!cfg.dense_early_exit);
        }
    }

    // Real process getenv wrapper works cleanly when env vars are unset in test.
    g_mock_env = nullptr;
    common_speculative_tier23_config proc_cfg;
    CHECK(common_speculative_load_tier23_config(proc_cfg, err) || !err.empty());

    // Null spec getters return false and reset outputs cleanly.
    CHECK(!common_speculative_get_tier23_config(nullptr, cfg));
    common_speculative_tier23_stats st;
    st.tree_verify_calls = 99;
    CHECK(!common_speculative_get_tier23_stats(nullptr, st));
    CHECK(st.tree_verify_calls == 0);
}

void test_verify_tree_greedy_prob_and_kv_compaction() {
    spec_draft_tree tree(100, 16, 4);
    int32_t n1 = -1, n2 = -1, n3 = -1, n4 = -1;
    CHECK(tree.add_child(0, 10, &n1) == spec_tree_status::OK);
    CHECK(tree.add_child(0, 20, &n2) == spec_tree_status::OK);
    CHECK(tree.add_child(n2, 21, &n3) == spec_tree_status::OK);
    CHECK(tree.add_child(n3, 22, &n4) == spec_tree_status::OK);

    // Greedy verification picks branch 0 -> 2(20) -> 3(21) -> 4(22) + bonus 77.
    std::vector<int32_t> target_argmax(tree.size(), 5);
    target_argmax[0]  = 20;
    target_argmax[n2] = 21;
    target_argmax[n3] = 22;
    target_argmax[n4] = 77;
    const std::vector<int32_t> kv_rows = { 1000, 1001, 1002, 1003, 1004 };

    common_speculative_tier23_stats stats;
    common_speculative_tree_verify_request req;
    req.tree                 = &tree;
    req.base_pos             = 12;
    req.target_argmax_tokens = &target_argmax;
    req.kv_rows_in           = &kv_rows;

    const auto out = common_speculative_verify_tree(nullptr, req, &stats);
    CHECK(out.ok());
    CHECK(out.mask.n_nodes == tree.size());
    CHECK(out.mask.at(n4, n2) == 1);
    CHECK(out.mask.at(n4, n1) == 0);
    CHECK(out.verify.n_accepted() == 3);
    CHECK(out.verify.has_bonus);
    CHECK(out.verify.bonus_token == 77);
    CHECK(out.kv_compacted);
    const std::vector<int32_t> expected_kv = { 1000, 1002, 1003, 1004 };
    CHECK(out.kv_rows_compacted == expected_kv);
    CHECK(stats.tree_verify_calls == 1);
    CHECK(stats.tree_accepted_tokens == 3);
    CHECK(stats.tree_kv_compactions == 1);
    CHECK(stats.tree_kv_rows_kept == 4);
    CHECK(stats.tree_kv_rows_discarded == 1);

    // Probabilistic verification path with deterministic seed.
    const size_t vocab = 32;
    std::vector<std::vector<float>> t_probs(tree.size(), std::vector<float>(vocab, 0.0f));
    std::vector<std::vector<float>> d_probs(tree.size(), std::vector<float>(vocab, 0.0f));
    for (size_t i = 0; i < tree.size(); ++i) {
        t_probs[i][1] = 1.0f;
        d_probs[i][1] = 1.0f;
    }
    t_probs[0][10]  = 1.0f; t_probs[0][1]  = 0.0f;
    d_probs[0][10]  = 1.0f; d_probs[0][1]  = 0.0f;
    t_probs[n1][9]  = 1.0f; t_probs[n1][1] = 0.0f;
    d_probs[n1][9]  = 1.0f; d_probs[n1][1] = 0.0f;

    common_speculative_tree_verify_request prob_req;
    prob_req.tree         = &tree;
    prob_req.base_pos     = 20;
    prob_req.target_probs = &t_probs;
    prob_req.draft_probs  = &d_probs;
    prob_req.seed         = 42;
    const auto prob_out = common_speculative_verify_tree(nullptr, prob_req, &stats);
    CHECK(prob_out.ok());
    CHECK(prob_out.verify.n_accepted() == 1);
    CHECK(prob_out.verify.accepted_tokens[0] == 10);
    CHECK(prob_out.verify.has_bonus);
    CHECK(prob_out.verify.bonus_token == 9);
    CHECK(stats.tree_verify_calls == 2);
    CHECK(stats.tree_accepted_tokens == 4);

    // Fail-closed: neither greedy nor probabilistic supplied.
    common_speculative_tree_verify_request bad_req;
    bad_req.tree = &tree;
    CHECK(!common_speculative_verify_tree(nullptr, bad_req, &stats).ok());

    // Fail-closed: both greedy and probabilistic supplied.
    bad_req.target_argmax_tokens = &target_argmax;
    bad_req.target_probs         = &t_probs;
    CHECK(!common_speculative_verify_tree(nullptr, bad_req, &stats).ok());

    // Fail-closed: mismatched KV row count.
    const std::vector<int32_t> short_kv = { 1, 2 };
    req.kv_rows_in = &short_kv;
    CHECK(common_speculative_verify_tree(nullptr, req, &stats).status == spec_tree_status::ERR_SIZE_MISMATCH);
}

void test_self_spec_plan_and_commit_watermarks() {
    self_spec_config cfg;
    cfg.n_layers    = 12;
    cfg.exit_layer  = 4;
    cfg.draft_len   = 4;
    cfg.prompt_len  = 16;
    cfg.adapt_window = 4;

    self_spec_controller ctl;
    CHECK(ctl.init(cfg) == self_spec_status::OK);

    common_speculative_tier23_stats stats;

    // Uninitialized / missing controller fails closed.
    self_spec_controller uninit_ctl;
    CHECK(common_speculative_plan_self_spec(nullptr, 2, &uninit_ctl, &stats).status == self_spec_status::INVALID_STATE);
    CHECK(common_speculative_plan_self_spec(nullptr, 2, nullptr, &stats).status == self_spec_status::INVALID_STATE);

    // Plan draft step advances lower layers only.
    const auto draft_plan = common_speculative_plan_self_spec(nullptr, 3, &ctl, &stats);
    CHECK(draft_plan.status == self_spec_status::OK);
    CHECK(draft_plan.base_pos == 16);
    CHECK(draft_plan.lower_kv_target == 19);
    CHECK(draft_plan.upper_kv_target == 16);
    CHECK(ctl.layer_kv_len_at(0) == 19);
    CHECK(ctl.layer_kv_len_at(3) == 19);
    CHECK(ctl.layer_kv_len_at(4) == 16);
    CHECK(ctl.layer_kv_len_at(11) == 16);
    CHECK(stats.self_spec_draft_plans == 1);

    // Double-plan while draft pending fails closed.
    CHECK(common_speculative_plan_self_spec(nullptr, 2, &ctl, &stats).status == self_spec_status::INVALID_STATE);

    // Commit synchronizes all layers to base_pos + k + 1.
    const std::vector<int32_t> draft_toks  = { 10, 20, 30 };
    const std::vector<int32_t> target_toks = { 10, 20, 99, 88 };
    self_spec_verify_plan vplan;
    CHECK(common_speculative_commit_self_spec(nullptr, draft_toks, target_toks, vplan, &ctl, &stats) == self_spec_status::OK);
    CHECK(vplan.n_accepted == 2);
    CHECK(vplan.n_emitted == 3);
    CHECK(vplan.bonus_token == 99);
    CHECK(vplan.kv_rollback_to == 19);
    CHECK(vplan.lower_kv_len_after == 19);
    CHECK(vplan.upper_kv_len_after == 19);
    CHECK(ctl.is_kv_synchronized());
    CHECK(ctl.committed_pos() == 19);
    CHECK(stats.self_spec_commits == 1);

    // Length mismatch fails closed without corrupting committed state.
    CHECK(common_speculative_commit_self_spec(nullptr, draft_toks, target_toks, vplan, &ctl, &stats) == self_spec_status::INVALID_STATE);
    CHECK(ctl.is_kv_synchronized());
    CHECK(ctl.committed_pos() == 19);
}

void test_vocab_shortlist_and_lossless_fallback() {
    // 6-token vocab, hidden_dim = 2, 2 clusters.
    const int32_t vocab_size = 6;
    const int32_t dim = 2;
    const std::vector<float> lm_head = {
        10.0f,  0.0f, // tok 0: strong match for h=[1,0]
         9.0f,  0.0f, // tok 1: cluster 0
         8.5f,  0.1f, // tok 2: cluster 0
         0.0f,  0.5f, // tok 3: cluster 1 (small norm)
         0.1f,  0.4f, // tok 4: cluster 1 (small norm)
         0.0f,  0.2f, // tok 5: cluster 1 (small norm)
    };
    const std::vector<float> centroids = {
        9.166667f, 0.033333f,
        0.033333f, 0.366667f,
    };
    const std::vector<int32_t> token_cluster = { 0, 0, 0, 1, 1, 1 };
    const float hidden[2] = { 1.0f, 0.0f };

    vocab_shortlist_planner planner;
    CHECK(planner.init(vocab_size) == vocab_shortlist_status::ok);
    CHECK(planner.set_frequency_shortlist({ 0, 1 }) == vocab_shortlist_status::ok);
    CHECK(planner.set_clusters_from_lm_head(lm_head.data(), dim, 2, centroids, token_cluster) == vocab_shortlist_status::ok);

    common_speculative_tier23_stats stats;

    // Wide margin: shortlist hits without full-vocab fallback.
    common_speculative_vocab_shortlist_request req;
    req.hidden_state   = hidden;
    req.hidden_dim     = dim;
    req.lm_head        = lm_head.data();
    req.top_k_clusters = 1;
    req.min_margin     = 1.0;

    const auto hit_res = common_speculative_apply_vocab_shortlist(nullptr, req, &planner, &stats);
    CHECK(hit_res.ok());
    CHECK(!hit_res.used_full_vocab);
    CHECK(hit_res.plan.rows_computed == 3);
    CHECK(hit_res.logits.size() == 3);
    CHECK(stats.vocab_shortlist_calls == 1);
    CHECK(stats.vocab_shortlist_hits == 1);
    CHECK(stats.vocab_full_fallbacks == 0);

    // Tight margin forces lossless full-vocab fallback.
    req.min_margin = 50.0;
    const auto fb_res = common_speculative_apply_vocab_shortlist(nullptr, req, &planner, &stats);
    CHECK(fb_res.ok());
    CHECK(fb_res.used_full_vocab);
    CHECK(fb_res.is_lossless);
    CHECK(fb_res.plan.rows_computed == vocab_size);
    CHECK(fb_res.logits.size() == static_cast<size_t>(vocab_size));
    CHECK(stats.vocab_shortlist_calls == 2);
    CHECK(stats.vocab_full_fallbacks == 1);

    // Non-finite explicit tail bound triggers lossless full-vocab fallback.
    req.min_margin           = 0.0;
    req.has_explicit_tail_ub = true;
    req.explicit_tail_ub     = std::numeric_limits<double>::quiet_NaN();
    const auto nan_fb = common_speculative_apply_vocab_shortlist(nullptr, req, &planner, &stats);
    CHECK(nan_fb.ok());
    CHECK(nan_fb.used_full_vocab);
    CHECK(nan_fb.is_lossless);
    CHECK(stats.vocab_full_fallbacks == 2);

    // Uninitialized cluster radii fail closed to full vocab.
    vocab_shortlist_planner no_radii;
    CHECK(no_radii.init(vocab_size) == vocab_shortlist_status::ok);
    CHECK(no_radii.set_frequency_shortlist({ 0, 1 }) == vocab_shortlist_status::ok);
    vocab_shortlist_cluster_data raw_clusters;
    raw_clusters.hidden_dim    = dim;
    raw_clusters.n_clusters    = 2;
    raw_clusters.centroids     = centroids;
    raw_clusters.token_cluster = token_cluster;
    CHECK(no_radii.set_clusters(raw_clusters) == vocab_shortlist_status::ok);

    req.has_explicit_tail_ub = false;
    req.lm_head              = nullptr;
    const std::vector<float> precomputed = { 10.0f, 9.0f, 8.5f };
    req.shortlist_logits     = &precomputed;
    const auto rad_fb = common_speculative_apply_vocab_shortlist(nullptr, req, &no_radii, &stats);
    CHECK(rad_fb.ok());
    CHECK(rad_fb.used_full_vocab);
    CHECK(rad_fb.is_lossless);
    CHECK(stats.vocab_full_fallbacks == 3);
}

void test_dense_early_exit_guards_and_execution() {
    auto make_obs = [](int32_t layer, int32_t tok, double p1, double p2, double ent) {
        dense_early_exit_observation obs;
        obs.layer_index        = layer;
        obs.top1_token_id      = tok;
        obs.top2_token_id      = tok + 1;
        obs.p_top1             = p1;
        obs.p_top2             = p2;
        obs.normalized_entropy = ent;
        return obs;
    };

    dense_early_exit_config cfg;
    cfg.n_layers       = 8;
    cfg.min_exit_layer = 2;
    cfg.check_stride   = 1;
    cfg.patience       = 1;
    cfg.min_margin     = 0.30;
    cfg.max_entropy    = 0.50;
    cfg.max_kv_lag     = 2;
    cfg.audit_every_n  = 0;

    dense_early_exit_controller ctl;
    CHECK(ctl.init(cfg) == dense_early_exit_status::OK);

    common_speculative_tier23_stats stats;

    // Prefill must force full pass even when confidence is high.
    std::vector<dense_early_exit_observation> confident_obs = {
        make_obs(0, 7, 0.95, 0.02, 0.05),
        make_obs(1, 7, 0.95, 0.02, 0.05),
        make_obs(2, 7, 0.96, 0.01, 0.04),
    };
    common_speculative_dense_early_exit_request prefill_req;
    prefill_req.pos          = 0;
    prefill_req.is_prefill   = true;
    prefill_req.observations = &confident_obs;
    const auto prefill_res = common_speculative_eval_dense_early_exit(nullptr, prefill_req, &ctl, &stats);
    CHECK(prefill_res.ok());
    CHECK(prefill_res.token_decision.force_full_pass);
    CHECK(prefill_res.token_decision.reason == dense_early_exit_reason::PREFILL_FORCED_FULL);
    CHECK(!prefill_res.exited_early);
    CHECK(prefill_res.executed_layers == 8);

    // Decode token 1 exits early at layer 2 (3 executed layers).
    common_speculative_dense_early_exit_request dec1_req;
    dec1_req.pos          = 1;
    dec1_req.is_prefill   = false;
    dec1_req.observations = &confident_obs;
    const auto dec1_res = common_speculative_eval_dense_early_exit(nullptr, dec1_req, &ctl, &stats);
    CHECK(dec1_res.ok());
    CHECK(!dec1_res.token_decision.force_full_pass);
    CHECK(dec1_res.exited_early);
    CHECK(dec1_res.executed_layers == 3);
    CHECK(dec1_res.last_layer_decision.exit_layer == 2);

    // Decode token 2 hits max_kv_lag (pos 2 - exact 0 == 2) -> forced full pass!
    common_speculative_dense_early_exit_request dec2_req;
    dec2_req.pos          = 2;
    dec2_req.is_prefill   = false;
    dec2_req.observations = &confident_obs;
    const auto dec2_res = common_speculative_eval_dense_early_exit(nullptr, dec2_req, &ctl, &stats);
    CHECK(dec2_res.ok());
    CHECK(dec2_res.token_decision.force_full_pass);
    CHECK(dec2_res.token_decision.reason == dense_early_exit_reason::KV_LAG_FORCED_FULL);
    CHECK(!dec2_res.exited_early);
    CHECK(dec2_res.executed_layers == 8);

    CHECK(stats.early_exit_calls == 3);
    CHECK(stats.early_exit_taken == 1);
    CHECK(stats.early_exit_forced_full == 2);

    // Recurrent/SSM layer mask forces full pass unconditionally.
    dense_early_exit_config rec_cfg = cfg;
    rec_cfg.layer_is_recurrent.assign(8, 0);
    rec_cfg.layer_is_recurrent[3] = 1;
    dense_early_exit_controller rec_ctl;
    CHECK(rec_ctl.init(rec_cfg) == dense_early_exit_status::OK);

    common_speculative_dense_early_exit_request rec_req;
    rec_req.pos            = 0;
    rec_req.is_prefill     = false;
    rec_req.observations   = &confident_obs;
    rec_req.final_token_id = 7;
    const auto rec_res = common_speculative_eval_dense_early_exit(nullptr, rec_req, &rec_ctl, &stats);
    CHECK(rec_res.ok());
    CHECK(rec_res.token_decision.force_full_pass);
    CHECK(rec_res.token_decision.reason == dense_early_exit_reason::RECURRENT_SSM_FORCED_FULL);
    CHECK(!rec_res.exited_early);
    CHECK(rec_res.executed_layers == 8);
}

void test_common_speculative_object_wiring() {
    common_speculative_tier23_config env_cfg;
    std::string err;
    CHECK(common_speculative_load_tier23_config(env_cfg, err));
    CHECK(err.empty());

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
    common_speculative_ptr spec(common_speculative_init(params, 1));
    CHECK(spec != nullptr);

    common_speculative_tier23_config loaded_cfg;
    CHECK(common_speculative_get_tier23_config(spec.get(), loaded_cfg));
    CHECK(loaded_cfg.spec_tree == env_cfg.spec_tree);
    CHECK(loaded_cfg.self_spec == env_cfg.self_spec);
    CHECK(loaded_cfg.vocab_shortlist == env_cfg.vocab_shortlist);
    CHECK(loaded_cfg.dense_early_exit == env_cfg.dense_early_exit);

    // Self-spec owned controller matches env flag.
    self_spec_config ss_cfg;
    ss_cfg.n_layers   = 8;
    ss_cfg.exit_layer = 3;
    ss_cfg.draft_len  = 2;
    ss_cfg.prompt_len = 4;
    if (loaded_cfg.self_spec) {
        CHECK(common_speculative_init_self_spec(spec.get(), ss_cfg) == self_spec_status::OK);
        const auto dp = common_speculative_plan_self_spec(spec.get(), 2);
        CHECK(dp.status == self_spec_status::OK);
        self_spec_verify_plan vp;
        CHECK(common_speculative_commit_self_spec(spec.get(), { 1, 2 }, { 1, 9, 8 }, vp) == self_spec_status::OK);
    } else {
        CHECK(common_speculative_init_self_spec(spec.get(), ss_cfg) == self_spec_status::INVALID_STATE);
        CHECK(common_speculative_plan_self_spec(spec.get(), 2).status == self_spec_status::INVALID_STATE);
    }

    // Vocab shortlist owned planner matches env flag.
    if (loaded_cfg.vocab_shortlist) {
        CHECK(common_speculative_init_vocab_shortlist(spec.get(), 4) == vocab_shortlist_status::ok);
        common_speculative_vocab_shortlist_request vs_req;
        const auto vs_res = common_speculative_apply_vocab_shortlist(spec.get(), vs_req);
        CHECK(vs_res.ok());
        CHECK(vs_res.used_full_vocab);
    } else {
        CHECK(common_speculative_init_vocab_shortlist(spec.get(), 4) == vocab_shortlist_status::invalid_vocab_size);
    }

    // Dense early-exit owned controller matches env flag.
    dense_early_exit_config ee_cfg;
    ee_cfg.n_layers       = 4;
    ee_cfg.min_exit_layer = 1;
    ee_cfg.audit_every_n  = 0;
    if (loaded_cfg.dense_early_exit) {
        CHECK(common_speculative_init_dense_early_exit(spec.get(), ee_cfg) == dense_early_exit_status::OK);
        common_speculative_dense_early_exit_request ee_req;
        ee_req.pos            = 0;
        ee_req.is_prefill     = true;
        ee_req.final_token_id = 3;
        const auto ee_res = common_speculative_eval_dense_early_exit(spec.get(), ee_req);
        CHECK(ee_res.ok());
        CHECK(ee_res.token_decision.force_full_pass);
    } else {
        CHECK(common_speculative_init_dense_early_exit(spec.get(), ee_cfg) == dense_early_exit_status::NOT_INITIALIZED);
    }

    // Tree verify always updates stats on the attached common_speculative.
    spec_draft_tree tree(10, 8, 4);
    int32_t c1 = -1;
    CHECK(tree.add_child(0, 11, &c1) == spec_tree_status::OK);
    const std::vector<int32_t> argmax = { 11, 22 };
    const std::vector<int32_t> kv_rows = { 50, 51 };
    common_speculative_tree_verify_request t_req;
    t_req.tree                 = &tree;
    t_req.base_pos             = 0;
    t_req.target_argmax_tokens = &argmax;
    t_req.kv_rows_in           = &kv_rows;
    const auto t_out = common_speculative_verify_tree(spec.get(), t_req);
    CHECK(t_out.ok());

    common_speculative_tier23_stats st;
    CHECK(common_speculative_get_tier23_stats(spec.get(), st));
    CHECK(st.tree_verify_calls == 1);
    CHECK(st.tree_accepted_tokens == 1);
    CHECK(st.tree_kv_compactions == 1);
    if (loaded_cfg.self_spec) {
        CHECK(st.self_spec_draft_plans == 1);
        CHECK(st.self_spec_commits == 1);
    }
    if (loaded_cfg.vocab_shortlist) {
        CHECK(st.vocab_shortlist_calls == 1);
        CHECK(st.vocab_full_fallbacks == 1);
    }
    if (loaded_cfg.dense_early_exit) {
        CHECK(st.early_exit_calls == 1);
        CHECK(st.early_exit_forced_full == 1);
    }

    common_speculative_print_stats(spec.get());
}

} // namespace

int main() {
    run_test("tier23_config_defaults_and_fail_closed", test_tier23_config_defaults_and_fail_closed);
    run_test("verify_tree_greedy_prob_and_kv_compaction", test_verify_tree_greedy_prob_and_kv_compaction);
    run_test("self_spec_plan_and_commit_watermarks", test_self_spec_plan_and_commit_watermarks);
    run_test("vocab_shortlist_and_lossless_fallback", test_vocab_shortlist_and_lossless_fallback);
    run_test("dense_early_exit_guards_and_execution", test_dense_early_exit_guards_and_execution);
    run_test("common_speculative_object_wiring", test_common_speculative_object_wiring);

    std::printf("Summary: %d / %d tests passed (%d failures)\n", g_tests_passed, g_tests, g_failures);
    return g_failures == 0 ? 0 : 1;
}
