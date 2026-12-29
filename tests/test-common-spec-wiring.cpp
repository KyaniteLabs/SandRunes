#include "speculative.h"
#include "ngram-cache.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <thread>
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

    // Fail-closed: malformed branch_proposals.
    std::vector<std::vector<common_speculative_branch_proposal>> bad_props(1);
    prob_req.branch_proposals = &bad_props;
    CHECK(common_speculative_verify_tree(nullptr, prob_req, &stats).status == spec_tree_status::ERR_SIZE_MISMATCH);

    std::vector<std::vector<common_speculative_branch_proposal>> bad_tok_props(tree.size());
    bad_tok_props[0].push_back({ -1, std::vector<float>(vocab, 1.0f) });
    prob_req.branch_proposals = &bad_tok_props;
    CHECK(common_speculative_verify_tree(nullptr, prob_req, &stats).status == spec_tree_status::ERR_INVALID_TOKEN);

    std::vector<std::vector<common_speculative_branch_proposal>> bad_dist_props(tree.size());
    bad_dist_props[0].push_back({ 10, std::vector<float>(vocab, 0.0f) });
    prob_req.branch_proposals = &bad_dist_props;
    CHECK(common_speculative_verify_tree(nullptr, prob_req, &stats).status == spec_tree_status::ERR_INVALID_DISTRIBUTION);
}

void test_verify_tree_sampling_distribution_exact() {
    constexpr int32_t k_trials = 60000;
    constexpr double  k_tol    = 0.015;
    const std::vector<float> q_unif = { 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f };

    auto emitted_first = [](const spec_tree_verify_result & r) -> int32_t {
        if (!r.accepted_tokens.empty()) {
            return r.accepted_tokens[0];
        }
        return r.has_bonus ? r.bonus_token : -1;
    };

    // Case 1: Scalar-probability mode (draft_probs == nullptr) with target
    // (.50, .30, .20) and uniform child token 0 (draft_prob = 1/3).
    // Token 0 MUST land within tight tolerance of 50% (not 100%!).
    {
        spec_draft_tree tree(1, 8, 4);
        int32_t c0 = -1;
        CHECK(tree.add_child(0, 0, &c0, 1.0f / 3.0f) == spec_tree_status::OK);
        const std::vector<std::vector<float>> t_probs = {
            { 0.50f, 0.30f, 0.20f },
            { 0.50f, 0.30f, 0.20f },
        };

        int32_t counts[3] = { 0, 0, 0 };
        for (int32_t i = 0; i < k_trials; ++i) {
            common_speculative_tree_verify_request req;
            req.tree         = &tree;
            req.base_pos     = 0;
            req.target_probs = &t_probs;
            req.seed         = 0x12345678ULL + static_cast<uint64_t>(i);
            const auto out = common_speculative_verify_tree(nullptr, req);
            CHECK(out.ok());
            const int32_t tok = emitted_first(out.verify);
            CHECK(tok >= 0 && tok < 3);
            if (tok >= 0 && tok < 3) {
                ++counts[tok];
            }
        }
        const double p0 = static_cast<double>(counts[0]) / k_trials;
        const double p1 = static_cast<double>(counts[1]) / k_trials;
        const double p2 = static_cast<double>(counts[2]) / k_trials;
        CHECK(std::fabs(p0 - 0.50) <= k_tol);
        CHECK(std::fabs(p1 - 0.30) <= k_tol);
        CHECK(std::fabs(p2 - 0.20) <= k_tol);
    }

    // Case 2: Deduplicated 3-draw sibling tree from uniform q without
    // full per-branch proposal sequence, target (.45, .35, .20).
    // Token 0 MUST land within tight tolerance of 45%.
    {
        uint64_t draw_rng = 0xabcdef0123456789ULL;
        int32_t counts[3] = { 0, 0, 0 };
        for (int32_t i = 0; i < k_trials; ++i) {
            spec_draft_tree tree(1, 8, 4);
            bool seen[3] = { false, false, false };
            for (int d = 0; d < 3; ++d) {
                const int32_t tok = spec_tree_detail::sample_categorical(
                        { 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 }, draw_rng);
                if (!seen[tok]) {
                    seen[tok] = true;
                    CHECK(tree.add_child(0, tok, nullptr, 1.0f / 3.0f) == spec_tree_status::OK);
                }
            }
            const std::vector<std::vector<float>> t_probs(tree.size(), { 0.45f, 0.35f, 0.20f });
            const std::vector<std::vector<float>> d_probs(tree.size(), q_unif);

            common_speculative_tree_verify_request req;
            req.tree         = &tree;
            req.base_pos     = 0;
            req.target_probs = &t_probs;
            req.draft_probs  = &d_probs;
            req.seed         = 0x99887766ULL + static_cast<uint64_t>(i);
            const auto out = common_speculative_verify_tree(nullptr, req);
            CHECK(out.ok());
            const int32_t tok = emitted_first(out.verify);
            CHECK(tok >= 0 && tok < 3);
            if (tok >= 0 && tok < 3) {
                ++counts[tok];
            }
        }
        const double p0 = static_cast<double>(counts[0]) / k_trials;
        const double p1 = static_cast<double>(counts[1]) / k_trials;
        const double p2 = static_cast<double>(counts[2]) / k_trials;
        CHECK(std::fabs(p0 - 0.45) <= k_tol);
        CHECK(std::fabs(p1 - 0.35) <= k_tol);
        CHECK(std::fabs(p2 - 0.20) <= k_tol);
    }

    // Case 3: Explicit full un-deduplicated branch_proposals enables
    // SpecInfer Alg. 1 sequential residual sampling with exact target (.50, .30, .20).
    {
        uint64_t draw_rng = 0x55aa55aa11223344ULL;
        int32_t counts[3] = { 0, 0, 0 };
        for (int32_t i = 0; i < k_trials; ++i) {
            spec_draft_tree tree(1, 8, 4);
            std::vector<common_speculative_branch_proposal> root_props;
            root_props.reserve(3);
            bool seen[3] = { false, false, false };
            for (int d = 0; d < 3; ++d) {
                const int32_t tok = spec_tree_detail::sample_categorical(
                        { 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 }, draw_rng);
                root_props.push_back({ tok, q_unif });
                if (!seen[tok]) {
                    seen[tok] = true;
                    CHECK(tree.add_child(0, tok, nullptr, 1.0f / 3.0f) == spec_tree_status::OK);
                }
            }
            const std::vector<std::vector<float>> t_probs(tree.size(), { 0.50f, 0.30f, 0.20f });
            std::vector<std::vector<common_speculative_branch_proposal>> all_props(tree.size());
            all_props[0] = std::move(root_props);

            common_speculative_tree_verify_request req;
            req.tree             = &tree;
            req.base_pos         = 0;
            req.target_probs     = &t_probs;
            req.branch_proposals = &all_props;
            req.seed             = 0x44332211ULL + static_cast<uint64_t>(i);
            const auto out = common_speculative_verify_tree(nullptr, req);
            CHECK(out.ok());
            const int32_t tok = emitted_first(out.verify);
            CHECK(tok >= 0 && tok < 3);
            if (tok >= 0 && tok < 3) {
                ++counts[tok];
            }
        }
        const double p0 = static_cast<double>(counts[0]) / k_trials;
        const double p1 = static_cast<double>(counts[1]) / k_trials;
        const double p2 = static_cast<double>(counts[2]) / k_trials;
        CHECK(std::fabs(p0 - 0.50) <= k_tol);
        CHECK(std::fabs(p1 - 0.30) <= k_tol);
        CHECK(std::fabs(p2 - 0.20) <= k_tol);
    }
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

    // Invalid token IDs ({-1, -1}) must fail closed BEFORE mutating any watermark.
    const auto dp2 = common_speculative_plan_self_spec(nullptr, 2, &ctl, &stats);
    CHECK(dp2.status == self_spec_status::OK);
    CHECK(ctl.is_draft_pending());
    CHECK(ctl.layer_kv_len_at(0) == 21);
    CHECK(ctl.layer_kv_len_at(4) == 19);
    CHECK(common_speculative_commit_self_spec(nullptr, { -1, -1 }, { -1, -1, 5 }, vplan, &ctl, &stats) != self_spec_status::OK);
    CHECK(ctl.is_draft_pending());
    CHECK(ctl.committed_pos() == 19);
    CHECK(ctl.layer_kv_len_at(0) == 21);
    CHECK(ctl.layer_kv_len_at(4) == 19);
    CHECK(stats.self_spec_commits == 1);

    // Negative target bonus token must also fail closed with zero mutation.
    CHECK(common_speculative_commit_self_spec(nullptr, { 10, 20 }, { 10, 20, -5 }, vplan, &ctl, &stats) != self_spec_status::OK);
    CHECK(ctl.is_draft_pending());
    CHECK(ctl.committed_pos() == 19);
    CHECK(ctl.layer_kv_len_at(0) == 21);
    CHECK(stats.self_spec_commits == 1);

    // Abort cleanly restores committed watermarks on all layers.
    CHECK(common_speculative_abort_self_spec(nullptr, &ctl) == self_spec_status::OK);
    CHECK(!ctl.is_draft_pending());
    CHECK(ctl.is_kv_synchronized());
    CHECK(ctl.committed_pos() == 19);
    CHECK(ctl.layer_kv_len_at(0) == 19);
    CHECK(ctl.layer_kv_len_at(3) == 19);
    CHECK(ctl.layer_kv_len_at(4) == 19);
    CHECK(ctl.layer_kv_len_at(11) == 19);

    // Aborting with no pending draft or null/uninit controller fails closed.
    CHECK(common_speculative_abort_self_spec(nullptr, &ctl) == self_spec_status::INVALID_STATE);
    CHECK(common_speculative_abort_self_spec(nullptr, &uninit_ctl) == self_spec_status::INVALID_STATE);
    CHECK(common_speculative_abort_self_spec(nullptr, nullptr) == self_spec_status::INVALID_STATE);

    // Subsequent draft step succeeds cleanly after abort.
    const auto dp3 = common_speculative_plan_self_spec(nullptr, 2, &ctl, &stats);
    CHECK(dp3.status == self_spec_status::OK);
    CHECK(common_speculative_abort_self_spec(nullptr, &ctl) == self_spec_status::OK);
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

    // Uninitialized cluster radii without lm_head fail closed with full_eval_required.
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
    CHECK(!rad_fb.ok());
    CHECK(rad_fb.needs_full_eval);
    CHECK(rad_fb.status == vocab_shortlist_status::full_eval_required);
    CHECK(!rad_fb.used_full_vocab);
    CHECK(!rad_fb.is_lossless);
    CHECK(rad_fb.logits.empty());
    CHECK(stats.vocab_full_fallbacks == 3);

    // Argmax tie-break: shortlist token 1 score 7.0 vs omitted tail bound 7.0
    // with min_margin=0.0 MUST require full-vocab evaluation.
    vocab_shortlist_planner tie_planner;
    CHECK(tie_planner.init(4) == vocab_shortlist_status::ok);
    CHECK(tie_planner.set_frequency_shortlist({ 1 }) == vocab_shortlist_status::ok);
    const std::vector<float> tie_logits = { 7.0f };
    common_speculative_vocab_shortlist_request tie_req;
    tie_req.shortlist_logits     = &tie_logits;
    tie_req.has_explicit_tail_ub = true;
    tie_req.explicit_tail_ub     = 7.0;
    tie_req.min_margin           = 0.0;
    const auto tie_res = common_speculative_apply_vocab_shortlist(nullptr, tie_req, &tie_planner, &stats);
    CHECK(!tie_res.ok());
    CHECK(tie_res.needs_full_eval);
    CHECK(tie_res.status == vocab_shortlist_status::full_eval_required);
    CHECK(!tie_res.used_full_vocab);
    CHECK(!tie_res.is_lossless);
    CHECK(tie_res.logits.empty());
    CHECK(stats.vocab_full_fallbacks == 4);

    // Strictly higher shortlist lead passes without fallback.
    tie_req.explicit_tail_ub = std::nextafter(7.0, 6.0);
    const auto lead_res = common_speculative_apply_vocab_shortlist(nullptr, tie_req, &tie_planner, &stats);
    CHECK(lead_res.ok());
    CHECK(!lead_res.needs_full_eval);
    CHECK(lead_res.logits == tie_logits);
    CHECK(stats.vocab_shortlist_hits == 2);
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

    // Prefill with only early-layer observation and no final_layer_completed
    // MUST fail closed without advancing layer L-1 exact KV watermark.
    std::vector<dense_early_exit_observation> confident_obs = {
        make_obs(0, 7, 0.95, 0.02, 0.05),
        make_obs(1, 7, 0.95, 0.02, 0.05),
        make_obs(2, 7, 0.96, 0.01, 0.04),
    };
    const std::vector<dense_early_exit_observation> layer0_only = {
        make_obs(0, 7, 0.95, 0.02, 0.05),
    };
    common_speculative_dense_early_exit_request bad_prefill_req;
    bad_prefill_req.pos          = 0;
    bad_prefill_req.is_prefill   = true;
    bad_prefill_req.observations = &layer0_only;
    const auto bad_prefill_res = common_speculative_eval_dense_early_exit(nullptr, bad_prefill_req, &ctl, &stats);
    CHECK(!bad_prefill_res.ok());
    CHECK(bad_prefill_res.executed_layers < cfg.n_layers);
    CHECK(ctl.kv_exact_pos(cfg.n_layers - 1) == -1);
    CHECK(ctl.last_pos() == -1);

    // final_layer_completed=false with final_token_id set still fails closed on early obs.
    bad_prefill_req.final_token_id = 7;
    const auto bad_prefill_tok = common_speculative_eval_dense_early_exit(nullptr, bad_prefill_req, &ctl, &stats);
    CHECK(!bad_prefill_tok.ok());
    CHECK(bad_prefill_tok.executed_layers < cfg.n_layers);
    CHECK(ctl.kv_exact_pos(cfg.n_layers - 1) == -1);

    // final_layer_completed=true without final_token_id or final-layer obs fails closed.
    bad_prefill_req.final_token_id        = -1;
    bad_prefill_req.final_layer_completed = true;
    const auto bad_prefill_notok = common_speculative_eval_dense_early_exit(nullptr, bad_prefill_req, &ctl, &stats);
    CHECK(!bad_prefill_notok.ok());
    CHECK(ctl.kv_exact_pos(cfg.n_layers - 1) == -1);

    // Prefill must force full pass even when confidence is high (with explicit completion).
    common_speculative_dense_early_exit_request prefill_req;
    prefill_req.pos                   = 0;
    prefill_req.is_prefill            = true;
    prefill_req.observations          = &confident_obs;
    prefill_req.final_token_id        = 7;
    prefill_req.final_layer_completed = true;
    const auto prefill_res = common_speculative_eval_dense_early_exit(nullptr, prefill_req, &ctl, &stats);
    CHECK(prefill_res.ok());
    CHECK(prefill_res.token_decision.force_full_pass);
    CHECK(prefill_res.token_decision.reason == dense_early_exit_reason::PREFILL_FORCED_FULL);
    CHECK(!prefill_res.exited_early);
    CHECK(prefill_res.executed_layers == 8);
    CHECK(ctl.kv_exact_pos(7) == 0);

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
    CHECK(ctl.kv_exact_pos(7) == 0);

    // Decode token 2 hits max_kv_lag: incomplete early obs MUST NOT advance layer 7.
    common_speculative_dense_early_exit_request dec2_bad;
    dec2_bad.pos          = 2;
    dec2_bad.is_prefill   = false;
    dec2_bad.observations = &confident_obs;
    const auto dec2_bad_res = common_speculative_eval_dense_early_exit(nullptr, dec2_bad, &ctl, &stats);
    CHECK(!dec2_bad_res.ok());
    CHECK(dec2_bad_res.executed_layers < 8);
    CHECK(ctl.kv_exact_pos(7) == 0);

    // Decode token 2 with final-layer observation commits full pass without flag.
    std::vector<dense_early_exit_observation> full_obs = confident_obs;
    full_obs.push_back(make_obs(7, 11, 0.90, 0.05, 0.10));
    common_speculative_dense_early_exit_request dec2_req;
    dec2_req.pos          = 2;
    dec2_req.is_prefill   = false;
    dec2_req.observations = &full_obs;
    const auto dec2_res = common_speculative_eval_dense_early_exit(nullptr, dec2_req, &ctl, &stats);
    CHECK(dec2_res.ok());
    CHECK(dec2_res.token_decision.force_full_pass);
    CHECK(dec2_res.token_decision.reason == dense_early_exit_reason::KV_LAG_FORCED_FULL);
    CHECK(!dec2_res.exited_early);
    CHECK(dec2_res.executed_layers == 8);
    CHECK(ctl.kv_exact_pos(7) == 2);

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
    rec_req.pos                   = 0;
    rec_req.is_prefill            = false;
    rec_req.observations          = &confident_obs;
    rec_req.final_token_id        = 7;
    rec_req.final_layer_completed = true;
    const auto rec_res = common_speculative_eval_dense_early_exit(nullptr, rec_req, &rec_ctl, &stats);
    CHECK(rec_res.ok());
    CHECK(rec_res.token_decision.force_full_pass);
    CHECK(rec_res.token_decision.reason == dense_early_exit_reason::RECURRENT_SSM_FORCED_FULL);
    CHECK(!rec_res.exited_early);
    CHECK(rec_res.executed_layers == 8);
    CHECK(rec_ctl.kv_exact_pos(7) == 0);
}

void test_tier23_stats_saturation_and_atomicity() {
    const uint64_t umax = std::numeric_limits<uint64_t>::max();

    // Atomic saturating add never wraps.
    std::atomic<uint64_t> ac{ umax };
    CHECK(common_speculative_sat_add_u64(ac, 1) == umax);
    CHECK(ac.load() == umax);
    ac.store(umax - 2);
    CHECK(common_speculative_sat_add_u64(ac, 5) == umax);
    CHECK(ac.load() == umax);

    // Multi-threaded atomic increments preserve exact sum and saturate cleanly.
    std::atomic<uint64_t> mt_sum{ 0 };
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&]() {
            for (int i = 0; i < 5000; ++i) {
                common_speculative_sat_add_u64(mt_sum, 1);
            }
        });
    }
    for (auto & th : threads) {
        th.join();
    }
    CHECK(mt_sum.load() == 20000);

    std::atomic<uint64_t> mt_sat{ umax - 10 };
    threads.clear();
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&]() {
            for (int i = 0; i < 100; ++i) {
                common_speculative_sat_add_u64(mt_sat, 1);
            }
        });
    }
    for (auto & th : threads) {
        th.join();
    }
    CHECK(mt_sat.load() == umax);

    // Helper API stats_out counters saturate at UINT64_MAX instead of wrapping.
    common_speculative_tier23_stats sat;
    sat.tree_verify_calls      = umax;
    sat.tree_accepted_tokens   = umax;
    sat.tree_kv_compactions    = umax;
    sat.tree_kv_rows_kept      = umax;
    sat.tree_kv_rows_discarded = umax;
    sat.self_spec_draft_plans  = umax;
    sat.self_spec_commits      = umax;
    sat.self_spec_skew_rejects = umax;
    sat.vocab_shortlist_calls  = umax;
    sat.vocab_shortlist_hits   = umax;
    sat.vocab_full_fallbacks   = umax;
    sat.early_exit_calls       = umax;
    sat.early_exit_taken       = umax;
    sat.early_exit_forced_full = umax;

    spec_draft_tree tree(10, 8, 4);
    int32_t c1 = -1;
    CHECK(tree.add_child(0, 11, &c1) == spec_tree_status::OK);
    const std::vector<int32_t> argmax = { 11, 22 };
    const std::vector<int32_t> kv_rows = { 1, 2 };
    common_speculative_tree_verify_request t_req;
    t_req.tree                 = &tree;
    t_req.base_pos             = 0;
    t_req.target_argmax_tokens = &argmax;
    t_req.kv_rows_in           = &kv_rows;
    CHECK(common_speculative_verify_tree(nullptr, t_req, &sat).ok());
    CHECK(sat.tree_verify_calls == umax);
    CHECK(sat.tree_accepted_tokens == umax);
    CHECK(sat.tree_kv_compactions == umax);
    CHECK(sat.tree_kv_rows_kept == umax);
    CHECK(sat.tree_kv_rows_discarded == umax);

    self_spec_config ss_cfg;
    ss_cfg.n_layers   = 8;
    ss_cfg.exit_layer = 3;
    ss_cfg.draft_len  = 2;
    ss_cfg.prompt_len = 4;
    self_spec_controller ss_ctl;
    CHECK(ss_ctl.init(ss_cfg) == self_spec_status::OK);
    CHECK(common_speculative_plan_self_spec(nullptr, 2, &ss_ctl, &sat).status == self_spec_status::OK);
    self_spec_verify_plan vp;
    CHECK(common_speculative_commit_self_spec(nullptr, { 1, 2 }, { 1, 9, 8 }, vp, &ss_ctl, &sat) == self_spec_status::OK);
    CHECK(sat.self_spec_draft_plans == umax);
    CHECK(sat.self_spec_commits == umax);

    vocab_shortlist_planner vs_p;
    CHECK(vs_p.init(4) == vocab_shortlist_status::ok);
    common_speculative_vocab_shortlist_request vs_req;
    CHECK(!common_speculative_apply_vocab_shortlist(nullptr, vs_req, &vs_p, &sat).ok());
    CHECK(sat.vocab_shortlist_calls == umax);
    CHECK(sat.vocab_full_fallbacks == umax);

    dense_early_exit_config ee_cfg;
    ee_cfg.n_layers       = 4;
    ee_cfg.min_exit_layer = 1;
    ee_cfg.audit_every_n  = 0;
    dense_early_exit_controller ee_ctl;
    CHECK(ee_ctl.init(ee_cfg) == dense_early_exit_status::OK);
    common_speculative_dense_early_exit_request ee_req;
    ee_req.pos                   = 0;
    ee_req.is_prefill            = true;
    ee_req.final_token_id        = 3;
    ee_req.final_layer_completed = true;
    CHECK(common_speculative_eval_dense_early_exit(nullptr, ee_req, &ee_ctl, &sat).ok());
    CHECK(sat.early_exit_calls == umax);
    CHECK(sat.early_exit_forced_full == umax);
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
    CHECK(common_speculative_swa_bound(nullptr) == 0);
    CHECK(common_speculative_swa_bound(spec.get()) == 0);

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
        CHECK(!vs_res.ok());
        CHECK(vs_res.needs_full_eval);
        CHECK(vs_res.status == vocab_shortlist_status::full_eval_required);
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
        ee_req.pos                   = 0;
        ee_req.is_prefill            = true;
        ee_req.final_token_id        = 3;
        ee_req.final_layer_completed = true;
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

struct scoped_env_var {
    std::string key;
    bool had_old = false;
    std::string old_val;

    scoped_env_var(const char * k, const char * v) : key(k) {
        const char * prev = std::getenv(k);
        if (prev != nullptr) {
            had_old = true;
            old_val = prev;
        }
        if (v != nullptr) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
    }

    ~scoped_env_var() {
        if (had_old) {
            setenv(key.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

void test_draft_loop_spec_tree_and_vocab_shortlist_wiring() {
    // 1. Default-off: common_speculative_draft() leaves tree stats at 0.
    {
        scoped_env_var g_tree("SANDRUNE_SPEC_TREE", "0");
        scoped_env_var g_vs("SANDRUNE_VOCAB_SHORTLIST", "0");
        common_params_speculative params;
        params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
        params.ngram_simple.size_n   = 2;
        params.ngram_simple.size_m   = 4;
        params.ngram_simple.min_hits = 1;
        common_speculative_ptr spec(common_speculative_init(params, 1));
        CHECK(spec != nullptr);

        const llama_tokens prompt = { 9, 1, 2, 3, 4, 5, 6, 7, 1 };
        llama_tokens draft;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.pos0     = 9;
        dp.id_last  = 2;
        dp.prompt   = &prompt;
        dp.result   = &draft;
        dp.n_max    = 4;
        common_speculative_draft(spec.get());
        CHECK(!draft.empty());

        spec_draft_tree tree;
        spec_tree_attention_mask mask;
        CHECK(!common_speculative_get_draft_tree(spec.get(), 0, tree, mask));
        common_speculative_tier23_stats st;
        CHECK(common_speculative_get_tier23_stats(spec.get(), st));
        CHECK(st.tree_draft_builds == 0);
        CHECK(st.tree_draft_nodes == 0);
        CHECK(st.vocab_shortlist_calls == 0);
    }

    // 2. SANDRUNE_SPEC_TREE=1: common_speculative_draft() builds & validates
    //    a candidate verification tree + causal mask and records real stats.
    {
        scoped_env_var g_tree("SANDRUNE_SPEC_TREE", "1");
        scoped_env_var g_vs("SANDRUNE_VOCAB_SHORTLIST", "1");
        common_params_speculative params;
        params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
        params.ngram_simple.size_n   = 2;
        params.ngram_simple.size_m   = 4;
        params.ngram_simple.min_hits = 1;
        common_speculative_ptr spec(common_speculative_init(params, 1));
        CHECK(spec != nullptr);

        const llama_tokens prompt = { 9, 1, 2, 3, 4, 5, 6, 7, 1 };
        llama_tokens draft;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.pos0     = 9;
        dp.id_last  = 2;
        dp.prompt   = &prompt;
        dp.result   = &draft;
        dp.n_max    = 4;
        common_speculative_draft(spec.get());
        CHECK(!draft.empty());

        spec_draft_tree tree;
        spec_tree_attention_mask mask;
        CHECK(common_speculative_get_draft_tree(spec.get(), 0, tree, mask));
        CHECK(tree.size() == 1 + draft.size());
        CHECK(mask.base_pos == 9);
        CHECK(tree.verify_invariants(&mask, nullptr));

        common_speculative_tier23_stats st;
        CHECK(common_speculative_get_tier23_stats(spec.get(), st));
        CHECK(st.tree_draft_builds == 1);
        CHECK(st.tree_draft_nodes == tree.size());
        CHECK(st.tree_verify_calls == 0);
        // N-gram lookup drafters must not trigger model-drafter vocab shortlist.
        CHECK(st.vocab_shortlist_calls == 0);

        // 2b. With candidate distributions attached, draft tree adds sibling branches.
        std::vector<std::vector<llama_token_data>> draft_q = {
            { { 3, 4.0f, 0.7f }, { 9, 2.5f, 0.25f } },
            { { 4, 4.0f, 0.8f }, { 8, 2.0f, 0.15f } },
            { { 5, 4.0f, 0.9f }, { 7, 1.5f, 0.10f } },
        };
        const size_t first_tree_nodes = tree.size();
        draft.clear();
        dp.drafting = true;
        dp.pos0     = 9;
        dp.id_last  = 2;
        dp.prompt   = &prompt;
        dp.result   = &draft;
        dp.result_q = &draft_q;
        dp.n_max    = 3;
        common_speculative_draft(spec.get());
        CHECK(draft.size() == 3);
        CHECK(common_speculative_get_draft_tree(spec.get(), 0, tree, mask));
        CHECK(tree.size() == 1 + 2 * draft.size());
        CHECK(tree.verify_invariants(&mask, nullptr));
        CHECK(common_speculative_get_tier23_stats(spec.get(), st));
        CHECK(st.tree_draft_builds == 2);
        CHECK(st.tree_draft_nodes == first_tree_nodes + 1 + 2 * draft.size());

        // 3. Vocab shortlist draft check: hit, tie fallback, sparse hit, and
        //    greedy null-candidates fallback.
        CHECK(common_speculative_init_vocab_shortlist(spec.get(), 6) == vocab_shortlist_status::ok);
        const std::vector<int32_t> ctx = { 0, 1 };

        // Full-vocab coverage with strict lead in shortlist -> hit.
        const std::vector<llama_token_data> full_hit = {
            { 0, 9.0f, 0.70f }, { 1, 7.0f, 0.20f }, { 2, 1.0f, 0.03f },
            { 3, 0.5f, 0.03f }, { 4, 0.2f, 0.02f }, { 5, 0.1f, 0.02f },
        };
        CHECK(common_speculative_draft_check_vocab_shortlist(spec.get(), ctx, 0, &full_hit));

        // Full-vocab coverage with tie against omitted tail -> safe fallback.
        const std::vector<llama_token_data> full_tie = {
            { 0, 5.0f, 0.30f }, { 1, 4.0f, 0.20f }, { 2, 5.0f, 0.30f },
            { 3, 0.5f, 0.07f }, { 4, 0.2f, 0.07f }, { 5, 0.1f, 0.06f },
        };
        CHECK(!common_speculative_draft_check_vocab_shortlist(spec.get(), ctx, 0, &full_tie));

        // Sparse top-k candidates with drafted token in shortlist and strict lead -> hit.
        const std::vector<llama_token_data> sparse_hit = {
            { 0, 8.0f, 0.80f }, { 2, 2.0f, 0.20f },
        };
        CHECK(common_speculative_draft_check_vocab_shortlist(spec.get(), ctx, 0, &sparse_hit));

        // Sparse top-k candidates with drafted token outside shortlist -> safe fallback.
        CHECK(!common_speculative_draft_check_vocab_shortlist(spec.get(), ctx, 2, &sparse_hit));

        // Greedy / missing candidates -> safe fallback.
        CHECK(!common_speculative_draft_check_vocab_shortlist(spec.get(), ctx, 0, nullptr));

        CHECK(common_speculative_get_tier23_stats(spec.get(), st));
        CHECK(st.vocab_shortlist_calls == 5);
        CHECK(st.vocab_shortlist_hits == 2);
        CHECK(st.vocab_full_fallbacks == 3);
    }
}

static void test_sp05_atomic_ngram_cache_and_cross_slot_pool() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "sandrune-sp05-test";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    const fs::path cache_path = tmp_dir / "dynamic_ngram.bin";
    const fs::path bad_path   = tmp_dir / "corrupt_ngram.bin";
    fs::remove(cache_path, ec);
    fs::remove(bad_path, ec);

    // 1. Atomic save + reload round-trip and clean rejection of truncated/corrupt files.
    common_ngram_cache nc;
    std::vector<llama_token> corpus;
    for (int rep = 0; rep < 6; ++rep) {
        corpus.push_back(101);
        corpus.push_back(102);
        corpus.push_back(103);
        corpus.push_back(104);
        corpus.push_back(105);
    }
    common_ngram_cache_update(nc, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, corpus, static_cast<int>(corpus.size()), false);
    common_ngram_cache_save(nc, cache_path.string());
    CHECK(fs::exists(cache_path, ec));

    common_ngram_cache loaded = common_ngram_cache_load(cache_path.string());
    CHECK(loaded.size() == nc.size());

    {
        std::ofstream bad_out(bad_path, std::ios::binary | std::ios::trunc);
        const char junk[7] = { 1, 2, 3, 4, 5, 6, 7 };
        bad_out.write(junk, sizeof(junk));
    }
    bool threw_corrupt = false;
    try {
        (void) common_ngram_cache_load(bad_path.string());
    } catch (const std::ifstream::failure &) {
        threw_corrupt = true;
    }
    CHECK(threw_corrupt);

    // 2. Overflow-safe saturating merge (no signed int32 UB).
    common_ngram_cache lhs;
    common_ngram_cache rhs;
    const llama_token key_toks[2] = { 77, 88 };
    const common_ngram ng(key_toks, 2);
    lhs[ng][99] = std::numeric_limits<int32_t>::max() - 2;
    rhs[ng][99] = 10;
    common_ngram_cache_merge(lhs, rhs);
    CHECK(lhs[ng][99] == std::numeric_limits<int32_t>::max());

    // 3. Cross-slot live sharing in common_speculative_impl_ngram_cache (slot 0 teaches, slot 1 drafts).
    {
        common_params_speculative sparams;
        sparams.types = { COMMON_SPECULATIVE_TYPE_NGRAM_CACHE };
        sparams.ngram_cache.lookup_cache_dynamic = (tmp_dir / "shared_session.bin").string();
        fs::remove(sparams.ngram_cache.lookup_cache_dynamic, ec);

        common_speculative_ptr spec(common_speculative_init(sparams, /*n_seq*/ 2));
        CHECK(spec != nullptr);

        // Slot 0 observes a repeating 5-token domain pattern via begin() (exact server request entry).
        std::vector<llama_token> slot0_prompt;
        for (int rep = 0; rep < 6; ++rep) {
            slot0_prompt.push_back(501);
            slot0_prompt.push_back(502);
            slot0_prompt.push_back(503);
            slot0_prompt.push_back(504);
            slot0_prompt.push_back(505);
        }
        common_speculative_begin(spec.get(), 0, slot0_prompt);
        std::vector<llama_token> slot0_out;
        auto & dp0 = common_speculative_get_draft_params(spec.get(), 0);
        dp0.drafting = true;
        dp0.prompt   = &slot0_prompt;
        dp0.id_last  = 501;
        dp0.n_max    = 3;
        dp0.result   = &slot0_out;
        auto & dp1 = common_speculative_get_draft_params(spec.get(), 1);
        dp1.drafting = false;
        common_speculative_draft(spec.get());

        // Slot 1 has a brand-new short prompt ending with [501, 502] (zero local repetitions),
        // yet immediately drafts [503, 504, 505] from the shared live dynamic n-gram pool!
        std::vector<llama_token> slot1_prompt = { 901, 902, 501 };
        common_speculative_begin(spec.get(), 1, slot1_prompt);
        std::vector<llama_token> slot1_out;
        dp0.drafting = false;
        dp1.drafting = true;
        dp1.prompt   = &slot1_prompt;
        dp1.id_last  = 502;
        dp1.n_max    = 3;
        dp1.result   = &slot1_out;
        common_speculative_draft(spec.get());

        CHECK(slot1_out.size() >= 2);
        CHECK(slot1_out[0] == 503);
        CHECK(slot1_out[1] == 504);

        // Destructor atomically persists shared_session.bin.
        spec.reset();
        CHECK(fs::exists(sparams.ngram_cache.lookup_cache_dynamic, ec));
        common_ngram_cache persisted = common_ngram_cache_load(sparams.ngram_cache.lookup_cache_dynamic);
        CHECK(!persisted.empty());
    }

    fs::remove_all(tmp_dir, ec);
}

static void test_sp05_no_double_count_and_tail_window_parity() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "sandrune-sp05-parity-test";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    const fs::path cache_path = tmp_dir / "no_double_count.bin";
    fs::remove(cache_path, ec);

    // 1. Verify begin() + draft() + next begin() never double-counts prompt n-grams,
    //    while still folding newly generated tokens once.
    {
        scoped_env_var g_live("SANDRUNE_DISABLE_NGRAM_LIVE_SHARE", nullptr);
        common_params_speculative sparams;
        sparams.types = { COMMON_SPECULATIVE_TYPE_NGRAM_CACHE };
        sparams.ngram_cache.lookup_cache_dynamic = cache_path.string();

        common_speculative_ptr spec(common_speculative_init(sparams, /*n_seq*/ 1));
        CHECK(spec != nullptr);

        std::vector<llama_token> prompt = { 700, 701, 702, 703, 704, 705 };
        common_speculative_begin(spec.get(), 0, prompt);

        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        std::vector<llama_token> out;

        // Decode 3 new tokens: 706, 707, 708.
        const std::vector<llama_token> gen = { 706, 707, 708 };
        for (llama_token tok : gen) {
            out.clear();
            dp.drafting = true;
            dp.prompt   = &prompt;
            dp.id_last  = tok;
            dp.n_max    = 4;
            dp.result   = &out;
            common_speculative_draft(spec.get());
            prompt.push_back(tok);
        }

        // Next request triggers merge of slot context into shared dynamic cache.
        const std::vector<llama_token> prompt2 = { 800, 801, 802, 803 };
        common_speculative_begin(spec.get(), 0, prompt2);

        spec.reset();

        common_ngram_cache persisted = common_ngram_cache_load(cache_path.string());
        const llama_token k_prompt[2] = { 701, 702 };
        const common_ngram ng_prompt(k_prompt, 2);
        CHECK(persisted.count(ng_prompt) == 1);
        CHECK(persisted[ng_prompt][703] == 1);

        const llama_token k_gen[2] = { 704, 705 };
        const common_ngram ng_gen(k_gen, 2);
        CHECK(persisted.count(ng_gen) == 1);
        CHECK(persisted[ng_gen][706] == 1);

        const llama_token k_gen2[2] = { 706, 707 };
        const common_ngram ng_gen2(k_gen2, 2);
        CHECK(persisted.count(ng_gen2) == 1);
        CHECK(persisted[ng_gen2][708] == 1);
    }

    // 2. Verify O(1) tail-window drafting matches full-history reference token-for-token
    //    across normal decode steps and a context-shift truncation event.
    {
        scoped_env_var g_live("SANDRUNE_DISABLE_NGRAM_LIVE_SHARE", "1");
        common_params_speculative sparams;
        sparams.types = { COMMON_SPECULATIVE_TYPE_NGRAM_CACHE };
        common_speculative_ptr spec(common_speculative_init(sparams, /*n_seq*/ 1));
        CHECK(spec != nullptr);

        // Build a 128-token prompt with repeating motifs separated by unique tokens.
        std::vector<llama_token> prompt;
        prompt.reserve(160);
        for (int i = 0; i < 16; ++i) {
            prompt.push_back(1000 + i);
            prompt.push_back(41);
            prompt.push_back(42);
            prompt.push_back(43);
            prompt.push_back(44);
            prompt.push_back(45);
            prompt.push_back(46);
            prompt.push_back(2000 + i);
        }

        common_speculative_begin(spec.get(), 0, prompt);

        common_ngram_cache ref_ctx;
        common_ngram_cache ref_dyn;
        common_ngram_cache ref_stc;
        size_t ref_cache_size = 0;

        const std::vector<llama_token> stream = {
            41, 42, 43, 44, 45, 46, 999, 41, 42, 43, 44, 45, 46,
            3001, 3002, 3003, 3004, 3001, 3002, 3003, 3004, 3001, 3002,
            41, 42, 43, 44, 45, 46, 3001, 3002, 3003,
        };

        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        for (size_t step = 0; step < stream.size(); ++step) {
            const llama_token id_last = stream[step];

            // Reference full-history update + draft.
            std::vector<llama_token> ref_inp = prompt;
            ref_inp.push_back(id_last);
            if (ref_cache_size < ref_inp.size()) {
                const size_t nnew = ref_inp.size() - ref_cache_size;
                common_ngram_cache_update(
                        ref_ctx, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                        ref_inp, static_cast<int>(nnew), false);
                ref_cache_size = ref_inp.size();
            }
            std::vector<llama_token> ref_out = { id_last };
            common_ngram_cache_draft(
                    ref_inp, ref_out, 8, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    ref_ctx, ref_dyn, ref_stc);
            if (!ref_out.empty()) {
                ref_out.erase(ref_out.begin());
            }

            // Implementation under test.
            std::vector<llama_token> got_out;
            dp.drafting = true;
            dp.prompt   = &prompt;
            dp.id_last  = id_last;
            dp.n_max    = 8;
            dp.result   = &got_out;
            common_speculative_draft(spec.get());

            CHECK(got_out == ref_out);
            prompt.push_back(id_last);
        }

        // Simulate context-shift truncation (prompt shrinks below previous cache_size)
        // and verify draft_one recovers cleanly without out-of-bounds access.
        prompt.erase(prompt.begin(), prompt.begin() + 64);
        std::vector<llama_token> post_shift_out;
        dp.drafting = true;
        dp.prompt   = &prompt;
        dp.id_last  = 42;
        dp.n_max    = 4;
        dp.result   = &post_shift_out;
        common_speculative_draft(spec.get());
        CHECK(!post_shift_out.empty());
        CHECK(post_shift_out[0] == 43);
    }

    fs::remove_all(tmp_dir, ec);
}

static void test_sp05_async_persistence_and_clean_join() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "sandrune-sp05-async-test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    const fs::path cache_path = tmp_dir / "async_dynamic.bin";

    {
        scoped_env_var g_live("SANDRUNE_DISABLE_NGRAM_LIVE_SHARE", nullptr);
        common_params_speculative sparams;
        sparams.types = { COMMON_SPECULATIVE_TYPE_NGRAM_CACHE };
        sparams.ngram_cache.lookup_cache_dynamic = cache_path.string();

        common_speculative_ptr spec(common_speculative_init(sparams, /*n_seq*/ 2));
        CHECK(spec != nullptr);

        // Trigger multiple background checkpoints (>= 256 tokens each) across rounds.
        for (int round = 0; round < 4; ++round) {
            std::vector<llama_token> big_prompt;
            big_prompt.reserve(320);
            for (int i = 0; i < 64; ++i) {
                const llama_token base = 10000 + round * 1000 + i * 5;
                big_prompt.push_back(base + 0);
                big_prompt.push_back(base + 1);
                big_prompt.push_back(base + 2);
                big_prompt.push_back(base + 3);
                big_prompt.push_back(base + 4);
            }
            common_speculative_begin(spec.get(), round % 2, big_prompt);
        }

        // Add one final small request (< stride) that only the destructor save can flush.
        const std::vector<llama_token> tail_prompt = { 42001, 42002, 42003, 42004 };
        common_speculative_begin(spec.get(), 0, tail_prompt);

        // Immediate destruction must join background thread and persist final state.
        spec.reset();
    }

    CHECK(fs::exists(cache_path, ec));
    common_ngram_cache persisted = common_ngram_cache_load(cache_path.string());

    // Early round n-gram must be present.
    const llama_token k_early[2] = { 10000, 10001 };
    const common_ngram ng_early(k_early, 2);
    CHECK(persisted.count(ng_early) == 1);
    CHECK(persisted[ng_early][10002] == 1);

    // Final tail n-gram must be present (proves authoritative save ran after worker join).
    const llama_token k_tail[2] = { 42001, 42002 };
    const common_ngram ng_tail(k_tail, 2);
    CHECK(persisted.count(ng_tail) == 1);
    CHECK(persisted[ng_tail][42003] == 1);

    // No stray temporary files left behind.
    int n_tmp_files = 0;
    for (const auto & entry : fs::directory_iterator(tmp_dir, ec)) {
        const std::string fname = entry.path().filename().string();
        if (fname.find(".tmp") != std::string::npos) {
            ++n_tmp_files;
        }
    }
    CHECK(n_tmp_files == 0);

    fs::remove_all(tmp_dir, ec);
}

int main() {
    run_test("tier23_config_defaults_and_fail_closed", test_tier23_config_defaults_and_fail_closed);
    run_test("verify_tree_greedy_prob_and_kv_compaction", test_verify_tree_greedy_prob_and_kv_compaction);
    run_test("verify_tree_sampling_distribution_exact", test_verify_tree_sampling_distribution_exact);
    run_test("self_spec_plan_and_commit_watermarks", test_self_spec_plan_and_commit_watermarks);
    run_test("vocab_shortlist_and_lossless_fallback", test_vocab_shortlist_and_lossless_fallback);
    run_test("dense_early_exit_guards_and_execution", test_dense_early_exit_guards_and_execution);
    run_test("tier23_stats_saturation_and_atomicity", test_tier23_stats_saturation_and_atomicity);
    run_test("common_speculative_object_wiring", test_common_speculative_object_wiring);
    run_test("draft_loop_spec_tree_and_vocab_shortlist_wiring", test_draft_loop_spec_tree_and_vocab_shortlist_wiring);
    run_test("sp05_atomic_ngram_cache_and_cross_slot_pool", test_sp05_atomic_ngram_cache_and_cross_slot_pool);
    run_test("sp05_no_double_count_and_tail_window_parity", test_sp05_no_double_count_and_tail_window_parity);
    run_test("sp05_async_persistence_and_clean_join", test_sp05_async_persistence_and_clean_join);

    std::printf("Summary: %d / %d tests passed (%d failures)\n", g_tests_passed, g_tests, g_failures);
    return g_failures == 0 ? 0 : 1;
}
