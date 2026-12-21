#include "speculative-tree.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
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

void test_medusa_lookahead_tree_and_mask() {
    // Build a multi-branch Medusa/Lookahead tree rooted at token 100:
    //   0 (tok=100, d=0)
    //   |-- 1 (tok=10, d=1)
    //   |   |-- 3 (tok=11, d=2)
    //   |   |   `-- 6 (tok=12, d=3)
    //   |   `-- 4 (tok=15, d=2)
    //   `-- 2 (tok=20, d=1)
    //       `-- 5 (tok=21, d=2)
    //           |-- 7 (tok=22, d=3)
    //           `-- 8 (tok=25, d=3)
    spec_draft_tree tree(100, 16, 4);
    int32_t n1 = -1, n2 = -1, n3 = -1, n4 = -1;
    int32_t n5 = -1, n6 = -1, n7 = -1, n8 = -1;

    CHECK(tree.add_child(0, 10, &n1) == spec_tree_status::OK);
    CHECK(tree.add_child(0, 20, &n2) == spec_tree_status::OK);
    CHECK(tree.add_child(n1, 11, &n3) == spec_tree_status::OK);
    CHECK(tree.add_child(n1, 15, &n4) == spec_tree_status::OK);
    CHECK(tree.add_child(n2, 21, &n5) == spec_tree_status::OK);
    CHECK(tree.add_child(n3, 12, &n6) == spec_tree_status::OK);
    CHECK(tree.add_child(n5, 22, &n7) == spec_tree_status::OK);
    CHECK(tree.add_child(n5, 25, &n8) == spec_tree_status::OK);
    CHECK(tree.size() == 9);

    const int64_t base_pos = 42;
    spec_tree_attention_mask mask;
    CHECK(tree.build_tree_attention_mask(base_pos, mask) == spec_tree_status::OK);
    CHECK(mask.n_nodes == 9);
    CHECK(mask.base_pos == base_pos);
    CHECK(mask.mask.size() == 81);
    CHECK(mask.positions.size() == 9);

    // Exact RoPE positions: base_pos + depth[i].
    const std::vector<int64_t> expected_pos = {
        42, 43, 43, 44, 44, 44, 45, 45, 45
    };
    CHECK(mask.positions == expected_pos);

    // Spot-check ancestor visibility and cross-branch isolation.
    CHECK(mask.at(n6, 0) == 1);
    CHECK(mask.at(n6, n1) == 1);
    CHECK(mask.at(n6, n3) == 1);
    CHECK(mask.at(n6, n6) == 1);
    CHECK(mask.at(n6, n4) == 0); // sibling branch isolated
    CHECK(mask.at(n6, n2) == 0); // other root branch isolated
    CHECK(mask.at(n6, n5) == 0);
    CHECK(mask.at(n7, n8) == 0); // siblings isolated
    CHECK(mask.at(n8, n7) == 0);
    CHECK(mask.at(n8, n5) == 1);
    CHECK(mask.at(n8, n2) == 1);
    CHECK(mask.at(n8, 0) == 1);
    CHECK(mask.at(0, n1) == 0);  // root cannot see descendants
    CHECK(mask.at(99, 0) == 0);  // out-of-bounds query returns 0

    std::string err;
    CHECK(tree.verify_invariants(&mask, &err));
    CHECK(err.empty());
}

void test_greedy_tree_accepts_deeper_branch_and_compacts_kv() {
    // Branch 1 (first child of root): 0 -> 1(10) -> 3(11)
    // Branch 2 (second child of root): 0 -> 2(20) -> 4(21) -> 5(22) -> 6(23)
    spec_draft_tree tree(1, 16, 6);
    int32_t n1 = -1, n2 = -1, n3 = -1, n4 = -1, n5 = -1, n6 = -1;
    CHECK(tree.add_child(0, 10, &n1) == spec_tree_status::OK);
    CHECK(tree.add_child(0, 20, &n2) == spec_tree_status::OK);
    CHECK(tree.add_child(n1, 11, &n3) == spec_tree_status::OK);
    CHECK(tree.add_child(n2, 21, &n4) == spec_tree_status::OK);
    CHECK(tree.add_child(n4, 22, &n5) == spec_tree_status::OK);
    CHECK(tree.add_child(n5, 23, &n6) == spec_tree_status::OK);

    // Target disagrees with branch 1 (wants 20 instead of 10), then matches
    // all 4 tokens of branch 2 and emits bonus token 99.
    std::vector<int32_t> target_argmax(tree.size(), 77);
    target_argmax[0]  = 20;
    target_argmax[n2] = 21;
    target_argmax[n4] = 22;
    target_argmax[n5] = 23;
    target_argmax[n6] = 99;

    const spec_tree_verify_result tree_res = tree.verify_greedy_tree(target_argmax);
    CHECK(tree_res.ok());
    CHECK(tree_res.n_accepted() == 4);
    CHECK((tree_res.accepted_node_ids == std::vector<int32_t>{ 0, n2, n4, n5, n6 }));
    CHECK((tree_res.accepted_tokens == std::vector<int32_t>{ 20, 21, 22, 23 }));
    CHECK(tree_res.has_bonus);
    CHECK(tree_res.bonus_token == 99);
    CHECK((tree_res.emitted_tokens() == std::vector<int32_t>{ 20, 21, 22, 23, 99 }));
    CHECK(tree_res.keep_indices == tree_res.accepted_node_ids);

    // Compare against linear chain containing only branch 1: accepts 0 tokens.
    spec_draft_tree linear(1, 16, 6);
    int32_t l1 = -1, l2 = -1;
    CHECK(linear.add_child(0, 10, &l1) == spec_tree_status::OK);
    CHECK(linear.add_child(l1, 11, &l2) == spec_tree_status::OK);
    const std::vector<int32_t> linear_target = { 20, 11, 77 };
    const spec_tree_verify_result linear_res = linear.verify_greedy_tree(linear_target);
    CHECK(linear_res.ok());
    CHECK(linear_res.n_accepted() == 0);
    CHECK(tree_res.n_accepted() > linear_res.n_accepted());

    // Exact KV-row compaction permutation maps tree rows to linear sequence.
    std::vector<int32_t> kv_rows;
    kv_rows.reserve(tree.size());
    for (size_t i = 0; i < tree.size(); ++i) {
        kv_rows.push_back(1000 + static_cast<int32_t>(i));
    }
    std::vector<int32_t> compacted;
    CHECK(spec_tree_compact_kv_rows(kv_rows, tree_res.keep_indices, compacted) == spec_tree_status::OK);
    const std::vector<int32_t> expected_kv = {
        1000 + 0, 1000 + n2, 1000 + n4, 1000 + n5, 1000 + n6
    };
    CHECK(compacted == expected_kv);

    // Verify keep_indices is strictly increasing (safe for forward in-place copy).
    for (size_t t = 1; t < tree_res.keep_indices.size(); ++t) {
        CHECK(tree_res.keep_indices[t] > tree_res.keep_indices[t - 1]);
        CHECK(tree.node(tree_res.keep_indices[t])->depth == static_cast<int32_t>(t));
        CHECK(tree.node(tree_res.keep_indices[t])->parent == tree_res.keep_indices[t - 1]);
    }

    // Fail-closed compaction checks.
    std::vector<int32_t> bad_out;
    CHECK(spec_tree_compact_kv_rows(kv_rows, {}, bad_out) == spec_tree_status::ERR_EMPTY_TREE);
    CHECK(spec_tree_compact_kv_rows(kv_rows, { 0, 99 }, bad_out) == spec_tree_status::ERR_INVALID_PARENT);
    CHECK(spec_tree_compact_kv_rows(kv_rows, { 0, 2, 2 }, bad_out) == spec_tree_status::ERR_DUPLICATE_SIBLING);
}

void test_prob_tree_deeper_branch_and_exact_rejection() {
    // Multi-branch tree where branch 1 (tok=1) has target prob 0.0 and
    // branch 2 (tok=2 -> tok=3 -> tok=4) has target prob 1.0 along every edge.
    const size_t vocab = 8;
    spec_draft_tree tree(0, 16, 6);
    int32_t b1 = -1, b2 = -1, b2_1 = -1, b2_2 = -1;
    CHECK(tree.add_child(0, 1, &b1, 0.6f) == spec_tree_status::OK);
    CHECK(tree.add_child(0, 2, &b2, 0.4f) == spec_tree_status::OK);
    CHECK(tree.add_child(b2, 3, &b2_1, 0.8f) == spec_tree_status::OK);
    CHECK(tree.add_child(b2_1, 4, &b2_2, 0.7f) == spec_tree_status::OK);

    std::vector<std::vector<float>> target(tree.size(), std::vector<float>(vocab, 0.0f));
    target[0][2]    = 1.0f;
    target[b1][5]   = 1.0f;
    target[b2][3]   = 1.0f;
    target[b2_1][4] = 1.0f;
    target[b2_2][6] = 1.0f;

    const spec_tree_verify_result res1 = tree.verify_prob_tree(target, 12345ULL);
    const spec_tree_verify_result res2 = tree.verify_prob_tree(target, 12345ULL);
    CHECK(res1.ok());
    CHECK(res1.n_accepted() == 3);
    CHECK((res1.accepted_node_ids == std::vector<int32_t>{ 0, b2, b2_1, b2_2 }));
    CHECK((res1.accepted_tokens == std::vector<int32_t>{ 2, 3, 4 }));
    CHECK(res1.has_bonus);
    CHECK(res1.bonus_token == 6);
    CHECK(res1.keep_indices == res1.accepted_node_ids);
    // Determinism under identical RNG seed.
    CHECK(res1.accepted_node_ids == res2.accepted_node_ids);
    CHECK(res1.bonus_token == res2.bonus_token);

    // Strictly beats linear chain of branch 1 (0 accepted tokens).
    spec_draft_tree linear(0, 8, 4);
    CHECK(linear.add_child(0, 1, nullptr, 0.6f) == spec_tree_status::OK);
    std::vector<std::vector<float>> lin_target(2, std::vector<float>(vocab, 0.0f));
    lin_target[0][2] = 1.0f;
    lin_target[1][5] = 1.0f;
    const spec_tree_verify_result lin_res = linear.verify_prob_tree(lin_target, 12345ULL);
    CHECK(lin_res.ok());
    CHECK(lin_res.n_accepted() == 0);
    CHECK(lin_res.bonus_token == 2);
    CHECK(res1.n_accepted() > lin_res.n_accepted());

    // Statistical check: single-child rejection sampling with full draft
    // distribution reproduces exact target marginal p = {0.2, 0.5, 0.3}.
    const std::vector<float> p = { 0.2f, 0.5f, 0.3f };
    const std::vector<float> q = { 0.5f, 0.4f, 0.1f };
    const int trials = 12000;
    std::vector<int> counts(3, 0);
    uint64_t draw_rng = 0xdeadbeefcafe1234ULL;

    for (int t = 0; t < trials; ++t) {
        const double u = spec_tree_detail::splitmix64_uniform01(draw_rng);
        int32_t tok = 2;
        if (u < 0.5) {
            tok = 0;
        } else if (u < 0.9) {
            tok = 1;
        }
        spec_draft_tree st(0, 4, 2);
        CHECK(st.add_child(0, tok, nullptr, q[static_cast<size_t>(tok)]) == spec_tree_status::OK);
        const std::vector<std::vector<float>> t_probs = { p, p };
        const std::vector<std::vector<float>> d_probs = { q, q };
        const spec_tree_verify_result vr = st.verify_prob_tree(
            t_probs, static_cast<uint64_t>(t) * 2654435761ULL + 17ULL, &d_probs);
        CHECK(vr.ok());
        const int32_t first = vr.n_accepted() > 0 ? vr.accepted_tokens[0] : vr.bonus_token;
        CHECK(first >= 0 && first < 3);
        ++counts[static_cast<size_t>(first)];
    }

    for (size_t k = 0; k < 3; ++k) {
        const double empirical = static_cast<double>(counts[k]) / static_cast<double>(trials);
        CHECK(std::fabs(empirical - static_cast<double>(p[k])) < 0.025);
    }
}

void test_specinfer_alg1_k2_and_residual_fallback() {
    // 1. Exact k=2 target marginal p with SpecInfer Alg. 1 full-vocab updates:
    //    p = {0.25, 0.25, 0.30, 0.20}, q = {0.50, 0.50, 0.00, 0.00}.
    //    Half of all i.i.d. draws produce two distinct siblings {0, 1}.
    //    Because r1 = norm(max(0, p - q)) = {0, 0, 0.6, 0.4} satisfies r2 == r1,
    //    unique-sibling deduplication has zero bias vs true i.i.d. SpecInfer Alg. 1.
    {
        const std::vector<float> p = { 0.25f, 0.25f, 0.30f, 0.20f };
        const std::vector<float> q = { 0.50f, 0.50f, 0.00f, 0.00f };
        const int trials = 60000;
        std::vector<int> counts(4, 0);
        uint64_t draw_rng = 0x123456789abcdef0ULL;

        for (int t = 0; t < trials; ++t) {
            const int32_t c1 = (spec_tree_detail::splitmix64_uniform01(draw_rng) < 0.5) ? 0 : 1;
            const int32_t c2 = (spec_tree_detail::splitmix64_uniform01(draw_rng) < 0.5) ? 0 : 1;
            spec_draft_tree st(0, 6, 2);
            CHECK(st.add_child(0, c1, nullptr, q[static_cast<size_t>(c1)]) == spec_tree_status::OK);
            if (c2 != c1) {
                CHECK(st.add_child(0, c2, nullptr, q[static_cast<size_t>(c2)]) == spec_tree_status::OK);
            }
            const std::vector<std::vector<float>> t_probs(st.size(), p);
            const std::vector<std::vector<float>> d_probs(st.size(), q);
            const spec_tree_verify_result vr = st.verify_prob_tree(
                t_probs, static_cast<uint64_t>(t) * 2654435761ULL + 101ULL, &d_probs);
            CHECK(vr.ok());
            const int32_t first = vr.n_accepted() > 0 ? vr.accepted_tokens[0] : vr.bonus_token;
            CHECK(first >= 0 && first < 4);
            ++counts[static_cast<size_t>(first)];
        }
        for (size_t k = 0; k < 4; ++k) {
            const double empirical = static_cast<double>(counts[k]) / static_cast<double>(trials);
            CHECK(std::fabs(empirical - static_cast<double>(p[k])) < 0.01);
        }
    }

    // 2. General k=2 sequential full-vocab subtraction:
    //    p = {0.30, 0.30, 0.30, 0.10}, q = {0.45, 0.45, 0.02, 0.08}.
    //    After rejecting tok0: r1 = norm(max(0, p - q)) = {0, 0, 14/15, 1/15}.
    //    After rejecting tok1: r2 = norm(max(0, r1 - q)) = {0, 0, 1.0, 0.0}.
    //    Every double rejection with draft_probs != nullptr must emit bonus_token == 2.
    {
        const std::vector<float> p = { 0.30f, 0.30f, 0.30f, 0.10f };
        const std::vector<float> q = { 0.45f, 0.45f, 0.02f, 0.08f };
        spec_draft_tree st(0, 6, 2);
        CHECK(st.add_child(0, 0, nullptr, q[0]) == spec_tree_status::OK);
        CHECK(st.add_child(0, 1, nullptr, q[1]) == spec_tree_status::OK);
        const std::vector<std::vector<float>> t_probs(st.size(), p);
        const std::vector<std::vector<float>> d_probs(st.size(), q);

        int rejected_both = 0;
        int bonus_tok2 = 0;
        for (int t = 0; t < 10000; ++t) {
            const spec_tree_verify_result vr = st.verify_prob_tree(
                t_probs, static_cast<uint64_t>(t) * 11400714819323198485ULL + 7ULL, &d_probs);
            CHECK(vr.ok());
            if (vr.n_accepted() == 0) {
                ++rejected_both;
                if (vr.bonus_token == 2) {
                    ++bonus_tok2;
                }
            }
        }
        CHECK(rejected_both > 500);
        CHECK(bonus_tok2 == rejected_both);
    }

    // 3. p == q edge case: next_sum <= 0 triggers clean fallback without crash.
    {
        const std::vector<float> pq = { 0.5f, 0.5f };
        spec_draft_tree st(0, 4, 2);
        CHECK(st.add_child(0, 0, nullptr, 0.5f) == spec_tree_status::OK);
        const std::vector<std::vector<float>> probs(st.size(), pq);
        const spec_tree_verify_result vr = st.verify_prob_tree(probs, 42ULL, &probs);
        CHECK(vr.ok());
        const int32_t tok = vr.n_accepted() > 0 ? vr.accepted_tokens[0] : vr.bonus_token;
        CHECK(tok == 0 || tok == 1);
    }

    // 4. General k=2 i.i.d. sampling with unique-sibling tree matches exact analytical
    //    unique-sibling marginal {0.3, 0.3, 0.291, 0.109} (0.009 shift when c1 == c2 is skipped).
    {
        const std::vector<float> p = { 0.30f, 0.30f, 0.30f, 0.10f };
        const std::vector<float> q = { 0.45f, 0.45f, 0.02f, 0.08f };
        const std::vector<double> expected = { 0.30, 0.30, 0.291, 0.109 };
        const int trials = 60000;
        std::vector<int> counts(4, 0);
        uint64_t draw_rng = 0xfeedface01234567ULL;

        auto sample_q = [&](uint64_t & rng) -> int32_t {
            const double u = spec_tree_detail::splitmix64_uniform01(rng);
            if (u < 0.45) {
                return 0;
            }
            if (u < 0.90) {
                return 1;
            }
            if (u < 0.92) {
                return 2;
            }
            return 3;
        };

        for (int t = 0; t < trials; ++t) {
            const int32_t c1 = sample_q(draw_rng);
            const int32_t c2 = sample_q(draw_rng);
            spec_draft_tree st(0, 6, 2);
            CHECK(st.add_child(0, c1, nullptr, q[static_cast<size_t>(c1)]) == spec_tree_status::OK);
            if (c2 != c1) {
                CHECK(st.add_child(0, c2, nullptr, q[static_cast<size_t>(c2)]) == spec_tree_status::OK);
            }
            const std::vector<std::vector<float>> t_probs(st.size(), p);
            const std::vector<std::vector<float>> d_probs(st.size(), q);
            const spec_tree_verify_result vr = st.verify_prob_tree(
                t_probs, static_cast<uint64_t>(t) * 2654435761ULL + 31ULL, &d_probs);
            CHECK(vr.ok());
            const int32_t first = vr.n_accepted() > 0 ? vr.accepted_tokens[0] : vr.bonus_token;
            CHECK(first >= 0 && first < 4);
            ++counts[static_cast<size_t>(first)];
        }
        for (size_t k = 0; k < 4; ++k) {
            const double empirical = static_cast<double>(counts[k]) / static_cast<double>(trials);
            CHECK(std::fabs(empirical - expected[k]) < 0.01);
        }
    }
}

void test_fail_closed_validation() {
    // Invalid construction configs.
    spec_draft_tree bad_nodes(0, 0, 4);
    CHECK(bad_nodes.init_status() == spec_tree_status::ERR_INVALID_CONFIG);
    CHECK(bad_nodes.empty());
    CHECK(!bad_nodes.verify_invariants());
    CHECK(bad_nodes.add_child(0, 1) == spec_tree_status::ERR_INVALID_CONFIG);
    CHECK(bad_nodes.build_tree_attention_mask(0).n_nodes == 0);

    spec_draft_tree bad_root(-5, 8, 4);
    CHECK(bad_root.init_status() == spec_tree_status::ERR_INVALID_TOKEN);
    CHECK(!bad_root.verify_invariants());

    // Parent bounds, duplicate sibling, negative token, invalid prob, depth & node caps.
    spec_draft_tree tree(7, 4, 2);
    CHECK(tree.add_child(-1, 1) == spec_tree_status::ERR_INVALID_PARENT);
    CHECK(tree.add_child(1, 1) == spec_tree_status::ERR_INVALID_PARENT);
    CHECK(tree.add_child(0, -1) == spec_tree_status::ERR_INVALID_TOKEN);
    CHECK(tree.add_child(0, 2, nullptr, -0.1f) == spec_tree_status::ERR_INVALID_DISTRIBUTION);
    CHECK(tree.add_child(0, 2, nullptr, 1.1f) == spec_tree_status::ERR_INVALID_DISTRIBUTION);
    CHECK(tree.add_child(0, 2, nullptr, std::numeric_limits<float>::quiet_NaN()) ==
          spec_tree_status::ERR_INVALID_DISTRIBUTION);

    int32_t a = -1, b = -1, c = -1;
    CHECK(tree.add_child(0, 10, &a) == spec_tree_status::OK);
    CHECK(tree.add_child(0, 10) == spec_tree_status::ERR_DUPLICATE_SIBLING);
    CHECK(tree.add_child(a, 20, &b) == spec_tree_status::OK);
    // Max depth reached at b (depth == 2).
    CHECK(tree.add_child(b, 30) == spec_tree_status::ERR_MAX_DEPTH);
    // Add 4th node under root to fill max_nodes == 4.
    CHECK(tree.add_child(0, 11, &c) == spec_tree_status::OK);
    CHECK(tree.size() == 4);
    CHECK(tree.add_child(0, 12) == spec_tree_status::ERR_MAX_NODES);
    CHECK(tree.add_child(a, 21) == spec_tree_status::ERR_MAX_NODES);
    // Same token under different parents is allowed.
    CHECK(tree.size() == 4);
    spec_draft_tree diff_parent(0, 8, 3);
    int32_t p1 = -1, p2 = -1;
    CHECK(diff_parent.add_child(0, 10, &p1) == spec_tree_status::OK);
    CHECK(diff_parent.add_child(0, 20, &p2) == spec_tree_status::OK);
    CHECK(diff_parent.add_child(p1, 99) == spec_tree_status::OK);
    CHECK(diff_parent.add_child(p2, 99) == spec_tree_status::OK);
    CHECK(diff_parent.verify_invariants());

    // Position overflow and negative base_pos guards.
    spec_tree_attention_mask ovf_mask;
    CHECK(tree.build_tree_attention_mask(std::numeric_limits<int64_t>::max(), ovf_mask) ==
          spec_tree_status::ERR_ALLOC_OVERFLOW);
    spec_tree_attention_mask neg_mask;
    CHECK(tree.build_tree_attention_mask(-1, neg_mask) ==
          spec_tree_status::ERR_ALLOC_OVERFLOW);
    CHECK(neg_mask.n_nodes == 0);

    // Greedy/prob verification size mismatch and invalid distributions.
    CHECK(tree.verify_greedy_tree({ 1, 2 }).status == spec_tree_status::ERR_SIZE_MISMATCH);
    CHECK(tree.verify_greedy_tree({ 1, -2, 3, 4 }).status == spec_tree_status::ERR_INVALID_TOKEN);

    std::vector<std::vector<float>> bad_dist(4, std::vector<float>(25, 0.0f));
    CHECK(tree.verify_prob_tree(bad_dist, 1ULL).status == spec_tree_status::ERR_INVALID_DISTRIBUTION);
    for (auto & row : bad_dist) {
        row[0] = 1.0f;
    }
    bad_dist[0][1] = -0.5f;
    CHECK(tree.verify_prob_tree(bad_dist, 1ULL).status == spec_tree_status::ERR_INVALID_DISTRIBUTION);
    bad_dist[0][1] = 0.0f;
    // Out-of-range child token for vocab size 5 (child c has tok=11, b has tok=20).
    std::vector<std::vector<float>> tiny_vocab(4, std::vector<float>(5, 0.2f));
    CHECK(tree.verify_prob_tree(tiny_vocab, 1ULL).status == spec_tree_status::ERR_INVALID_TOKEN);
    CHECK(tree.verify_prob_tree(std::vector<std::vector<float>>(2), 1ULL).status ==
          spec_tree_status::ERR_SIZE_MISMATCH);
    // Ragged target_probs rows must be rejected with ERR_SIZE_MISMATCH.
    std::vector<std::vector<float>> ragged(4, std::vector<float>(25, 0.04f));
    ragged[2].push_back(0.04f);
    CHECK(tree.verify_prob_tree(ragged, 1ULL).status == spec_tree_status::ERR_SIZE_MISMATCH);

    // Corrupted mask must fail verify_invariants().
    spec_tree_attention_mask mask;
    CHECK(tree.build_tree_attention_mask(10, mask) == spec_tree_status::OK);
    CHECK(tree.verify_invariants(&mask));

    spec_tree_attention_mask non_reflexive = mask;
    non_reflexive.mask[0] = 0;
    CHECK(!tree.verify_invariants(&non_reflexive));

    spec_tree_attention_mask non_antisym = mask;
    non_antisym.mask[0 * 4 + 1] = 1; // root sees child 1 while child 1 sees root
    CHECK(!tree.verify_invariants(&non_antisym));

    spec_tree_attention_mask non_trans = mask;
    non_trans.mask[2 * 4 + 0] = 0; // node 2 sees 1, 1 sees 0, break 2 -> 0
    CHECK(!tree.verify_invariants(&non_trans));

    spec_tree_attention_mask bad_pos = mask;
    bad_pos.positions[2] += 1;
    CHECK(!tree.verify_invariants(&bad_pos));

    spec_tree_attention_mask non_binary = mask;
    non_binary.mask[1] = 2;
    CHECK(!tree.verify_invariants(&non_binary));
}

void test_fuzz_2000_random_trees() {
    uint64_t rng = 0x517cc1b727220a95ULL;
    const int32_t vocab_size = 24;
    int total_accepted_nodes = 0;
    int verified_trees = 0;

    for (int step = 0; step < 2000; ++step) {
        const size_t max_nodes = 1 + static_cast<size_t>(spec_tree_detail::splitmix64_next(rng) % 32);
        const size_t max_depth = 1 + static_cast<size_t>(spec_tree_detail::splitmix64_next(rng) % 8);
        const int32_t root_tok = static_cast<int32_t>(spec_tree_detail::splitmix64_next(rng) % vocab_size);
        const int64_t base_pos = static_cast<int64_t>(spec_tree_detail::splitmix64_next(rng) % 10000);

        spec_draft_tree tree(root_tok, max_nodes, max_depth);
        const int attempts = static_cast<int>(max_nodes * 2 + 4);

        for (int a = 0; a < attempts; ++a) {
            const int32_t parent = static_cast<int32_t>(
                spec_tree_detail::splitmix64_next(rng) % (tree.size() + 2));
            const int32_t tok = static_cast<int32_t>(
                spec_tree_detail::splitmix64_next(rng) % vocab_size);
            const float dp = static_cast<float>(spec_tree_detail::splitmix64_uniform01(rng));

            const size_t prev_size = tree.size();
            int32_t new_id = -1;
            const spec_tree_status st = tree.add_child(parent, tok, &new_id, dp);
            if (st == spec_tree_status::OK) {
                CHECK(tree.size() == prev_size + 1);
                CHECK(new_id == static_cast<int32_t>(prev_size));
            } else {
                // Failed insertion must leave tree unchanged.
                CHECK(tree.size() == prev_size);
                CHECK(st == spec_tree_status::ERR_INVALID_PARENT ||
                      st == spec_tree_status::ERR_MAX_NODES ||
                      st == spec_tree_status::ERR_MAX_DEPTH ||
                      st == spec_tree_status::ERR_DUPLICATE_SIBLING);
            }
        }

        spec_tree_attention_mask mask;
        CHECK(tree.build_tree_attention_mask(base_pos, mask) == spec_tree_status::OK);
        std::string err;
        const bool ok_inv = tree.verify_invariants(&mask, &err);
        if (!ok_inv) {
            std::fprintf(stderr, "Fuzz step %d invariant failure: %s\n", step, err.c_str());
        }
        CHECK(ok_inv);

        // Verify greedy path and KV compaction invariants on every tree.
        std::vector<int32_t> target_argmax(tree.size(), 0);
        for (size_t i = 0; i < tree.size(); ++i) {
            const auto & kids = tree.node(static_cast<int32_t>(i))->children;
            if (!kids.empty() && (spec_tree_detail::splitmix64_next(rng) % 3) != 0) {
                const int32_t pick = kids[static_cast<size_t>(
                    spec_tree_detail::splitmix64_next(rng) % kids.size())];
                target_argmax[i] = tree.node(pick)->token;
            } else {
                target_argmax[i] = static_cast<int32_t>(
                    spec_tree_detail::splitmix64_next(rng) % vocab_size);
            }
        }

        const spec_tree_verify_result vr = tree.verify_greedy_tree(target_argmax);
        CHECK(vr.ok());
        CHECK(vr.has_bonus);
        CHECK(vr.bonus_token >= 0 && vr.bonus_token < vocab_size);
        CHECK(vr.accepted_node_ids.size() == vr.accepted_tokens.size() + 1);
        CHECK(vr.accepted_node_ids[0] == 0);
        CHECK(vr.keep_indices == vr.accepted_node_ids);

        for (size_t t = 1; t < vr.accepted_node_ids.size(); ++t) {
            const int32_t nid = vr.accepted_node_ids[t];
            const int32_t pid = vr.accepted_node_ids[t - 1];
            CHECK(nid > pid);
            CHECK(tree.node(nid)->parent == pid);
            CHECK(tree.node(nid)->depth == static_cast<int32_t>(t));
            CHECK(tree.node(nid)->token == vr.accepted_tokens[t - 1]);
            // Every accepted node can attend to all earlier accepted nodes.
            for (size_t s = 0; s <= t; ++s) {
                CHECK(mask.at(static_cast<size_t>(nid), static_cast<size_t>(vr.accepted_node_ids[s])) == 1);
            }
        }

        total_accepted_nodes += static_cast<int>(vr.n_accepted());
        ++verified_trees;
    }

    CHECK(verified_trees == 2000);
    CHECK(total_accepted_nodes > 0);
}

} // namespace

int main() {
    run_test("medusa_lookahead_tree_and_mask", test_medusa_lookahead_tree_and_mask);
    run_test("greedy_tree_accepts_deeper_branch_and_compacts_kv", test_greedy_tree_accepts_deeper_branch_and_compacts_kv);
    run_test("prob_tree_deeper_branch_and_exact_rejection", test_prob_tree_deeper_branch_and_exact_rejection);
    run_test("specinfer_alg1_k2_and_residual_fallback", test_specinfer_alg1_k2_and_residual_fallback);
    run_test("fail_closed_validation", test_fail_closed_validation);
    run_test("fuzz_2000_random_trees", test_fuzz_2000_random_trees);

    std::printf("Summary: %d/%d tests passed, %d assertion failures\n",
                g_tests_passed, g_tests, g_failures);
    return g_failures == 0 ? 0 : 1;
}
