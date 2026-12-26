#include "../tools/server/server-block-sparse-attn.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace bsa = server_block_sparse_attn;

static int g_tests_run    = 0;
static int g_tests_failed = 0;

static void check(bool cond, const char * msg, int line) {
    ++g_tests_run;
    if (!cond) {
        ++g_tests_failed;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
    }
}

#define CHECK(cond, msg) check((cond), (msg), __LINE__)

static bool contains_id(const std::vector<uint32_t> & ids, uint32_t id) {
    return std::binary_search(ids.begin(), ids.end(), id);
}

static bool is_strictly_sorted_unique(const std::vector<uint32_t> & ids) {
    for (size_t i = 1; i < ids.size(); ++i) {
        if (ids[i] <= ids[i - 1]) {
            return false;
        }
    }
    return true;
}

static void test_envelope_construction() {
    const std::vector<std::vector<float>> keys = {
        { 1.5f, -3.0f,  0.0f,  2.25f},
        {-2.0f, -1.0f,  4.5f,  2.25f},
        { 0.5f, -5.5f, -1.25f, 2.25f},
    };

    bsa::kv_page_envelope env_vec;
    CHECK(bsa::build_kv_page_envelope(7, 192, keys, env_vec) == bsa::status::ok,
          "vector build_kv_page_envelope should succeed");
    CHECK(env_vec.page_id == 7, "page_id mismatch");
    CHECK(env_vec.token_start == 192, "token_start mismatch");
    CHECK(env_vec.token_count == 3, "token_count mismatch");
    CHECK(env_vec.head_dim() == 4, "head_dim mismatch");
    CHECK(env_vec.k_min[0] == -2.0f && env_vec.k_max[0] == 1.5f, "dim 0 bounds mismatch");
    CHECK(env_vec.k_min[1] == -5.5f && env_vec.k_max[1] == -1.0f, "dim 1 bounds mismatch");
    CHECK(env_vec.k_min[2] == -1.25f && env_vec.k_max[2] == 4.5f, "dim 2 bounds mismatch");
    CHECK(env_vec.k_min[3] == 2.25f && env_vec.k_max[3] == 2.25f, "dim 3 constant bounds mismatch");

    std::vector<float> flat;
    for (const auto & row : keys) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    bsa::kv_page_envelope env_raw;
    CHECK(bsa::build_kv_page_envelope(7, 192, flat.data(), 3, 4, env_raw) == bsa::status::ok,
          "raw build_kv_page_envelope should succeed");
    CHECK(env_raw.k_min == env_vec.k_min && env_raw.k_max == env_vec.k_max,
          "raw and vector envelope builders must match exactly");
}

static void test_exact_upper_bound_5000_pairs() {
    std::mt19937 rng(0x51a9e05u);
    const std::vector<size_t> dims = {1, 7, 16, 32, 64, 128};
    const std::vector<size_t> sizes = {1, 2, 4, 16, 32, 64};

    int violations = 0;
    int trials = 0;

    for (int i = 0; i < 5000; ++i) {
        const size_t dim = dims[static_cast<size_t>(i) % dims.size()];
        const size_t page_sz = sizes[(static_cast<size_t>(i) / dims.size()) % sizes.size()];

        // Mix normal, uniform, signed-extreme, and small-scale distributions.
        float scale = 1.0f;
        switch (i % 4) {
            case 0: scale = 1.0f; break;
            case 1: scale = 100.0f; break;
            case 2: scale = 0.01f; break;
            case 3: scale = 1e-4f; break;
        }

        std::uniform_real_distribution<float> dist(-scale, scale);

        std::vector<float> q(dim);
        for (size_t d = 0; d < dim; ++d) {
            q[d] = dist(rng);
        }

        std::vector<float> flat(page_sz * dim);
        std::vector<std::vector<float>> page_keys(page_sz, std::vector<float>(dim));
        for (size_t t = 0; t < page_sz; ++t) {
            for (size_t d = 0; d < dim; ++d) {
                const float v = dist(rng);
                flat[t * dim + d] = v;
                page_keys[t][d] = v;
            }
        }

        bsa::kv_page_envelope env;
        const bsa::status bst = bsa::build_kv_page_envelope(
                static_cast<uint32_t>(i),
                static_cast<uint32_t>(i * 64),
                flat.data(),
                page_sz,
                dim,
                env);
        if (bst != bsa::status::ok) {
            ++violations;
            continue;
        }

        double score = 0.0;
        double max_dot = 0.0;
        bsa::status vst = bsa::status::invalid_config;
        const bool ok_raw = bsa::verify_upper_bound(
                q.data(), q.size(), flat.data(), page_sz, dim, env, 1e-5, &score, &max_dot, &vst);
        const bool ok_vec = bsa::verify_upper_bound(q, page_keys, env, 1e-5);
        if (!ok_raw || !ok_vec || vst != bsa::status::ok) {
            ++violations;
        }
        // Products of floats are exact in double, so exact upper bound holds tightly.
        const double tight_eps = 1e-9 * std::max(1.0, std::max(std::fabs(score), std::fabs(max_dot)));
        if (score + tight_eps < max_dot) {
            ++violations;
        }
        ++trials;
    }

    CHECK(trials == 5000, "expected 5000 random upper-bound trials");
    CHECK(violations == 0, "Quest upper-bound inequality violated in random trials");

    // Verify helper catches an under-bounding corrupted envelope.
    const std::vector<float> q = {2.0f, -3.0f};
    const std::vector<std::vector<float>> page_keys = {{5.0f, -4.0f}};
    bsa::kv_page_envelope bad_env;
    CHECK(bsa::build_kv_page_envelope(0, 0, page_keys, bad_env) == bsa::status::ok,
          "build valid envelope before tampering");
    bad_env.k_min[0] = 0.0f;
    bad_env.k_max[0] = 1.0f; // under-bounds key 5.0 with q[0] = +2.0
    double bad_score = 0.0;
    double true_dot = 0.0;
    bsa::status bad_st = bsa::status::invalid_config;
    const bool bad_ok = bsa::verify_upper_bound(
            q, page_keys, bad_env, 1e-5, &bad_score, &true_dot, &bad_st);
    CHECK(bad_st == bsa::status::ok, "tampered envelope check should evaluate cleanly");
    CHECK(!bad_ok && bad_score < true_dot, "verify_upper_bound must detect under-bounding envelope");
}

static void test_sink_and_local_protection() {
    const std::vector<float> q = {1.0f, 1.0f, 1.0f, 1.0f};
    const size_t n_pages = 12;

    // Make sinks (0,1) and local window (9,10,11) extremely negative so only
    // unconditional protection keeps them selected.
    std::vector<bsa::kv_page_envelope> pages;
    for (uint32_t p = 0; p < n_pages; ++p) {
        float val = 10.0f + static_cast<float>(p % 5);
        if (p < 2 || p >= 9) {
            val = -1000.0f;
        }
        bsa::kv_page_envelope env;
        const std::vector<std::vector<float>> keys(16, std::vector<float>(4, val));
        CHECK(bsa::build_kv_page_envelope(p, p * 16, keys, env) == bsa::status::ok,
              "build protection test page");
        pages.push_back(env);
    }

    // Shuffle input order to verify protection tracks token_start, not vector index.
    std::vector<bsa::kv_page_envelope> shuffled = pages;
    std::reverse(shuffled.begin(), shuffled.end());

    bsa::sparse_attn_config cfg;
    cfg.sink_pages         = 2;
    cfg.local_window_pages = 3;
    cfg.top_k_middle       = 2;

    const bsa::sparse_page_selection sel = bsa::select_sparse_pages(q, shuffled, cfg);
    CHECK(sel.st == bsa::status::ok, "sink/local protection selection should succeed");
    CHECK(is_strictly_sorted_unique(sel.selected_page_ids), "selected_page_ids must be sorted unique");
    CHECK(sel.selected_page_ids.size() == 7, "expected 2 sink + 3 local + 2 middle = 7 pages");
    CHECK(sel.sink_page_ids == std::vector<uint32_t>({0, 1}), "leading sinks must be {0, 1}");
    CHECK(sel.local_page_ids == std::vector<uint32_t>({9, 10, 11}), "trailing local must be {9, 10, 11}");
    CHECK(sel.middle_page_ids == std::vector<uint32_t>({3, 4}), "top-2 middle pages must be {3, 4} (tie-break picks 3 over 8)");
    CHECK(contains_id(sel.selected_page_ids, 0) && contains_id(sel.selected_page_ids, 1),
          "sinks must be protected even with worst score");
    CHECK(contains_id(sel.selected_page_ids, 9) && contains_id(sel.selected_page_ids, 10) &&
          contains_id(sel.selected_page_ids, 11),
          "local window must be protected even with worst score");

    // Overlapping sink + local window covers entire small context cleanly.
    std::vector<bsa::kv_page_envelope> small_pages(pages.begin(), pages.begin() + 4);
    bsa::sparse_attn_config overlap_cfg;
    overlap_cfg.sink_pages         = 3;
    overlap_cfg.local_window_pages = 3;
    overlap_cfg.top_k_middle       = 5;
    const bsa::sparse_page_selection ov = bsa::select_sparse_pages(q, small_pages, overlap_cfg);
    CHECK(ov.st == bsa::status::ok, "overlap config should succeed");
    CHECK(ov.selected_page_ids == std::vector<uint32_t>({0, 1, 2, 3}),
          "overlapping sink/local must return all unique page_ids");
    CHECK(ov.middle_page_ids.empty(), "no middle pages left under full overlap");
    CHECK(ov.kv_bytes_saved_ratio == 0.0, "saved ratio must be 0 when all pages selected");

    // Pure sink + local (top_k_middle == 0) is valid.
    bsa::sparse_attn_config sl_cfg;
    sl_cfg.sink_pages         = 1;
    sl_cfg.local_window_pages = 2;
    sl_cfg.top_k_middle       = 0;
    const bsa::sparse_page_selection sl = bsa::select_sparse_pages(q, pages, sl_cfg);
    CHECK(sl.st == bsa::status::ok, "sink+local-only budget should succeed");
    CHECK(sl.selected_page_ids == std::vector<uint32_t>({0, 10, 11}),
          "sink+local-only must select exactly {0, 10, 11}");
    CHECK(sl.middle_page_ids.empty(), "sink+local-only must pick 0 middle pages");
}

static void test_needle_recall_64k_context() {
    const size_t total_pages = 1024;
    const size_t page_tokens = 64; // 1024 * 64 = 65,536 tokens (64K context)
    const size_t head_dim    = 128;
    const uint32_t needle_page = 317;
    const size_t needle_tok    = 29;

    std::mt19937 rng(0x64ca11u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> jitter(-0.05f, 0.05f);

    // Build query vector q with unit-variance coordinates (||q|| = sqrt(head_dim)),
    // matching normalized attention projections.
    std::vector<float> q(head_dim);
    double q_norm2 = 0.0;
    for (size_t d = 0; d < head_dim; ++d) {
        q[d] = nd(rng);
        q_norm2 += static_cast<double>(q[d]) * static_cast<double>(q[d]);
    }
    const float q_scale = static_cast<float>(std::sqrt(static_cast<double>(head_dim) / q_norm2));
    for (size_t d = 0; d < head_dim; ++d) {
        q[d] *= q_scale;
    }

    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<bsa::kv_page_envelope> pages;
    pages.reserve(total_pages);
    std::vector<double> page_max_logits(total_pages, -std::numeric_limits<double>::infinity());
    std::vector<double> page_lse_terms(total_pages, 0.0);
    std::vector<double> page_scores(total_pages, 0.0);

    // Pre-generate coherent distractor pages (low dot with q, tight intra-page spread)
    // and plant one high-alignment needle key inside needle_page.
    double global_max_logit = -std::numeric_limits<double>::infinity();
    std::vector<float> flat(page_tokens * head_dim);

    for (uint32_t p = 0; p < total_pages; ++p) {
        std::vector<float> base(head_dim);
        double dot_bq = 0.0;
        for (size_t d = 0; d < head_dim; ++d) {
            base[d] = nd(rng) * 0.2f;
            dot_bq += static_cast<double>(base[d]) * static_cast<double>(q[d]);
        }
        // Project out q component so distractor bases stay weakly correlated with q.
        for (size_t d = 0; d < head_dim; ++d) {
            base[d] -= static_cast<float>(dot_bq / static_cast<double>(head_dim)) * q[d];
        }

        double max_logit = -std::numeric_limits<double>::infinity();
        std::vector<double> logits(page_tokens, 0.0);

        for (size_t t = 0; t < page_tokens; ++t) {
            double dot = 0.0;
            for (size_t d = 0; d < head_dim; ++d) {
                float v = base[d] + jitter(rng);
                if (p == needle_page && t == needle_tok) {
                    v = q[d] * 2.0f;
                }
                flat[t * head_dim + d] = v;
                dot += static_cast<double>(q[d]) * static_cast<double>(v);
            }
            const double logit = dot * inv_sqrt_d;
            logits[t] = logit;
            if (logit > max_logit) {
                max_logit = logit;
            }
        }

        bsa::kv_page_envelope env;
        const bsa::status bst = bsa::build_kv_page_envelope(
                p, p * static_cast<uint32_t>(page_tokens), flat.data(), page_tokens, head_dim, env);
        CHECK(bst == bsa::status::ok, "64K page envelope build should succeed");

        double score = 0.0;
        CHECK(bsa::score_page_quest(q, env, score) == bsa::status::ok,
              "64K page Quest score should succeed");
        CHECK(bsa::verify_upper_bound(q.data(), q.size(), flat.data(), page_tokens, head_dim, env),
              "64K page Quest upper bound must hold");

        double lse_sum = 0.0;
        for (size_t t = 0; t < page_tokens; ++t) {
            lse_sum += std::exp(logits[t] - max_logit);
        }

        page_max_logits[p] = max_logit;
        page_lse_terms[p]  = lse_sum;
        page_scores[p]     = score;
        if (max_logit > global_max_logit) {
            global_max_logit = max_logit;
        }
        pages.push_back(std::move(env));
    }

    // Compute exact softmax mass per page.
    double total_mass = 0.0;
    std::vector<double> page_mass(total_pages, 0.0);
    for (size_t p = 0; p < total_pages; ++p) {
        page_mass[p] = page_lse_terms[p] * std::exp(page_max_logits[p] - global_max_logit);
        total_mass += page_mass[p];
    }

    bsa::sparse_attn_config cfg;
    cfg.sink_pages         = 2;
    cfg.local_window_pages = 8;
    cfg.top_k_middle       = 32;
    cfg.expected_head_dim  = static_cast<uint32_t>(head_dim);

    const bsa::sparse_page_selection sel = bsa::select_sparse_pages(q, pages, cfg);
    CHECK(sel.st == bsa::status::ok, "64K sparse page selection should succeed");
    CHECK(sel.total_pages == 1024 && sel.total_tokens == 65536, "expected exact 64K context totals");
    CHECK(sel.selected_page_ids.size() == 42, "expected 2 + 8 + 32 = 42 selected pages");
    CHECK(is_strictly_sorted_unique(sel.selected_page_ids), "64K selected_page_ids must be sorted unique");
    CHECK(sel.kv_bytes_saved_ratio > 0.80, "expected >80% KV page reduction at 64K");
    CHECK(contains_id(sel.middle_page_ids, needle_page), "needle page must be recalled in top-k middle");
    CHECK(contains_id(sel.selected_page_ids, needle_page), "needle page must be in selected_page_ids");

    double selected_mass = 0.0;
    for (uint32_t pid : sel.selected_page_ids) {
        selected_mass += page_mass[pid];
    }
    const double needle_mass = page_mass[needle_page];
    const double recovered_needle_mass = contains_id(sel.selected_page_ids, needle_page) ? needle_mass : 0.0;
    const double needle_recall = (needle_mass > 0.0) ? (recovered_needle_mass / needle_mass) : 0.0;

    CHECK(needle_recall == 1.0, "expected 100% of needle page attention mass recovered");
    CHECK(selected_mass / total_mass > 0.99, "expected selected pages to capture >99% total attention mass");
    std::printf("INFO: 64K needle test: selected=%zu/%zu pages, kv_saved=%.2f%%, needle_recall=%.2f%%, total_mass=%.4f%%\n",
                sel.selected_page_ids.size(),
                sel.total_pages,
                sel.kv_bytes_saved_ratio * 100.0,
                needle_recall * 100.0,
                (selected_mass / total_mass) * 100.0);
    (void) page_scores;
}

static void test_deterministic_tie_breaking() {
    const std::vector<float> q = {1.0f, -1.0f, 2.0f};
    std::vector<bsa::kv_page_envelope> pages;

    // Pages 0 (sink), 9 (local), and middle pages 1..8 all share identical score.
    for (uint32_t p = 0; p < 10; ++p) {
        bsa::kv_page_envelope env;
        const std::vector<std::vector<float>> keys = {
            {1.0f, -1.0f, 1.0f},
            {1.0f, -1.0f, 1.0f},
        };
        CHECK(bsa::build_kv_page_envelope(p, p * 2, keys, env) == bsa::status::ok,
              "build tie-break page");
        pages.push_back(env);
    }

    bsa::sparse_attn_config cfg;
    cfg.sink_pages         = 1;
    cfg.local_window_pages = 1;
    cfg.top_k_middle       = 3;

    const bsa::sparse_page_selection s1 = bsa::select_sparse_pages(q, pages, cfg);
    CHECK(s1.st == bsa::status::ok, "tie-break run 1 should succeed");
    CHECK(s1.middle_page_ids == std::vector<uint32_t>({1, 2, 3}),
          "tie-break must pick lowest page_ids {1, 2, 3}");

    // Reverse input order; result must remain identical.
    std::vector<bsa::kv_page_envelope> rev(pages.rbegin(), pages.rend());
    const bsa::sparse_page_selection s2 = bsa::select_sparse_pages(q, rev, cfg);
    CHECK(s2.st == bsa::status::ok, "tie-break run 2 should succeed");
    CHECK(s2.selected_page_ids == s1.selected_page_ids, "tie-break must be permutation-invariant");
    CHECK(s2.middle_page_ids == s1.middle_page_ids, "middle tie-break must be permutation-invariant");
}

static void test_fail_closed_validation() {
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float pinf_f = std::numeric_limits<float>::infinity();
    const float ninf_f = -std::numeric_limits<float>::infinity();

    bsa::kv_page_envelope env;

    // Envelope builder rejections.
    CHECK(bsa::build_kv_page_envelope(0, 0, nullptr, 4, 4, env) == bsa::status::invalid_config,
          "null keys pointer must fail closed");
    CHECK(bsa::build_kv_page_envelope(0, 0, std::vector<std::vector<float>>{}, env) == bsa::status::empty_page,
          "empty page_keys must fail closed");
    const float dummy = 1.0f;
    CHECK(bsa::build_kv_page_envelope(0, 0, &dummy, 0, 4, env) == bsa::status::empty_page,
          "zero token_count must fail closed");
    CHECK(bsa::build_kv_page_envelope(0, 0, &dummy, 1, 0, env) == bsa::status::invalid_dimension,
          "zero head_dim must fail closed");
    CHECK(bsa::build_kv_page_envelope(0, std::numeric_limits<uint32_t>::max() - 1, &dummy, 2, 1, env) ==
          bsa::status::invalid_token_range,
          "uint32 token range wrap must fail closed");

    const std::vector<std::vector<float>> ragged = {{1.0f, 2.0f}, {1.0f}};
    CHECK(bsa::build_kv_page_envelope(0, 0, ragged, env) == bsa::status::dimension_mismatch,
          "ragged page_keys must fail closed");

    const std::vector<std::vector<float>> nan_keys = {{1.0f, nan_f}};
    const std::vector<std::vector<float>> pinf_keys = {{pinf_f, 1.0f}};
    const std::vector<std::vector<float>> ninf_keys = {{1.0f, ninf_f}};
    CHECK(bsa::build_kv_page_envelope(0, 0, nan_keys, env) == bsa::status::non_finite_value,
          "NaN in page_keys must fail closed");
    CHECK(bsa::build_kv_page_envelope(0, 0, pinf_keys, env) == bsa::status::non_finite_value,
          "+Inf in page_keys must fail closed");
    CHECK(bsa::build_kv_page_envelope(0, 0, ninf_keys, env) == bsa::status::non_finite_value,
          "-Inf in page_keys must fail closed");

    // Valid baseline page.
    bsa::kv_page_envelope valid_page;
    CHECK(bsa::build_kv_page_envelope(0, 0, std::vector<std::vector<float>>{{1.0f, 2.0f, 3.0f}}, valid_page) ==
          bsa::status::ok,
          "build valid baseline page");
    const std::vector<float> valid_q = {1.0f, 1.0f, 1.0f};
    const bsa::sparse_attn_config valid_cfg{1, 0, 0, 0};

    // Query rejections.
    double score = 0.0;
    CHECK(bsa::score_page_quest(std::vector<float>{}, valid_page, score) == bsa::status::invalid_dimension,
          "empty query must fail closed");
    CHECK(bsa::score_page_quest(std::vector<float>{1.0f, 2.0f}, valid_page, score) ==
          bsa::status::dimension_mismatch,
          "query dim mismatch must fail closed");
    CHECK(bsa::score_page_quest(std::vector<float>{1.0f, nan_f, 3.0f}, valid_page, score) ==
          bsa::status::non_finite_value,
          "NaN query must fail closed");
    CHECK(bsa::score_page_quest(std::vector<float>{pinf_f, 1.0f, 1.0f}, valid_page, score) ==
          bsa::status::non_finite_value,
          "+Inf query must fail closed");
    CHECK(bsa::score_page_quest(std::vector<float>{1.0f, ninf_f, 1.0f}, valid_page, score) ==
          bsa::status::non_finite_value,
          "-Inf query must fail closed");

    // Corrupted envelopes.
    bsa::kv_page_envelope bad_env = valid_page;
    bad_env.k_min[1] = 9.0f; // k_min > k_max
    CHECK(bsa::score_page_quest(valid_q, bad_env, score) == bsa::status::invalid_config,
          "k_min > k_max must fail closed");
    bad_env = valid_page;
    bad_env.k_max[0] = nan_f;
    CHECK(bsa::score_page_quest(valid_q, bad_env, score) == bsa::status::non_finite_value,
          "NaN in envelope must fail closed");
    bad_env = valid_page;
    bad_env.k_min[2] = ninf_f;
    CHECK(bsa::score_page_quest(valid_q, bad_env, score) == bsa::status::non_finite_value,
          "-Inf in envelope must fail closed");
    bad_env = valid_page;
    bad_env.token_count = 0;
    CHECK(bsa::score_page_quest(valid_q, bad_env, score) == bsa::status::empty_page,
          "zero token_count envelope must fail closed");
    bad_env = valid_page;
    bad_env.k_max.pop_back();
    CHECK(bsa::score_page_quest(valid_q, bad_env, score) == bsa::status::dimension_mismatch,
          "mismatched k_min/k_max sizes must fail closed");

    // Selector rejections (must also return cleared selection).
    auto check_failed_sel = [](const bsa::sparse_page_selection & s, bsa::status expected, const char * msg) {
        CHECK(s.st == expected, msg);
        CHECK(s.selected_page_ids.empty() && s.kv_bytes_saved_ratio == 0.0 && s.total_pages == 0,
              "failed selection must clear outputs");
    };

    const bsa::sparse_attn_config zero_budget{0, 0, 0, 0};
    check_failed_sel(bsa::select_sparse_pages(valid_q, {valid_page}, zero_budget),
                     bsa::status::invalid_budget, "zero total budget must fail closed");
    check_failed_sel(bsa::select_sparse_pages(valid_q, {}, valid_cfg),
                     bsa::status::empty_page, "empty pages vector must fail closed");
    bsa::sparse_attn_config bad_dim_cfg{1, 0, 0, 4};
    check_failed_sel(bsa::select_sparse_pages(valid_q, {valid_page}, bad_dim_cfg),
                     bsa::status::dimension_mismatch, "expected_head_dim mismatch must fail closed");
    check_failed_sel(bsa::select_sparse_pages(std::vector<float>{nan_f, 1.0f, 1.0f}, {valid_page}, valid_cfg),
                     bsa::status::non_finite_value, "NaN q in selector must fail closed");
    check_failed_sel(bsa::select_sparse_pages(valid_q, {valid_page, valid_page}, valid_cfg),
                     bsa::status::duplicate_page_id, "duplicate page_id must fail closed");
    bsa::kv_page_envelope wrong_dim_page;
    CHECK(bsa::build_kv_page_envelope(1, 1, std::vector<std::vector<float>>{{1.0f, 2.0f}}, wrong_dim_page) ==
          bsa::status::ok,
          "build wrong_dim_page");
    check_failed_sel(bsa::select_sparse_pages(valid_q, {valid_page, wrong_dim_page}, valid_cfg),
                     bsa::status::dimension_mismatch, "page head_dim mismatch in selector must fail closed");

    // verify_upper_bound rejections.
    bsa::status vst = bsa::status::ok;
    CHECK(!bsa::verify_upper_bound(valid_q, {{1.0f, 2.0f, 3.0f}}, valid_page, -1.0, nullptr, nullptr, &vst) &&
          vst == bsa::status::invalid_config,
          "negative eps must fail closed");
    CHECK(!bsa::verify_upper_bound(valid_q, {{1.0f, 2.0f, 3.0f}}, valid_page, nan_f, nullptr, nullptr, &vst) &&
          vst == bsa::status::invalid_config,
          "NaN eps must fail closed");
    CHECK(!bsa::verify_upper_bound(valid_q, {{1.0f, nan_f, 3.0f}}, valid_page, 1e-5, nullptr, nullptr, &vst) &&
          vst == bsa::status::non_finite_value,
          "NaN key in verify_upper_bound must fail closed");
}

static void test_dc_box_midpoint_and_span_expansion() {
    const float nan_f  = std::numeric_limits<float>::quiet_NaN();
    const float pinf_f = std::numeric_limits<float>::infinity();
    const std::vector<float> q = {1.0f, 1.0f, 1.0f, 1.0f};

    // Pages 0 (sink) and 15 (local). Middle pages 1..14:
    // High-variance zero-mean distractor boxes [-2, +2] achieve Quest UB = +8.0, midpoint = 0.0.
    // Coherent needle page 7 has keys [+0.5, +0.7], achieving Quest UB = +2.8, midpoint = +2.4.
    std::vector<bsa::kv_page_envelope> pages;
    for (uint32_t p = 0; p < 16; ++p) {
        std::vector<std::vector<float>> keys;
        if (p == 7) {
            keys = {
                {0.5f, 0.5f, 0.5f, 0.5f},
                {0.7f, 0.7f, 0.7f, 0.7f},
            };
        } else {
            keys = {
                {-2.0f, -2.0f, -2.0f, -2.0f},
                { 2.0f,  2.0f,  2.0f,  2.0f},
            };
        }
        bsa::kv_page_envelope env;
        CHECK(bsa::build_kv_page_envelope(p, p * 4, keys, env) == bsa::status::ok,
              "build DC-Box test page");
        pages.push_back(std::move(env));
    }

    bsa::sparse_attn_config ub_cfg;
    ub_cfg.sink_pages            = 1;
    ub_cfg.local_window_pages    = 1;
    ub_cfg.top_k_middle          = 4;
    ub_cfg.dual_channel_midpoint = false;
    const bsa::sparse_page_selection ub_sel = bsa::select_sparse_pages(q, pages, ub_cfg);
    CHECK(ub_sel.st == bsa::status::ok, "UB-only selection should succeed");
    CHECK(!contains_id(ub_sel.middle_page_ids, 7),
          "UB-only misses coherent needle behind high-variance zero-mean distractors");

    bsa::sparse_attn_config dc_cfg = ub_cfg;
    dc_cfg.dual_channel_midpoint = true;
    const bsa::sparse_page_selection dc_sel = bsa::select_sparse_pages(q, pages, dc_cfg);
    CHECK(dc_sel.st == bsa::status::ok, "DC-Box selection should succeed");
    CHECK(dc_sel.middle_page_ids.size() == 4, "DC-Box fills exact top_k_middle budget");
    CHECK(is_strictly_sorted_unique(dc_sel.selected_page_ids), "DC-Box selected_page_ids must be sorted unique");
    CHECK(contains_id(dc_sel.middle_page_ids, 7), "DC-Box Channel B must recover coherent needle page 7");

    // Asymmetric [-1..+4] span expansion around anchor page 7 -> {6, 7, 8, 9, 10, 11}.
    // Use UB=0 distractors on others except page 7 so page 7 is the sole top-1 anchor.
    std::vector<bsa::kv_page_envelope> span_pages;
    for (uint32_t p = 0; p < 16; ++p) {
        const float val = (p == 7) ? 5.0f : 0.0f;
        bsa::kv_page_envelope env;
        CHECK(bsa::build_kv_page_envelope(p, p * 4, std::vector<std::vector<float>>{{val, val, val, val}}, env) ==
              bsa::status::ok, "build span test page");
        span_pages.push_back(std::move(env));
    }
    bsa::sparse_attn_config span_cfg;
    span_cfg.sink_pages         = 1;
    span_cfg.local_window_pages = 1;
    span_cfg.top_k_middle       = 1;
    span_cfg.span_expand_left   = 1;
    span_cfg.span_expand_right  = 4;
    const bsa::sparse_page_selection sp = bsa::select_sparse_pages(q, span_pages, span_cfg);
    CHECK(sp.st == bsa::status::ok, "span expansion should succeed");
    CHECK(sp.middle_page_ids == std::vector<uint32_t>({6, 7, 8, 9, 10, 11}),
          "[-1..+4] span expansion around page 7 must select {6..11}");
    CHECK(sp.selected_page_ids == std::vector<uint32_t>({0, 6, 7, 8, 9, 10, 11, 15}),
          "span expansion must union cleanly with sink and local pages");
    CHECK(sp.selected_tokens == 8 && sp.total_tokens == 16 &&
          std::fabs(sp.kv_bytes_saved_ratio - 0.5) < 1e-12,
          "span expansion must track selected_tokens and saved_ratio accurately");

    // Boundary clamp test: anchor near end (page 13, local=15, sink=0) with huge span must not wrap or duplicate.
    span_pages[7].k_min.assign(4, 0.0f);
    span_pages[7].k_max.assign(4, 0.0f);
    span_pages[13].k_min.assign(4, 5.0f);
    span_pages[13].k_max.assign(4, 5.0f);
    span_cfg.span_expand_left  = 100;
    span_cfg.span_expand_right = 100;
    const bsa::sparse_page_selection sp_clamp = bsa::select_sparse_pages(q, span_pages, span_cfg);
    CHECK(sp_clamp.st == bsa::status::ok && sp_clamp.selected_page_ids.size() == 16 &&
          is_strictly_sorted_unique(sp_clamp.selected_page_ids) && sp_clamp.kv_bytes_saved_ratio == 0.0,
          "boundary-clamped span expansion must cover all unique pages without wrap");

    // score_page_midpoint fail-closed checks.
    double mid = 0.0;
    CHECK(bsa::score_page_midpoint(nullptr, 4, pages[7], mid) == bsa::status::invalid_config,
          "null query in score_page_midpoint must fail closed");
    CHECK(bsa::score_page_midpoint(std::vector<float>{1.0f, 2.0f}, pages[7], mid) == bsa::status::dimension_mismatch,
          "dim mismatch in score_page_midpoint must fail closed");
    CHECK(bsa::score_page_midpoint(std::vector<float>{nan_f, 1.0f, 1.0f, 1.0f}, pages[7], mid) == bsa::status::non_finite_value,
          "NaN query in score_page_midpoint must fail closed");
    CHECK(bsa::score_page_midpoint(std::vector<float>{pinf_f, 1.0f, 1.0f, 1.0f}, pages[7], mid) == bsa::status::non_finite_value,
          "+Inf query in score_page_midpoint must fail closed");
    bsa::kv_page_envelope bad_env = pages[7];
    bad_env.k_max[0] = nan_f;
    CHECK(bsa::score_page_midpoint(q, bad_env, mid) == bsa::status::non_finite_value,
          "NaN envelope in score_page_midpoint must fail closed");
}

int main() {
    test_envelope_construction();
    test_exact_upper_bound_5000_pairs();
    test_sink_and_local_protection();
    test_needle_recall_64k_context();
    test_deterministic_tie_breaking();
    test_fail_closed_validation();
    test_dc_box_midpoint_and_span_expansion();

    if (g_tests_failed != 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", g_tests_failed, g_tests_run);
        return 1;
    }
    std::printf("PASS: %d / %d checks passed\n", g_tests_run, g_tests_run);
    return 0;
}
