#include "vocab-shortlist.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

float dot_f32(const float * a, const float * b, int32_t dim) {
    float acc = 0.0f;
    for (int32_t d = 0; d < dim; ++d) {
        acc += a[d] * b[d];
    }
    return acc;
}

bool bits_equal_f32(float a, float b) {
    uint32_t ua = 0;
    uint32_t ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

bool bits_equal_f64(double a, double b) {
    uint64_t ua = 0;
    uint64_t ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

std::vector<double> softmax_f64(const std::vector<float> & logits) {
    std::vector<double> probs(logits.size(), 0.0);
    double max_v = -std::numeric_limits<double>::infinity();
    for (float v : logits) {
        const double dv = static_cast<double>(v);
        if (dv > max_v) {
            max_v = dv;
        }
    }
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const double dv = static_cast<double>(logits[i]);
        if (std::isinf(dv) && dv < 0.0) {
            probs[i] = 0.0;
        } else {
            const double e = std::exp(dv - max_v);
            probs[i] = e;
            sum += e;
        }
    }
    for (size_t i = 0; i < probs.size(); ++i) {
        probs[i] /= sum;
    }
    return probs;
}

int32_t argmax_f32(const std::vector<float> & logits) {
    int32_t best_id = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < logits.size(); ++i) {
        if (best_id < 0 || logits[i] > best_val) {
            best_val = logits[i];
            best_id = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

bool is_strictly_sorted_unique(const std::vector<int32_t> & rows, int32_t vocab_size) {
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] < 0 || rows[i] >= vocab_size) {
            return false;
        }
        if (i > 0 && rows[i] <= rows[i - 1]) {
            return false;
        }
    }
    return true;
}

std::vector<uint64_t> pack_bitset(const std::vector<bool> & mask) {
    const size_t n_words = (mask.size() + 63u) / 64u;
    std::vector<uint64_t> words(n_words, 0u);
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i]) {
            words[i >> 6u] |= (uint64_t{1} << (i & 63u));
        }
    }
    return words;
}

void test_grammar_exact_lossless_500_cases() {
    ++g_tests_run;
    std::mt19937 rng(20261220u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    constexpr int32_t k_cases = 500;
    double sum_saved_ratio = 0.0;
    double min_saved_ratio = 1.0;

    for (int32_t c = 0; c < k_cases; ++c) {
        // Vary vocab_size across non-multiple-of-64 boundaries and hidden_dim.
        const int32_t vocab_size = 256 + (c % 5) * 63; // 256, 319, 382, 445, 508
        const int32_t hidden_dim = 16 + (c % 4) * 8;   // 16, 24, 32, 40

        std::vector<float> lm_head(static_cast<size_t>(vocab_size) * static_cast<size_t>(hidden_dim));
        std::vector<float> hidden(static_cast<size_t>(hidden_dim));
        for (float & v : lm_head) {
            v = dist(rng);
        }
        for (float & v : hidden) {
            v = dist(rng);
        }

        // Constrained JSON/schema mask: 1..floor(0.08 * vocab_size) allowed tokens
        // -> strictly >90% lm_head FLOPs saved on every single case.
        const int32_t max_allowed = std::max(1, vocab_size / 13); // <= ~7.7%
        std::uniform_int_distribution<int32_t> count_dist(1, max_allowed);
        const int32_t n_allowed = count_dist(rng);

        std::vector<int32_t> all_ids(static_cast<size_t>(vocab_size));
        for (int32_t t = 0; t < vocab_size; ++t) {
            all_ids[static_cast<size_t>(t)] = t;
        }
        std::shuffle(all_ids.begin(), all_ids.end(), rng);

        std::vector<int32_t> allowed_noisy(
            all_ids.begin(), all_ids.begin() + n_allowed);
        // Inject duplicates and reverse order to prove canonical dedup + sort.
        for (int32_t i = 0; i < n_allowed; i += 2) {
            allowed_noisy.push_back(allowed_noisy[static_cast<size_t>(i)]);
        }
        std::reverse(allowed_noisy.begin(), allowed_noisy.end());

        std::vector<bool> mask(static_cast<size_t>(vocab_size), false);
        for (int32_t i = 0; i < n_allowed; ++i) {
            mask[static_cast<size_t>(all_ids[static_cast<size_t>(i)])] = true;
        }
        const std::vector<uint64_t> words = pack_bitset(mask);

        vocab_shortlist_planner planner(vocab_size);
        CHECK(planner.valid());

        const vocab_shortlist_plan p_tok = planner.plan_from_grammar_tokens(allowed_noisy);
        const vocab_shortlist_plan p_bit = planner.plan_from_grammar_bitset(mask);
        const vocab_shortlist_plan p_wrd = planner.plan_from_grammar_mask_words(words.data(), words.size());

        CHECK(p_tok.ok() && p_bit.ok() && p_wrd.ok());
        CHECK(p_tok.mode == vocab_shortlist_mode::grammar_exact);
        CHECK(p_tok.is_lossless && p_bit.is_lossless && p_wrd.is_lossless);
        CHECK(p_tok.rows_computed == n_allowed);
        CHECK(p_tok.full_vocab_size == vocab_size);
        CHECK(p_tok.active_rows == p_bit.active_rows);
        CHECK(p_tok.active_rows == p_wrd.active_rows);
        CHECK(is_strictly_sorted_unique(p_tok.active_rows, vocab_size));
        CHECK(p_tok.compute_saved_ratio > 0.90);
        CHECK(bits_equal_f64(p_tok.compute_saved_ratio, p_bit.compute_saved_ratio));
        CHECK(bits_equal_f64(p_tok.compute_saved_ratio, p_wrd.compute_saved_ratio));

        sum_saved_ratio += p_tok.compute_saved_ratio;
        if (p_tok.compute_saved_ratio < min_saved_ratio) {
            min_saved_ratio = p_tok.compute_saved_ratio;
        }

        // Full-vocab projection + grammar mask.
        std::vector<float> full_logits(static_cast<size_t>(vocab_size));
        for (int32_t t = 0; t < vocab_size; ++t) {
            const float * w = lm_head.data() + static_cast<size_t>(t) * static_cast<size_t>(hidden_dim);
            full_logits[static_cast<size_t>(t)] = dot_f32(w, hidden.data(), hidden_dim);
        }
        std::vector<float> masked_logits(static_cast<size_t>(vocab_size),
                                         -std::numeric_limits<float>::infinity());
        for (int32_t t = 0; t < vocab_size; ++t) {
            if (mask[static_cast<size_t>(t)]) {
                masked_logits[static_cast<size_t>(t)] = full_logits[static_cast<size_t>(t)];
            }
        }
        const int32_t full_argmax = argmax_f32(masked_logits);
        const std::vector<double> full_probs = softmax_f64(masked_logits);

        // Grammar-shortlist projection (ONLY active_rows evaluated).
        std::vector<float> short_logits;
        const vocab_shortlist_status pst = vocab_shortlist_planner::project_active_rows_f32(
            lm_head.data(), vocab_size, hidden_dim, hidden.data(), p_tok.active_rows, short_logits);
        CHECK(pst == vocab_shortlist_status::ok);
        CHECK(short_logits.size() == p_tok.active_rows.size());

        const std::vector<double> short_probs = softmax_f64(short_logits);
        const int32_t short_local_argmax = argmax_f32(short_logits);
        CHECK(short_local_argmax >= 0);
        const int32_t short_argmax = p_tok.active_rows[static_cast<size_t>(short_local_argmax)];

        // Bit-exact logit, softmax, and argmax parity.
        CHECK(short_argmax == full_argmax);
        for (size_t i = 0; i < p_tok.active_rows.size(); ++i) {
            const int32_t tok = p_tok.active_rows[i];
            CHECK(bits_equal_f32(short_logits[i], full_logits[static_cast<size_t>(tok)]));
            CHECK(bits_equal_f64(short_probs[i], full_probs[static_cast<size_t>(tok)]));
        }
    }

    CHECK(min_saved_ratio > 0.90);
    std::printf("  grammar_exact (500 cases): avg_saved=%.2f%% min_saved=%.2f%%\n",
                100.0 * (sum_saved_ratio / static_cast<double>(k_cases)),
                100.0 * min_saved_ratio);
}

void test_grammar_json_schema_large_vocab_savings() {
    ++g_tests_run;
    constexpr int32_t k_vocab = 32000;
    vocab_shortlist_planner planner(k_vocab);

    std::vector<int32_t> json_tokens = {
        31999, 10, 42, 100, 128, 255, 256, 512, 1024, 2048, 4096, 8192,
        10, 42, 0, 15, 63, 64, 127, 16384, 20000, 25000, 30000, 31998, 12345, 777
    };
    const vocab_shortlist_plan plan = planner.plan_from_grammar_tokens(json_tokens);
    CHECK(plan.ok());
    CHECK(plan.is_lossless);
    CHECK(plan.full_vocab_size == k_vocab);
    CHECK(plan.rows_computed == 24);
    CHECK(is_strictly_sorted_unique(plan.active_rows, k_vocab));
    CHECK(plan.compute_saved_ratio > 0.999);
    CHECK(std::fabs(plan.compute_saved_ratio - (1.0 - 24.0 / 32000.0)) < 1e-15);

    std::vector<bool> mask(static_cast<size_t>(k_vocab), false);
    for (int32_t t : plan.active_rows) {
        mask[static_cast<size_t>(t)] = true;
    }
    const std::vector<uint64_t> words = pack_bitset(mask);
    const vocab_shortlist_plan p_words = planner.plan_from_grammar_mask_words(words.data(), words.size());
    CHECK(p_words.ok());
    CHECK(p_words.active_rows == plan.active_rows);
    CHECK(p_words.rows_computed == 24);
}

void test_fallback_guard_1000_adversarial_draws() {
    ++g_tests_run;
    std::mt19937 rng(987654321u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> eps_dist(1e-5f, 2.0f);

    constexpr int32_t k_draws      = 1000;
    constexpr int32_t k_vocab      = 128;
    constexpr int32_t k_hidden     = 32;
    constexpr int32_t k_shortlist  = 16;
    constexpr int32_t k_n_clusters = 8;

    std::vector<int32_t> freq_tokens;
    for (int32_t t = 0; t < k_shortlist; ++t) {
        freq_tokens.push_back(t);
    }

    int32_t norm_bound_violations    = 0;
    int32_t cluster_bound_violations = 0;
    int32_t norm_silent_corruptions    = 0;
    int32_t cluster_silent_corruptions = 0;
    int32_t unrecovered_argmax         = 0;

    for (int32_t draw = 0; draw < k_draws; ++draw) {
        std::vector<float> lm_head(static_cast<size_t>(k_vocab) * static_cast<size_t>(k_hidden));
        std::vector<float> hidden(static_cast<size_t>(k_hidden));
        for (float & v : lm_head) {
            v = dist(rng);
        }
        for (float & v : hidden) {
            v = dist(rng);
        }

        // Ensure hidden has non-zero norm so we can craft an adversarial tail row.
        double h_sq = 0.0;
        for (float v : hidden) {
            h_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        if (h_sq < 1e-4) {
            hidden[0] = 1.0f;
            h_sq = 1.0;
        }

        // Compute current shortlist max logit.
        std::vector<float> shortlist_logits;
        const vocab_shortlist_status st0 = vocab_shortlist_planner::project_active_rows_f32(
            lm_head.data(), k_vocab, k_hidden, hidden.data(), freq_tokens, shortlist_logits);
        CHECK(st0 == vocab_shortlist_status::ok);
        float s_max = -std::numeric_limits<float>::infinity();
        for (float v : shortlist_logits) {
            if (v > s_max) {
                s_max = v;
            }
        }

        // Adversarially align a tail token with hidden so its logit strictly
        // exceeds shortlist_max by a margin ranging from razor-thin (1e-5) to large.
        const int32_t adv_tok = k_shortlist + (draw % (k_vocab - k_shortlist));
        const float target_gain = (draw < 300) ? (1e-5f * static_cast<float>(draw + 1)) : eps_dist(rng);
        const float target_logit = s_max + target_gain;
        const double scale = static_cast<double>(target_logit) / h_sq;
        float * adv_row = lm_head.data() + static_cast<size_t>(adv_tok) * static_cast<size_t>(k_hidden);
        for (int32_t d = 0; d < k_hidden; ++d) {
            adv_row[d] = static_cast<float>(scale * static_cast<double>(hidden[static_cast<size_t>(d)]));
        }

        // Compute true global argmax and true tail max logit.
        std::vector<float> full_logits(static_cast<size_t>(k_vocab));
        float true_tail_max = -std::numeric_limits<float>::infinity();
        for (int32_t t = 0; t < k_vocab; ++t) {
            const float * w = lm_head.data() + static_cast<size_t>(t) * static_cast<size_t>(k_hidden);
            const float logit = dot_f32(w, hidden.data(), k_hidden);
            full_logits[static_cast<size_t>(t)] = logit;
            if (t >= k_shortlist && logit > true_tail_max) {
                true_tail_max = logit;
            }
        }
        const int32_t true_argmax = argmax_f32(full_logits);
        // Verify our adversarial construction actually placed argmax in the tail.
        CHECK(true_argmax >= k_shortlist);

        // 1. Exact Cauchy-Schwarz norm tail bound.
        vocab_shortlist_planner planner(k_vocab);
        CHECK(planner.set_frequency_shortlist(freq_tokens) == vocab_shortlist_status::ok);
        const vocab_shortlist_plan s_plan = planner.plan_shortlist();
        CHECK(s_plan.ok() && !s_plan.is_lossless);
        CHECK(s_plan.rows_computed == k_shortlist);

        const vocab_shortlist_tail_bound norm_tb =
            vocab_shortlist_planner::compute_tail_upper_bound_from_lm_head(
                lm_head.data(), k_vocab, k_hidden, s_plan.active_rows, hidden.data(), true);
        CHECK(norm_tb.ok() && norm_tb.has_tail);
        if (norm_tb.upper_bound < static_cast<double>(true_tail_max)) {
            ++norm_bound_violations;
        }
        const bool fb_norm_0 = vocab_shortlist_planner::needs_full_vocab_fallback(
            shortlist_logits, norm_tb.upper_bound, 0.0);
        const bool fb_norm_1 = vocab_shortlist_planner::needs_full_vocab_fallback(
            shortlist_logits, norm_tb.upper_bound, 1.0);
        if (!fb_norm_0 || !fb_norm_1) {
            ++norm_silent_corruptions;
        }

        // 2. Exact clustered centroid + residual radius tail bound.
        std::vector<int32_t> token_cluster(static_cast<size_t>(k_vocab));
        std::vector<float> centroids(static_cast<size_t>(k_n_clusters) * static_cast<size_t>(k_hidden), 0.0f);
        std::vector<int32_t> cluster_counts(static_cast<size_t>(k_n_clusters), 0);
        for (int32_t t = 0; t < k_vocab; ++t) {
            const int32_t cid = t % k_n_clusters;
            token_cluster[static_cast<size_t>(t)] = cid;
            ++cluster_counts[static_cast<size_t>(cid)];
            const float * w = lm_head.data() + static_cast<size_t>(t) * static_cast<size_t>(k_hidden);
            float * mu = centroids.data() + static_cast<size_t>(cid) * static_cast<size_t>(k_hidden);
            for (int32_t d = 0; d < k_hidden; ++d) {
                mu[d] += w[d];
            }
        }
        for (int32_t c = 0; c < k_n_clusters; ++c) {
            float * mu = centroids.data() + static_cast<size_t>(c) * static_cast<size_t>(k_hidden);
            const float inv = 1.0f / static_cast<float>(cluster_counts[static_cast<size_t>(c)]);
            for (int32_t d = 0; d < k_hidden; ++d) {
                mu[d] *= inv;
            }
        }
        CHECK(planner.set_clusters_from_lm_head(
                  lm_head.data(), k_hidden, k_n_clusters, centroids, token_cluster) ==
              vocab_shortlist_status::ok);
        const vocab_shortlist_tail_bound cl_tb =
            planner.compute_tail_upper_bound_clustered(
                s_plan.active_rows, hidden.data(), k_hidden, true);
        CHECK(cl_tb.ok() && cl_tb.has_tail);
        if (cl_tb.upper_bound < static_cast<double>(true_tail_max)) {
            ++cluster_bound_violations;
        }
        if (!vocab_shortlist_planner::needs_full_vocab_fallback(
                shortlist_logits, cl_tb.upper_bound, 0.0)) {
            ++cluster_silent_corruptions;
        }

        // Verify full-vocab fallback recovers the exact global argmax.
        if (fb_norm_0) {
            const vocab_shortlist_plan full_plan = planner.plan_full_vocab();
            CHECK(full_plan.ok() && full_plan.is_lossless);
            std::vector<float> recovered;
            CHECK(vocab_shortlist_planner::project_active_rows_f32(
                      lm_head.data(), k_vocab, k_hidden, hidden.data(),
                      full_plan.active_rows, recovered) == vocab_shortlist_status::ok);
            const int32_t rec_argmax = full_plan.active_rows[static_cast<size_t>(argmax_f32(recovered))];
            if (rec_argmax != true_argmax) {
                ++unrecovered_argmax;
            }
        }
    }

    CHECK(norm_bound_violations == 0);
    CHECK(cluster_bound_violations == 0);
    CHECK(norm_silent_corruptions == 0);
    CHECK(cluster_silent_corruptions == 0);
    CHECK(unrecovered_argmax == 0);
    std::printf("  fallback_guard (1000 adversarial draws): norm_corruptions=%d cluster_corruptions=%d\n",
                norm_silent_corruptions, cluster_silent_corruptions);
}

void test_confident_shortlist_accept_without_fallback() {
    ++g_tests_run;
    constexpr int32_t k_vocab  = 64;
    constexpr int32_t k_hidden = 16;

    std::vector<float> lm_head(static_cast<size_t>(k_vocab) * static_cast<size_t>(k_hidden), 0.0f);
    std::vector<float> hidden(static_cast<size_t>(k_hidden), 0.0f);
    hidden[0] = 2.0f;

    // Put a dominant token in the shortlist (token 3 -> logit 20.0), small tail (<= 1.0).
    lm_head[static_cast<size_t>(3) * static_cast<size_t>(k_hidden)] = 10.0f;
    for (int32_t t = 8; t < k_vocab; ++t) {
        lm_head[static_cast<size_t>(t) * static_cast<size_t>(k_hidden)] = 0.5f;
    }

    vocab_shortlist_planner planner(k_vocab);
    CHECK(planner.set_frequency_shortlist({ 0, 1, 2, 3, 4, 5, 6, 7 }) == vocab_shortlist_status::ok);
    const vocab_shortlist_plan plan = planner.plan_shortlist();
    CHECK(plan.ok());
    CHECK(plan.rows_computed == 8);
    CHECK(std::fabs(plan.compute_saved_ratio - 0.875) < 1e-15);

    std::vector<float> short_logits;
    CHECK(vocab_shortlist_planner::project_active_rows_f32(
              lm_head.data(), k_vocab, k_hidden, hidden.data(), plan.active_rows, short_logits) ==
          vocab_shortlist_status::ok);

    const vocab_shortlist_tail_bound tb =
        vocab_shortlist_planner::compute_tail_upper_bound_from_lm_head(
            lm_head.data(), k_vocab, k_hidden, plan.active_rows, hidden.data(), true);
    CHECK(tb.ok() && tb.has_tail);
    CHECK(!vocab_shortlist_planner::needs_full_vocab_fallback(short_logits, tb.upper_bound, 5.0));
    CHECK(plan.active_rows[static_cast<size_t>(argmax_f32(short_logits))] == 3);

    // Asking for a margin larger than max - tail_upper_bound triggers fallback.
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback(short_logits, tb.upper_bound, 19.5));

    // Exact boundary: strict lead required (margin == min_margin triggers fallback
    // so omitted lower-ID tokens cannot win ties); 1 ulp stricter accepts.
    const std::vector<float> edge_logits = { 2.0f, 5.0f, -1.0f };
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback(edge_logits, 3.0, 2.0));
    const double slightly_higher_margin = std::nextafter(3.0, 2.0);
    CHECK(!vocab_shortlist_planner::needs_full_vocab_fallback(edge_logits, slightly_higher_margin, 2.0));
    const double slightly_below = std::nextafter(3.0, 4.0);
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback(edge_logits, slightly_below, 2.0));

    // Lower-ID tie-break guard: shortlist score 7 vs tail bound 7 with min_margin=0
    // MUST trigger full-vocab fallback.
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback({ 7.0f }, 7.0, 0.0));
    CHECK(!vocab_shortlist_planner::needs_full_vocab_fallback({ 7.0f }, std::nextafter(7.0, 6.0), 0.0));
}

void test_clustered_context_and_unassigned_planning() {
    ++g_tests_run;
    constexpr int32_t k_vocab      = 12;
    constexpr int32_t k_hidden     = 2;
    constexpr int32_t k_n_clusters = 3;

    // Cluster 0: tokens {0, 1, 2}, centroid (1, 0)
    // Cluster 1: tokens {3, 4, 5}, centroid (0, 1)
    // Cluster 2: tokens {6, 7, 8}, centroid (-1, 0)
    // Unassigned: tokens {9, 10, 11}
    const std::vector<float> centroids = {
        1.0f,  0.0f,
        0.0f,  1.0f,
       -1.0f,  0.0f,
    };
    const std::vector<int32_t> token_cluster = {
        0, 0, 0,  1, 1, 1,  2, 2, 2,  -1, -1, -1
    };

    std::vector<float> lm_head(static_cast<size_t>(k_vocab) * static_cast<size_t>(k_hidden), 0.0f);
    for (int32_t t = 0; t < k_vocab; ++t) {
        const int32_t c = token_cluster[static_cast<size_t>(t)];
        float * w = lm_head.data() + static_cast<size_t>(t) * static_cast<size_t>(k_hidden);
        if (c >= 0) {
            w[0] = centroids[static_cast<size_t>(c) * 2u] + 0.1f;
            w[1] = centroids[static_cast<size_t>(c) * 2u + 1u];
        } else {
            w[0] = 0.0f;
            w[1] = 0.25f;
        }
    }

    vocab_shortlist_planner planner(k_vocab);
    CHECK(planner.set_frequency_shortlist({ 10, 2, 10 }) == vocab_shortlist_status::ok);
    CHECK(planner.set_clusters_from_lm_head(
              lm_head.data(), k_hidden, k_n_clusters, centroids, token_cluster) ==
          vocab_shortlist_status::ok);
    CHECK(planner.has_clusters());

    // Hidden state (0, 1) selects Cluster 1 ({3, 4, 5}).
    // Combined with freq {2, 10} and context {7, 2, 9} -> {2, 3, 4, 5, 7, 9, 10}.
    const float h[2] = { 0.0f, 1.0f };
    const vocab_shortlist_plan plan = planner.plan_shortlist({ 7, 2, 9 }, h, k_hidden, 1);
    CHECK(plan.ok());
    const std::vector<int32_t> expected = { 2, 3, 4, 5, 7, 9, 10 };
    CHECK(plan.active_rows == expected);
    CHECK(plan.rows_computed == 7);
    CHECK(!plan.is_lossless);
    CHECK(std::fabs(plan.compute_saved_ratio - (1.0 - 7.0 / 12.0)) < 1e-15);

    // Exact tie between cluster 0 (1,0) and cluster 2 (-1,0) at h=(0,0) picks smaller cluster ID (0).
    const float h_zero[2] = { 0.0f, 0.0f };
    vocab_shortlist_planner tie_planner(k_vocab);
    CHECK(tie_planner.set_clusters_from_lm_head(
              lm_head.data(), k_hidden, k_n_clusters, centroids, token_cluster) ==
          vocab_shortlist_status::ok);
    const vocab_shortlist_plan tie_plan = tie_planner.plan_shortlist({}, h_zero, k_hidden, 1);
    CHECK(tie_plan.ok());
    const std::vector<int32_t> expected_tie = { 0, 1, 2 };
    CHECK(tie_plan.active_rows == expected_tie);

    // Full coverage reports has_tail=false.
    const vocab_shortlist_plan full = planner.plan_full_vocab();
    const vocab_shortlist_tail_bound full_tb =
        planner.compute_tail_upper_bound_clustered(full.active_rows, h, k_hidden, true);
    CHECK(full_tb.ok() && !full_tb.has_tail);

    const vocab_shortlist_tail_bound full_norm_tb =
        vocab_shortlist_planner::compute_tail_upper_bound_from_lm_head(
            lm_head.data(), k_vocab, k_hidden, full.active_rows, h, true);
    CHECK(full_norm_tb.ok() && !full_norm_tb.has_tail);
}

void test_fail_closed_validation() {
    ++g_tests_run;
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();
    const float  fnan = std::numeric_limits<float>::quiet_NaN();
    const float  finf = std::numeric_limits<float>::infinity();

    // Invalid vocab sizes.
    for (int32_t bad_v : { 0, -1, -4096 }) {
        vocab_shortlist_planner bad(bad_v);
        CHECK(!bad.valid());
        CHECK(bad.init(bad_v) == vocab_shortlist_status::invalid_vocab_size);
        CHECK(bad.plan_full_vocab().status == vocab_shortlist_status::invalid_vocab_size);
        CHECK(bad.plan_from_grammar_tokens({ 0 }).status == vocab_shortlist_status::invalid_vocab_size);
        CHECK(bad.plan_from_grammar_bitset({ true }).status == vocab_shortlist_status::invalid_vocab_size);
        CHECK(bad.plan_shortlist({ 0 }).status == vocab_shortlist_status::invalid_vocab_size);
        CHECK(bad.set_frequency_shortlist({ 0 }) == vocab_shortlist_status::invalid_vocab_size);
    }

    // Grammar validation.
    vocab_shortlist_planner p(70); // non-multiple of 64 to test padding bits
    CHECK(p.valid());
    CHECK(p.plan_from_grammar_tokens({}).status == vocab_shortlist_status::empty_grammar_mask);
    CHECK(p.plan_from_grammar_tokens({ -1 }).status == vocab_shortlist_status::invalid_token_id);
    CHECK(p.plan_from_grammar_tokens({ 70 }).status == vocab_shortlist_status::invalid_token_id);
    CHECK(p.plan_from_grammar_tokens({ 0, std::numeric_limits<int32_t>::max() }).status ==
          vocab_shortlist_status::invalid_token_id);
    CHECK(p.plan_from_grammar_tokens({ std::numeric_limits<int32_t>::min() }).status ==
          vocab_shortlist_status::invalid_token_id);

    std::vector<bool> wrong_sz(69, true);
    CHECK(p.plan_from_grammar_bitset(wrong_sz).status == vocab_shortlist_status::invalid_bitset_size);
    std::vector<bool> empty_mask(70, false);
    CHECK(p.plan_from_grammar_bitset(empty_mask).status == vocab_shortlist_status::empty_grammar_mask);

    uint64_t zero_words[2] = { 0u, 0u };
    CHECK(p.plan_from_grammar_mask_words(nullptr, 2).status == vocab_shortlist_status::invalid_bitset_size);
    CHECK(p.plan_from_grammar_mask_words(zero_words, 1).status == vocab_shortlist_status::invalid_bitset_size);
    CHECK(p.plan_from_grammar_mask_words(zero_words, 3).status == vocab_shortlist_status::invalid_bitset_size);
    CHECK(p.plan_from_grammar_mask_words(zero_words, 2).status == vocab_shortlist_status::empty_grammar_mask);
    uint64_t oob_pad_words[2] = { 1u, uint64_t{1} << 6u }; // bit 70 is out of range for vocab 70
    CHECK(p.plan_from_grammar_mask_words(oob_pad_words, 2).status == vocab_shortlist_status::invalid_token_id);

    // Shortlist validation.
    CHECK(p.set_frequency_shortlist({ -1 }) == vocab_shortlist_status::invalid_token_id);
    CHECK(p.set_frequency_shortlist({ 70 }) == vocab_shortlist_status::invalid_token_id);
    CHECK(p.plan_shortlist().status == vocab_shortlist_status::empty_shortlist);
    CHECK(p.plan_shortlist({ 70 }).status == vocab_shortlist_status::invalid_token_id);
    CHECK(p.plan_shortlist({ -5 }).status == vocab_shortlist_status::invalid_token_id);
    CHECK(p.plan_shortlist({}, nullptr, 0, -1).status == vocab_shortlist_status::invalid_cluster_spec);
    CHECK(p.plan_shortlist({}, nullptr, 0, 1).status == vocab_shortlist_status::invalid_cluster_spec);

    // Fallback guard fail-closed validation.
    const std::vector<float> ok_logits = { 1.0f, 3.0f, 2.0f };
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback({}, 0.0, 0.0));
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback(nullptr, 3, 0.0, 0.0));
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback({ 1.0f, fnan, 2.0f }, 0.0, 0.0));
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback({ 1.0f, finf, 2.0f }, 0.0, 0.0));
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback({ 1.0f, -finf, 2.0f }, 0.0, 0.0));
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback(ok_logits, qnan, 0.0));
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback(ok_logits, pinf, 0.0));
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback(ok_logits, ninf, 0.0));
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback(ok_logits, 0.0, qnan));
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback(ok_logits, 0.0, pinf));
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback(ok_logits, 0.0, ninf));
    CHECK(vocab_shortlist_planner::needs_full_vocab_fallback(ok_logits, 0.0, -0.01));

    // Cluster validation: missing radii fails closed in clustered tail bound.
    vocab_shortlist_planner cp(4);
    vocab_shortlist_cluster_data bad_cd;
    CHECK(cp.set_clusters(bad_cd) == vocab_shortlist_status::invalid_cluster_spec);

    bad_cd.hidden_dim = 2;
    bad_cd.n_clusters = 2;
    bad_cd.centroids = { 1.0f, 0.0f, 0.0f, 1.0f };
    bad_cd.token_cluster = { 0, 0, 1, 1 };
    CHECK(cp.set_clusters(bad_cd) == vocab_shortlist_status::ok);
    const float h2[2] = { 1.0f, 0.0f };
    CHECK(cp.compute_tail_upper_bound_clustered({ 0 }, h2, 2).status ==
          vocab_shortlist_status::invalid_cluster_spec);

    bad_cd.centroids[0] = fnan;
    CHECK(cp.set_clusters(bad_cd) == vocab_shortlist_status::invalid_cluster_spec);
    bad_cd.centroids[0] = 1.0f;
    bad_cd.token_cluster[3] = 2;
    CHECK(cp.set_clusters(bad_cd) == vocab_shortlist_status::invalid_cluster_spec);
    bad_cd.token_cluster[3] = -2;
    CHECK(cp.set_clusters(bad_cd) == vocab_shortlist_status::invalid_cluster_spec);
    bad_cd.token_cluster[3] = 1;
    bad_cd.cluster_radius = { 0.1, -0.1 };
    CHECK(cp.set_clusters(bad_cd) == vocab_shortlist_status::invalid_cluster_spec);
    bad_cd.cluster_radius = { 0.1, qnan };
    CHECK(cp.set_clusters(bad_cd) == vocab_shortlist_status::invalid_cluster_spec);

    // Non-finite hidden state in cluster planning & Cauchy-Schwarz overflow guard.
    bad_cd.cluster_radius = { 0.1, 0.1 };
    CHECK(cp.set_clusters(bad_cd) == vocab_shortlist_status::ok);
    const float bad_h2[2] = { fnan, 0.0f };
    CHECK(cp.plan_shortlist({}, bad_h2, 2, 1).status == vocab_shortlist_status::invalid_logit_value);
    CHECK(cp.compute_tail_upper_bound_clustered({ 0 }, bad_h2, 2).status ==
          vocab_shortlist_status::invalid_logit_value);
    // Extreme hidden_dim forces f32 dot rounding gamma check to fail closed (+inf).
    CHECK(std::isinf(vocab_shortlist_planner::compute_cauchy_schwarz_upper_bound(
        1.0, h2, 10000000, true)));

    // Missing unassigned_max_row_norm fails closed when unassigned token is inactive.
    bad_cd.token_cluster = { 0, 0, 1, -1 };
    bad_cd.unassigned_max_row_norm = -1.0;
    CHECK(cp.set_clusters(bad_cd) == vocab_shortlist_status::ok);
    CHECK(cp.compute_tail_upper_bound_clustered({ 0, 1, 2 }, h2, 2).status ==
          vocab_shortlist_status::invalid_cluster_spec);

    // Projection helper validation.
    std::vector<float> out_logits;
    const float tiny_lm[8] = { 1, 0, 0, 1, 1, 1, -1, 0 };
    CHECK(vocab_shortlist_planner::project_active_rows_f32(
              tiny_lm, 0, 2, h2, { 0 }, out_logits) == vocab_shortlist_status::invalid_vocab_size);
    CHECK(vocab_shortlist_planner::project_active_rows_f32(
              nullptr, 4, 2, h2, { 0 }, out_logits) == vocab_shortlist_status::invalid_logit_value);
    CHECK(vocab_shortlist_planner::project_active_rows_f32(
              tiny_lm, 4, 2, h2, {}, out_logits) == vocab_shortlist_status::empty_shortlist);
    CHECK(vocab_shortlist_planner::project_active_rows_f32(
              tiny_lm, 4, 2, h2, { 4 }, out_logits) == vocab_shortlist_status::invalid_token_id);

    // Status string coverage.
    CHECK(std::strcmp(vocab_shortlist_status_str(vocab_shortlist_status::ok), "ok") == 0);
    CHECK(std::strcmp(vocab_shortlist_status_str(vocab_shortlist_status::empty_grammar_mask),
                      "empty_grammar_mask") == 0);
}

} // namespace

int main() {
    test_grammar_exact_lossless_500_cases();
    test_grammar_json_schema_large_vocab_savings();
    test_fallback_guard_1000_adversarial_draws();
    test_confident_shortlist_accept_without_fallback();
    test_clustered_context_and_unassigned_planning();
    test_fail_closed_validation();

    if (g_failures > 0) {
        std::fprintf(stderr, "test-vocab-shortlist: %d failure(s) across %d tests\n",
                     g_failures, g_tests_run);
        return 1;
    }
    std::printf("test-vocab-shortlist: ALL %d tests passed (0 failures)\n", g_tests_run);
    return 0;
}
