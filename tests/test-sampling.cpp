#include "ggml.h"
#include "llama.h"
#include "sampling.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

extern struct llama_sampler * llama_sampler_init_dry_testing(float dry_multiplier, float dry_base, int32_t dry_allowed_length, int32_t dry_penalty_last_n, const std::vector<std::vector<llama_token>>& seq_breakers);

static void dump(const llama_token_data_array * cur_p) {
    for (size_t i = 0; i < cur_p->size; i++) {
        printf("%d: %f (%f)\n", cur_p->data[i].id, cur_p->data[i].p, cur_p->data[i].logit);
    }
}

#define DUMP(__cur_p) do { printf("%s:%d (%s)\n", __FILE__, __LINE__, __func__); dump((__cur_p)); printf("-\n"); } while(0)

struct sampler_tester {
    sampler_tester(size_t n_vocab) {
        cur.reserve(n_vocab);
        for (llama_token token_id = 0; token_id < (llama_token)n_vocab; token_id++) {
            const float logit = logf(token_id);
            cur.emplace_back(llama_token_data{token_id, logit, 0.0f});
        }

        cur_p = llama_token_data_array { cur.data(), cur.size(), -1, false };
    }

    sampler_tester(const std::vector<float> & probs, const std::vector<float> & probs_expected) : probs_expected(probs_expected) {
        cur.reserve(probs.size());
        for (llama_token token_id = 0; token_id < (llama_token)probs.size(); token_id++) {
            const float logit = logf(probs[token_id]);
            cur.emplace_back(llama_token_data{token_id, logit, probs[token_id]});
        }

        cur_p = llama_token_data_array { cur.data(), cur.size(), -1, false };
    }

    void apply(llama_sampler * sampler) {
        llama_sampler_apply(sampler, &cur_p);
        llama_sampler_free(sampler);
    }

    void check() {
        GGML_ASSERT(cur_p.size == probs_expected.size());
        for (size_t i = 0; i < cur_p.size; i++) {
            GGML_ASSERT(fabs(cur_p.data[i].p - probs_expected[i]) < 1e-5);
        }
    }

    llama_token_data_array cur_p;

private:
    const std::vector<float> probs_expected;

    std::vector<llama_token_data> cur;
};

static llama_token sample_dist(llama_sampler * sampler, const std::vector<float> & logits) {
    std::vector<llama_token_data> cur;
    for (llama_token token_id = 0; token_id < (llama_token) logits.size(); ++token_id) {
        cur.push_back({ token_id, logits[token_id], 0.0f });
    }

    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(sampler, &cur_p);
    GGML_ASSERT(cur_p.selected >= 0);
    GGML_ASSERT((size_t) cur_p.selected < cur_p.size);
    return cur_p.data[cur_p.selected].id;
}

static void test_dist_singleton_rng() {
    llama_sampler * singleton = llama_sampler_init_dist(4242);
    llama_sampler * control   = llama_sampler_init_dist(4242);

    sample_dist(singleton, { 0.0f });
    sample_dist(control,   { 0.0f, 0.0f });

    const std::vector<float> logits(256, 0.0f);
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(sample_dist(singleton, logits) == sample_dist(control, logits));
    }

    llama_sampler_free(singleton);
    llama_sampler_free(control);
}

static void test_partial_sort_bucket0_tail_boundary() {
    auto safe_cmp = [](const llama_token_data & a, const llama_token_data & b) {
        const bool a_nan = std::isnan(a.logit);
        const bool b_nan = std::isnan(b.logit);
        if (a_nan != b_nan) {
            return b_nan;
        }
        if (a.logit != b.logit) {
            return a.logit > b.logit;
        }
        return a.id < b.id;
    };

    // Case 1: use_tail path with tokens inside (bucket_low, bucket_low + 20/128).
    {
        const size_t n = 2000;
        const int k = 150;
        std::vector<llama_token_data> cur(n);
        for (size_t i = 0; i < n; ++i) {
            float l = -24.0f;
            if (i < 50) {
                l = -1.0f - 0.001f * (float) i;
            } else if (i < 150) {
                l = -19.95f - 0.0001f * (float) (i - 50);
            } else {
                l = -24.0f - 0.0001f * (float) (i - 150);
            }
            cur[i] = { (llama_token) i, l, 0.0f };
        }
        // Make max_l = 0.0f so bucket_low = -20.0f and -19.95f falls in bucket 0.
        cur[0].logit = 0.0f;

        std::vector<llama_token_data> ref = cur;
        std::partial_sort(ref.begin(), ref.begin() + k, ref.end(), safe_cmp);

        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler * s = llama_sampler_init_top_k(k);
        llama_sampler_apply(s, &cur_p);
        llama_sampler_free(s);
        GGML_ASSERT(cur_p.size == (size_t) k);
        for (int i = 0; i < k; ++i) {
            GGML_ASSERT(cur_p.data[i].id == ref[i].id);
            GGML_ASSERT(cur_p.data[i].logit == ref[i].logit);
        }
    }

    // Case 2: !use_tail fallback (top_p passes &max_l) with >4*min_keep & >1024 tokens in bucket 0.
    {
        const size_t n = 5000;
        const size_t min_keep = 150;
        std::vector<llama_token_data> cur(n);
        for (size_t i = 0; i < n; ++i) {
            float l = -24.0f - 0.0001f * (float) i;
            if (i < 50) {
                l = -0.01f * (float) i;
            } else if (i < 250) {
                l = -19.95f - 0.0001f * (float) (i - 50);
            }
            cur[i] = { (llama_token) i, l, 0.0f };
        }
        cur[4999].logit = NAN;

        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler * s = llama_sampler_init_top_p(0.99f, min_keep);
        llama_sampler_apply(s, &cur_p);
        llama_sampler_free(s);
        GGML_ASSERT(cur_p.size >= min_keep);
        for (size_t i = 0; i < min_keep; ++i) {
            GGML_ASSERT(!std::isnan(cur_p.data[i].logit));
            GGML_ASSERT(cur_p.data[i].id == (llama_token) i);
        }
    }

    // Case 3: temp_ext with leading NaN must not poison finite comparisons (no crash, finite kept finite).
    {
        std::vector<llama_token_data> cur = {
            { 0, NAN, 0.0f },
            { 1, 2.0f, 0.0f },
            { 2, 1.0f, 0.0f },
            { 3, 0.0f, 0.0f },
        };
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler * s = llama_sampler_init_temp_ext(0.8f, 0.2f, 1.0f);
        llama_sampler_apply(s, &cur_p);
        llama_sampler_free(s);
    }
}

static void test_temp(const std::vector<float> & probs, const std::vector<float> & probs_expected, float temp) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_temp(temp));
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_temp_ext(const std::vector<float> & probs, const std::vector<float> & probs_expected, float temp, float delta, float exponent) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_temp_ext(temp, delta, exponent));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_top_k(const std::vector<float> & probs, const std::vector<float> & probs_expected, int k) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_k(k));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_top_p(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_p(p, 0));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_min_p(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_min_p(p, 0));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_xtc(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p, float t) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_xtc(p, t, 0, 0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_typical(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_typical(p, 0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_penalties(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    const std::vector<float> & probs_expected, float repeat_penalty, float alpha_frequency, float alpha_presence
) {
    GGML_ASSERT(probs.size() == probs_expected.size());

    sampler_tester tester(probs, probs_expected);

    auto * sampler = llama_sampler_init_penalties((int32_t) probs.size(), (int32_t) last_tokens.size(), repeat_penalty, alpha_frequency, alpha_presence);

    for (size_t i = 0; i < last_tokens.size(); i++) {
        llama_sampler_accept(sampler, last_tokens[i]);
    }

    DUMP(&tester.cur_p);
    tester.apply(sampler);
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_dry(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    const std::vector<float> & expected_probs, float dry_multiplier, float dry_base,
    int dry_allowed_length, int dry_penalty_last_n,
    const std::vector<std::vector<llama_token>> & seq_breakers
) {
    GGML_ASSERT(probs.size() == expected_probs.size());

    sampler_tester tester(probs, expected_probs);

    auto * sampler = llama_sampler_init_dry_testing(dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, seq_breakers);

    for (size_t i = 0; i < last_tokens.size(); i++) {
        llama_sampler_accept(sampler, last_tokens[i]);
    }

    DUMP(&tester.cur_p);
    tester.apply(sampler);
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);
    tester.check();
}

static void test_top_n_sigma(const std::vector<float> & probs, const std::vector<float> & probs_expected, int n) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_n_sigma(n));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_sampler_queue(const size_t n_vocab, const std::string & samplers_sequence, const int top_k, const float top_p, const float min_p
) {
    sampler_tester tester(n_vocab);

          llama_token min_token_id = 0;
    const llama_token max_token_id = n_vocab - 1;

    for (auto s : samplers_sequence) {
        switch (s) {
            case 'k': tester.apply(llama_sampler_init_top_k(top_k)); break;
            case 'y': GGML_ABORT("typical test not implemented");
            case 'p': tester.apply(llama_sampler_init_top_p(top_p, 1)); break;
            case 'm': tester.apply(llama_sampler_init_min_p(min_p, 1)); break;
            case 't': GGML_ABORT("temperature test not implemented");
            default : GGML_ABORT("Unknown sampler");
        }

        tester.apply(llama_sampler_init_dist(0));

        auto & cur_p = tester.cur_p;

        const int size = cur_p.size;

        if (s == 'k') {
            const int expected_size = std::min(size, top_k);
            min_token_id = std::max(min_token_id, (llama_token)(n_vocab - top_k));

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(cur_p.data[0].id == max_token_id);
            GGML_ASSERT(cur_p.data[expected_size-1].id == min_token_id);
        } else if (s == 'p') {
            const int softmax_divisor = n_vocab * (n_vocab-1) / 2 - min_token_id * (min_token_id-1) / 2;
            const int softmax_numerator_target = ceilf(top_p * softmax_divisor);

                min_token_id  = n_vocab;
            int expected_size = 0;
            int cumsum        = 0;
            do { // do-while because always at least one token is sampled
                min_token_id--;
                expected_size++;

                cumsum += min_token_id;
            } while (cumsum < softmax_numerator_target);

            // token 0 has p == 0, need special consideration for cumsum because top_p immediately returns
            if (min_token_id == 1) {
                min_token_id--;
                expected_size += 1;
            }

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[0].id == max_token_id);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[expected_size-1].id == min_token_id);
        } else if (s == 'm') {
            int expected_size = ceilf((1.0f - min_p) * n_vocab);
            expected_size = std::max(expected_size, 1);
            expected_size = std::min(expected_size, size);

            min_token_id = floorf(min_p * n_vocab);
            min_token_id = std::max(min_token_id, 1);
            min_token_id = std::max(min_token_id, (llama_token)(n_vocab - size));
            min_token_id = std::min(min_token_id, (llama_token)(n_vocab - 1));

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[0].id == max_token_id);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[expected_size-1].id == min_token_id);
        } else {
            GGML_ABORT("fatal error");
        }
    }

    printf("Sampler queue %3s OK with n_vocab=%05zu top_k=%5d top_p=%f min_p=%f\n",
           samplers_sequence.c_str(), n_vocab, top_k, top_p, min_p);
}

static std::vector<llama_token_data> apply_top_k(std::vector<llama_token_data> cur, int32_t k) {
    llama_token_data_array arr = { cur.data(), cur.size(), -1, false };

    llama_sampler * smpl = llama_sampler_init_top_k(k);
    llama_sampler_apply(smpl, &arr);
    llama_sampler_free(smpl);

    return std::vector<llama_token_data>(arr.data, arr.data + arr.size);
}

static bool same_token_data(const std::vector<llama_token_data> & a, const std::vector<llama_token_data> & b) {
    return a.size() == b.size() && (a.empty() || memcmp(a.data(), b.data(), a.size()*sizeof(llama_token_data)) == 0);
}

// the top k of the logits that common_sampler_top_k_logits keeps must be the top k of all logits
static void test_top_k_logits(const std::vector<float> & logits, int32_t k, bool expect_ok, size_t n_keep = 0) {
    std::vector<llama_token_data> out;
    const bool ok = common_sampler_top_k_logits(logits.data(), (int32_t) logits.size(), k, out);
    if (ok != expect_ok) {
        fprintf(stderr, "top-k logits n=%zu k=%d: got %d, want %d\n", logits.size(), k, ok, expect_ok);
        GGML_ASSERT(false);
    }
    if (ok) {
        std::vector<llama_token_data> all(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) {
            all[i] = { (llama_token) i, logits[i], 0.0f };
        }
        GGML_ASSERT(same_token_data(apply_top_k(out, k), apply_top_k(all, k)));
        GGML_ASSERT(n_keep == 0 || out.size() == n_keep);
    }
}

static void test_top_k_logits() {
    std::mt19937 rng(42);

    for (int32_t n : { 200, 4096 }) {
        std::normal_distribution<float> nd(0.0f, 3.0f);
        std::vector<float> logits(n);

        for (int rep = 0; rep < 16; ++rep) {
            for (auto & l : logits) {
                l = nd(rng);
                if (rep % 2 == 1) {
                    l = std::round(4.0f*l)/4.0f; // many ties
                }
            }
            for (int32_t k : { 1, 2, 20, 40, 127, 128 }) {
                test_top_k_logits(logits, k, true);
            }
        }

        // ascending ids: every logit is kept
        for (int32_t i = 0; i < n; ++i) {
            logits[i] = 1e-3f*i;
        }
        test_top_k_logits(logits, 20, true, n);

        // all equal: no logit after the first k is kept
        std::fill(logits.begin(), logits.end(), 0.5f);
        test_top_k_logits(logits, 20, true, 20);

        // fewer than k finite logits
        std::fill(logits.begin(), logits.end(), -INFINITY);
        for (int32_t i = 1; i < 20; ++i) {
            logits[(i*7919) % n] = (float) i;
        }
        test_top_k_logits(logits, 20, true);
    }

    // descending ids: no logit after the first k is kept
    const int32_t n = 4096;
    std::vector<float> logits(n);
    for (int32_t i = 0; i < n; ++i) {
        logits[i] = -1.0f - (float) i;
    }
    test_top_k_logits(logits, 20, true, 20);

    // +0 and -0 are equal, the result keeps the sign
    {
        std::vector<float> l(logits);
        l[5]     =  0.0f;
        l[9]     = -0.0f;
        l[n - 1] =  0.0f;
        test_top_k_logits(l, 20, true);
    }

    // NaN in the first k logits or after them, in blocks with no other logit above the threshold
    for (int32_t at : { 0, 5, 19, 20, 1000, n - 1 }) {
        std::vector<float> l(logits);
        l[at] = std::numeric_limits<float>::quiet_NaN();
        test_top_k_logits(l, 20, false);
    }

    // arguments the helper does not take
    test_top_k_logits(logits, 0, false);
    test_top_k_logits(logits, 128, true);
    test_top_k_logits(logits, 129, false);
    test_top_k_logits({ 1.0f, 2.0f, 3.0f }, 3, false);
    test_top_k_logits({ 1.0f, 2.0f, 3.0f }, 4, false);
}

static void bench(llama_sampler * cnstr, const char * cnstr_name, const std::vector<llama_token_data> & data, int n_iter) {
    std::vector<llama_token_data> cur(data.size());
    std::copy(data.begin(), data.end(), cur.begin());
    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(cnstr, &cur_p);
    llama_sampler_reset(cnstr);
    const int64_t t_start = ggml_time_us();
    for (int i = 0; i < n_iter; i++) {
        std::copy(data.begin(), data.end(), cur.begin());
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(cnstr, &cur_p);
        llama_sampler_reset(cnstr);
    }
    const int64_t t_end = ggml_time_us();
    llama_sampler_free(cnstr);
    printf("%-43s: %8.3f us/iter\n", cnstr_name, (t_end - t_start) / (float)n_iter);
}

#define BENCH(__cnstr, __data, __n_iter) bench((__cnstr), #__cnstr, (__data), (__n_iter))

static void test_perf() {
    const int n_vocab = 1 << 17;

    std::vector<llama_token_data> data;

    data.reserve(n_vocab);
    for (int i = 0; i < n_vocab; i++) {
        const float logit = 2.0f*((double)(rand())/RAND_MAX - 0.5);
        data.emplace_back(llama_token_data{i, logit, 0.0f});
    }

    BENCH(llama_sampler_init_top_k  (40),                     data, 32);
    BENCH(llama_sampler_init_top_p  (0.8f, 1),                data, 32);
    BENCH(llama_sampler_init_min_p  (0.2f, 1),                data, 32);
    BENCH(llama_sampler_init_typical(0.5f, 1),                data, 32);
    BENCH(llama_sampler_init_xtc    (1.0f, 0.1f, 1, 1),       data, 32);
}

static void test_lane2_regressions() {
    // 1. Penalties: identity vs reordered cur_p, plus empty history no-op.
    {
        auto build_data = [](bool reverse_order) {
            std::vector<llama_token_data> v;
            for (int i = 0; i < 64; ++i) {
                const int id = reverse_order ? (63 - i) : i;
                v.push_back({ (llama_token) id, 0.5f * (id - 20), 0.0f });
            }
            return v;
        };
        auto d_id  = build_data(false);
        auto d_rev = build_data(true);
        llama_token_data_array a_id  = { d_id.data(),  d_id.size(),  -1, false };
        llama_token_data_array a_rev = { d_rev.data(), d_rev.size(), -1, false };

        llama_sampler * s_id  = llama_sampler_init_penalties(64, 16, 1.3f, 0.4f, 0.7f);
        llama_sampler * s_rev = llama_sampler_init_penalties(64, 16, 1.3f, 0.4f, 0.7f);
        a_id.sorted = true;
        llama_sampler_apply(s_id, &a_id);
        GGML_ASSERT(a_id.sorted == true); // empty token_count early-return

        const std::vector<llama_token> hist = { 0, 5, 5, 19, 40, 63, 70 };
        for (llama_token t : hist) {
            llama_sampler_accept(s_id, t);
            llama_sampler_accept(s_rev, t);
        }
        llama_sampler_apply(s_id, &a_id);
        llama_sampler_apply(s_rev, &a_rev);
        for (int i = 0; i < 64; ++i) {
            const float l_id  = d_id[i].logit;
            const float l_rev = d_rev[63 - i].logit;
            GGML_ASSERT(fabsf(l_id - l_rev) < 1e-6f);
        }
        llama_sampler_free(s_id);
        llama_sampler_free(s_rev);
    }

    // 2. DRY: identity vs reordered cur_p, single-token breaker, and empty match early-return.
    {
        auto build_data = [](bool reverse_order) {
            std::vector<llama_token_data> v;
            for (int i = 0; i < 32; ++i) {
                const int id = reverse_order ? (31 - i) : i;
                v.push_back({ (llama_token) id, 1.0f, 0.0f });
            }
            return v;
        };
        auto d_id  = build_data(false);
        auto d_rev = build_data(true);
        llama_token_data_array a_id  = { d_id.data(),  d_id.size(),  -1, true };
        llama_token_data_array a_rev = { d_rev.data(), d_rev.size(), -1, false };

        const std::vector<std::vector<llama_token>> breakers = { { 9 } };
        llama_sampler * s_id  = llama_sampler_init_dry_testing(2.0f, 1.5f, 2, 16, breakers);
        llama_sampler * s_rev = llama_sampler_init_dry_testing(2.0f, 1.5f, 2, 16, breakers);
        // No repeated tail -> dry_max_token_repeat empty -> early return keeps sorted flag.
        const std::vector<llama_token> no_rep = { 1, 2, 3, 4, 5 };
        for (llama_token t : no_rep) {
            llama_sampler_accept(s_id, t);
        }
        llama_sampler_apply(s_id, &a_id);
        GGML_ASSERT(a_id.sorted == true);
        llama_sampler_reset(s_id);

        const std::vector<llama_token> rep = { 3, 4, 7, 10, 3, 4, 9, 11, 3, 4 };
        for (llama_token t : rep) {
            llama_sampler_accept(s_id, t);
            llama_sampler_accept(s_rev, t);
        }
        llama_sampler_apply(s_id, &a_id);
        llama_sampler_apply(s_rev, &a_rev);
        for (int i = 0; i < 32; ++i) {
            GGML_ASSERT(fabsf(d_id[i].logit - d_rev[31 - i].logit) < 1e-6f);
        }
        GGML_ASSERT(d_id[7].logit < 1.0f);   // penalized repeat extension
        GGML_ASSERT(d_id[9].logit == 1.0f);  // single-token breaker exempt
        llama_sampler_free(s_id);
        llama_sampler_free(s_rev);
    }

    // 3. min_p edge cases: p >= 1, all -INF, all NaN, min_keep > 1 (< and >= matches).
    {
        std::vector<llama_token_data> d_inf(16);
        for (int i = 0; i < 16; ++i) {
            d_inf[i] = { i, -INFINITY, 0.0f };
        }
        llama_token_data_array a_inf = { d_inf.data(), d_inf.size(), -1, false };
        llama_sampler * s_mp = llama_sampler_init_min_p(0.2f, 3);
        llama_sampler_apply(s_mp, &a_inf);
        GGML_ASSERT(a_inf.size == 3);

        std::vector<llama_token_data> d_nan(16);
        for (int i = 0; i < 16; ++i) {
            d_nan[i] = { i, NAN, 0.0f };
        }
        llama_token_data_array a_nan = { d_nan.data(), d_nan.size(), -1, false };
        llama_sampler_apply(s_mp, &a_nan);
        GGML_ASSERT(a_nan.size == 3);

        // Only 1 token matches min_p = 0.9, but min_keep = 3 must return top 3 descending.
        std::vector<llama_token_data> d_mk = {
            { 0, 1.0f, 0.0f }, { 1, 5.0f, 0.0f }, { 2, 10.0f, 0.0f },
            { 3, 2.0f, 0.0f }, { 4, 8.0f, 0.0f },
        };
        llama_token_data_array a_mk = { d_mk.data(), d_mk.size(), -1, false };
        llama_sampler * s_mp_hi = llama_sampler_init_min_p(0.9f, 3);
        llama_sampler_apply(s_mp_hi, &a_mk);
        GGML_ASSERT(a_mk.size == 3);
        GGML_ASSERT(a_mk.data[0].id == 2 && a_mk.data[1].id == 4 && a_mk.data[2].id == 1);

        // p > 1.0 with min_keep = 2 returns top 2 descending.
        std::vector<llama_token_data> d_gt1 = {
            { 0, 1.0f, 0.0f }, { 1, 9.0f, 0.0f }, { 2, 3.0f, 0.0f }, { 3, 7.0f, 0.0f },
        };
        llama_token_data_array a_gt1 = { d_gt1.data(), d_gt1.size(), -1, false };
        llama_sampler * s_mp_gt1 = llama_sampler_init_min_p(1.5f, 2);
        llama_sampler_apply(s_mp_gt1, &a_gt1);
        GGML_ASSERT(a_gt1.size == 2);
        GGML_ASSERT(a_gt1.data[0].id == 1 && a_gt1.data[1].id == 3);

        // p == 1.0 with min_keep = 1 compacts in-place keeping all max-logit ties.
        std::vector<llama_token_data> d_eq1 = {
            { 0, 2.0f, 0.0f }, { 1, 6.0f, 0.0f }, { 2, 4.0f, 0.0f }, { 3, 6.0f, 0.0f },
        };
        llama_token_data_array a_eq1 = { d_eq1.data(), d_eq1.size(), -1, false };
        llama_sampler * s_mp_eq1 = llama_sampler_init_min_p(1.0f, 1);
        llama_sampler_apply(s_mp_eq1, &a_eq1);
        GGML_ASSERT(a_eq1.size == 2);
        GGML_ASSERT(a_eq1.data[0].id == 1 && a_eq1.data[1].id == 3);

        llama_sampler_free(s_mp);
        llama_sampler_free(s_mp_hi);
        llama_sampler_free(s_mp_gt1);
        llama_sampler_free(s_mp_eq1);
    }

    // 4. High-logit partial_sort ([+15..+45]) and multi-chunk lazy top_p (> 256).
    {
        const int n = 1500;
        std::vector<llama_token_data> d_hi(n);
        for (int i = 0; i < n; ++i) {
            const float l = 15.0f + 30.0f * (float) ((i * 37) % n) / (float) n;
            d_hi[i] = { i, l, 0.0f };
        }
        auto d_copy = d_hi;
        llama_token_data_array a_k = { d_copy.data(), d_copy.size(), -1, false };
        llama_sampler * s_k = llama_sampler_init_top_k(200);
        llama_sampler_apply(s_k, &a_k);
        GGML_ASSERT(a_k.size == 200 && a_k.sorted);
        std::sort(d_hi.begin(), d_hi.end(), [](const llama_token_data & a, const llama_token_data & b) {
            return a.logit > b.logit;
        });
        for (int i = 0; i < 200; ++i) {
            GGML_ASSERT(a_k.data[i].id == d_hi[i].id);
        }
        llama_sampler_free(s_k);

        // Uniform-ish logits force top_p to expand past 256 -> 1024 and keep populated .p values.
        std::vector<llama_token_data> d_tp(1200);
        for (int i = 0; i < 1200; ++i) {
            d_tp[i] = { i, 30.0f + 0.0001f * (float) ((i * 17) % 1200), 0.0f };
        }
        llama_token_data_array a_tp = { d_tp.data(), d_tp.size(), -1, false };
        llama_sampler * s_tp = llama_sampler_init_top_p(0.5f, 1);
        llama_sampler_apply(s_tp, &a_tp);
        GGML_ASSERT(a_tp.sorted && a_tp.size == 583);
        float sum_p = 0.0f;
        for (size_t i = 0; i < a_tp.size; ++i) {
            GGML_ASSERT(std::isfinite(a_tp.data[i].p) && a_tp.data[i].p > 0.0f);
            if (i > 0) {
                GGML_ASSERT(a_tp.data[i - 1].logit >= a_tp.data[i].logit);
            }
            sum_p += a_tp.data[i].p;
        }
        GGML_ASSERT(sum_p >= 0.5f);
        llama_sampler_free(s_tp);
    }

    // 5. typical with -INF logits must not produce NaN.
    {
        std::vector<llama_token_data> d_typ = {
            { 0, -INFINITY, 0.0f }, { 1, 2.0f, 0.0f }, { 2, 2.0f, 0.0f },
            { 3, -INFINITY, 0.0f }, { 4, 2.0f, 0.0f },
        };
        llama_token_data_array a_typ = { d_typ.data(), d_typ.size(), -1, false };
        llama_sampler * s_typ = llama_sampler_init_typical(0.6f, 1);
        llama_sampler_apply(s_typ, &a_typ);
        GGML_ASSERT(a_typ.size >= 1 && a_typ.size <= 3);
        for (size_t i = 0; i < a_typ.size; ++i) {
            GGML_ASSERT(std::isfinite(a_typ.data[i].p) && a_typ.data[i].p > 0.0f);
            GGML_ASSERT(std::isfinite(a_typ.data[i].logit));
        }
        llama_sampler_free(s_typ);
    }

    // 6. xtc compacts in-place without advancing cur_p->data.
    {
        std::vector<llama_token_data> d_xtc = {
            { 0, logf(0.4f), 0.0f }, { 1, logf(0.3f), 0.0f },
            { 2, logf(0.2f), 0.0f }, { 3, logf(0.1f), 0.0f },
        };
        llama_token_data * orig_ptr = d_xtc.data();
        llama_token_data_array a_xtc = { orig_ptr, d_xtc.size(), -1, false };
        llama_sampler * s_xtc = llama_sampler_init_xtc(1.0f, 0.19f, 1, 42);
        llama_sampler_apply(s_xtc, &a_xtc);
        GGML_ASSERT(a_xtc.data == orig_ptr);
        GGML_ASSERT(a_xtc.size == 2);
        GGML_ASSERT(a_xtc.data[0].id == 2 && a_xtc.data[1].id == 3);
        llama_sampler_free(s_xtc);
    }

    // 7. temp_ext with delta > 0 on unsorted input yields normalized probabilities.
    {
        std::vector<llama_token_data> d_te = {
            { 0, 1.0f, 0.0f }, { 1, 5.0f, 0.0f }, { 2, 2.0f, 0.0f }, { 3, 0.5f, 0.0f },
        };
        llama_token_data_array a_te = { d_te.data(), d_te.size(), -1, false };
        llama_sampler * s_te = llama_sampler_init_temp_ext(0.8f, 0.4f, 1.0f);
        llama_sampler_apply(s_te, &a_te);
        float p_sum = 0.0f;
        for (size_t i = 0; i < a_te.size; ++i) {
            GGML_ASSERT(std::isfinite(a_te.data[i].p) && a_te.data[i].p > 0.0f);
            p_sum += a_te.data[i].p;
        }
        GGML_ASSERT(fabsf(p_sum - 1.0f) < 1e-5f);
        GGML_ASSERT(a_te.data[1].p > a_te.data[2].p && a_te.data[2].p > a_te.data[0].p);
        llama_sampler_free(s_te);
    }
}

int main(void) {
    ggml_time_init();

    test_dist_singleton_rng();
    test_partial_sort_bucket0_tail_boundary();
    test_lane2_regressions();

    test_temp({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f);
    test_temp({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.0f);

    test_temp_ext({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f, 0.0f, 1.0f);
    test_temp_ext({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.0f, 0.0f, 1.0f);

    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {1.0f}, 1);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.44444f, 0.33333f, 0.22222f}, 3);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f, 0.3f, 0.2f, 0.1f}, 4);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 0);

    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {1.0f}, 0);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.571429f, 0.428571f}, 0.7f);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.44444f, 0.33333f, 0.22222f}, 0.8f);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f);

    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f/1.0f, 0.2f/1.0f, 0.3f/1.0f, 0.4f/1.0f}, 0.00f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f/1.0f, 0.2f/1.0f, 0.3f/1.0f, 0.4f/1.0f}, 0.24f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.2f/0.9f, 0.3f/0.9f, 0.4f/0.9f},            0.26f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.2f/0.9f, 0.3f/0.9f, 0.4f/0.9f},            0.49f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.3f/0.7f, 0.4f/0.7f},                       0.51f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.3f/0.7f, 0.4f/0.7f},                       0.74f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  0.76f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  1.00f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  1.05f);

    printf("XTC should:\n");
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.1f},                                0.99f, 0.09f);
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.2f, 0.1f},                          0.99f, 0.19f);
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.3f, 0.2f, 0.1f},                    0.99f, 0.29f);

    printf("XTC should not:\n");
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.4f, 0.3f, 0.2f, 0.1f},              0.99f, 0.39f);

    test_typical({0.97f, 0.01f, 0.01f, 0.01f}, {0.97f},            0.5f);
    test_typical({0.4f, 0.2f, 0.2f, 0.2f},     {0.2f, 0.2f, 0.2f}, 0.5f);

    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0}, {0, 0.25f, 0.25f, 0.25f, 0.25f},   50.0f, 0.0f, 0.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2}, {0, 0, 0, 0.5f, 0.5f},       50.0f, 0.0f, 0.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, {0, 0, 0, 0.5f, 0.5f}, 50.0f, 0.0f, 0.0f);

    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0},             {0.000011f, 0.249997f, 0.249997f, 0.249997f, 0.249997f}, 1.0f, 5.0f, 5.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2},       {0.000023f, 0.000023f, 0.000023f, 0.499966f, 0.499966f}, 1.0f, 5.0f, 5.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, {0.000000f, 0.000023f, 0.000023f, 0.499977f, 0.499977f}, 1.0f, 5.0f, 5.0f);


    test_dry({0.25f, 0.25f, 0.25f, 0.25f}, {0, 1}, {0.25f, 0.25f, 0.25f, 0.25f}, 1.0f, 1.1f, 2, 4, {});
    test_dry({0.25f, 0.25f, 0.25f, 0.25f}, {0, 1, 2, 0, 1}, {0.296923f, 0.296923f, 0.109232f, 0.296923f}, 1.0f, 1.1f, 2, 5, {});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 3, 4, 0, 1}, {0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, 1.0f, 1.1f, 2, 6, {{3}});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 1}, {0.241818f, 0.241818f, 0.032727f, 0.241818f, 0.241818f}, 2.0f, 1.1f, 2, 5, {});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 3, 4, 0, 1}, {0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, 1.0f, 1.1f, 4, 7, {});

    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.428571f, 0.571429f}, 1.00f);
    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 0.00f); // top_n_sigma == 0 now represents a no-op rather than greedy decoding as of PR#13345
    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 3.00f);

    test_sampler_queue(10000, "k", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "k",     1, 1.0f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.0f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0f, 1e-12);

    test_sampler_queue(10000, "k",   100, 1.0000f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.0003f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.8000f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0000f, 9997.9f/9999.0f);
    test_sampler_queue(10000, "m", 10000, 1.0000f, 0.1f);

    test_sampler_queue(10000, "kp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "km", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mp", 100, 0.8f, 9997.9f/9999.0f);
    test_sampler_queue(10000, "mp", 100, 0.8f, 0.1f);

    test_sampler_queue(10000, "kpm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "kmp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pkm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pmk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mkp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mpk", 100, 0.8f, 0.1f);

    test_top_k_logits();

    printf("OK\n");

    test_perf();

    return 0;
}
