// Focused unit test for KV-11 (SANDRUNE_TARGET_VOCAB_LIMIT).
// Validates:
//   1. Strict fail-closed parsing of SANDRUNE_TARGET_VOCAB_LIMIT values.
//   2. Zero-copy ggml_view_2d slicing of the target lm_head weight matches full
//      matmul on active rows [0, M) for single-token and batched outputs.
//   3. Tail padding with -INFINITY keeps excluded rows masked even after
//      post-head softcapping and even when all active logits are negative.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-graph.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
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

void test_parse_target_vocab_cap() {
    bool invalid = false;

    // Default OFF when unset, empty, or blank.
    CHECK(llm_graph_context::parse_target_vocab_cap(nullptr, 151936, &invalid) == 0);
    CHECK(!invalid);
    CHECK(llm_graph_context::parse_target_vocab_cap("", 151936, &invalid) == 0);
    CHECK(!invalid);
    CHECK(llm_graph_context::parse_target_vocab_cap("   \t ", 151936, &invalid) == 0);
    CHECK(!invalid);

    // Invalid / non-numeric / signed / trailing-garbage / overflow cases fail closed.
    const char * bad_inputs[] = {
        "0",
        "-1",
        "-1024",
        "+1024",
        "1023",
        "512",
        "abc",
        "32768abc",
        "1024.5",
        "0x8000",
        "99999999999999999999999999",
    };
    for (const char * raw : bad_inputs) {
        invalid = false;
        const int64_t cap = llm_graph_context::parse_target_vocab_cap(raw, 151936, &invalid);
        CHECK(cap == 0);
        CHECK(invalid);
    }

    // Must be strictly less than n_vocab.
    CHECK(llm_graph_context::parse_target_vocab_cap("1024", 1024, &invalid) == 0);
    CHECK(invalid);
    CHECK(llm_graph_context::parse_target_vocab_cap("151936", 151936, &invalid) == 0);
    CHECK(invalid);
    CHECK(llm_graph_context::parse_target_vocab_cap("151937", 151936, &invalid) == 0);
    CHECK(invalid);

    // Valid values inside [1024, n_vocab).
    CHECK(llm_graph_context::parse_target_vocab_cap("1024", 1025, &invalid) == 1024);
    CHECK(!invalid);
    CHECK(llm_graph_context::parse_target_vocab_cap("32768", 151936, &invalid) == 32768);
    CHECK(!invalid);
    CHECK(llm_graph_context::parse_target_vocab_cap(" 65536 ", 151936, &invalid) == 65536);
    CHECK(!invalid);
}

void test_sliced_lm_head_and_pad_cpu() {
    constexpr int64_t n_embd   = 16;
    constexpr int64_t n_vocab  = 1200;
    constexpr int64_t cap      = 1024;
    constexpr int64_t n_out    = 3;
    constexpr float   softcap  = 30.0f;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> w_data((size_t) n_embd * (size_t) n_vocab);
    for (float & v : w_data) {
        v = dist(rng);
    }
    // Force row 0..cap-1 outputs to be strongly negative for row 0 test below.
    std::vector<float> x_data((size_t) n_embd * (size_t) n_out);
    for (float & v : x_data) {
        v = dist(rng);
    }
    // Make token 0's input produce strongly negative dot products on active rows
    // by setting active weights row-wise? Instead just verify exact match against
    // full matmul + softcap, and separately check negative-active argmax below.

    ggml_init_params params = {
        /*.mem_size   =*/ 64 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);
    if (ctx == nullptr) {
        return;
    }

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_out);
    std::memcpy(w->data, w_data.data(), w_data.size() * sizeof(float));
    std::memcpy(x->data, x_data.data(), x_data.size() * sizeof(float));

    // Full reference path with softcap.
    ggml_tensor * ref_mm = ggml_mul_mat(ctx, w, x);
    ggml_tensor * ref_sc = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, ref_mm, 1.0f / softcap)), softcap);

    // Sliced zero-copy path matching build_lora_mm + softcap + pad_target_logits.
    ggml_tensor * w_view = ggml_view_2d(ctx, w, w->ne[0], cap, w->nb[1], 0);
    CHECK(w_view->data == w->data);
    CHECK(ggml_is_contiguous(w_view));
    CHECK(w_view->ne[0] == n_embd);
    CHECK(w_view->ne[1] == cap);

    ggml_tensor * cap_mm = ggml_mul_mat(ctx, w_view, x);
    ggml_tensor * cap_sc = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cap_mm, 1.0f / softcap)), softcap);
    ggml_tensor * tail   = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_vocab - cap, cap_sc->ne[1], cap_sc->ne[2], cap_sc->ne[3]), -INFINITY);
    ggml_tensor * padded = ggml_concat(ctx, cap_sc, tail, 0);

    CHECK(padded->ne[0] == n_vocab);
    CHECK(padded->ne[1] == n_out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ref_sc);
    ggml_build_forward_expand(gf, padded);

    const ggml_status st = ggml_graph_compute_with_ctx(ctx, gf, 1);
    CHECK(st == GGML_STATUS_SUCCESS);

    const float * ref_ptr = (const float *) ref_sc->data;
    const float * pad_ptr = (const float *) padded->data;

    for (int64_t r = 0; r < n_out; ++r) {
        double max_logit = -std::numeric_limits<double>::infinity();
        for (int64_t i = 0; i < cap; ++i) {
            const float a = ref_ptr[r * n_vocab + i];
            const float b = pad_ptr[r * n_vocab + i];
            CHECK(std::fabs(a - b) <= 1e-5f);
            if ((double) b > max_logit) {
                max_logit = (double) b;
            }
        }
        for (int64_t i = cap; i < n_vocab; ++i) {
            const float v = pad_ptr[r * n_vocab + i];
            CHECK(std::isinf(v) && v < 0.0f);
            const double p = std::exp((double) v - max_logit);
            CHECK(p == 0.0);
        }
        // Check softmax argmax is strictly inside [0, cap).
        int64_t best_idx = -1;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < n_vocab; ++i) {
            const float v = pad_ptr[r * n_vocab + i];
            if (v > best_val) {
                best_val = v;
                best_idx = i;
            }
        }
        CHECK(best_idx >= 0 && best_idx < cap);
    }

    ggml_free(ctx);
}

void test_negative_active_logits_beat_masked_tail() {
    constexpr int64_t n_vocab = 1200;
    constexpr int64_t cap     = 1024;

    ggml_init_params params = {
        /*.mem_size   =*/ 8 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);
    if (ctx == nullptr) {
        return;
    }

    ggml_tensor * active = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cap, 1);
    float * active_ptr = (float *) active->data;
    for (int64_t i = 0; i < cap; ++i) {
        active_ptr[i] = -200.0f - (float) i;
    }
    active_ptr[777] = -150.0f;

    ggml_tensor * tail   = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_vocab - cap, 1, 1, 1), -INFINITY);
    ggml_tensor * padded = ggml_concat(ctx, active, tail, 0);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, padded);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS);

    const float * out = (const float *) padded->data;
    int64_t best_idx = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < n_vocab; ++i) {
        if (out[i] > best_val) {
            best_val = out[i];
            best_idx = i;
        }
    }
    CHECK(best_idx == 777);
    for (int64_t i = cap; i < n_vocab; ++i) {
        CHECK(std::isinf(out[i]) && out[i] < 0.0f);
    }

    ggml_free(ctx);
}

void test_special_tail_slab_preserved() {
    // Verify 3-segment layout: [0, cap) active head | [cap, tail_start) -INF gap | [tail_start, n_vocab) EOG/control tail.
    constexpr int64_t n_embd     = 16;
    constexpr int64_t n_vocab    = 1500;
    constexpr int64_t cap        = 1024;
    constexpr int64_t tail_start = 1480;
    constexpr int64_t n_tail     = n_vocab - tail_start;

    ggml_init_params params = {
        /*.mem_size   =*/ 16 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);
    if (ctx == nullptr) {
        return;
    }

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_vocab);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);

    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    float * wp = (float *) w->data;
    float * xp = (float *) x->data;
    for (int64_t i = 0; i < n_embd * n_vocab; ++i) {
        wp[i] = dist(rng);
    }
    for (int64_t i = 0; i < n_embd; ++i) {
        xp[i] = dist(rng);
    }
    // Make EOG token at tail_start + 5 the clear winner so we verify special tail beats head & gap.
    for (int64_t j = 0; j < n_embd; ++j) {
        wp[(tail_start + 5) * n_embd + j] = xp[j] * 50.0f;
    }

    ggml_tensor * full_logits = ggml_mul_mat(ctx, w, x);
    ggml_tensor * w_head = ggml_view_2d(ctx, w, w->ne[0], cap, w->nb[1], 0);
    ggml_tensor * w_tail = ggml_view_2d(ctx, w, w->ne[0], n_tail, w->nb[1], (size_t) tail_start * w->nb[1]);
    ggml_tensor * head_logits = ggml_mul_mat(ctx, w_head, x);
    ggml_tensor * tail_logits = ggml_mul_mat(ctx, w_tail, x);
    ggml_tensor * gap = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tail_start - cap, 1, 1, 1), -INFINITY);
    ggml_tensor * stitched = ggml_concat(ctx, ggml_concat(ctx, head_logits, gap, 0), tail_logits, 0);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, full_logits);
    ggml_build_forward_expand(gf, stitched);
    CHECK(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS);

    const float * ref = (const float *) full_logits->data;
    const float * got = (const float *) stitched->data;
    for (int64_t i = 0; i < cap; ++i) {
        CHECK(std::fabs(got[i] - ref[i]) < 1e-4f);
    }
    for (int64_t i = cap; i < tail_start; ++i) {
        CHECK(std::isinf(got[i]) && got[i] < 0.0f);
    }
    for (int64_t i = tail_start; i < n_vocab; ++i) {
        CHECK(std::fabs(got[i] - ref[i]) < 1e-4f);
    }
    int64_t best_idx = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < n_vocab; ++i) {
        if (got[i] > best_val) {
            best_val = got[i];
            best_idx = i;
        }
    }
    CHECK(best_idx == tail_start + 5);

    ggml_free(ctx);
}

} // namespace

int main() {
    test_parse_target_vocab_cap();
    test_sliced_lm_head_and_pad_cpu();
    test_negative_active_logits_beat_masked_tail();
    test_special_tail_slab_preserved();

    if (g_failures != 0) {
        std::fprintf(stderr, "test-target-vocab-limit: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-target-vocab-limit: ALL CHECKS PASSED\n");
    return 0;
}
