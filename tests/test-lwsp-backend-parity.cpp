// Cross-backend LWSP numerical parity oracle for SandRunes ggml (CPU vs GPU).
//
// Guards four real hardware findings:
//   1. F32 x F32 looped residual block with GGML_PREC_F32 accumulator (and
//      src[1] GGML_PREC_F32 where the GPU backend supports it) must stay
//      accurate (< 1e-4) and match early-stop fixed-point loop count (regression
//      guard for RADV dot2 and Metal half-input truncation).
//   2. F16-weight bounded bipolar looped block (LWSP-1 contract) must match
//      CPU vs GPU argmax exactly with zero NaN/Inf.
//   3. Q8_0 matmul with mixed-scale activations (18.0 + 0.5 in one 32-block)
//      must preserve FP32 accuracy (< 0.05) on int-dot GPUs when src1 precision
//      is pinned via ggml_prec_set_src(node, GGML_PREC_F16, 1).
//   4. Single F32 x F32 matmul with src[1] pinned to GGML_PREC_F32 must preserve
//      full FP32 precision (< 1e-5) on backends that support it (e.g. Metal
//      _prec_f32 kernels).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void check_true(bool cond, const char * msg, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::cerr << "[FAIL] test-lwsp-backend-parity.cpp:" << line << ": " << msg << "\n";
    }
}

#define CHECK_MSG(cond, msg) check_true((cond), (msg), __LINE__)

struct BackendPair {
    ggml_backend_t cpu = nullptr;
    std::string    cpu_name;
    ggml_backend_t gpu = nullptr;
    std::string    gpu_name;
};

static bool dev_supports_f32_mul_mat(ggml_backend_dev_t dev) {
    const size_t meta_mem = ggml_tensor_overhead() * 8u + 4096u;
    ggml_context * ctx = ggml_init({ meta_mem, nullptr, /*no_alloc=*/true });
    if (!ctx) {
        return false;
    }
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 32);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 32);
    ggml_tensor * mm = ggml_mul_mat(ctx, a, b);
    ggml_prec_set_acc(mm, GGML_PREC_F32);
    const bool ok = ggml_backend_dev_supports_op(dev, mm);
    ggml_free(ctx);
    return ok;
}

BackendPair open_backends() {
    BackendPair bp;
    bp.cpu = ggml_backend_cpu_init();
    if (bp.cpu) {
        ggml_backend_cpu_set_n_threads(bp.cpu, 2);
        ggml_backend_dev_t dev = ggml_backend_get_device(bp.cpu);
        bp.cpu_name = dev ? ggml_backend_dev_description(dev) : ggml_backend_name(bp.cpu);
    }
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type dtype = ggml_backend_dev_type(dev);
        if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            if (!dev_supports_f32_mul_mat(dev)) {
                std::cout << "[open_backends] skipping GPU without F32 MUL_MAT support: "
                          << ggml_backend_dev_description(dev) << "\n";
                continue;
            }
            ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
            if (b) {
                bp.gpu = b;
                bp.gpu_name = ggml_backend_dev_description(dev);
                break;
            }
        }
    }
    return bp;
}

void close_backends(BackendPair & bp) {
    if (bp.gpu) ggml_backend_free(bp.gpu);
    if (bp.cpu) ggml_backend_free(bp.cpu);
    bp.gpu = nullptr;
    bp.cpu = nullptr;
}

static bool has_non_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) return true;
    }
    return false;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

struct LoopRunResult {
    std::vector<float> state;
    std::vector<float> logits;
    int                loops_run = 0;
};

// Build and execute a normless looped attention + ReLU-MLP residual block on one backend.
LoopRunResult run_looped_block(
        ggml_backend_t               backend,
        ggml_backend_t               cpu_fallback,
        ggml_type                    weight_type,
        bool                         pin_f32_prec,
        int                          d_model,
        int                          n_tok,
        int                          max_loops,
        bool                         early_stop,
        float                        early_stop_eps,
        const std::vector<float> &   h_init,
        const std::vector<float> &   wq_f,
        const std::vector<float> &   wk_f,
        const std::vector<float> &   wv_f,
        const std::vector<float> &   wo_f,
        const std::vector<float> &   w1_f,
        const std::vector<float> &   b1_f,
        const std::vector<float> &   w2_f,
        const std::vector<float> &   b2_f) {
    LoopRunResult out;
    const size_t n_w_elems = static_cast<size_t>(d_model) * static_cast<size_t>(d_model);
    const size_t meta_mem = ggml_tensor_overhead() * 64u + 1024u * 1024u;
    ggml_context * wctx = ggml_init({ meta_mem, nullptr, /*no_alloc=*/true });
    ggml_tensor * Wq = ggml_new_tensor_2d(wctx, weight_type, d_model, d_model);
    ggml_tensor * Wk = ggml_new_tensor_2d(wctx, weight_type, d_model, d_model);
    ggml_tensor * Wv = ggml_new_tensor_2d(wctx, weight_type, d_model, d_model);
    ggml_tensor * Wo = ggml_new_tensor_2d(wctx, weight_type, d_model, d_model);
    ggml_tensor * W1 = ggml_new_tensor_2d(wctx, weight_type, d_model, d_model);
    ggml_tensor * W2 = ggml_new_tensor_2d(wctx, weight_type, d_model, d_model);
    ggml_tensor * b1 = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, d_model);
    ggml_tensor * b2 = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, d_model);

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    auto upload_mat = [&](ggml_tensor * t, const std::vector<float> & src) {
        if (weight_type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, src.data(), 0, n_w_elems * sizeof(float));
        } else if (weight_type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> tmp(n_w_elems);
            ggml_fp32_to_fp16_row(src.data(), tmp.data(), static_cast<int64_t>(n_w_elems));
            ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size() * sizeof(ggml_fp16_t));
        } else {
            const size_t nbytes = ggml_nbytes(t);
            std::vector<uint8_t> tmp(nbytes);
            ggml_quantize_chunk(weight_type, src.data(), tmp.data(), 0, d_model, d_model, nullptr);
            ggml_backend_tensor_set(t, tmp.data(), 0, nbytes);
        }
    };
    upload_mat(Wq, wq_f);
    upload_mat(Wk, wk_f);
    upload_mat(Wv, wv_f);
    upload_mat(Wo, wo_f);
    upload_mat(W1, w1_f);
    upload_mat(W2, w2_f);
    ggml_backend_tensor_set(b1, b1_f.data(), 0, b1_f.size() * sizeof(float));
    ggml_backend_tensor_set(b2, b2_f.data(), 0, b2_f.size() * sizeof(float));

    std::vector<ggml_backend_t> backends;
    backends.push_back(backend);
    if (backend != cpu_fallback) {
        backends.push_back(cpu_fallback);
    }
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends.data(), nullptr, static_cast<int>(backends.size()), 512, false, true);

    size_t gmem = ggml_tensor_overhead() * 128u + ggml_graph_overhead_custom(256, false);
    ggml_context * gctx = ggml_init({ gmem, nullptr, /*no_alloc=*/true });
    ggml_cgraph * g = ggml_new_graph_custom(gctx, 256, false);

    ggml_tensor * h_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, d_model, n_tok);
    ggml_set_input(h_in);
    ggml_tensor * Q = ggml_mul_mat(gctx, Wq, h_in);
    ggml_tensor * K = ggml_mul_mat(gctx, Wk, h_in);
    ggml_tensor * V = ggml_mul_mat(gctx, Wv, h_in);
    ggml_tensor * S = ggml_mul_mat(gctx, K, Q);
    ggml_tensor * P = ggml_soft_max_ext(gctx, S, nullptr, 1.0f / std::sqrt(static_cast<float>(d_model)), 0.0f);
    ggml_tensor * Vt = ggml_cont(gctx, ggml_transpose(gctx, V));
    ggml_tensor * O = ggml_mul_mat(gctx, Vt, P);
    ggml_tensor * ao = ggml_mul_mat(gctx, Wo, O);
    ggml_tensor * h1 = ggml_add(gctx, h_in, ao);
    ggml_tensor * z1 = ggml_add(gctx, ggml_mul_mat(gctx, W1, h1), b1);
    ggml_tensor * a1 = ggml_relu(gctx, z1);
    ggml_tensor * z2 = ggml_add(gctx, ggml_mul_mat(gctx, W2, a1), b2);
    ggml_tensor * h_out = ggml_add(gctx, h1, z2);
    ggml_set_output(h_out);
    ggml_build_forward_expand(g, h_out);

    if (pin_f32_prec) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            ggml_tensor * node = ggml_graph_node(g, i);
            if (node->op == GGML_OP_MUL_MAT) {
                CHECK_MSG(ggml_prec_set_acc(node, GGML_PREC_F32), "pin F32 accumulator");
                // Metal checks src[1] precision to select _prec_f32 kernels instead of half inputs;
                // Vulkan, Ampere+ CUDA, and HIP decline src[1]=F32, so revert if unsupported.
                if (ggml_prec_set_src(node, GGML_PREC_F32, 1) && dev &&
                        !ggml_backend_dev_supports_op(dev, node)) {
                    CHECK_MSG(ggml_prec_set_src(node, GGML_PREC_UNDEFINED, 1), "revert unsupported src1 F32 pin");
                }
            }
        }
    }

    if (!ggml_backend_sched_alloc_graph(sched, g)) {
        std::cerr << "[FAIL] ggml_backend_sched_alloc_graph failed\n";
        ++g_failed;
        ggml_free(gctx);
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return out;
    }

    if (backend != cpu_fallback) {
        int cpu_fallback_ops = 0;
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            ggml_tensor * node = ggml_graph_node(g, i);
            if (ggml_backend_sched_get_tensor_backend(sched, node) == cpu_fallback) {
                ++cpu_fallback_ops;
            }
        }
        CHECK_MSG(cpu_fallback_ops == 0, "GPU looped graph must have 0 CPU fallback ops");
    }

    std::vector<float> h_cur = h_init;
    std::vector<float> h_nxt(h_init.size(), 0.0f);
    for (int t = 0; t < max_loops; ++t) {
        out.loops_run = t + 1;
        ggml_backend_tensor_set(h_in, h_cur.data(), 0, h_cur.size() * sizeof(float));
        ggml_status st = ggml_backend_sched_graph_compute(sched, g);
        CHECK_MSG(st == GGML_STATUS_SUCCESS, "step graph compute succeeded");
        ggml_backend_tensor_get(h_out, h_nxt.data(), 0, h_nxt.size() * sizeof(float));
        if (early_stop) {
            float d = max_abs_diff(h_nxt, h_cur);
            if (d <= early_stop_eps) {
                h_cur.swap(h_nxt);
                break;
            }
        }
        h_cur.swap(h_nxt);
    }

    out.state = h_cur;
    out.logits = h_cur;

    ggml_backend_sched_free(sched);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return out;
}

void test_lwsp_f32_prec_f32_loop_fixed_point(const BackendPair & bp) {
    // Non-dyadic F32 values (>= 1/1024 drift if truncated to FP16 in shared memory).
    const int d_model = 32;
    const int n_tok = 32;
    const int max_loops = 24;
    const size_t nw = static_cast<size_t>(d_model) * d_model;
    std::vector<float> wq(nw, 0.0f), wk(nw, 0.0f), wv(nw, 0.0f), wo(nw, 0.0f), w1(nw, 0.0f), w2(nw, 0.0f);
    std::vector<float> b1(d_model, 0.0f), b2(d_model, 0.0f);
    std::vector<float> h_init(static_cast<size_t>(d_model) * n_tok, 0.0f);

    for (int i = 0; i < d_model; ++i) {
        wq[i * d_model + i] = 0.33333334f;
        wk[i * d_model + i] = 0.33333334f;
        wv[i * d_model + i] = 0.05012345f;
        wo[i * d_model + i] = -0.10037123f;
        w1[i * d_model + i] = (i % 2 == 0) ? 0.5012345f : -0.5012345f;
        w2[i * d_model + i] = 0.1257319f;
        // Include a deliberate near-threshold offset + large scalar channel (>16) that
        // magnifies FP16 rounding (ulp at 18.0 in FP16 is 1/64 = 0.015625!).
        if (i == 0) {
            b1[i] = 18.001234f;
            b2[i] = -0.501234f;
        } else {
            b1[i] = -0.0012345f * static_cast<float>(i);
            b2[i] = 0.000713f * static_cast<float>(i);
        }
    }
    // Add off-diagonal couplings so full matrix multiply (not just diagonal) is exercised.
    for (int r = 0; r < d_model; ++r) {
        for (int c = 0; c < d_model; ++c) {
            const float pat = static_cast<float>(((r * 7 + c * 13) % 11) - 5) * 0.00113f;
            wq[r * d_model + c] += pat;
            wk[r * d_model + c] += pat * 0.9f;
            w1[r * d_model + c] += pat * 0.5f;
        }
    }
    for (int t = 0; t < n_tok; ++t) {
        for (int d = 0; d < d_model; ++d) {
            h_init[t * d_model + d] = (d == 0)
                ? 18.001234f
                : ((d == 3) ? (0.5f + 0.00123f * static_cast<float>(t % 5)) : (((t + d) % 2 == 0) ? 0.25f : -0.25f));
        }
    }

    auto cpu_res = run_looped_block(bp.cpu, bp.cpu, GGML_TYPE_F32, true, d_model, n_tok, max_loops, false, 0.0f,
                                    h_init, wq, wk, wv, wo, w1, b1, w2, b2);
    CHECK_MSG(!has_non_finite(cpu_res.state), "F32 CPU state finite");

    if (bp.gpu) {
        auto gpu_res = run_looped_block(bp.gpu, bp.cpu, GGML_TYPE_F32, true, d_model, n_tok, max_loops, false, 0.0f,
                                        h_init, wq, wk, wv, wo, w1, b1, w2, b2);
        CHECK_MSG(!has_non_finite(gpu_res.state), "F32 GPU state finite");
        const float diff = max_abs_diff(cpu_res.state, gpu_res.state);
        std::cout << "[test_lwsp_f32_prec_f32_loop_fixed_point] cpu_vs_gpu_max_abs_diff=" << diff << "\n";
        CHECK_MSG(diff < 1e-4f, "F32 + GGML_PREC_F32 CPU vs GPU max_abs_diff < 1e-4");
    }

    // Contractive fixed-point fixture (exact early-stop loop count parity).
    std::vector<float> zero_m(nw, 0.0f), zero_b(d_model, 0.0f);
    std::vector<float> w_ctr(nw, 0.0f);
    for (int i = 0; i < d_model; ++i) {
        w_ctr[i * d_model + i] = -0.5f;
    }
    std::vector<float> h_bipolar(static_cast<size_t>(d_model) * n_tok, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        for (int d = 0; d < d_model; ++d) {
            h_bipolar[t * d_model + d] = (d == 0) ? 18.001953f : ((d % 2 == 0) ? 1.0f : -1.0f);
        }
    }
    auto cpu_es = run_looped_block(bp.cpu, bp.cpu, GGML_TYPE_F32, true, d_model, n_tok, max_loops, true, 1e-5f,
                                   h_bipolar, zero_m, zero_m, zero_m, zero_m, w_ctr, zero_b, w_ctr, zero_b);
    CHECK_MSG(cpu_es.loops_run > 1 && cpu_es.loops_run <= max_loops, "F32 CPU early-stop valid loop count");
    if (bp.gpu) {
        auto gpu_es = run_looped_block(bp.gpu, bp.cpu, GGML_TYPE_F32, true, d_model, n_tok, max_loops, true, 1e-5f,
                                       h_bipolar, zero_m, zero_m, zero_m, zero_m, w_ctr, zero_b, w_ctr, zero_b);
        std::cout << "[test_lwsp_f32_prec_f32_loop_fixed_point] early_stop cpu_loops=" << cpu_es.loops_run
                  << " gpu_loops=" << gpu_es.loops_run << "\n";
        CHECK_MSG(gpu_es.loops_run == cpu_es.loops_run, "F32 + GGML_PREC_F32 early-stop loop count matches CPU");
    }
}

void test_lwsp_f16_weights_bipolar_loop_parity(const BackendPair & bp) {
    // Bounded bipolar LWSP-1 contract: max|W| <= 16, dyadic weights, max|score| <= 49.
    const int d_model = 32;
    const int n_tok = 32;
    const int max_loops = 8;
    const size_t nw = static_cast<size_t>(d_model) * d_model;
    std::vector<float> wq(nw, 0.0f), wk(nw, 0.0f), wv(nw, 0.0f), wo(nw, 0.0f), w1(nw, 0.0f), w2(nw, 0.0f);
    std::vector<float> b1(d_model, 0.0f), b2(d_model, 0.0f);
    std::vector<float> h_init(static_cast<size_t>(d_model) * n_tok, 0.0f);

    for (int i = 0; i < d_model; ++i) {
        wq[i * d_model + i] = (i < 16) ? 1.0f : 0.0f;
        wk[i * d_model + i] = (i < 16) ? 1.0f : 0.0f;
        wv[i * d_model + i] = (i >= 16) ? 0.25f : 0.0f;
        wo[i * d_model + i] = (i >= 16) ? 0.5f : 0.0f;
        w1[i * d_model + i] = 0.5f;
        w2[i * d_model + i] = (i % 2 == 0) ? 0.125f : -0.125f;
        b1[i] = -0.25f;
    }
    for (int t = 0; t < n_tok; ++t) {
        for (int d = 0; d < d_model; ++d) {
            if (d < 4) {
                h_init[t * d_model + d] = ((t >> d) & 1) ? 1.0f : -1.0f;
            } else if (d < 16) {
                h_init[t * d_model + d] = ((t + d) & 1) ? 0.5f : -0.5f;
            } else {
                h_init[t * d_model + d] = static_cast<float>((t + d) % 3) * 0.25f;
            }
        }
    }

    auto cpu_res = run_looped_block(bp.cpu, bp.cpu, GGML_TYPE_F16, true, d_model, n_tok, max_loops, false, 0.0f,
                                    h_init, wq, wk, wv, wo, w1, b1, w2, b2);
    CHECK_MSG(!has_non_finite(cpu_res.state), "F16 CPU state finite");

    if (bp.gpu) {
        auto gpu_res = run_looped_block(bp.gpu, bp.cpu, GGML_TYPE_F16, true, d_model, n_tok, max_loops, false, 0.0f,
                                        h_init, wq, wk, wv, wo, w1, b1, w2, b2);
        CHECK_MSG(!has_non_finite(gpu_res.state), "F16 GPU state finite");
        const float diff = max_abs_diff(cpu_res.state, gpu_res.state);
        bool argmax_ok = true;
        for (int t = 0; t < n_tok; ++t) {
            int bc = 0, bg = 0;
            for (int d = 1; d < d_model; ++d) {
                if (cpu_res.state[t * d_model + d] > cpu_res.state[t * d_model + bc]) bc = d;
                if (gpu_res.state[t * d_model + d] > gpu_res.state[t * d_model + bg]) bg = d;
            }
            if (bc != bg) { argmax_ok = false; break; }
        }
        std::cout << "[test_lwsp_f16_weights_bipolar_loop_parity] max_abs_diff=" << diff
                  << " argmax_ok=" << (argmax_ok ? 1 : 0) << "\n";
        CHECK_MSG(diff < 2e-2f, "F16 bounded bipolar CPU vs GPU max_abs_diff < 2e-2");
        CHECK_MSG(argmax_ok, "F16 bounded bipolar CPU vs GPU exact argmax parity");
    }
}

void test_lwsp_q8_0_src1_prec_f32_guard(const BackendPair & bp) {
    // Reproduces the lwsp1_chains block-32 dynamic activation quantization cliff:
    // scalar 18.0 shares the same 32-element block as a 0.5 state bit.
    const int d_model = 32;
    const int n_out = 32;
    const int n_tok = 32;
    std::vector<float> w_f32(static_cast<size_t>(d_model) * n_out, 0.0f);
    for (int r = 0; r < n_out; ++r) {
        w_f32[r * d_model + 1] = 16.0f;
        w_f32[r * d_model + 0] = (r == 0) ? 0.5f : 0.0f;
        if (r < 8) {
            w_f32[r * d_model + 2 + r] = 1.0f;
        }
    }
    std::vector<float> x_f32(static_cast<size_t>(d_model) * n_tok, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        x_f32[t * d_model + 0] = 18.0f;
        x_f32[t * d_model + 1] = (t % 2 == 0) ? 0.5f : -0.5f;
        x_f32[t * d_model + 2 + (t % 8)] = 0.03f;
    }

    // Exact FP32 reference using the Q8_0-dequantized weights.
    const size_t q8_bytes = ggml_row_size(GGML_TYPE_Q8_0, d_model) * n_out;
    std::vector<uint8_t> w_q8(q8_bytes);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, w_f32.data(), w_q8.data(), 0, n_out, d_model, nullptr);
    std::vector<float> w_deq(static_cast<size_t>(d_model) * n_out, 0.0f);
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(w_q8.data(), w_deq.data(), static_cast<int64_t>(w_deq.size()));

    std::vector<float> ref(static_cast<size_t>(n_out) * n_tok, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < n_out; ++r) {
            double acc = 0.0;
            for (int k = 0; k < d_model; ++k) {
                acc += static_cast<double>(w_deq[r * d_model + k]) * static_cast<double>(x_f32[t * d_model + k]);
            }
            ref[t * n_out + r] = static_cast<float>(acc);
        }
    }

    if (!bp.gpu) {
        std::cout << "[test_lwsp_q8_0_src1_prec_f32_guard] no GPU backend; skipped GPU check (CPU ref OK)\n";
        return;
    }

    size_t meta_mem = ggml_tensor_overhead() * 16u + 65536u;
    ggml_context * wctx = ggml_init({ meta_mem, nullptr, /*no_alloc=*/true });
    ggml_tensor * W = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, d_model, n_out);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, bp.gpu);
    ggml_backend_tensor_set(W, w_q8.data(), 0, q8_bytes);

    std::vector<ggml_backend_t> backends{ bp.gpu, bp.cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends.data(), nullptr, 2, 64, false, true);
    ggml_context * gctx = ggml_init({ ggml_tensor_overhead() * 16u + ggml_graph_overhead_custom(64, false), nullptr, true });
    ggml_cgraph * g = ggml_new_graph_custom(gctx, 64, false);
    ggml_tensor * X = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, d_model, n_tok);
    ggml_set_input(X);
    ggml_tensor * Y = ggml_mul_mat(gctx, W, X);
    ggml_prec_set_acc(Y, GGML_PREC_F32);
    ggml_prec_set_src(Y, GGML_PREC_F16, 1);
    ggml_set_output(Y);
    ggml_build_forward_expand(g, Y);

    CHECK_MSG(ggml_backend_sched_alloc_graph(sched, g), "Q8_0 src1 prec F16 alloc ok");
    CHECK_MSG(ggml_backend_sched_get_tensor_backend(sched, Y) == bp.gpu,
              "Q8_0 src1 GGML_PREC_F16 must stay on GPU with 0 CPU fallback");
    ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));
    CHECK_MSG(ggml_backend_sched_graph_compute(sched, g) == GGML_STATUS_SUCCESS, "Q8_0 src1 prec F16 compute ok");
    std::vector<float> got(ref.size(), 0.0f);
    ggml_backend_tensor_get(Y, got.data(), 0, got.size() * sizeof(float));

    const float diff = max_abs_diff(ref, got);
    std::cout << "[test_lwsp_q8_0_src1_prec_f32_guard] gpu=" << bp.gpu_name << " max_abs_diff=" << diff << "\n";
    CHECK_MSG(!has_non_finite(got), "Q8_0 GPU output finite");
    CHECK_MSG(diff < 0.05f, "Q8_0 + src1 GGML_PREC_F16 max_abs_diff < 0.05 vs dequant FP32 ref");

    ggml_backend_sched_free(sched);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

void test_lwsp_f32_mul_mat_src1_prec_guard(const BackendPair & bp) {
    // Single 32x32 F32 x F32 matmul with 18.001234f (FP16 ULP at 18.0 is 0.015625).
    // Guards Metal kernel_mul_mm_f32_f32_prec_f32 dispatch when src[1] is pinned to F32.
    const int d_model = 32;
    const int n_out = 32;
    const int n_tok = 32;
    std::vector<float> w_f32(static_cast<size_t>(d_model) * n_out, 0.0f);
    std::vector<float> x_f32(static_cast<size_t>(d_model) * n_tok, 0.0f);
    for (int r = 0; r < n_out; ++r) {
        w_f32[r * d_model + r] = 1.0f;
        w_f32[r * d_model + ((r + 1) % d_model)] = 0.250617f;
        w_f32[r * d_model + 0] = (r == 0) ? 1.000123f : 0.125f;
    }
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < d_model; ++k) {
            x_f32[t * d_model + k] = (k == 0)
                ? 18.001234f
                : (0.125f + 0.00137f * static_cast<float>((t + k) % 7));
        }
    }

    std::vector<float> ref(static_cast<size_t>(n_out) * n_tok, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < n_out; ++r) {
            double acc = 0.0;
            for (int k = 0; k < d_model; ++k) {
                acc += static_cast<double>(w_f32[r * d_model + k]) * static_cast<double>(x_f32[t * d_model + k]);
            }
            ref[t * n_out + r] = static_cast<float>(acc);
        }
    }

    if (!bp.gpu) {
        std::cout << "[test_lwsp_f32_mul_mat_src1_prec_guard] no capable GPU backend; skipped\n";
        return;
    }

    size_t meta_mem = ggml_tensor_overhead() * 16u + 65536u;
    ggml_context * wctx = ggml_init({ meta_mem, nullptr, /*no_alloc=*/true });
    ggml_tensor * W = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, d_model, n_out);
    ggml_context * gctx = ggml_init({ ggml_tensor_overhead() * 16u + ggml_graph_overhead_custom(64, false), nullptr, true });
    ggml_cgraph * g = ggml_new_graph_custom(gctx, 64, false);
    ggml_tensor * X = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, d_model, n_tok);
    ggml_set_input(X);
    ggml_tensor * Y = ggml_mul_mat(gctx, W, X);
    CHECK_MSG(ggml_prec_set_acc(Y, GGML_PREC_F32), "pin F32 accumulator on guard");
    CHECK_MSG(ggml_prec_set_src(Y, GGML_PREC_F32, 1), "pin F32 src1 on guard");

    ggml_backend_dev_t gpu_dev = ggml_backend_get_device(bp.gpu);
    if (!gpu_dev || !ggml_backend_dev_supports_op(gpu_dev, Y)) {
        std::cout << "[test_lwsp_f32_mul_mat_src1_prec_guard] gpu=" << bp.gpu_name
                  << " declines src1=GGML_PREC_F32; skipped\n";
        ggml_free(gctx);
        ggml_free(wctx);
        return;
    }

    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, bp.gpu);
    ggml_backend_tensor_set(W, w_f32.data(), 0, w_f32.size() * sizeof(float));

    std::vector<ggml_backend_t> backends{ bp.gpu, bp.cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends.data(), nullptr, 2, 64, false, true);
    ggml_set_output(Y);
    ggml_build_forward_expand(g, Y);

    CHECK_MSG(ggml_backend_sched_alloc_graph(sched, g), "F32 src1 prec F32 alloc ok");
    CHECK_MSG(ggml_backend_sched_get_tensor_backend(sched, Y) == bp.gpu,
              "F32 src1 GGML_PREC_F32 must stay on GPU with 0 CPU fallback");
    ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));
    CHECK_MSG(ggml_backend_sched_graph_compute(sched, g) == GGML_STATUS_SUCCESS, "F32 src1 prec F32 compute ok");
    std::vector<float> got(ref.size(), 0.0f);
    ggml_backend_tensor_get(Y, got.data(), 0, got.size() * sizeof(float));

    const float diff = max_abs_diff(ref, got);
    std::cout << "[test_lwsp_f32_mul_mat_src1_prec_guard] gpu=" << bp.gpu_name << " max_abs_diff=" << diff << "\n";
    CHECK_MSG(!has_non_finite(got), "F32 src1 prec F32 GPU output finite");
    CHECK_MSG(diff < 1e-5f, "F32 + src1 GGML_PREC_F32 max_abs_diff < 1e-5 vs FP64 ref");

    ggml_backend_sched_free(sched);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

} // namespace

int main() {
    ggml_backend_load_all();
    BackendPair bp = open_backends();
    if (!bp.cpu) {
        std::cerr << "[FAIL] Could not initialize CPU backend\n";
        return 1;
    }
    std::cout << "CPU: " << bp.cpu_name << "\n";
    if (bp.gpu) {
        std::cout << "GPU: " << bp.gpu_name << "\n";
    } else {
        std::cout << "GPU: (none available in this build)\n";
    }

    test_lwsp_f32_prec_f32_loop_fixed_point(bp);
    test_lwsp_f16_weights_bipolar_loop_parity(bp);
    test_lwsp_q8_0_src1_prec_f32_guard(bp);
    test_lwsp_f32_mul_mat_src1_prec_guard(bp);

    close_backends(bp);
    if (g_failed != 0) {
        std::cerr << "FAILED: " << g_failed << " / " << g_checks << " checks failed\n";
        return 1;
    }
    std::cout << "ALL PASS: " << g_checks << " checks passed\n";
    return 0;
}
