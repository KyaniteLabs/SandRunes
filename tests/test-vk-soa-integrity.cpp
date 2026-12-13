#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

std::vector<uint8_t> make_quant_data(ggml_type type, int64_t ne0, int64_t ne1, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> src((size_t)(ne0 * ne1));
    for (float & v : src) {
        v = dist(rng);
    }
    const size_t nbytes = (size_t)ne1 * ggml_row_size(type, ne0);
    std::vector<uint8_t> dst(nbytes);
    ggml_quantize_chunk(type, src.data(), dst.data(), 0, ne1, ne0, nullptr);
    return dst;
}

std::vector<float> make_f32_data(int64_t n, std::mt19937 & rng, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out((size_t)n);
    for (float & v : out) {
        v = dist(rng);
    }
    return out;
}

void verify_bytes_exact(const ggml_tensor * t, const std::vector<uint8_t> & ref, const char * tag) {
    GGML_ASSERT(ggml_nbytes(t) == ref.size());
    std::vector<uint8_t> got(ref.size());
    ggml_backend_tensor_get(t, got.data(), 0, ref.size());
    if (memcmp(got.data(), ref.data(), ref.size()) != 0) {
        for (size_t i = 0; i < ref.size(); ++i) {
            if (got[i] != ref[i]) {
                fprintf(stderr, "FAIL [%s] byte mismatch at offset %zu / %zu: got=0x%02x expected=0x%02x\n",
                        tag, i, ref.size(), got[i], ref[i]);
                break;
            }
        }
        std::abort();
    }
}

ggml_backend_buffer_ptr alloc_ctx_with_usage(
        ggml_context * ctx, ggml_backend_buffer_type_t buft, ggml_backend_buffer_usage usage) {
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft));
    GGML_ASSERT(buf != nullptr);
    ggml_backend_buffer_set_usage(buf.get(), usage);
    return buf;
}

void verify_mul_mat_vs_cpu(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        ggml_type type,
        int64_t ne0,
        int64_t ne1,
        ggml_tensor * vk_a,
        const std::vector<uint8_t> & host_aos,
        std::mt19937 & rng,
        const char * tag) {
    const int64_t ncols = 4;
    const std::vector<float> b_data = make_f32_data(ne0 * ncols, rng);

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };

    // Vulkan compute graph using pre-allocated vk_a
    ggml_context_ptr ctx_vk(ggml_init(params));
    ggml_tensor * b_vk = ggml_new_tensor_2d(ctx_vk.get(), GGML_TYPE_F32, ne0, ncols);
    ggml_tensor * out_vk = ggml_mul_mat(ctx_vk.get(), vk_a, b_vk);
    ggml_backend_buffer_ptr buf_vk(alloc_ctx_with_usage(ctx_vk.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(b_vk, b_data.data(), 0, b_data.size() * sizeof(float));

    ggml_cgraph * gf_vk = ggml_new_graph(ctx_vk.get());
    ggml_build_forward_expand(gf_vk, out_vk);
    GGML_ASSERT(ggml_backend_graph_compute(vk, gf_vk) == GGML_STATUS_SUCCESS);

    std::vector<float> res_vk((size_t)(ne1 * ncols));
    ggml_backend_tensor_get(out_vk, res_vk.data(), 0, res_vk.size() * sizeof(float));

    // CPU reference graph
    ggml_context_ptr ctx_cpu(ggml_init(params));
    ggml_tensor * a_cpu = ggml_new_tensor_2d(ctx_cpu.get(), type, ne0, ne1);
    ggml_tensor * b_cpu = ggml_new_tensor_2d(ctx_cpu.get(), GGML_TYPE_F32, ne0, ncols);
    ggml_tensor * out_cpu = ggml_mul_mat(ctx_cpu.get(), a_cpu, b_cpu);
    ggml_backend_buffer_ptr buf_cpu(alloc_ctx_with_usage(ctx_cpu.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(a_cpu, host_aos.data(), 0, host_aos.size());
    ggml_backend_tensor_set(b_cpu, b_data.data(), 0, b_data.size() * sizeof(float));

    ggml_cgraph * gf_cpu = ggml_new_graph(ctx_cpu.get());
    ggml_build_forward_expand(gf_cpu, out_cpu);
    GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_cpu) == GGML_STATUS_SUCCESS);

    std::vector<float> res_cpu((size_t)(ne1 * ncols));
    ggml_backend_tensor_get(out_cpu, res_cpu.data(), 0, res_cpu.size() * sizeof(float));

    double err_sum = 0.0;
    double ref_sum = 0.0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < res_vk.size(); ++i) {
        if (!std::isfinite(res_vk[i]) || !std::isfinite(res_cpu[i])) {
            fprintf(stderr, "FAIL [%s] non-finite MUL_MAT output at %zu (vk=%f cpu=%f)\n", tag, i, res_vk[i], res_cpu[i]);
            std::abort();
        }
        const double d = (double)res_vk[i] - (double)res_cpu[i];
        err_sum += d * d;
        ref_sum += (double)res_cpu[i] * (double)res_cpu[i];
        max_diff = std::max(max_diff, std::fabs(res_vk[i] - res_cpu[i]));
    }
    const double nmse = ref_sum > 0.0 ? err_sum / ref_sum : err_sum;
    if (nmse > 5e-4 || max_diff > 0.5f) {
        fprintf(stderr, "FAIL [%s] MUL_MAT mismatch: nmse=%.6g max_diff=%.6g\n", tag, nmse, max_diff);
        std::abort();
    }
}

void test_p1_kv_cache_regression(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        ggml_type kv_type,
        std::mt19937 & rng) {
    const int64_t hsk = 128;
    const int64_t nh = 8;
    const int64_t width = hsk * nh; // 1024 -> satisfies SB8 shape eligibility if usage were ignored
    const int64_t kv_rows = 16;
    const int64_t n_batch = 4;

    ggml_init_params kv_params = {
        /* .mem_size = */ ggml_tensor_overhead() * 16,
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };

    // Vulkan KV cache in USAGE_ANY (mutable KV allocation)
    ggml_context_ptr kv_ctx_vk(ggml_init(kv_params));
    ggml_tensor * k_cache_vk = ggml_new_tensor_4d(kv_ctx_vk.get(), kv_type, width, kv_rows, 1, 1);
    ggml_tensor * v_cache_vk = ggml_new_tensor_4d(kv_ctx_vk.get(), kv_type, width, kv_rows, 1, 1);
    ggml_backend_buffer_ptr kv_buf_vk(alloc_ctx_with_usage(kv_ctx_vk.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_buffer_clear(kv_buf_vk.get(), 0);

    // CPU reference KV cache
    ggml_context_ptr kv_ctx_cpu(ggml_init(kv_params));
    ggml_tensor * k_cache_cpu = ggml_new_tensor_4d(kv_ctx_cpu.get(), kv_type, width, kv_rows, 1, 1);
    ggml_tensor * v_cache_cpu = ggml_new_tensor_4d(kv_ctx_cpu.get(), kv_type, width, kv_rows, 1, 1);
    ggml_backend_buffer_ptr kv_buf_cpu(alloc_ctx_with_usage(kv_ctx_cpu.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_buffer_clear(kv_buf_cpu.get(), 0);

    ggml_backend_t sched_backends[2] = { vk, cpu };
    ggml_backend_buffer_type_t sched_bufts[2] = { vk_buft, cpu_buft };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(sched_backends, sched_bufts, 2, 256, false, true));
    GGML_ASSERT(sched != nullptr);

    auto run_pass = [&](int64_t row_start) {
        const std::vector<float> k_cur_data = make_f32_data(width * n_batch, rng);
        const std::vector<float> v_cur_data = make_f32_data(width * n_batch, rng);
        const std::vector<float> q_data = make_f32_data(hsk * n_batch * nh, rng);
        std::vector<int64_t> row_idx((size_t)n_batch);
        for (int64_t i = 0; i < n_batch; ++i) {
            row_idx[(size_t)i] = row_start + i;
        }
        std::vector<ggml_fp16_t> mask_data((size_t)(kv_rows * n_batch));
        const ggml_fp16_t zero16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t neginf16 = ggml_fp32_to_fp16(-INFINITY);
        for (int64_t r = 0; r < n_batch; ++r) {
            for (int64_t c = 0; c < kv_rows; ++c) {
                mask_data[(size_t)(r * kv_rows + c)] = (c < row_start + n_batch) ? zero16 : neginf16;
            }
        }

        ggml_init_params gparams = {
            /* .mem_size = */ ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
            /* .mem_base = */ nullptr,
            /* .no_alloc = */ true,
        };

        auto build = [&](ggml_context * ctx, ggml_tensor * kc, ggml_tensor * vc,
                         ggml_tensor * & out_k_cur, ggml_tensor * & out_v_cur,
                         ggml_tensor * & out_rows, ggml_tensor * & out_q, ggml_tensor * & out_mask,
                         ggml_tensor * & out_set_k, ggml_tensor * & out_set_v) -> ggml_tensor * {
            out_k_cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, n_batch);
            out_v_cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, n_batch);
            out_rows  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_batch);
            out_q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hsk, n_batch, nh, 1);
            out_mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv_rows, n_batch, 1, 1);

            out_set_k = ggml_set_rows(ctx, kc, out_k_cur, out_rows);
            out_set_v = ggml_set_rows(ctx, vc, out_v_cur, out_rows);

            const size_t head_stride = ggml_row_size(kv_type, hsk);
            ggml_tensor * k_view = ggml_view_4d(ctx, out_set_k, hsk, kv_rows, nh, 1,
                                                out_set_k->nb[1], head_stride, out_set_k->nb[2], 0);
            ggml_tensor * v_view = ggml_view_4d(ctx, out_set_v, hsk, kv_rows, nh, 1,
                                                out_set_v->nb[1], head_stride, out_set_v->nb[2], 0);

            return ggml_flash_attn_ext(ctx, out_q, k_view, v_view, out_mask, 1.0f / sqrtf((float)hsk), 0.0f, 0.0f);
        };

        // Scheduled Vulkan execution (proves SET_ROWS + FLASH_ATTN_EXT stay on Vulkan0 with 0 fallback)
        ggml_context_ptr ctx_vk(ggml_init(gparams));
        ggml_tensor * vk_k_cur, * vk_v_cur, * vk_rows, * vk_q, * vk_mask, * vk_set_k, * vk_set_v;
        ggml_tensor * vk_fa = build(ctx_vk.get(), k_cache_vk, v_cache_vk,
                                    vk_k_cur, vk_v_cur, vk_rows, vk_q, vk_mask, vk_set_k, vk_set_v);
        ggml_cgraph * gf_vk = ggml_new_graph(ctx_vk.get());
        ggml_build_forward_expand(gf_vk, vk_fa);

        ggml_backend_sched_reset(sched.get());
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf_vk));
        if (ggml_backend_sched_get_tensor_backend(sched.get(), vk_set_k) != vk ||
            ggml_backend_sched_get_tensor_backend(sched.get(), vk_set_v) != vk ||
            ggml_backend_sched_get_tensor_backend(sched.get(), vk_fa) != vk) {
            fprintf(stderr, "FAIL [KV %s pass row=%lld] unexpected CPU fallback in sched!\n",
                    ggml_type_name(kv_type), (long long)row_start);
            std::abort();
        }

        ggml_backend_tensor_set(vk_k_cur, k_cur_data.data(), 0, k_cur_data.size() * sizeof(float));
        ggml_backend_tensor_set(vk_v_cur, v_cur_data.data(), 0, v_cur_data.size() * sizeof(float));
        ggml_backend_tensor_set(vk_rows,  row_idx.data(),    0, row_idx.size() * sizeof(int64_t));
        ggml_backend_tensor_set(vk_q,     q_data.data(),     0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(vk_mask,  mask_data.data(),  0, mask_data.size() * sizeof(ggml_fp16_t));

        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf_vk) == GGML_STATUS_SUCCESS);
        std::vector<float> res_vk((size_t)ggml_nelements(vk_fa));
        ggml_backend_tensor_get(vk_fa, res_vk.data(), 0, res_vk.size() * sizeof(float));

        // CPU reference
        ggml_context_ptr ctx_cpu(ggml_init(gparams));
        ggml_tensor * c_k_cur, * c_v_cur, * c_rows, * c_q, * c_mask, * c_set_k, * c_set_v;
        ggml_tensor * c_fa = build(ctx_cpu.get(), k_cache_cpu, v_cache_cpu,
                                   c_k_cur, c_v_cur, c_rows, c_q, c_mask, c_set_k, c_set_v);
        ggml_backend_buffer_ptr c_buf(alloc_ctx_with_usage(ctx_cpu.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(c_k_cur, k_cur_data.data(), 0, k_cur_data.size() * sizeof(float));
        ggml_backend_tensor_set(c_v_cur, v_cur_data.data(), 0, v_cur_data.size() * sizeof(float));
        ggml_backend_tensor_set(c_rows,  row_idx.data(),    0, row_idx.size() * sizeof(int64_t));
        ggml_backend_tensor_set(c_q,     q_data.data(),     0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(c_mask,  mask_data.data(),  0, mask_data.size() * sizeof(ggml_fp16_t));

        ggml_cgraph * gf_cpu = ggml_new_graph(ctx_cpu.get());
        ggml_build_forward_expand(gf_cpu, c_fa);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_cpu) == GGML_STATUS_SUCCESS);

        std::vector<float> res_cpu((size_t)ggml_nelements(c_fa));
        ggml_backend_tensor_get(c_fa, res_cpu.data(), 0, res_cpu.size() * sizeof(float));
        GGML_ASSERT(res_vk.size() == res_cpu.size());

        double err_sum = 0.0;
        double ref_sum = 0.0;
        float max_diff = 0.0f;
        for (size_t i = 0; i < res_vk.size(); ++i) {
            if (!std::isfinite(res_vk[i]) || !std::isfinite(res_cpu[i])) {
                fprintf(stderr, "FAIL [KV %s row=%lld] non-finite FA output at %zu\n",
                        ggml_type_name(kv_type), (long long)row_start, i);
                std::abort();
            }
            const double d = (double)res_vk[i] - (double)res_cpu[i];
            err_sum += d * d;
            ref_sum += (double)res_cpu[i] * (double)res_cpu[i];
            max_diff = std::max(max_diff, std::fabs(res_vk[i] - res_cpu[i]));
        }
        const double nmse = ref_sum > 0.0 ? err_sum / ref_sum : err_sum;
        if (nmse > 5e-3 || max_diff > 0.15f) {
            fprintf(stderr, "FAIL [KV %s row=%lld] FA mismatch: nmse=%.6g max_diff=%.6g\n",
                    ggml_type_name(kv_type), (long long)row_start, nmse, max_diff);
            std::abort();
        }
    };

    run_pass(0);
    run_pass(4);
    printf("[PASS] P1-1 KV cache regression (%s, width=%lld, 2 passes, 0 fallback)\n",
           ggml_type_name(kv_type), (long long)width);
}

void test_p1_2_partial_transfers_for_type(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        ggml_type type,
        std::mt19937 & rng) {
    const int64_t ne0 = 1024;
    const int64_t ne1 = 4;
    const size_t row_bytes = ggml_row_size(type, ne0);
    const size_t blk_bytes = ggml_type_size(type);
    const size_t slice256_bytes = ggml_row_size(type, 256);
    const size_t total_bytes = (size_t)ne1 * row_bytes;

    const std::vector<uint8_t> init_aos = make_quant_data(type, ne0, ne1, rng);
    const std::vector<uint8_t> patch1 = make_quant_data(type, 256, 1, rng);
    const std::vector<uint8_t> patch2 = make_quant_data(type, 512, 1, rng);
    const std::vector<uint8_t> patch3 = make_quant_data(type, 512, 1, rng);
    const std::vector<uint8_t> patch_blk = make_quant_data(type, 256, 1, rng);
    GGML_ASSERT(patch1.size() == slice256_bytes);

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 64,
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };

    // Subtest A: AoS USAGE_ANY -> partial views of packed USAGE_WEIGHTS (copy, copy_async, copy_n)
    {
        ggml_context_ptr ctx_w(ggml_init(params));
        ggml_tensor * w = ggml_new_tensor_2d(ctx_w.get(), type, ne0, ne1);
        ggml_tensor * w_v0 = ggml_view_1d(ctx_w.get(), w, 256, row_bytes + slice256_bytes);
        ggml_tensor * w_v1 = ggml_view_1d(ctx_w.get(), w, 256, 2 * row_bytes);
        ggml_tensor * w_v2 = ggml_view_1d(ctx_w.get(), w, 256, 3 * row_bytes + slice256_bytes);
        ggml_backend_buffer_ptr buf_w(alloc_ctx_with_usage(ctx_w.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));

        ggml_context_ptr ctx_a(ggml_init(params));
        ggml_tensor * aos0 = ggml_new_tensor_1d(ctx_a.get(), type, 256);
        ggml_tensor * aos1 = ggml_new_tensor_1d(ctx_a.get(), type, 256);
        ggml_tensor * aos2 = ggml_new_tensor_1d(ctx_a.get(), type, 256);
        ggml_backend_buffer_ptr buf_a(alloc_ctx_with_usage(ctx_a.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));

        std::vector<uint8_t> ref = init_aos;
        ggml_backend_tensor_set(w, init_aos.data(), 0, total_bytes);
        ggml_backend_tensor_set(aos0, patch1.data(), 0, slice256_bytes);
        ggml_backend_tensor_set(aos1, patch2.data(), 0, slice256_bytes);
        ggml_backend_tensor_set(aos2, patch3.data(), 0, slice256_bytes);

        ggml_backend_tensor_copy(aos0, w_v0);
        memcpy(ref.data() + row_bytes + slice256_bytes, patch1.data(), slice256_bytes);
        verify_bytes_exact(w, ref, "P1-2A sync copy AoS->packed view");

        ggml_backend_tensor_copy_async(vk, vk, aos1, w_v1);
        ggml_backend_synchronize(vk);
        memcpy(ref.data() + 2 * row_bytes, patch2.data(), slice256_bytes);
        verify_bytes_exact(w, ref, "P1-2A async copy AoS->packed view");

        const ggml_tensor * batch_srcs[2] = { aos0, aos2 };
        ggml_tensor * batch_dsts[2] = { w_v1, w_v2 };
        ggml_backend_tensor_copy_n(batch_srcs, batch_dsts, 2);
        memcpy(ref.data() + 2 * row_bytes, patch1.data(), slice256_bytes);
        memcpy(ref.data() + 3 * row_bytes + slice256_bytes, patch3.data(), slice256_bytes);
        verify_bytes_exact(w, ref, "P1-2A copy_n AoS->packed views");
        verify_mul_mat_vs_cpu(vk, cpu, vk_buft, cpu_buft, type, ne0, ne1, w, ref, rng, "P1-2A MUL_MAT");
    }

    // Subtest B: Partial host writes into fresh unpacked USAGE_WEIGHTS (set, set_2d, set_async, set_n)
    {
        auto check_fresh_partial = [&](int mode, const char * tag) {
            ggml_context_ptr ctx_w(ggml_init(params));
            ggml_tensor * w = ggml_new_tensor_2d(ctx_w.get(), type, ne0, ne1);
            ggml_tensor * v_lo = ggml_view_2d(ctx_w.get(), w, ne0, 2, w->nb[1], 0);
            ggml_tensor * v_hi = ggml_view_2d(ctx_w.get(), w, ne0, 2, w->nb[1], 2 * row_bytes);
            ggml_backend_buffer_ptr buf_w(alloc_ctx_with_usage(ctx_w.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
            ggml_backend_buffer_clear(buf_w.get(), 0);

            const size_t half = 2 * row_bytes;
            if (mode == 0) {
                ggml_backend_tensor_set(w, init_aos.data(), 0, half);
                ggml_backend_tensor_set(w, init_aos.data() + half, half, total_bytes - half);
            } else if (mode == 1) {
                ggml_backend_tensor_set_2d(w, init_aos.data(), 0, row_bytes, 2, 2 * row_bytes, 2 * row_bytes);
                ggml_backend_tensor_set_2d(w, init_aos.data() + row_bytes, row_bytes, row_bytes, 2, 2 * row_bytes, 2 * row_bytes);
            } else if (mode == 2) {
                ggml_backend_tensor_set_async(vk, w, init_aos.data(), 0, half);
                ggml_backend_tensor_set_async(vk, w, init_aos.data() + half, half, total_bytes - half);
                ggml_backend_synchronize(vk);
            } else {
                ggml_tensor * ts[2] = { v_lo, v_hi };
                const size_t offs[2] = { 0, 0 };
                const size_t szs[2] = { half, half };
                const size_t doffs[2] = { 0, half };
                ggml_backend_tensor_set_n(ts, init_aos.data(), offs, szs, doffs, 2);
            }
            verify_bytes_exact(w, init_aos, tag);
            verify_mul_mat_vs_cpu(vk, cpu, vk_buft, cpu_buft, type, ne0, ne1, w, init_aos, rng, tag);
        };
        check_fresh_partial(0, "P1-2B fresh partial set");
        check_fresh_partial(1, "P1-2B fresh partial set_2d");
        check_fresh_partial(2, "P1-2B fresh partial set_async");
        check_fresh_partial(3, "P1-2B fresh partial set_n");
    }

    // Subtest C: Partial host writes into ALREADY packed USAGE_WEIGHTS (aligned & unaligned)
    {
        ggml_context_ptr ctx_w(ggml_init(params));
        ggml_tensor * w = ggml_new_tensor_2d(ctx_w.get(), type, ne0, ne1);
        ggml_tensor * v_unaligned = ggml_view_2d(ctx_w.get(), w, 256, 1, w->nb[1], row_bytes + blk_bytes);
        ggml_backend_buffer_ptr buf_w(alloc_ctx_with_usage(ctx_w.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));

        std::vector<uint8_t> ref = init_aos;
        ggml_backend_tensor_set(w, init_aos.data(), 0, total_bytes);

        // set_tensor arbitrary byte-unaligned patch, then valid block overwrite at unaligned blk_bytes
        ggml_backend_tensor_set(w, patch_blk.data(), blk_bytes + 3, 11);
        memcpy(ref.data() + blk_bytes + 3, patch_blk.data(), 11);
        verify_bytes_exact(w, ref, "P1-2C packed partial set byte-unaligned");
        ggml_backend_tensor_set(w, patch_blk.data(), blk_bytes, blk_bytes);
        memcpy(ref.data() + blk_bytes, patch_blk.data(), blk_bytes);
        verify_bytes_exact(w, ref, "P1-2C packed partial set unaligned block");

        // set_tensor_2d strided patch
        ggml_backend_tensor_set_2d(w, patch1.data(), slice256_bytes, slice256_bytes, 2, row_bytes, 0);
        memcpy(ref.data() + slice256_bytes, patch1.data(), slice256_bytes);
        memcpy(ref.data() + row_bytes + slice256_bytes, patch1.data(), slice256_bytes);
        verify_bytes_exact(w, ref, "P1-2C packed partial set_2d");

        // set_tensor_async unaligned patch
        ggml_backend_tensor_set_async(vk, v_unaligned, patch_blk.data(), 0, blk_bytes);
        ggml_backend_synchronize(vk);
        memcpy(ref.data() + row_bytes + blk_bytes, patch_blk.data(), blk_bytes);
        verify_bytes_exact(w, ref, "P1-2C packed partial set_async view");

        // set_tensor_2d_async strided patch across packed rows
        ggml_backend_tensor_set_2d_async(vk, w, patch2.data(), 2 * row_bytes, blk_bytes, 2, row_bytes, blk_bytes);
        ggml_backend_synchronize(vk);
        memcpy(ref.data() + 2 * row_bytes, patch2.data(), blk_bytes);
        memcpy(ref.data() + 3 * row_bytes, patch2.data() + blk_bytes, blk_bytes);
        verify_bytes_exact(w, ref, "P1-2C packed partial set_2d_async");

        // set_tensor_n partial packed writes
        ggml_tensor * ts[2] = { w, v_unaligned };
        const size_t offs[2] = { 3 * row_bytes + blk_bytes, 0 };
        const size_t szs[2] = { blk_bytes, blk_bytes };
        const size_t doffs[2] = { 0, blk_bytes };
        ggml_backend_tensor_set_n(ts, patch3.data(), offs, szs, doffs, 2);
        memcpy(ref.data() + 3 * row_bytes + blk_bytes, patch3.data(), blk_bytes);
        memcpy(ref.data() + row_bytes + blk_bytes, patch3.data() + blk_bytes, blk_bytes);
        verify_bytes_exact(w, ref, "P1-2C packed partial set_n");
        verify_mul_mat_vs_cpu(vk, cpu, vk_buft, cpu_buft, type, ne0, ne1, w, ref, rng, "P1-2C MUL_MAT");
    }

    // Subtest D: memset_tensor on ALREADY packed USAGE_WEIGHTS (value == 0 and value == 0x5A, unaligned & aligned)
    {
        ggml_context_ptr ctx_w(ggml_init(params));
        ggml_tensor * w = ggml_new_tensor_2d(ctx_w.get(), type, ne0, ne1);
        ggml_backend_buffer_ptr buf_w(alloc_ctx_with_usage(ctx_w.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));

        std::vector<uint8_t> ref = init_aos;
        ggml_backend_tensor_set(w, init_aos.data(), 0, total_bytes);

        // Unaligned zero fill right at block 0 (specifically catches value!=0 guard regression)
        ggml_backend_tensor_memset(w, 0, 0, blk_bytes);
        memset(ref.data(), 0, blk_bytes);
        verify_bytes_exact(w, ref, "P1-2D memset value=0 unaligned blk0");

        // Unaligned zero fill inside row 1
        ggml_backend_tensor_memset(w, 0, row_bytes + blk_bytes, blk_bytes);
        memset(ref.data() + row_bytes + blk_bytes, 0, blk_bytes);
        verify_bytes_exact(w, ref, "P1-2D memset value=0 unaligned row1");

        // Non-zero byte fill unaligned
        ggml_backend_tensor_memset(w, 0x5A, 2 * row_bytes + blk_bytes, blk_bytes);
        memset(ref.data() + 2 * row_bytes + blk_bytes, 0x5A, blk_bytes);
        verify_bytes_exact(w, ref, "P1-2D memset value=0x5A unaligned");

        // Superblock-aligned value=0x5A & value=0 full-half clears
        const size_t aligned_half = (type == GGML_TYPE_Q6_K) ? (2 * row_bytes) : row_bytes;
        ggml_backend_tensor_memset(w, 0x5A, total_bytes - aligned_half, aligned_half);
        memset(ref.data() + total_bytes - aligned_half, 0x5A, aligned_half);
        verify_bytes_exact(w, ref, "P1-2D memset value=0x5A aligned");

        ggml_backend_tensor_memset(w, 0, 0, aligned_half);
        memset(ref.data(), 0, aligned_half);
        verify_bytes_exact(w, ref, "P1-2D memset value=0 aligned");
    }

    // Subtest E: packed -> AoS / packed->packed aligned+unaligned / overlapping same-buffer / mixed copy_n
    {
        ggml_context_ptr ctx_w(ggml_init(params));
        ggml_tensor * src_p = ggml_new_tensor_2d(ctx_w.get(), type, ne0, ne1);
        ggml_tensor * dst_p = ggml_new_tensor_2d(ctx_w.get(), type, ne0, ne1);
        ggml_tensor * fresh_w = ggml_new_tensor_2d(ctx_w.get(), type, ne0, ne1);

        ggml_tensor * src_blk = ggml_view_2d(ctx_w.get(), src_p, 256, 1, src_p->nb[1], blk_bytes);
        ggml_tensor * dst_blk = ggml_view_2d(ctx_w.get(), dst_p, 256, 1, dst_p->nb[1], row_bytes + blk_bytes);
        ggml_tensor * src_al = ggml_view_2d(ctx_w.get(), src_p, ne0, 2, src_p->nb[1], 0);
        ggml_tensor * dst_al = ggml_view_2d(ctx_w.get(), dst_p, ne0, 2, dst_p->nb[1], 2 * row_bytes);
        // Same-buffer overlapping views inside src_p (rows 0..1 -> rows 1..2)
        ggml_tensor * ov_src = ggml_view_2d(ctx_w.get(), src_p, ne0, 2, src_p->nb[1], 0);
        ggml_tensor * ov_dst = ggml_view_2d(ctx_w.get(), src_p, ne0, 2, src_p->nb[1], row_bytes);

        ggml_backend_buffer_ptr buf_w(alloc_ctx_with_usage(ctx_w.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));

        ggml_context_ptr ctx_a(ggml_init(params));
        ggml_tensor * dst_aos = ggml_new_tensor_2d(ctx_a.get(), type, ne0, ne1);
        // Same-buffer overlapping views inside pure-AoS USAGE_ANY dst_aos
        ggml_tensor * aos_ov_01 = ggml_view_2d(ctx_a.get(), dst_aos, ne0, 2, dst_aos->nb[1], 0);
        ggml_tensor * aos_ov_12 = ggml_view_2d(ctx_a.get(), dst_aos, ne0, 2, dst_aos->nb[1], row_bytes);
        ggml_backend_buffer_ptr buf_a(alloc_ctx_with_usage(ctx_a.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));

        ggml_backend_tensor_set(src_p, init_aos.data(), 0, total_bytes);
        std::vector<uint8_t> dst_ref = make_quant_data(type, ne0, ne1, rng);
        ggml_backend_tensor_set(dst_p, dst_ref.data(), 0, total_bytes);

        // Packed -> AoS USAGE_ANY
        ggml_backend_tensor_copy(src_p, dst_aos);
        verify_bytes_exact(dst_aos, init_aos, "P1-2E packed->AoS full copy");

        // Pure AoS -> AoS overlapping same-buffer copies (forward sync, backward async, forward async)
        std::vector<uint8_t> aos_ref = init_aos;
        ggml_backend_tensor_copy(aos_ov_01, aos_ov_12);
        memmove(aos_ref.data() + row_bytes, aos_ref.data(), 2 * row_bytes);
        verify_bytes_exact(dst_aos, aos_ref, "P1-2E AoS overlapping forward sync");

        aos_ref = init_aos;
        ggml_backend_tensor_set(dst_aos, init_aos.data(), 0, total_bytes);
        ggml_backend_tensor_copy_async(vk, vk, aos_ov_12, aos_ov_01);
        ggml_backend_synchronize(vk);
        memmove(aos_ref.data(), aos_ref.data() + row_bytes, 2 * row_bytes);
        verify_bytes_exact(dst_aos, aos_ref, "P1-2E AoS overlapping backward async");

        aos_ref = init_aos;
        ggml_backend_tensor_set(dst_aos, init_aos.data(), 0, total_bytes);
        ggml_backend_tensor_copy_async(vk, vk, aos_ov_01, aos_ov_12);
        ggml_backend_synchronize(vk);
        memmove(aos_ref.data() + row_bytes, aos_ref.data(), 2 * row_bytes);
        verify_bytes_exact(dst_aos, aos_ref, "P1-2E AoS overlapping forward async");

        // Packed unaligned slice -> packed unaligned slice
        ggml_backend_tensor_copy(src_blk, dst_blk);
        memcpy(dst_ref.data() + row_bytes + blk_bytes, init_aos.data() + blk_bytes, slice256_bytes);
        verify_bytes_exact(dst_p, dst_ref, "P1-2E packed->packed partial unaligned");

        // Packed -> packed aligned partial (rows 0..1 on Q6_K = 1680 B; 256-elem on others)
        ggml_backend_tensor_copy_async(vk, vk, src_al, dst_al);
        ggml_backend_synchronize(vk);
        memcpy(dst_ref.data() + 2 * row_bytes, init_aos.data(), 2 * row_bytes);
        verify_bytes_exact(dst_p, dst_ref, "P1-2E packed->packed aligned async");

        // Overlapping same-buffer copy (sync forward, async backward, sync backward)
        std::vector<uint8_t> ov_ref = init_aos;
        ggml_backend_tensor_copy(ov_src, ov_dst);
        memmove(ov_ref.data() + row_bytes, ov_ref.data(), 2 * row_bytes);
        verify_bytes_exact(src_p, ov_ref, "P1-2E overlapping forward sync");

        ggml_backend_tensor_copy_async(vk, vk, ov_dst, ov_src);
        ggml_backend_synchronize(vk);
        memmove(ov_ref.data(), ov_ref.data() + row_bytes, 2 * row_bytes);
        verify_bytes_exact(src_p, ov_ref, "P1-2E overlapping backward async");
        verify_mul_mat_vs_cpu(vk, cpu, vk_buft, cpu_buft, type, ne0, ne1, src_p, ov_ref, rng, "P1-2E overlap MUL_MAT");

        // Mixed copy_n: full src_p -> fresh_w (updates mark) + src_p view -> AoS dst_aos
        // Note: fresh_w is written BEFORE any read from fresh_w is impossible because a second entry touches dst_p, not fresh_w.
        ggml_backend_tensor_copy_n(
            std::array<const ggml_tensor *, 2>{ src_p, dst_p }.data(),
            std::array<ggml_tensor *, 2>{ fresh_w, dst_aos }.data(),
            2);
        verify_bytes_exact(fresh_w, ov_ref, "P1-2E copy_n fresh_w");
        verify_bytes_exact(dst_aos, dst_ref, "P1-2E copy_n dst_aos");

        // Also test copy_n where [0] reads fresh_w2 and [1] overwrites fresh_w2 (same-batch mark transition guard)
        ggml_context_ptr ctx_w2(ggml_init(params));
        ggml_tensor * fresh_w2 = ggml_new_tensor_2d(ctx_w2.get(), type, ne0, ne1);
        ggml_backend_buffer_ptr buf_w2(alloc_ctx_with_usage(ctx_w2.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
        ggml_backend_buffer_clear(buf_w2.get(), 0);
        const std::vector<uint8_t> zeros(total_bytes, 0);
        ggml_backend_tensor_copy_n(
            std::array<const ggml_tensor *, 2>{ fresh_w2, src_p }.data(),
            std::array<ggml_tensor *, 2>{ dst_aos, fresh_w2 }.data(),
            2);
        verify_bytes_exact(dst_aos, zeros, "P1-2E copy_n fresh_w2(zeros)->dst_aos");
        verify_bytes_exact(fresh_w2, ov_ref, "P1-2E copy_n src_p->fresh_w2");
        verify_mul_mat_vs_cpu(vk, cpu, vk_buft, cpu_buft, type, ne0, ne1, fresh_w2, ov_ref, rng, "P1-2E fresh_w2 MUL_MAT");
    }

    printf("[PASS] P1-2 partial transfer & memset integrity (%s, A..E + MUL_MAT)\n", ggml_type_name(type));
}

bool detect_dp4a_q8_1_mmvq(
        ggml_backend_t vk,
        ggml_backend_buffer_type_t vk_buft) {
    // Q5_1 uses pure FP32 dot on non-DP4A paths (exact -33554432 at b=32768),
    // whereas DP4A Q8_1 MMVQ saturates block_q8_1.ds.y = fp16(32 * 32768) to +Inf.
    const int64_t ne0 = 1024;
    const int64_t ne1 = 64;
    const int64_t ncols = 2;
    std::vector<float> a_src((size_t)(ne0 * ne1), -1.0f);
    std::vector<uint8_t> a_quant((size_t)ne1 * ggml_row_size(GGML_TYPE_Q5_1, ne0));
    ggml_quantize_chunk(GGML_TYPE_Q5_1, a_src.data(), a_quant.data(), 0, ne1, ne0, nullptr);
    const std::vector<float> b_data((size_t)(ne0 * ncols), 32768.0f);

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q5_1, ne0, ne1);
    ggml_tensor * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ncols);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), a, b);
    ggml_backend_buffer_ptr buf(alloc_ctx_with_usage(ctx.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(a, a_quant.data(), 0, a_quant.size());
    ggml_backend_tensor_set(b, b_data.data(), 0, b_data.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    GGML_ASSERT(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res((size_t)(ne1 * ncols));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
    return !std::isfinite(res[0]);
}

bool detect_dp4a_q8_1_mmq(
        ggml_backend_t vk,
        ggml_backend_buffer_type_t vk_buft) {
    // Q5_1 at n=32 uses pure FP32 mul_mm when MMQ Q8_1 is inactive (exact 0.0 for zero A * 32768 B),
    // whereas DP4A Q8_1 MMQ saturates block_q8_1.ds.y = fp16(32 * 32768) to +Inf and produces NaN.
    const int64_t ne0 = 1024;
    const int64_t ne1 = 64;
    const int64_t ncols = 32;
    std::vector<float> a_src((size_t)(ne0 * ne1), 0.0f);
    std::vector<uint8_t> a_quant((size_t)ne1 * ggml_row_size(GGML_TYPE_Q5_1, ne0));
    ggml_quantize_chunk(GGML_TYPE_Q5_1, a_src.data(), a_quant.data(), 0, ne1, ne0, nullptr);
    const std::vector<float> b_data((size_t)(ne0 * ncols), 32768.0f);

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q5_1, ne0, ne1);
    ggml_tensor * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ncols);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), a, b);
    ggml_backend_buffer_ptr buf(alloc_ctx_with_usage(ctx.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(a, a_quant.data(), 0, a_quant.size());
    ggml_backend_tensor_set(b, b_data.data(), 0, b_data.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    GGML_ASSERT(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res((size_t)(ne1 * ncols));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
    return !std::isfinite(res[0]);
}

void run_q5_0_case(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        const char * label,
        int64_t ne0,
        int64_t ne1,
        int64_t ncols,
        bool alternating_sign,
        float b_mag,
        bool force_prec_f16) {
    // Alternating weights (-1.0, +0.9375) quantize exactly at d=1/16 (q=0, q=31 -> w=-16, +15),
    // and alternating B (+b_mag, -b_mag) cancels block_q8_1 sum(b) to 0 for DP4A paths while keeping
    // the 4-term FP16 partial product magnitude above 65504 when |b_mag| >= 16384.
    std::vector<float> a_src((size_t)(ne0 * ne1));
    for (int64_t row = 0; row < ne1; ++row) {
        for (int64_t col = 0; col < ne0; ++col) {
            a_src[(size_t)(row * ne0 + col)] = (alternating_sign && (col & 1)) ? 0.9375f : -1.0f;
        }
    }
    const size_t a_bytes = (size_t)ne1 * ggml_row_size(GGML_TYPE_Q5_0, ne0);
    std::vector<uint8_t> a_quant(a_bytes);
    ggml_quantize_chunk(GGML_TYPE_Q5_0, a_src.data(), a_quant.data(), 0, ne1, ne0, nullptr);

    std::vector<float> b_data((size_t)(ne0 * ncols));
    for (int64_t c = 0; c < ncols; ++c) {
        for (int64_t col = 0; col < ne0; ++col) {
            b_data[(size_t)(c * ne0 + col)] = (alternating_sign && (col & 1)) ? -b_mag : b_mag;
        }
    }

    ggml_init_params params = {
        /* .mem_size = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_base = */ nullptr,
        /* .no_alloc = */ true,
    };

    ggml_context_ptr ctx_vk(ggml_init(params));
    ggml_tensor * a_vk = ggml_new_tensor_2d(ctx_vk.get(), GGML_TYPE_Q5_0, ne0, ne1);
    ggml_tensor * b_vk = ggml_new_tensor_2d(ctx_vk.get(), GGML_TYPE_F32, ne0, ncols);
    ggml_tensor * out_vk = ggml_mul_mat(ctx_vk.get(), a_vk, b_vk);
    if (force_prec_f16) {
        GGML_ASSERT(ggml_prec_set_src(out_vk, GGML_PREC_F16, 1));
    }
    ggml_backend_buffer_ptr buf_vk(alloc_ctx_with_usage(ctx_vk.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(a_vk, a_quant.data(), 0, a_quant.size());
    ggml_backend_tensor_set(b_vk, b_data.data(), 0, b_data.size() * sizeof(float));

    ggml_cgraph * gf_vk = ggml_new_graph(ctx_vk.get());
    ggml_build_forward_expand(gf_vk, out_vk);
    GGML_ASSERT(ggml_backend_graph_compute(vk, gf_vk) == GGML_STATUS_SUCCESS);

    std::vector<float> res_vk((size_t)(ne1 * ncols));
    ggml_backend_tensor_get(out_vk, res_vk.data(), 0, res_vk.size() * sizeof(float));

    ggml_context_ptr ctx_cpu(ggml_init(params));
    ggml_tensor * a_cpu = ggml_new_tensor_2d(ctx_cpu.get(), GGML_TYPE_Q5_0, ne0, ne1);
    ggml_tensor * b_cpu = ggml_new_tensor_2d(ctx_cpu.get(), GGML_TYPE_F32, ne0, ncols);
    ggml_tensor * out_cpu = ggml_mul_mat(ctx_cpu.get(), a_cpu, b_cpu);
    ggml_backend_buffer_ptr buf_cpu(alloc_ctx_with_usage(ctx_cpu.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(a_cpu, a_quant.data(), 0, a_quant.size());
    ggml_backend_tensor_set(b_cpu, b_data.data(), 0, b_data.size() * sizeof(float));

    ggml_cgraph * gf_cpu = ggml_new_graph(ctx_cpu.get());
    ggml_build_forward_expand(gf_cpu, out_cpu);
    GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_cpu) == GGML_STATUS_SUCCESS);

    std::vector<float> res_cpu((size_t)(ne1 * ncols));
    ggml_backend_tensor_get(out_cpu, res_cpu.data(), 0, res_cpu.size() * sizeof(float));

    const double expected = alternating_sign
        ? -(double)(ne0 / 2) * 1.9375 * (double)b_mag
        : -(double)ne0 * (double)b_mag;
    double max_rel = 0.0;
    // CPU Q5_0xQ8_0 quantizes uniform |B| < 127 * 2^-14 (~0.00775) with an FP16 subnormal d_b
    // (losing precision at 17*2^-18 and flushing to 0 at 2^-19), whereas Vulkan preserves both exact.
    const bool check_cpu = std::abs(b_mag) >= 1.0f;
    for (size_t i = 0; i < res_vk.size(); ++i) {
        if (!std::isfinite(res_vk[i]) || (check_cpu && !std::isfinite(res_cpu[i]))) {
            fprintf(stderr, "FAIL [%s] non-finite output at %zu (vk=%f cpu=%f)\n", label, i, res_vk[i], res_cpu[i]);
            std::abort();
        }
        const double rel_exp = std::abs((double)res_vk[i] - expected) / std::max(1e-12, std::abs(expected));
        const double rel_cpu = check_cpu
            ? std::abs((double)res_vk[i] - (double)res_cpu[i]) / std::max(1e-12, std::abs((double)res_cpu[i]))
            : 0.0;
        max_rel = std::max(max_rel, std::max(rel_cpu, rel_exp));
        if (rel_exp > 1e-5 || (check_cpu && rel_cpu > 5e-4)) {
            fprintf(stderr, "FAIL [%s] mismatch at %zu: vk=%.9g cpu=%.9g expected=%.9g (rel_cpu=%.3e rel_exp=%.3e)\n",
                    label, i, res_vk[i], res_cpu[i], expected, rel_cpu, rel_exp);
            std::abort();
        }
    }
    printf("[PASS] %s (max_rel=%.3e)\n", label, max_rel);
}

void test_q5_0_fp16_bounds_regression(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft) {
    struct q5_0_case {
        const char * label;
        int64_t ne0;
        int64_t ne1;
        int64_t ncols;
        bool alternating_sign;
        float b_mag;
    };
    const bool uses_dp4a_q8_1 = detect_dp4a_q8_1_mmvq(vk, vk_buft);
    if (uses_dp4a_q8_1) {
        printf("[INFO] DP4A Q8_1 MMVQ active: Group A runs default dispatch; Group B sets GGML_PREC_F16 on src1 to bypass upstream block_q8_1 FP16 ds.y/d saturation.\n");
    }

    const std::array<q5_0_case, 3> group_a = {{
        { "Q5_0 alt-sign DP4A+FP32 trigger (b=+/-32512, n=2)",   1024, 1000, 2, true,  32512.0f },
        { "Q5_0 alt-sign cast_y_f16 trigger (b=+/-32512, n=4)",  2048, 4096, 4, true,  32512.0f },
        { "Q5_0 uniform max-exact Q8_1 (b=2032, n=2)",           1024, 1000, 2, false,  2032.0f },
    }};
    for (const q5_0_case & tc : group_a) {
        run_q5_0_case(vk, cpu, vk_buft, cpu_buft, tc.label, tc.ne0, tc.ne1, tc.ncols, tc.alternating_sign, tc.b_mag, false);
    }

    const std::array<q5_0_case, 7> group_b = {{
        { "Q5_0 exact overflow trigger (b=32768, f32_f32)",      1024, 1000, 2, false, 32768.0f },
        { "Q5_0 above-FP16 F32 activation (b=100000, f32_f32)",  1024, 1000, 2, false, 100000.0f },
        { "Q5_0 cast_y_f16 outlier (b=32768, f16_f32)",          2048, 4096, 4, false, 32768.0f },
        { "Q5_0 cast_y_f16 max finite FP16 (b=65504, f16_f32)",  2048, 4096, 4, false, 65504.0f },
        { "Q5_0 subnormal floor 2^-19 (f32_f32)",                1024, 1000, 2, false, 1.0f / 524288.0f },
        { "Q5_0 subnormal floor 2^-19 (f16_f32 cast_y_f16)",     2048, 4096, 4, false, 1.0f / 524288.0f },
        { "Q5_0 subnormal floor 17*2^-18 (f16_f32 cast_y_f16)",  2048, 4096, 4, false, 17.0f / 262144.0f },
    }};
    for (const q5_0_case & tc : group_b) {
        run_q5_0_case(vk, cpu, vk_buft, cpu_buft, tc.label, tc.ne0, tc.ne1, tc.ncols, tc.alternating_sign, tc.b_mag, uses_dp4a_q8_1);
    }
}

void run_mxfp4_sb16_bound_case(
        ggml_backend_t vk,
        ggml_backend_buffer_type_t vk_buft,
        const char * label,
        int64_t ne0,
        int64_t ne1,
        int64_t ncols,
        uint8_t e_byte,
        uint8_t q_byte,
        float b_val,
        double expected,
        bool force_prec_f16) {
    GGML_ASSERT((ne0 % 512) == 0);
    const size_t n_blocks = (size_t)(ne0 / 32) * (size_t)ne1;
    std::vector<uint8_t> a_quant(n_blocks * 17u);
    for (size_t b = 0; b < n_blocks; ++b) {
        a_quant[b * 17u] = e_byte;
        memset(a_quant.data() + b * 17u + 1u, q_byte, 16u);
    }
    std::vector<float> b_data((size_t)(ne0 * ncols), b_val);

    ggml_init_params params = { ggml_tensor_overhead() * 16u + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_MXFP4, ne0, ne1);
    ggml_tensor * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ncols);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), a, b);
    if (force_prec_f16) {
        GGML_ASSERT(ggml_prec_set_src(out, GGML_PREC_F16, 1));
    }
    ggml_backend_buffer_ptr buf(alloc_ctx_with_usage(ctx.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
    ggml_backend_tensor_set(a, a_quant.data(), 0, a_quant.size());
    ggml_backend_tensor_set(b, b_data.data(), 0, b_data.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    GGML_ASSERT(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res((size_t)(ne1 * ncols));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

    double max_rel = 0.0;
    for (size_t i = 0; i < res.size(); ++i) {
        if (!std::isfinite(res[i])) {
            fprintf(stderr, "FAIL [%s] non-finite output at %zu: %f\n", label, i, res[i]);
            std::abort();
        }
        const double err = std::abs((double)res[i] - expected);
        const double rel = (expected == 0.0) ? err : err / std::abs(expected);
        const double tol = force_prec_f16 ? 1e-3 : 1e-4;
        max_rel = std::max(max_rel, rel);
        if ((expected == 0.0 && err != 0.0) || (expected != 0.0 && rel > tol)) {
            fprintf(stderr, "FAIL [%s] mismatch at %zu: vk=%.9g expected=%.9g (rel=%.3e)\n",
                    label, i, res[i], expected, rel);
            std::abort();
        }
    }
    printf("[PASS] %s (max_rel=%.3e)\n", label, max_rel);
}

void run_mxfp4_sb16_e251_sparse_case(
        ggml_backend_t vk,
        ggml_backend_buffer_type_t vk_buft,
        const char * label,
        int64_t ncols) {
    const int64_t ne0 = 1024;
    const int64_t ne1 = 256;
    const size_t n_blocks_per_row = (size_t)(ne0 / 32);
    const size_t n_blocks = n_blocks_per_row * (size_t)ne1;
    std::vector<uint8_t> a_quant(n_blocks * 17u, 0u);
    for (int64_t r = 0; r < ne1; ++r) {
        for (size_t blk = 0; blk < n_blocks_per_row; ++blk) {
            a_quant[(size_t)r * n_blocks_per_row * 17u + blk * 17u] = 251u;
        }
        a_quant[(size_t)r * n_blocks_per_row * 17u + 1u] = 0x01u; // elem 0 = +0.5, elem 16 = 0
    }
    std::vector<float> b_data((size_t)(ne0 * ncols), 2032.0f);
    for (int64_t c = 0; c < ncols; ++c) {
        float * col = b_data.data() + (size_t)c * (size_t)ne0;
        for (int64_t i = 2; i < 32; ++i) {
            col[i] = 0.0f;
        }
        col[0] = 16.0f;
        col[1] = 2032.0f;
    }

    ggml_init_params params = { ggml_tensor_overhead() * 16u + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    ggml_tensor * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_MXFP4, ne0, ne1);
    ggml_tensor * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ncols);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), a, b);
    ggml_backend_buffer_ptr buf(alloc_ctx_with_usage(ctx.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
    ggml_backend_tensor_set(a, a_quant.data(), 0, a_quant.size());
    ggml_backend_tensor_set(b, b_data.data(), 0, b_data.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    GGML_ASSERT(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res((size_t)(ne1 * ncols));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));

    const double expected = std::ldexp(1.0, 127);
    double max_rel = 0.0;
    for (size_t i = 0; i < res.size(); ++i) {
        if (!std::isfinite(res[i])) {
            fprintf(stderr, "FAIL [%s] non-finite output at %zu: %f\n", label, i, res[i]);
            std::abort();
        }
        const double rel = std::abs((double)res[i] - expected) / expected;
        max_rel = std::max(max_rel, rel);
        if (rel > 1e-4) {
            fprintf(stderr, "FAIL [%s] mismatch at %zu: vk=%.9g expected=%.9g (rel=%.3e)\n",
                    label, i, res[i], expected, rel);
            std::abort();
        }
    }
    printf("[PASS] %s (max_rel=%.3e)\n", label, max_rel);
}

void test_mxfp4_sb16_bounds_regression(ggml_backend_t vk, ggml_backend_buffer_type_t vk_buft) {
    // Max finite E8M0 (e=254 => d=2^127) with zero weights checks no Inf*0 NaN from premature d*32.
    run_mxfp4_sb16_bound_case(vk, vk_buft, "MXFP4_SB16 e=254 zero weights (b=65504, n=1)",
                              1024, 256, 1, 254u, 0x00u, 65504.0f, 0.0, true);
    run_mxfp4_sb16_bound_case(vk, vk_buft, "MXFP4_SB16 e=254 zero weights cast_y_f16 (n=4)",
                              2048, 4096, 4, 254u, 0x00u, 65504.0f, 0.0, true);
    // High E8M0 (e=244 => d=2^117) uniform w=+0.5, b=1 verifies exact post-loop *32.0 scale (2^126).
    run_mxfp4_sb16_bound_case(vk, vk_buft, "MXFP4_SB16 e=244 uniform w=+0.5, b=1 (n=1)",
                              1024, 256, 1, 244u, 0x11u, 1.0f, std::ldexp(1.0, 126), true);
    // Max weight (+6.0 via nibble 7 => +12 * 0.5) * max finite FP16 b=65504 checks no f16vec2 overflow.
    run_mxfp4_sb16_bound_case(vk, vk_buft, "MXFP4_SB16 max w=+6, b=65504 (n=1)",
                              1024, 256, 1, 127u, 0x77u, 65504.0f, 1024.0 * 6.0 * 65504.0, true);
    run_mxfp4_sb16_bound_case(vk, vk_buft, "MXFP4_SB16 max w=+6, b=65504 cast_y_f16 (n=4)",
                              2048, 4096, 4, 127u, 0x77u, 65504.0f, 2048.0 * 6.0 * 65504.0, true);
    // Default precision DP4A/native path checks within Q8_1 representable range (b=2032.0).
    run_mxfp4_sb16_bound_case(vk, vk_buft, "MXFP4_SB16 default prec max w=+6, b=2032 (n=2)",
                              1024, 256, 2, 127u, 0x77u, 2032.0f, 1024.0 * 6.0 * 2032.0, false);
    // Max finite E8M0 (e=254 => d=2^127) with zero weights under default precision (Q8_1 dsb=16):
    // must multiply (q_sum * 0.5 * dsb) before da so da * dsb does not overflow to Inf * 0 = NaN.
    run_mxfp4_sb16_bound_case(vk, vk_buft, "MXFP4_SB16 default prec e=254 zero weights, b=2032 (n=2)",
                              1024, 256, 2, 254u, 0x00u, 2032.0f, 0.0, false);
    // Preflight n=32 exercises subgroup MMQ on DP4A+GGML_VK_DISABLE_COOPMAT=1 and mul_mm elsewhere.
    run_mxfp4_sb16_bound_case(vk, vk_buft, "MXFP4_SB16 default prec e=254 zero weights, b=2032 (n=32)",
                              1024, 256, 32, 254u, 0x00u, 2032.0f, 0.0, false);
    // Sparse finite E8M0 (e=251 => d=2^124, w[0]=+0.5, b[0]=16, dsb=16) under default precision:
    // true output 2^127 is finite even though naive da * dsb = 2^128 overflows FP32 to +Inf.
    run_mxfp4_sb16_e251_sparse_case(vk, vk_buft, "MXFP4_SB16 default prec e=251 sparse finite 2^127 (n=2)", 2);
    // On n=32, FP16-staged mul_mm stores dequantized w[0]=2^123 in FP16 shmem (>65504); gate e=251 n=32 to MMQ.
    if (detect_dp4a_q8_1_mmq(vk, vk_buft)) {
        printf("[INFO] DP4A Q8_1 MMQ active at n=32: running MXFP4_SB16 e=251 sparse finite MMQ regression.\n");
        run_mxfp4_sb16_e251_sparse_case(vk, vk_buft, "MXFP4_SB16 default prec e=251 sparse finite 2^127 (n=32)", 32);
    } else {
        printf("[INFO] DP4A Q8_1 MMQ inactive at n=32 (mul_mm FP16 shmem active): skipping e=251 n=32 MMQ regression.\n");
    }
}

} // namespace

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_backend_load_all();

    const char * dev_name = argc > 1 ? argv[1] : "Vulkan0";
    ggml_backend_ptr vk(ggml_backend_init_by_name(dev_name, nullptr));
    if (!vk) {
        printf("[SKIP] No %s device available; skipping test-vk-soa-integrity\n", dev_name);
        return 0;
    }
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    GGML_ASSERT(cpu != nullptr);

    ggml_backend_buffer_type_t vk_buft = ggml_backend_get_default_buffer_type(vk.get());
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(cpu.get());

    printf("Testing Vulkan SoA integrity on %s (%s)\n",
           ggml_backend_dev_name(ggml_backend_get_device(vk.get())),
           ggml_backend_dev_description(ggml_backend_get_device(vk.get())));

    std::mt19937 rng(20261212u);

    // P1-1: Quantized KV cache regression (width 1024 = 8 * 128)
    test_p1_kv_cache_regression(vk.get(), cpu.get(), vk_buft, cpu_buft, GGML_TYPE_Q4_0, rng);
    test_p1_kv_cache_regression(vk.get(), cpu.get(), vk_buft, cpu_buft, GGML_TYPE_Q8_0, rng);
    test_p1_kv_cache_regression(vk.get(), cpu.get(), vk_buft, cpu_buft, GGML_TYPE_IQ4_NL, rng);

    // P1-2: Partial transfer & memset integrity across SB8/SB2/SB16 quant types
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4 }) {
        test_p1_2_partial_transfers_for_type(vk.get(), cpu.get(), vk_buft, cpu_buft, type, rng);
    }

    // Q5_0 overflow-safe accumulation & two-sided FP16 bounds regression
    test_q5_0_fp16_bounds_regression(vk.get(), cpu.get(), vk_buft, cpu_buft);

    // MXFP4_SB16 E8M0 no-Inf*0-NaN & sh_agx_pair overflow safety regression
    test_mxfp4_sb16_bounds_regression(vk.get(), vk_buft);

    printf("ALL VK SOA INTEGRITY TESTS PASSED\n");
    return 0;
}
