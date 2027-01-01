#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static void fill(ggml_tensor * t, int salt, bool round_to_half = false) {
    std::vector<float> f(ggml_nelements(t));
    for (size_t i = 0; i < f.size(); ++i) {
        f[i] = std::sin(float(i + salt) * 0.63f) * 0.7f;
        if (round_to_half) {
            f[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(f[i]));
        }
    }
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(f.size());
        ggml_fp32_to_fp16_row(f.data(), h.data(), h.size());
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    } else {
        ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
    }
}

static std::vector<float> values(ggml_tensor * t) {
    std::vector<float> result(ggml_nelements(t));
    ggml_backend_tensor_get(t, result.data(), 0, ggml_nbytes(t));
    return result;
}

static std::vector<float> run(ggml_backend_t backend, int op, ggml_type type, bool invalid_index = false,
        bool round_to_half = false) {
    ggml_context * ctx = ggml_init({1 << 20, nullptr, true});
    CHECK(ctx);
    ggml_tensor * a;
    ggml_tensor * b;
    ggml_tensor * out;
    switch (op) {
        case GGML_OP_MUL_MAT:
            a = ggml_new_tensor_3d(ctx, type, 13, 7, 2);
            b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 13, 5, 4);
            out = ggml_mul_mat(ctx, a, b);
            break;
        case GGML_OP_SSM_CONV:
            a = ggml_new_tensor_3d(ctx, type, 9, 13, 3);
            b = ggml_new_tensor_2d(ctx, type, 4, 13);
            out = ggml_ssm_conv(ctx, a, b);
            break;
        case GGML_OP_GET_ROWS:
            a = ggml_new_tensor_2d(ctx, type, 11, 9);
            b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 5);
            out = ggml_get_rows(ctx, a, b);
            break;
        default:
            std::abort();
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    CHECK(ggml_backend_supports_op(backend, out));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf);
    fill(a, 1, round_to_half);
    if (op == GGML_OP_GET_ROWS) {
        const int32_t indices[] = {8, 0, 3, 8, invalid_index ? -1 : 2};
        ggml_backend_tensor_set(b, indices, 0, sizeof(indices));
    } else {
        fill(b, 8, round_to_half);
    }
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    CHECK(status == (invalid_index ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS));
    auto result = invalid_index ? std::vector<float>{} : values(out);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return result;
}

static void check_scheduler(ggml_backend_t ane, ggml_backend_t cpu, bool im2col) {
    ggml_context * ctx = ggml_init({1 << 20, nullptr, true});
    CHECK(ctx);
    ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 9, 8, 2);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8);
    ggml_tensor * conv;
    ggml_tensor * node;
    if (im2col) {
        a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 9, 8);
        b = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 4, 1, 8);
        conv = ggml_conv_1d_dw(ctx, b, a, 2, 1, 1);
        node = conv->src[0]; // MUL_MAT after IM2COL, not a separate enum
    } else {
        conv = ggml_ssm_conv(ctx, a, b);
        node = conv;
    }
    ggml_set_input(a);
    ggml_set_input(b);
    ggml_tensor * silu = ggml_silu(ctx, conv);
    CHECK(!ggml_backend_supports_op(ane, silu));
    ggml_tensor * strided = ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5, 9));
    CHECK(!ggml_backend_supports_op(ane, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 9, 7), strided)));
    ggml_tensor * quant = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 32, 4);
    CHECK(!ggml_backend_supports_op(ane, ggml_mul_mat(ctx, quant, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 3))));
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, silu);

    ggml_backend_t backends[] = {ane, cpu};
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    CHECK(sched && ggml_backend_sched_alloc_graph(sched, graph));
    CHECK(ggml_backend_sched_get_tensor_backend(sched, node) == ane);
    CHECK(ggml_backend_sched_get_tensor_backend(sched, silu) == cpu);
    fill(a, 4);
    fill(b, 8);
    CHECK(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    const auto actual = values(silu);
    ggml_backend_sched_free(sched);
    ggml_free(ctx);

    // Check one sample of the entire split graph, including the CPU consumer.
    const int start = im2col ? -1 : 0;
    float expected = 0;
    for (int i = 0; i < 4; ++i) {
        if (i + start >= 0) {
            float x = std::sin(float(i + start + 4) * 0.63f) * 0.7f;
            float w = std::sin(float(i + 8) * 0.63f) * 0.7f;
            if (im2col) {
                x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
                w = ggml_fp16_to_fp32(ggml_fp32_to_fp16(w));
            }
            expected += x * w;
        }
    }
    expected /= 1 + std::exp(-expected);
    CHECK(std::abs(actual[0] - expected) < 1e-5f);
}

static void check_shim(ggml_backend_t ane, bool fail, bool bad_layout, bool baked) {
    ggml_context * ctx = ggml_init({1 << 20, nullptr, true});
    CHECK(ctx);
    auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 2);
    auto * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 3, 2);
    auto * out = ggml_mul_mat(ctx, a, b);
    ggml_set_name(a, "test.weight");
    CHECK(!ggml_backend_supports_op(ane, ggml_mul_mat(ctx, b, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 3))));
    if (bad_layout || baked) {
        CHECK(!ggml_backend_supports_op(ane, out));
    }
    if (!bad_layout) {
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        auto * buf = ggml_backend_alloc_ctx_tensors(ctx, ane);
        CHECK(buf);
        const float av[] = {1, 2, 3, 4, 5, 6};
        if (baked) {
            const std::string dir = std::getenv("GGML_ANE_PROGRAM_DIR");
            std::ofstream weights(dir + "/MUL_MAT-3x2x1x1-3x2x1x1-w-test.weight.weights.f16", std::ios::binary);
            ggml_fp16_t half[6];
            ggml_fp32_to_fp16_row(av, half, 6);
            CHECK(weights.write(reinterpret_cast<const char *>(half), sizeof(half)));
            weights.close();
            CHECK(weights);
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        const float bv[] = {1, 0, 0, 0, 1, 0};
        ggml_fp16_t bh[6];
        ggml_fp32_to_fp16_row(bv, bh, 6);
        ggml_backend_tensor_set(a, av, 0, sizeof(av));
        ggml_backend_tensor_set(b, bh, 0, sizeof(bh));
        CHECK(ggml_backend_supports_op(ane, out));
        const std::vector<float> sentinel(4, -1.0f);
        ggml_backend_tensor_set(out, sentinel.data(), 0, ggml_nbytes(out));
        CHECK(ggml_backend_graph_compute(ane, graph) == (fail ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS));
        CHECK(values(out) == (fail ? sentinel : std::vector<float>{1, 4, 2, 5}));
        if (baked) {
            ggml_set_name(a, "other.weight");
            CHECK(!ggml_backend_supports_op(ane, out));
            ggml_set_name(a, "test.weight");
            const float wrong = 7;
            ggml_backend_tensor_set(a, &wrong, 0, sizeof(wrong));
            CHECK(!ggml_backend_supports_op(ane, out));
            CHECK(ggml_backend_graph_compute(ane, graph) == GGML_STATUS_FAILED);
        }
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const bool available = ggml_backend_dev_by_name("ANE") != nullptr;
    CHECK(argc == 2);
    if (std::strcmp(argv[1], "absent") == 0) {
        CHECK(!available);
        return 0;
    }
    CHECK(available);
    ggml_backend_t ane = ggml_backend_init_by_name("ANE", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(ane && cpu);
    const bool mock = std::strcmp(argv[1], "mock") == 0;
    if (!mock) {
        check_shim(ane, std::strcmp(argv[1], "shim-fail") == 0, std::strcmp(argv[1], "bad-layout") == 0,
                std::strcmp(argv[1], "baked") == 0);
        ggml_backend_free(cpu);
        ggml_backend_free(ane);
        return 0;
    }
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (int op : {GGML_OP_MUL_MAT, GGML_OP_SSM_CONV, GGML_OP_GET_ROWS}) {
            // The CPU SSM_CONV takes F32, so widen precisely the FP16 values used by ANE.
            const bool widen = type == GGML_TYPE_F16 && op == GGML_OP_SSM_CONV;
            const auto want = run(cpu, op, widen ? GGML_TYPE_F32 : type, false, widen);
            const auto got = run(ane, op, type);
            CHECK(got.size() == want.size() && !got.empty());
            for (size_t i = 0; i < want.size(); ++i) {
                CHECK(std::abs(got[i] - want[i]) < (type == GGML_TYPE_F16 ? 3e-3f : 1e-5f));
            }
        }
    }
    run(ane, GGML_OP_GET_ROWS, GGML_TYPE_F32, true);
    check_scheduler(ane, cpu, false);
    check_scheduler(ane, cpu, true);
    ggml_backend_free(cpu);
    ggml_backend_free(ane);
    return 0;
}
