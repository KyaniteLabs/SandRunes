#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

static constexpr uint32_t CANARY_WORD = 0xDEADBEEFu;
static constexpr int64_t CANARY_FLOATS = 256; // 1024 bytes (>= maxVulkanMinOffsetAlignment)

struct ggml_context_ptr {
    ggml_context * ctx {};
    explicit ggml_context_ptr(ggml_context * c = nullptr) : ctx(c) {}
    ~ggml_context_ptr() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
    ggml_context * get() const { return ctx; }
    ggml_context_ptr(const ggml_context_ptr &) = delete;
    ggml_context_ptr & operator=(const ggml_context_ptr &) = delete;
};

struct ggml_backend_ptr {
    ggml_backend_t backend {};
    explicit ggml_backend_ptr(ggml_backend_t b = nullptr) : backend(b) {}
    ~ggml_backend_ptr() {
        if (backend) {
            ggml_backend_free(backend);
        }
    }
    ggml_backend_t get() const { return backend; }
    operator bool() const { return backend != nullptr; }
    ggml_backend_ptr(const ggml_backend_ptr &) = delete;
    ggml_backend_ptr & operator=(const ggml_backend_ptr &) = delete;
};

struct ggml_backend_buffer_ptr {
    ggml_backend_buffer_t buf {};
    explicit ggml_backend_buffer_ptr(ggml_backend_buffer_t b = nullptr) : buf(b) {}
    ~ggml_backend_buffer_ptr() {
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
    }
    ggml_backend_buffer_t get() const { return buf; }
    ggml_backend_buffer_ptr(const ggml_backend_buffer_ptr &) = delete;
    ggml_backend_buffer_ptr & operator=(const ggml_backend_buffer_ptr &) = delete;
};

typedef void * (*fusion_get_t)(ggml_backend_dev_t);
typedef void (*fusion_stats_init_t)(void *);
typedef void (*fusion_stats_reset_t)(void *);
typedef int (*fusion_stats_get_t)(void *, const char **, uint64_t *, int);

struct fusion_probe {
    void * finfo {};
    fusion_stats_init_t init {};
    fusion_stats_reset_t reset {};
    fusion_stats_get_t get {};
    bool available = false;

    explicit fusion_probe(ggml_backend_dev_t dev) {
        auto * reg = ggml_backend_dev_backend_reg(dev);
        auto fn_get = (fusion_get_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_get");
        init  = (fusion_stats_init_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_init");
        reset = (fusion_stats_reset_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_reset");
        get   = (fusion_stats_get_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_get");
        if (fn_get && init && reset && get) {
            finfo = fn_get(dev);
            if (finfo) {
                init(finfo);
                available = true;
            }
        }
    }

    void clear() const {
        if (available) {
            reset(finfo);
        }
    }

    uint64_t count(const char * label) const {
        if (!available) {
            return 0;
        }
        int n = get(finfo, nullptr, nullptr, 0);
        if (n <= 0) {
            return 0;
        }
        std::vector<const char *> labels((size_t) n);
        std::vector<uint64_t> counts((size_t) n);
        int got = get(finfo, labels.data(), counts.data(), n);
        for (int i = 0; i < got; ++i) {
            if (labels[i] && std::strcmp(labels[i], label) == 0) {
                return counts[i];
            }
        }
        return 0;
    }
};

ggml_backend_buffer_t alloc_ctx(ggml_context * ctx, ggml_backend_buffer_type_t buft, enum ggml_backend_buffer_usage usage) {
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    GGML_ASSERT(buf != nullptr);
    ggml_backend_buffer_set_usage(buf, usage);
    return buf;
}

std::vector<float> make_random_floats(size_t n, float scale, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

std::vector<uint8_t> make_weight_bytes(ggml_type type, int64_t k, int64_t m, std::mt19937 & rng) {
    const float std_scale = 1.2f / std::sqrt((float) std::max<int64_t>(k, 1));
    std::vector<float> f32 = make_random_floats((size_t) (k * m), std_scale, rng);
    if (type == GGML_TYPE_F32) {
        std::vector<uint8_t> bytes(f32.size() * sizeof(float));
        std::memcpy(bytes.data(), f32.data(), bytes.size());
        return bytes;
    }
    std::vector<uint8_t> out(ggml_row_size(type, k) * (size_t) m);
    ggml_quantize_chunk(type, f32.data(), out.data(), 0, m, k, nullptr);
    return out;
}

void init_canary_buffer(ggml_tensor * backing, int64_t total_floats) {
    std::vector<uint32_t> pattern((size_t) total_floats, CANARY_WORD);
    ggml_backend_tensor_set(backing, pattern.data(), 0, pattern.size() * sizeof(uint32_t));
}

std::vector<float> read_guarded_floats(ggml_tensor * backing, int64_t m, const char * tag) {
    const int64_t total = CANARY_FLOATS + m + CANARY_FLOATS;
    std::vector<uint32_t> raw((size_t) total);
    ggml_backend_tensor_get(backing, raw.data(), 0, raw.size() * sizeof(uint32_t));
    for (int64_t i = 0; i < CANARY_FLOATS; ++i) {
        if (raw[(size_t) i] != CANARY_WORD) {
            std::fprintf(stderr, "FAIL [%s] pre-canary corrupted at word %lld: 0x%08x\n",
                tag, (long long) i, raw[(size_t) i]);
            std::abort();
        }
        const int64_t tail_idx = CANARY_FLOATS + m + i;
        if (raw[(size_t) tail_idx] != CANARY_WORD) {
            std::fprintf(stderr, "FAIL [%s] post-canary corrupted at word %lld: 0x%08x\n",
                tag, (long long) i, raw[(size_t) tail_idx]);
            std::abort();
        }
    }
    std::vector<float> res((size_t) m);
    std::memcpy(res.data(), raw.data() + CANARY_FLOATS, (size_t) m * sizeof(float));
    return res;
}

void check_vectors_close(const std::vector<float> & got, const std::vector<float> & ref, ggml_type wtype, const char * tag) {
    GGML_ASSERT(got.size() == ref.size());
    double err2 = 0.0;
    double ref2 = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "FAIL [%s] non-finite output at %zu (got=%f ref=%f)\n",
                tag, i, got[i], ref[i]);
            std::abort();
        }
        const double d = (double) got[i] - (double) ref[i];
        err2 += d * d;
        ref2 += (double) ref[i] * (double) ref[i];
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
    }
    const double nmse = ref2 > 1e-6 ? (err2 / ref2) : err2;
    const double max_nmse = (wtype == GGML_TYPE_F32 || wtype == GGML_TYPE_F16) ? 2e-5 : 1e-3;
    const float max_err = (wtype == GGML_TYPE_F32 || wtype == GGML_TYPE_F16) ? 2e-3f : 2e-1f;
    // Tiny odd-tail vectors (e.g. m=1) can have near-zero |ref| where ~1e-3 Q8_0 CPU activation
    // quantization noise inflates relative NMSE despite negligible absolute error.
    const bool tiny_quant_ok = (wtype != GGML_TYPE_F32 && wtype != GGML_TYPE_F16 && got.size() <= 4u && max_abs <= 5e-3f);
    if ((!tiny_quant_ok && nmse > max_nmse) || max_abs > max_err) {
        std::fprintf(stderr, "FAIL [%s] parity mismatch: nmse=%.6e (limit %.1e) max_abs=%.6g (limit %.3g)\n",
            tag, nmse, max_nmse, max_abs, max_err);
        std::abort();
    }
}

void run_qkv_case(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        const fusion_probe & probe,
        bool expect_fused,
        ggml_type wtype,
        enum ggml_backend_buffer_usage wusage,
        int64_t k,
        int64_t m0,
        int64_t m1,
        int64_t m2,
        std::mt19937 & rng,
        const char * label) {
    auto w0_bytes = make_weight_bytes(wtype, k, m0, rng);
    auto w1_bytes = make_weight_bytes(wtype, k, m1, rng);
    auto w2_bytes = make_weight_bytes(wtype, k, m2, rng);
    auto x_floats = make_random_floats((size_t) k, 1.0f, rng);

    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };

    // CPU reference
    ggml_context_ptr ctx_c(ggml_init(params));
    ggml_tensor * cw0 = ggml_new_tensor_2d(ctx_c.get(), wtype, k, m0);
    ggml_tensor * cw1 = ggml_new_tensor_2d(ctx_c.get(), wtype, k, m1);
    ggml_tensor * cw2 = ggml_new_tensor_2d(ctx_c.get(), wtype, k, m2);
    ggml_tensor * cx  = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, k, 1);
    ggml_tensor * cd0 = ggml_mul_mat(ctx_c.get(), cw0, cx);
    ggml_tensor * cd1 = ggml_mul_mat(ctx_c.get(), cw1, cx);
    ggml_tensor * cd2 = ggml_mul_mat(ctx_c.get(), cw2, cx);
    ggml_backend_buffer_ptr cbuf(alloc_ctx(ctx_c.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(cw0, w0_bytes.data(), 0, w0_bytes.size());
    ggml_backend_tensor_set(cw1, w1_bytes.data(), 0, w1_bytes.size());
    ggml_backend_tensor_set(cw2, w2_bytes.data(), 0, w2_bytes.size());
    ggml_backend_tensor_set(cx,  x_floats.data(), 0, x_floats.size() * sizeof(float));

    ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
    ggml_build_forward_expand(gf_c, cd0);
    ggml_build_forward_expand(gf_c, cd1);
    ggml_build_forward_expand(gf_c, cd2);
    GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_c) == GGML_STATUS_SUCCESS);

    std::vector<float> ref0((size_t) m0), ref1((size_t) m1), ref2((size_t) m2);
    ggml_backend_tensor_get(cd0, ref0.data(), 0, ref0.size() * sizeof(float));
    ggml_backend_tensor_get(cd1, ref1.data(), 0, ref1.size() * sizeof(float));
    ggml_backend_tensor_get(cd2, ref2.data(), 0, ref2.size() * sizeof(float));

    // Vulkan with canary-guarded output backing tensors
    ggml_context_ptr ctx_vw(ggml_init(params));
    ggml_tensor * vw0 = ggml_new_tensor_2d(ctx_vw.get(), wtype, k, m0);
    ggml_tensor * vw1 = ggml_new_tensor_2d(ctx_vw.get(), wtype, k, m1);
    ggml_tensor * vw2 = ggml_new_tensor_2d(ctx_vw.get(), wtype, k, m2);
    ggml_backend_buffer_ptr vbuf_w(alloc_ctx(ctx_vw.get(), vk_buft, wusage));
    ggml_backend_tensor_set(vw0, w0_bytes.data(), 0, w0_bytes.size());
    ggml_backend_tensor_set(vw1, w1_bytes.data(), 0, w1_bytes.size());
    ggml_backend_tensor_set(vw2, w2_bytes.data(), 0, w2_bytes.size());

    ggml_context_ptr ctx_va(ggml_init(params));
    ggml_tensor * vx = ggml_new_tensor_2d(ctx_va.get(), GGML_TYPE_F32, k, 1);
    ggml_tensor * vpad0 = ggml_new_tensor_1d(ctx_va.get(), GGML_TYPE_F32, CANARY_FLOATS + m0 + CANARY_FLOATS);
    ggml_tensor * vpad1 = ggml_new_tensor_1d(ctx_va.get(), GGML_TYPE_F32, CANARY_FLOATS + m1 + CANARY_FLOATS);
    ggml_tensor * vpad2 = ggml_new_tensor_1d(ctx_va.get(), GGML_TYPE_F32, CANARY_FLOATS + m2 + CANARY_FLOATS);
    ggml_tensor * g0 = ggml_view_2d(ctx_va.get(), vpad0, m0, 1, (size_t) m0 * sizeof(float), (size_t) CANARY_FLOATS * sizeof(float));
    ggml_tensor * g1 = ggml_view_2d(ctx_va.get(), vpad1, m1, 1, (size_t) m1 * sizeof(float), (size_t) CANARY_FLOATS * sizeof(float));
    ggml_tensor * g2 = ggml_view_2d(ctx_va.get(), vpad2, m2, 1, (size_t) m2 * sizeof(float), (size_t) CANARY_FLOATS * sizeof(float));
    g0->op = GGML_OP_MUL_MAT; g0->src[0] = vw0; g0->src[1] = vx;
    g1->op = GGML_OP_MUL_MAT; g1->src[0] = vw1; g1->src[1] = vx;
    g2->op = GGML_OP_MUL_MAT; g2->src[0] = vw2; g2->src[1] = vx;

    ggml_backend_buffer_ptr vbuf_a(alloc_ctx(ctx_va.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(vx, x_floats.data(), 0, x_floats.size() * sizeof(float));
    init_canary_buffer(vpad0, CANARY_FLOATS + m0 + CANARY_FLOATS);
    init_canary_buffer(vpad1, CANARY_FLOATS + m1 + CANARY_FLOATS);
    init_canary_buffer(vpad2, CANARY_FLOATS + m2 + CANARY_FLOATS);

    ggml_cgraph * gf_v = ggml_new_graph(ctx_va.get());
    ggml_build_forward_expand(gf_v, g0);
    ggml_build_forward_expand(gf_v, g1);
    ggml_build_forward_expand(gf_v, g2);

    probe.clear();
    GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
    const uint64_t hits = probe.count("QKV_MMV");
    if (expect_fused && hits != 1) {
        std::fprintf(stderr, "FAIL [%s] expected QKV_MMV=1, got %llu\n", label, (unsigned long long) hits);
        std::abort();
    }
    if (!expect_fused && hits != 0) {
        std::fprintf(stderr, "FAIL [%s] expected QKV_MMV=0, got %llu\n", label, (unsigned long long) hits);
        std::abort();
    }

    auto got0 = read_guarded_floats(vpad0, m0, label);
    auto got1 = read_guarded_floats(vpad1, m1, label);
    auto got2 = read_guarded_floats(vpad2, m2, label);
    check_vectors_close(got0, ref0, wtype, label);
    check_vectors_close(got1, ref1, wtype, label);
    check_vectors_close(got2, ref2, wtype, label);
    std::printf("[PASS] QKV %s (%s hits=%llu)\n", label, expect_fused ? "fused" : "unfused", (unsigned long long) hits);
}

enum swiglu_graph_kind {
    SW_B1_GLU_GU = 0,
    SW_B1_GLU_UG = 1,
    SW_B2A_GU    = 2,
    SW_B2A_UG    = 3,
    SW_B2B       = 4,
};

ggml_tensor * build_swiglu_subgraph(
        ggml_context * ctx,
        swiglu_graph_kind kind,
        ggml_tensor * w_gate,
        ggml_tensor * w_up,
        ggml_tensor * x,
        ggml_tensor ** out_gate = nullptr) {
    ggml_tensor * mm0 = nullptr;
    ggml_tensor * mm1 = nullptr;
    ggml_tensor * out = nullptr;
    switch (kind) {
        case SW_B1_GLU_GU:
            mm0 = ggml_mul_mat(ctx, w_gate, x);
            mm1 = ggml_mul_mat(ctx, w_up, x);
            out = ggml_swiglu_split(ctx, mm0, mm1);
            if (out_gate) *out_gate = mm0;
            return out;
        case SW_B1_GLU_UG:
            mm0 = ggml_mul_mat(ctx, w_up, x);
            mm1 = ggml_mul_mat(ctx, w_gate, x);
            out = ggml_swiglu_split(ctx, mm1, mm0);
            if (out_gate) *out_gate = mm1;
            return out;
        case SW_B2A_GU: {
            mm0 = ggml_mul_mat(ctx, w_gate, x);
            mm1 = ggml_mul_mat(ctx, w_up, x);
            ggml_tensor * s = ggml_silu(ctx, mm0);
            out = ggml_mul(ctx, s, mm1);
            if (out_gate) *out_gate = mm0;
            return out;
        }
        case SW_B2A_UG: {
            mm0 = ggml_mul_mat(ctx, w_up, x);
            mm1 = ggml_mul_mat(ctx, w_gate, x);
            ggml_tensor * s = ggml_silu(ctx, mm1);
            out = ggml_mul(ctx, mm0, s);
            if (out_gate) *out_gate = mm1;
            return out;
        }
        case SW_B2B: {
            mm0 = ggml_mul_mat(ctx, w_gate, x);
            ggml_tensor * s = ggml_silu(ctx, mm0);
            mm1 = ggml_mul_mat(ctx, w_up, x);
            out = ggml_mul(ctx, s, mm1);
            if (out_gate) *out_gate = mm0;
            return out;
        }
    }
    return nullptr;
}

void run_swiglu_case(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        const fusion_probe & probe,
        bool expect_fused,
        swiglu_graph_kind kind,
        ggml_type wtype,
        enum ggml_backend_buffer_usage wusage,
        int64_t k,
        int64_t m,
        std::mt19937 & rng,
        const char * label) {
    auto wg_bytes = make_weight_bytes(wtype, k, m, rng);
    auto wu_bytes = make_weight_bytes(wtype, k, m, rng);
    auto x_floats = make_random_floats((size_t) k, 1.0f, rng);

    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };

    ggml_context_ptr ctx_c(ggml_init(params));
    ggml_tensor * cwg = ggml_new_tensor_2d(ctx_c.get(), wtype, k, m);
    ggml_tensor * cwu = ggml_new_tensor_2d(ctx_c.get(), wtype, k, m);
    ggml_tensor * cx  = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, k, 1);
    ggml_tensor * cd  = build_swiglu_subgraph(ctx_c.get(), kind, cwg, cwu, cx);
    ggml_backend_buffer_ptr cbuf(alloc_ctx(ctx_c.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(cwg, wg_bytes.data(), 0, wg_bytes.size());
    ggml_backend_tensor_set(cwu, wu_bytes.data(), 0, wu_bytes.size());
    ggml_backend_tensor_set(cx,  x_floats.data(), 0, x_floats.size() * sizeof(float));

    ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
    ggml_build_forward_expand(gf_c, cd);
    GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_c) == GGML_STATUS_SUCCESS);

    std::vector<float> ref((size_t) m);
    ggml_backend_tensor_get(cd, ref.data(), 0, ref.size() * sizeof(float));

    ggml_context_ptr ctx_vw(ggml_init(params));
    ggml_tensor * vwg = ggml_new_tensor_2d(ctx_vw.get(), wtype, k, m);
    ggml_tensor * vwu = ggml_new_tensor_2d(ctx_vw.get(), wtype, k, m);
    ggml_backend_buffer_ptr vbuf_w(alloc_ctx(ctx_vw.get(), vk_buft, wusage));
    ggml_backend_tensor_set(vwg, wg_bytes.data(), 0, wg_bytes.size());
    ggml_backend_tensor_set(vwu, wu_bytes.data(), 0, wu_bytes.size());

    ggml_context_ptr ctx_va(ggml_init(params));
    ggml_tensor * vx   = ggml_new_tensor_2d(ctx_va.get(), GGML_TYPE_F32, k, 1);
    ggml_tensor * vpad = ggml_new_tensor_1d(ctx_va.get(), GGML_TYPE_F32, CANARY_FLOATS + m + CANARY_FLOATS);
    ggml_tensor * vd   = build_swiglu_subgraph(ctx_va.get(), kind, vwg, vwu, vx);

    // Put output inside canary-surrounded backing tensor while keeping exact op/src structure
    ggml_tensor * vd_guard = ggml_view_2d(ctx_va.get(), vpad, m, 1, (size_t) m * sizeof(float), (size_t) CANARY_FLOATS * sizeof(float));
    vd_guard->op = vd->op;
    vd_guard->flags = vd->flags;
    std::memcpy(vd_guard->op_params, vd->op_params, sizeof(vd->op_params));
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        vd_guard->src[s] = vd->src[s];
    }

    ggml_backend_buffer_ptr vbuf_a(alloc_ctx(ctx_va.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(vx, x_floats.data(), 0, x_floats.size() * sizeof(float));
    init_canary_buffer(vpad, CANARY_FLOATS + m + CANARY_FLOATS);

    ggml_cgraph * gf_v = ggml_new_graph(ctx_va.get());
    ggml_build_forward_expand(gf_v, vd_guard);

    probe.clear();
    GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
    const uint64_t hits = probe.count("SWIGLU_MMV");
    if (expect_fused && hits != 1) {
        std::fprintf(stderr, "FAIL [%s] expected SWIGLU_MMV=1, got %llu\n", label, (unsigned long long) hits);
        std::abort();
    }
    if (!expect_fused && hits != 0) {
        std::fprintf(stderr, "FAIL [%s] expected SWIGLU_MMV=0, got %llu\n", label, (unsigned long long) hits);
        std::abort();
    }

    auto got = read_guarded_floats(vpad, m, label);
    check_vectors_close(got, ref, wtype, label);
    std::printf("[PASS] SwiGLU %s (%s hits=%llu)\n", label, expect_fused ? "fused" : "unfused", (unsigned long long) hits);
}

void run_q4k_outlier_swiglu_test(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        const fusion_probe & probe,
        bool expect_fused) {
    // Regression test for fused Q4_K SwiGLU partial-accumulator FP16 overflow:
    // with d = 2^-10 (0x1400), dmin = 0, sc = 1, and all 4-bit weights = 15 (0xFF),
    // 8-product lane sums at activation = +/-600 / +1024 reach +/-72,000 / 122,880 > 65,504
    // BEFORE multiplying by d, producing Inf/NaN if partial sums use f16vec2.
    const int64_t k = 256;
    const int64_t m = 64;
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_K, k); // 144 bytes per 256-weight superblock
    GGML_ASSERT(row_bytes == 144u);
    std::vector<uint8_t> w_bytes(row_bytes * (size_t) m, 0u);
    for (int64_t row = 0; row < m; ++row) {
        uint8_t * blk = w_bytes.data() + (size_t) row * row_bytes;
        // fp16 d = 2^-10 (0x1400, little-endian), dmin = 0.0 (0x0000)
        blk[0] = 0x00u;
        blk[1] = 0x14u;
        blk[2] = 0x00u;
        blk[3] = 0x00u;
        // scales[0..3] = 1 (sc0..sc3 = 1, upper bits of sc4..sc7 = 0),
        // scales[4..7] = 0 (m0..m3 = 0), scales[8..11] = 1 (low nibble sc4..sc7 = 1, m4..m7 = 0)
        for (int i = 0; i < 4; ++i) {
            blk[4 + i]  = 0x01u;
            blk[8 + i]  = 0x00u;
            blk[12 + i] = 0x01u;
        }
        // all 128 quant bytes = 0xFF -> every low/high nibble = 15
        std::memset(blk + 16, 0xFF, 128);
    }

    const float outlier_vals[] = { 600.0f, 1024.0f, -600.0f };
    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    for (float act_val : outlier_vals) {
        std::vector<float> x_floats((size_t) k, act_val);
        char label[64];
        std::snprintf(label, sizeof(label), "q4_K_outlier_swiglu_x%.0f", act_val);

        // CPU reference
        ggml_context_ptr ctx_c(ggml_init(params));
        ggml_tensor * cwg = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_K, k, m);
        ggml_tensor * cwu = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_K, k, m);
        ggml_tensor * cx  = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * cd  = build_swiglu_subgraph(ctx_c.get(), SW_B1_GLU_GU, cwg, cwu, cx);
        ggml_backend_buffer_ptr cbuf(alloc_ctx(ctx_c.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(cwg, w_bytes.data(), 0, w_bytes.size());
        ggml_backend_tensor_set(cwu, w_bytes.data(), 0, w_bytes.size());
        ggml_backend_tensor_set(cx,  x_floats.data(), 0, x_floats.size() * sizeof(float));
        ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
        ggml_build_forward_expand(gf_c, cd);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_c) == GGML_STATUS_SUCCESS);
        std::vector<float> ref((size_t) m);
        ggml_backend_tensor_get(cd, ref.data(), 0, ref.size() * sizeof(float));

        // Vulkan fused path
        ggml_context_ptr ctx_vw(ggml_init(params)), ctx_va(ggml_init(params));
        ggml_tensor * vwg  = ggml_new_tensor_2d(ctx_vw.get(), GGML_TYPE_Q4_K, k, m);
        ggml_tensor * vwu  = ggml_new_tensor_2d(ctx_vw.get(), GGML_TYPE_Q4_K, k, m);
        ggml_tensor * vx   = ggml_new_tensor_2d(ctx_va.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * vpad = ggml_new_tensor_1d(ctx_va.get(), GGML_TYPE_F32, CANARY_FLOATS + m + CANARY_FLOATS);
        ggml_tensor * vd   = build_swiglu_subgraph(ctx_va.get(), SW_B1_GLU_GU, vwg, vwu, vx);
        // Pin F32 activations on both Vulkan matmuls so DP4A/MMVQ devices exercise the FP32-B fused Q4_K path
        GGML_ASSERT(ggml_prec_set_src(vd->src[0], GGML_PREC_F32, 1));
        GGML_ASSERT(ggml_prec_set_src(vd->src[1], GGML_PREC_F32, 1));
        ggml_tensor * vd_guard = ggml_view_2d(ctx_va.get(), vpad, m, 1, (size_t) m * sizeof(float),
                                              (size_t) CANARY_FLOATS * sizeof(float));
        vd_guard->op = vd->op;
        vd_guard->src[0] = vd->src[0];
        vd_guard->src[1] = vd->src[1];
        std::memcpy(vd_guard->op_params, vd->op_params, sizeof(vd->op_params));

        ggml_backend_buffer_ptr vwbuf(alloc_ctx(ctx_vw.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
        ggml_backend_buffer_ptr vabuf(alloc_ctx(ctx_va.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vwg, w_bytes.data(), 0, w_bytes.size());
        ggml_backend_tensor_set(vwu, w_bytes.data(), 0, w_bytes.size());
        ggml_backend_tensor_set(vx,  x_floats.data(), 0, x_floats.size() * sizeof(float));
        init_canary_buffer(vpad, CANARY_FLOATS + m + CANARY_FLOATS);

        ggml_cgraph * gf_v = ggml_new_graph(ctx_va.get());
        ggml_build_forward_expand(gf_v, vd_guard);

        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
        const uint64_t hits = probe.count("SWIGLU_MMV");
        if (expect_fused && hits != 1) {
            std::fprintf(stderr, "FAIL [%s] expected SWIGLU_MMV=1, got %llu\n", label, (unsigned long long) hits);
            std::abort();
        }
        if (!expect_fused && hits != 0) {
            std::fprintf(stderr, "FAIL [%s] expected SWIGLU_MMV=0, got %llu\n", label, (unsigned long long) hits);
            std::abort();
        }

        auto got = read_guarded_floats(vpad, m, label);
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
                std::fprintf(stderr, "FAIL [%s] non-finite output at %zu (got=%f ref=%f)\n",
                    label, i, got[i], ref[i]);
                std::abort();
            }
            const float denom = std::max(1.0f, std::fabs(ref[i]));
            const float rel = std::fabs(got[i] - ref[i]) / denom;
            if (rel > 1e-4f) {
                std::fprintf(stderr, "FAIL [%s] outlier mismatch at %zu: got=%.6g ref=%.6g rel=%.6g\n",
                    label, i, got[i], ref[i], rel);
                std::abort();
            }
        }
        std::printf("[PASS] SwiGLU %s (got[0]=%.2f ref[0]=%.2f hits=%llu)\n",
            label, got[0], ref[0], (unsigned long long) hits);
    }
}

void run_q5k_iq4nl_outlier_swiglu_test(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        const fusion_probe & probe,
        bool expect_q5k_fused,
        bool expect_iq4nl_fused,
        bool expect_q4k_fused) {
    // Regression test for fused Q5_K and IQ4_NL/IQ4_NL_SB8 SwiGLU FP32 accumulation safety:
    // verifies large +/-600, +1024, and +40000 outlier activations produce finite FP32 results
    // matching analytical FP64 truth (catching any accidental FP16 product/sum accumulation).
    // K=768 satisfies ggml_vk_iq4_nl_shape_sb8_eligible (ne[0] >= 768 && ne[0] % 256 == 0)
    // so the WEIGHTS case genuinely repacks and executes fused IQ4_NL_SB8.
    const int64_t k = 768;
    const int64_t m = 64;
    const float outlier_vals[] = { 600.0f, 1024.0f, -600.0f, 40000.0f };
    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };

    auto run_one = [&](ggml_type wtype, enum ggml_backend_buffer_usage wusage,
                       int64_t k_cur, const std::vector<uint8_t> & w_bytes,
                       double weight_sum_per_elem, const char * prefix,
                       bool pin_f32_act, bool expect_fused,
                       const std::vector<float> & acts, double rel_tol) {
        for (float act_val : acts) {
            std::vector<float> x_floats((size_t) k_cur, act_val);
            char label[112];
            std::snprintf(label, sizeof(label), "%s_outlier_swiglu_x%.0f", prefix, act_val);

            // Exact analytical FP64 ground truth (CPU quantizes F32 activations to Q8_0 for IQ4_NL,
            // which introduces ~0.07% activation rounding error unrelated to FP32 GPU accumulation).
            const double dot_exact = (double) k_cur * weight_sum_per_elem * (double) act_val;
            const double ref_exact = (dot_exact < -80.0) ? 0.0 : ((dot_exact / (1.0 + std::exp(-dot_exact))) * dot_exact);

            ggml_context_ptr ctx_vw(ggml_init(params)), ctx_va(ggml_init(params));
            ggml_tensor * vwg  = ggml_new_tensor_2d(ctx_vw.get(), wtype, k_cur, m);
            ggml_tensor * vwu  = ggml_new_tensor_2d(ctx_vw.get(), wtype, k_cur, m);
            ggml_tensor * vx   = ggml_new_tensor_2d(ctx_va.get(), GGML_TYPE_F32, k_cur, 1);
            ggml_tensor * vpad = ggml_new_tensor_1d(ctx_va.get(), GGML_TYPE_F32, CANARY_FLOATS + m + CANARY_FLOATS);
            ggml_tensor * vd   = build_swiglu_subgraph(ctx_va.get(), SW_B1_GLU_GU, vwg, vwu, vx);
            if (pin_f32_act) {
                // Pin F32 activations so DP4A devices exercise FP32-B fused kernels.
                GGML_ASSERT(ggml_prec_set_src(vd->src[0], GGML_PREC_F32, 1));
                GGML_ASSERT(ggml_prec_set_src(vd->src[1], GGML_PREC_F32, 1));
            }
            ggml_tensor * vd_guard = ggml_view_2d(ctx_va.get(), vpad, m, 1, (size_t) m * sizeof(float),
                                                  (size_t) CANARY_FLOATS * sizeof(float));
            vd_guard->op = vd->op;
            vd_guard->src[0] = vd->src[0];
            vd_guard->src[1] = vd->src[1];
            std::memcpy(vd_guard->op_params, vd->op_params, sizeof(vd->op_params));

            ggml_backend_buffer_ptr vwbuf(alloc_ctx(ctx_vw.get(), vk_buft, wusage));
            ggml_backend_buffer_ptr vabuf(alloc_ctx(ctx_va.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
            ggml_backend_tensor_set(vwg, w_bytes.data(), 0, w_bytes.size());
            ggml_backend_tensor_set(vwu, w_bytes.data(), 0, w_bytes.size());
            ggml_backend_tensor_set(vx,  x_floats.data(), 0, x_floats.size() * sizeof(float));
            init_canary_buffer(vpad, CANARY_FLOATS + m + CANARY_FLOATS);

            ggml_cgraph * gf_v = ggml_new_graph(ctx_va.get());
            ggml_build_forward_expand(gf_v, vd_guard);

            probe.clear();
            GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
            const uint64_t hits = probe.count("SWIGLU_MMV");
            if (expect_fused && hits != 1) {
                std::fprintf(stderr, "FAIL [%s] expected SWIGLU_MMV=1, got %llu\n", label, (unsigned long long) hits);
                std::abort();
            }
            if (!expect_fused && hits != 0) {
                std::fprintf(stderr, "FAIL [%s] expected SWIGLU_MMV=0, got %llu\n", label, (unsigned long long) hits);
                std::abort();
            }

            auto got = read_guarded_floats(vpad, m, label);
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) {
                    std::fprintf(stderr, "FAIL [%s] non-finite output at %zu (got=%f ref=%.6g)\n",
                        label, i, got[i], ref_exact);
                    std::abort();
                }
                const double denom = std::max(1.0, std::fabs(ref_exact));
                const double rel = std::fabs((double) got[i] - ref_exact) / denom;
                if (rel > rel_tol) {
                    std::fprintf(stderr, "FAIL [%s] outlier mismatch at %zu: got=%.6g ref=%.6g rel=%.6g\n",
                        label, i, got[i], ref_exact, rel);
                    std::abort();
                }
            }
            std::printf("[PASS] SwiGLU %s (got[0]=%.2f ref=%.2f hits=%llu)\n",
                label, got[0], ref_exact, (unsigned long long) hits);
        }
    };
    (void) cpu;
    (void) cpu_buft;

    const std::vector<float> all_outliers(std::begin(outlier_vals), std::end(outlier_vals));
    const std::vector<float> dp4a_40k = { 40000.0f };

    // Q5_K (K=768, FP32-B): d = 2^-10 (0x1400), dmin = 0, sc = 1, all 5-bit weights = 31
    auto make_q5k = [&](int64_t k_cur) {
        const size_t row_bytes = ggml_row_size(GGML_TYPE_Q5_K, k_cur);
        const int64_t nblk = k_cur / 256;
        GGML_ASSERT(row_bytes == (size_t) nblk * 176u);
        std::vector<uint8_t> w_q5k(row_bytes * (size_t) m, 0u);
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t b = 0; b < nblk; ++b) {
                uint8_t * blk = w_q5k.data() + (size_t) row * row_bytes + (size_t) b * 176u;
                blk[0] = 0x00u; blk[1] = 0x14u; // fp16 2^-10
                blk[2] = 0x00u; blk[3] = 0x00u; // dmin = 0
                for (int i = 0; i < 4; ++i) {
                    blk[4 + i]  = 0x01u;
                    blk[8 + i]  = 0x00u;
                    blk[12 + i] = 0x01u;
                }
                std::memset(blk + 16, 0xFF, 32);  // qh high bit = 1
                std::memset(blk + 48, 0xFF, 128); // qs nibbles = 15 -> total 31
            }
        }
        return w_q5k;
    };
    run_one(GGML_TYPE_Q5_K, GGML_BACKEND_BUFFER_USAGE_WEIGHTS, k, make_q5k(k), 31.0 / 1024.0,
            "q5_K", true, expect_q5k_fused, all_outliers, 1e-5);

    // IQ4_NL (AoS and SB8, K=768 >= 768 SB8 threshold): d = 2^-12 (0x0C00), all nibbles = 15 (+113)
    {
        const size_t row_bytes = ggml_row_size(GGML_TYPE_IQ4_NL, k);
        GGML_ASSERT(row_bytes == (size_t) (k / 32) * 18u);
        std::vector<uint8_t> w_iq4(row_bytes * (size_t) m, 0u);
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t b = 0; b < k / 32; ++b) {
                uint8_t * blk = w_iq4.data() + (size_t) row * row_bytes + (size_t) b * 18u;
                blk[0] = 0x00u; blk[1] = 0x0Cu; // fp16 2^-12
                std::memset(blk + 2, 0xFF, 16); // nibbles = 15 -> +113
            }
        }
        // Fused IQ4_NL/IQ4_NL_SB8 uses strict FP32 accumulation (1e-5, finite at x=40000);
        // standalone unfused mul_mat_vec_iq4_nl.comp accumulates in FP16 (~7e-4, overflows at 113*40000 > 65504).
        const double iq4_tol = expect_iq4nl_fused ? 1e-5 : 2e-3;
        const std::vector<float> iq4_acts = expect_iq4nl_fused
            ? all_outliers
            : std::vector<float>{ 600.0f, 1024.0f, -600.0f };
        run_one(GGML_TYPE_IQ4_NL, GGML_BACKEND_BUFFER_USAGE_ANY,     k, w_iq4, 113.0 / 4096.0,
                "iq4_nl_aos", true, expect_iq4nl_fused, iq4_acts, iq4_tol);
        run_one(GGML_TYPE_IQ4_NL, GGML_BACKEND_BUFFER_USAGE_WEIGHTS, k, w_iq4, 113.0 / 4096.0,
                "iq4_nl_sb8", true, expect_iq4nl_fused, iq4_acts, iq4_tol);
    }

    // DP4A (unpinned GGML_PREC_DEFAULT, K=2048 triggers Turing/RDNA MMVQ Q8_1) zero-NaN regression:
    // With x=40000, Q8_1 FP16 block sum ds.y overflows to +Inf. Guarding dm_scale.y != 0.0f in
    // mul_mat_vecq_fused.comp prevents 0.0 * Inf = NaN when dmin=0 (while Q8_1 8-bit quantization
    // inherently quantizes cancellation and sub-2^-19 activations identically to unfused mul_mat_vecq).
    const int64_t k_dp4a = 2048;
    if (expect_q5k_fused) {
        run_one(GGML_TYPE_Q5_K, GGML_BACKEND_BUFFER_USAGE_WEIGHTS, k_dp4a, make_q5k(k_dp4a), 31.0 / 1024.0,
                "q5_K_dp4a", false, true, dp4a_40k, 1e-2);
    }
    if (expect_q4k_fused) {
        const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_K, k_dp4a);
        const int64_t nblk = k_dp4a / 256;
        GGML_ASSERT(row_bytes == (size_t) nblk * 144u);
        std::vector<uint8_t> w_q4k(row_bytes * (size_t) m, 0u);
        for (int64_t row = 0; row < m; ++row) {
            for (int64_t b = 0; b < nblk; ++b) {
                uint8_t * blk = w_q4k.data() + (size_t) row * row_bytes + (size_t) b * 144u;
                blk[0] = 0x00u; blk[1] = 0x14u; // fp16 2^-10
                blk[2] = 0x00u; blk[3] = 0x00u; // dmin = 0
                for (int i = 0; i < 4; ++i) {
                    blk[4 + i]  = 0x01u;
                    blk[8 + i]  = 0x00u;
                    blk[12 + i] = 0x01u;
                }
                std::memset(blk + 16, 0xFF, 128); // nibbles = 15
            }
        }
        run_one(GGML_TYPE_Q4_K, GGML_BACKEND_BUFFER_USAGE_WEIGHTS, k_dp4a, w_q4k, 15.0 / 1024.0,
                "q4_K_dp4a", false, true, dp4a_40k, 1e-2);
    }
}

void run_agx_precision_regression_tests(
        ggml_backend_t vk,
        ggml_backend_dev_t vk_dev,
        ggml_backend_buffer_type_t vk_buft,
        const fusion_probe & probe,
        const std::function<bool(ggml_type)> & expect_qkv_for) {
    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };

    const bool is_honeykrisp_agx = [&]() -> bool {
#if !defined(__linux__)
        (void) vk_dev;
        return false;
#else
        const char * desc = ggml_backend_dev_description(vk_dev);
        if (!desc || std::strstr(desc, "Apple") == nullptr) {
            return false;
        }
        const char * dis_agx = std::getenv("GGML_VK_DISABLE_AGX_TUNING");
        if (dis_agx && std::atoi(dis_agx) != 0) {
            return false;
        }
        if (std::getenv("GGML_VK_DISABLE_F16") != nullptr ||
            std::getenv("GGML_VK_DISABLE_F16_B_MMV") != nullptr) {
            return false;
        }
        return true;
#endif
    }();

    auto make_const_weights = [](ggml_type wtype, int64_t k, int64_t m, uint8_t qval) -> std::vector<uint8_t> {
        const size_t row_bytes = ggml_row_size(wtype, k);
        std::vector<uint8_t> w_bytes(row_bytes * (size_t) m, 0u);
        if (wtype == GGML_TYPE_Q4_0) {
            const int64_t nblk = k / 32;
            const uint8_t qbyte = (uint8_t) (((qval & 0xFu) << 4u) | (qval & 0xFu));
            for (int64_t r = 0; r < m; ++r) {
                for (int64_t b = 0; b < nblk; ++b) {
                    uint8_t * blk = w_bytes.data() + (size_t) r * row_bytes + (size_t) b * 18u;
                    blk[0] = 0x00u; blk[1] = 0x3Cu; // fp16 1.0
                    std::memset(blk + 2, qbyte, 16);
                }
            }
        } else if (wtype == GGML_TYPE_Q8_0) {
            const int64_t nblk = k / 32;
            for (int64_t r = 0; r < m; ++r) {
                for (int64_t b = 0; b < nblk; ++b) {
                    uint8_t * blk = w_bytes.data() + (size_t) r * row_bytes + (size_t) b * 34u;
                    blk[0] = 0x00u; blk[1] = 0x3Cu; // fp16 1.0
                    std::memset(blk + 2, qval, 32);
                }
            }
        } else if (wtype == GGML_TYPE_IQ4_NL) {
            const int64_t nblk = k / 32;
            const uint8_t qbyte = (uint8_t) (((qval & 0xFu) << 4u) | (qval & 0xFu));
            for (int64_t r = 0; r < m; ++r) {
                for (int64_t b = 0; b < nblk; ++b) {
                    uint8_t * blk = w_bytes.data() + (size_t) r * row_bytes + (size_t) b * 18u;
                    blk[0] = 0x00u; blk[1] = 0x3Cu; // fp16 1.0
                    std::memset(blk + 2, qbyte, 16);
                }
            }
        } else if (wtype == GGML_TYPE_Q4_K) {
            const int64_t nblk = k / 256;
            const uint8_t qbyte = (uint8_t) (((qval & 0xFu) << 4u) | (qval & 0xFu));
            for (int64_t r = 0; r < m; ++r) {
                for (int64_t b = 0; b < nblk; ++b) {
                    uint8_t * blk = w_bytes.data() + (size_t) r * row_bytes + (size_t) b * 144u;
                    blk[0] = 0x00u; blk[1] = 0x3Cu; // d = 1.0
                    blk[2] = 0x00u; blk[3] = 0x00u; // dmin = 0.0
                    for (int i = 0; i < 4; ++i) {
                        blk[4 + i]  = 0x01u;
                        blk[8 + i]  = 0x00u;
                        blk[12 + i] = 0x01u;
                    }
                    std::memset(blk + 16, qbyte, 128);
                }
            }
        } else if (wtype == GGML_TYPE_Q5_K) {
            const int64_t nblk = k / 256;
            const uint8_t qlo = (uint8_t) (qval & 0xFu);
            const uint8_t qbyte = (uint8_t) ((qlo << 4u) | qlo);
            const uint8_t qhbyte = (qval & 0x10u) ? 0xFFu : 0x00u;
            for (int64_t r = 0; r < m; ++r) {
                for (int64_t b = 0; b < nblk; ++b) {
                    uint8_t * blk = w_bytes.data() + (size_t) r * row_bytes + (size_t) b * 176u;
                    blk[0] = 0x00u; blk[1] = 0x3Cu; // d = 1.0
                    blk[2] = 0x00u; blk[3] = 0x00u; // dmin = 0.0
                    for (int i = 0; i < 4; ++i) {
                        blk[4 + i]  = 0x01u;
                        blk[8 + i]  = 0x00u;
                        blk[12 + i] = 0x01u;
                    }
                    std::memset(blk + 16, qhbyte, 32);
                    std::memset(blk + 48, qbyte, 128);
                }
            }
        } else if (wtype == GGML_TYPE_Q6_K) {
            const int64_t nblk = k / 256;
            const uint8_t ql_nib = (uint8_t) (qval & 0xFu);
            const uint8_t ql_byte = (uint8_t) ((ql_nib << 4u) | ql_nib);
            const uint8_t qh_2b = (uint8_t) ((qval >> 4u) & 0x3u);
            const uint8_t qh_byte = (uint8_t) (qh_2b | (qh_2b << 2u) | (qh_2b << 4u) | (qh_2b << 6u));
            for (int64_t r = 0; r < m; ++r) {
                for (int64_t b = 0; b < nblk; ++b) {
                    uint8_t * blk = w_bytes.data() + (size_t) r * row_bytes + (size_t) b * 210u;
                    std::memset(blk, ql_byte, 128);
                    std::memset(blk + 128, qh_byte, 64);
                    std::memset(blk + 192, 0x01u, 16); // scales = +1
                    blk[208] = 0x00u; blk[209] = 0x3Cu; // d = 1.0
                }
            }
        }
        return w_bytes;
    };

    auto run_mm_check = [&](ggml_type wtype, int64_t k, int64_t m, uint8_t qval,
                            const std::vector<float> & x_floats, float expected, float tol, const char * label) {
        auto w_bytes = make_const_weights(wtype, k, m, qval);
        ggml_context_ptr ctx_w(ggml_init(params)), ctx_a(ggml_init(params));
        ggml_tensor * vw = ggml_new_tensor_2d(ctx_w.get(), wtype, k, m);
        ggml_tensor * vx = ggml_new_tensor_2d(ctx_a.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * vd = ggml_mul_mat(ctx_a.get(), vw, vx);
        ggml_backend_buffer_ptr wbuf(alloc_ctx(ctx_w.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
        ggml_backend_buffer_ptr abuf(alloc_ctx(ctx_a.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vw, w_bytes.data(), 0, w_bytes.size());
        ggml_backend_tensor_set(vx, x_floats.data(), 0, x_floats.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx_a.get());
        ggml_build_forward_expand(gf, vd);
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> got((size_t) m);
        ggml_backend_tensor_get(vd, got.data(), 0, got.size() * sizeof(float));
        for (size_t r = 0; r < got.size(); ++r) {
            if (!std::isfinite(got[r]) || std::fabs(got[r] - expected) > tol) {
                std::fprintf(stderr, "FAIL [%s] row %zu got=%.9g expected=%.9g tol=%.3g\n",
                    label, r, got[r], expected, tol);
                std::abort();
            }
        }
        std::printf("[PASS] AGX_PREC_MM %s (got[0]=%.9g expected=%.9g)\n", label, got[0], expected);
    };

    auto run_qkv_check = [&](ggml_type wtype, int64_t k, int64_t m, uint8_t qval,
                             const std::vector<float> & x_floats, float expected, float tol, const char * label) {
        // These fused-QKV FP32 precision regression tests specifically validate fused QKV kernels
        // (standalone unfused IQ4_NL accumulates in FP16 and cancels 1024 + 0.25 - 1024 to 0).
        if (!expect_qkv_for(wtype)) {
            return;
        }
        auto w_bytes = make_const_weights(wtype, k, m, qval);
        ggml_context_ptr ctx_w(ggml_init(params)), ctx_a(ggml_init(params));
        ggml_tensor * vw0 = ggml_new_tensor_2d(ctx_w.get(), wtype, k, m);
        ggml_tensor * vw1 = ggml_new_tensor_2d(ctx_w.get(), wtype, k, m);
        ggml_tensor * vw2 = ggml_new_tensor_2d(ctx_w.get(), wtype, k, m);
        ggml_tensor * vx  = ggml_new_tensor_2d(ctx_a.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * vd0 = ggml_mul_mat(ctx_a.get(), vw0, vx);
        ggml_tensor * vd1 = ggml_mul_mat(ctx_a.get(), vw1, vx);
        ggml_tensor * vd2 = ggml_mul_mat(ctx_a.get(), vw2, vx);
        GGML_ASSERT(ggml_prec_set_src(vd0, GGML_PREC_F32, 1));
        GGML_ASSERT(ggml_prec_set_src(vd1, GGML_PREC_F32, 1));
        GGML_ASSERT(ggml_prec_set_src(vd2, GGML_PREC_F32, 1));
        ggml_backend_buffer_ptr wbuf(alloc_ctx(ctx_w.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
        ggml_backend_buffer_ptr abuf(alloc_ctx(ctx_a.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vw0, w_bytes.data(), 0, w_bytes.size());
        ggml_backend_tensor_set(vw1, w_bytes.data(), 0, w_bytes.size());
        ggml_backend_tensor_set(vw2, w_bytes.data(), 0, w_bytes.size());
        ggml_backend_tensor_set(vx, x_floats.data(), 0, x_floats.size() * sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx_a.get());
        ggml_build_forward_expand(gf, vd0);
        ggml_build_forward_expand(gf, vd1);
        ggml_build_forward_expand(gf, vd2);
        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);
        const uint64_t hits = probe.count("QKV_MMV");
        const bool expect_this = expect_qkv_for(wtype);
        if (expect_this && hits != 1) {
            std::fprintf(stderr, "FAIL [%s] expected QKV_MMV=1, got %llu\n", label, (unsigned long long) hits);
            std::abort();
        }
        if (!expect_this && hits != 0) {
            std::fprintf(stderr, "FAIL [%s] expected QKV_MMV=0, got %llu\n", label, (unsigned long long) hits);
            std::abort();
        }
        std::vector<float> got((size_t) m);
        ggml_backend_tensor_get(vd0, got.data(), 0, got.size() * sizeof(float));
        for (size_t r = 0; r < got.size(); ++r) {
            if (!std::isfinite(got[r]) || std::fabs(got[r] - expected) > tol) {
                std::fprintf(stderr, "FAIL [%s] row %zu got=%.9g expected=%.9g tol=%.3g\n",
                    label, r, got[r], expected, tol);
                std::abort();
            }
        }
        std::printf("[PASS] AGX_PREC_QKV %s (got[0]=%.9g expected=%.9g hits=%llu)\n",
            label, got[0], expected, (unsigned long long) hits);
    };

    // 1. Cancellation regression: [1024, 0.25, -1024, 0, ...] with unit weights -> must equal 0.25
    std::vector<float> x_cancel_768(768u, 0.0f);
    x_cancel_768[0] = 1024.0f; x_cancel_768[1] = 0.25f; x_cancel_768[2] = -1024.0f;

    // Large M=2560, K=3584 (>2048 rows, >8M elements) exercises Honeykrisp f16-B _agx standalone paths.
    // Non-Honeykrisp devices (e.g. llvmpipe, discrete GPUs) dispatch generic standalone kernels instead.
    if (is_honeykrisp_agx) {
        std::vector<float> x_cancel_3584(3584u, 0.0f);
        x_cancel_3584[0] = 1024.0f; x_cancel_3584[1] = 0.25f; x_cancel_3584[2] = -1024.0f;
        run_mm_check(GGML_TYPE_Q4_0,   3584, 2560, 9u, x_cancel_3584, 0.25f, 1e-5f, "cancel_q4_0_sb8_k16_agx");
        run_mm_check(GGML_TYPE_Q8_0,   3584, 2560, 1u, x_cancel_3584, 0.25f, 1e-5f, "cancel_q8_0_sb8_k8_agx");
        run_mm_check(GGML_TYPE_Q5_K,   3584, 2560, 1u, x_cancel_3584, 0.25f, 1e-5f, "cancel_q5_k_pipe8_agx");
        run_mm_check(GGML_TYPE_IQ4_NL, 3584, 2560, 8u, x_cancel_3584, 0.25f, 1e-5f, "cancel_iq4_nl_sb8_k16_agx");
    } else {
        std::printf("[SKIP] AGX_PREC_MM standalone f16-B cancellation checks (non-Honeykrisp device)\n");
    }
    // Universal fused QKV (K=768, M=17, SB8-eligible and odd-row)
    run_qkv_check(GGML_TYPE_Q4_0,   768, 17, 9u, x_cancel_768, 0.25f, 1e-5f, "cancel_fused_qkv_q4_0_sb8");
    run_qkv_check(GGML_TYPE_Q8_0,   768, 17, 1u, x_cancel_768, 0.25f, 1e-5f, "cancel_fused_qkv_q8_0_sb8");
    run_qkv_check(GGML_TYPE_Q4_K,   768, 17, 1u, x_cancel_768, 0.25f, 1e-5f, "cancel_fused_qkv_q4_k");
    run_qkv_check(GGML_TYPE_Q5_K,   768, 17, 1u, x_cancel_768, 0.25f, 1e-5f, "cancel_fused_qkv_q5_k");
    run_qkv_check(GGML_TYPE_IQ4_NL, 768, 17, 8u, x_cancel_768, 0.25f, 1e-5f, "cancel_fused_qkv_iq4_nl_sb8");

    // 2. FP16 overflow regression: constant 40000.0 activations -> finite exact FP32 sum (no Inf)
    std::vector<float> x_40k_768(768u, 40000.0f);
    if (expect_qkv_for(GGML_TYPE_Q4_K)) {
        run_qkv_check(GGML_TYPE_Q4_K,   768, 17, 15u, x_40k_768,  460800000.0f, 1e3f, "overflow_fused_qkv_q4_k_40k_x15");
    }
    if (expect_qkv_for(GGML_TYPE_Q5_K)) {
        run_qkv_check(GGML_TYPE_Q5_K,   768, 17, 31u, x_40k_768,  952320000.0f, 1e3f, "overflow_fused_qkv_q5_k_40k_x31");
    }
    if (expect_qkv_for(GGML_TYPE_IQ4_NL)) {
        run_qkv_check(GGML_TYPE_IQ4_NL, 768, 17, 15u, x_40k_768, 3471360000.0f, 4e3f, "overflow_fused_qkv_iq4_nl_sb8_40k_x113");
    }
    run_mm_check (GGML_TYPE_Q5_K,   768, 17, 31u, x_40k_768,  952320000.0f, 1e3f, "overflow_q5_k_40k_x31_768");
    if (is_honeykrisp_agx) {
        std::vector<float> x_40k_3584(3584u, 40000.0f);
        run_mm_check(GGML_TYPE_Q5_K, 3584, 2560, 31u, x_40k_3584, 4444160000.0f, 1e4f, "overflow_q5_k_pipe8_agx_40k_x31");
    }

    // 3. FP16 underflow regression: 2^-19 activation in native-FP32-B fused QKV -> preserved (not 0)
    std::vector<float> x_tiny_768(768u, 0.0f);
    const float tiny_val = std::ldexp(1.0f, -19);
    x_tiny_768[0] = tiny_val;
    run_qkv_check(GGML_TYPE_Q8_0,   768, 17, 1u, x_tiny_768, tiny_val, 1e-10f, "underflow_fused_qkv_q8_0_sb8_2m19");
    run_qkv_check(GGML_TYPE_Q5_K,   768, 17, 1u, x_tiny_768, tiny_val, 1e-10f, "underflow_fused_qkv_q5_k_2m19");
    run_qkv_check(GGML_TYPE_IQ4_NL, 768, 17, 8u, x_tiny_768, tiny_val, 1e-10f, "underflow_fused_qkv_iq4_nl_sb8_2m19");
}

void run_negative_safety_tests(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        const fusion_probe & probe,
        std::mt19937 & rng,
        bool expect_sched_qkv,
        bool expect_sched_swiglu) {
    const int64_t k = 512;
    const int64_t m = 256;
    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };

    auto w0_b = make_weight_bytes(GGML_TYPE_Q4_0, k, m, rng);
    auto w1_b = make_weight_bytes(GGML_TYPE_Q4_0, k, m, rng);
    auto w2_b = make_weight_bytes(GGML_TYPE_Q4_0, k, m, rng);
    auto wq8_b = make_weight_bytes(GGML_TYPE_Q8_0, k, m, rng);
    auto x0_f = make_random_floats((size_t) k, 1.0f, rng);
    auto x1_f = make_random_floats((size_t) k, 1.0f, rng);

    // 1. SwiGLU intermediate marked OUTPUT / externally consumed -> must refuse SWIGLU_MMV
    {
        ggml_context_ptr ctx_c(ggml_init(params)), ctx_v(ggml_init(params));
        ggml_tensor * cwg = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * cwu = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * cx  = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * cg  = nullptr;
        ggml_tensor * cd  = build_swiglu_subgraph(ctx_c.get(), SW_B1_GLU_GU, cwg, cwu, cx, &cg);
        ggml_tensor * cextra = ggml_scale(ctx_c.get(), cg, 1.0f);
        ggml_backend_buffer_ptr cbuf(alloc_ctx(ctx_c.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(cwg, w0_b.data(), 0, w0_b.size());
        ggml_backend_tensor_set(cwu, w1_b.data(), 0, w1_b.size());
        ggml_backend_tensor_set(cx,  x0_f.data(), 0, x0_f.size() * sizeof(float));
        ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
        ggml_build_forward_expand(gf_c, cd);
        ggml_build_forward_expand(gf_c, cextra);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_c) == GGML_STATUS_SUCCESS);

        ggml_tensor * vwg = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vwu = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vx  = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * vg  = nullptr;
        ggml_tensor * vd  = build_swiglu_subgraph(ctx_v.get(), SW_B1_GLU_GU, vwg, vwu, vx, &vg);
        ggml_tensor * vextra = ggml_scale(ctx_v.get(), vg, 1.0f);
        ggml_backend_buffer_ptr vbuf(alloc_ctx(ctx_v.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vwg, w0_b.data(), 0, w0_b.size());
        ggml_backend_tensor_set(vwu, w1_b.data(), 0, w1_b.size());
        ggml_backend_tensor_set(vx,  x0_f.data(), 0, x0_f.size() * sizeof(float));
        ggml_cgraph * gf_v = ggml_new_graph(ctx_v.get());
        ggml_build_forward_expand(gf_v, vd);
        ggml_build_forward_expand(gf_v, vextra);
        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(probe.count("SWIGLU_MMV") == 0);

        std::vector<float> ref_d(m), got_d(m), ref_e(m), got_e(m);
        ggml_backend_tensor_get(cd, ref_d.data(), 0, ref_d.size() * sizeof(float));
        ggml_backend_tensor_get(vd, got_d.data(), 0, got_d.size() * sizeof(float));
        ggml_backend_tensor_get(cextra, ref_e.data(), 0, ref_e.size() * sizeof(float));
        ggml_backend_tensor_get(vextra, got_e.data(), 0, got_e.size() * sizeof(float));
        check_vectors_close(got_d, ref_d, GGML_TYPE_Q4_0, "neg_swiglu_external_d");
        check_vectors_close(got_e, ref_e, GGML_TYPE_Q4_0, "neg_swiglu_external_g");
        std::printf("[PASS] NEG swiglu_external_use (hits=0)\n");
    }

    // 2a. Pairwise Output Overlap WAW: d2 aliases d0 -> must refuse QKV_MMV and preserve serial semantics
    {
        ggml_context_ptr ctx_c(ggml_init(params)), ctx_v(ggml_init(params));
        ggml_tensor * cw0 = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * cw1 = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * cw2 = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * cx  = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * cd0 = ggml_mul_mat(ctx_c.get(), cw0, cx);
        ggml_tensor * cd1 = ggml_mul_mat(ctx_c.get(), cw1, cx);
        ggml_tensor * cd2 = ggml_view_2d(ctx_c.get(), cd0, m, 1, (size_t) m * sizeof(float), 0);
        cd2->op = GGML_OP_MUL_MAT; cd2->src[0] = cw2; cd2->src[1] = cx;
        ggml_backend_buffer_ptr cbuf(alloc_ctx(ctx_c.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(cw0, w0_b.data(), 0, w0_b.size());
        ggml_backend_tensor_set(cw1, w1_b.data(), 0, w1_b.size());
        ggml_backend_tensor_set(cw2, w2_b.data(), 0, w2_b.size());
        ggml_backend_tensor_set(cx,  x0_f.data(), 0, x0_f.size() * sizeof(float));
        ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
        ggml_build_forward_expand(gf_c, cd0);
        ggml_build_forward_expand(gf_c, cd1);
        ggml_build_forward_expand(gf_c, cd2);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_c) == GGML_STATUS_SUCCESS);

        ggml_tensor * vw0 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vw1 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vw2 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vx  = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * vd0 = ggml_mul_mat(ctx_v.get(), vw0, vx);
        ggml_tensor * vd1 = ggml_mul_mat(ctx_v.get(), vw1, vx);
        ggml_tensor * vd2 = ggml_view_2d(ctx_v.get(), vd0, m, 1, (size_t) m * sizeof(float), 0);
        vd2->op = GGML_OP_MUL_MAT; vd2->src[0] = vw2; vd2->src[1] = vx;
        ggml_backend_buffer_ptr vbuf(alloc_ctx(ctx_v.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vw0, w0_b.data(), 0, w0_b.size());
        ggml_backend_tensor_set(vw1, w1_b.data(), 0, w1_b.size());
        ggml_backend_tensor_set(vw2, w2_b.data(), 0, w2_b.size());
        ggml_backend_tensor_set(vx,  x0_f.data(), 0, x0_f.size() * sizeof(float));
        ggml_cgraph * gf_v = ggml_new_graph(ctx_v.get());
        ggml_build_forward_expand(gf_v, vd0);
        ggml_build_forward_expand(gf_v, vd1);
        ggml_build_forward_expand(gf_v, vd2);
        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(probe.count("QKV_MMV") == 0);

        std::vector<float> ref1(m), got1(m), ref2(m), got2(m);
        ggml_backend_tensor_get(cd1, ref1.data(), 0, ref1.size() * sizeof(float));
        ggml_backend_tensor_get(vd1, got1.data(), 0, got1.size() * sizeof(float));
        ggml_backend_tensor_get(cd2, ref2.data(), 0, ref2.size() * sizeof(float));
        ggml_backend_tensor_get(vd2, got2.data(), 0, got2.size() * sizeof(float));
        check_vectors_close(got1, ref1, GGML_TYPE_Q4_0, "neg_qkv_waw_d1");
        check_vectors_close(got2, ref2, GGML_TYPE_Q4_0, "neg_qkv_waw_d2");
        std::printf("[PASS] NEG qkv_pairwise_output_waw (hits=0)\n");
    }

    // 2b. OP_NONE Leaf Input Overlap WAR: d2 aliases w0 (F32 weight read by m0) -> must refuse QKV_MMV
    {
        auto f0_b = make_weight_bytes(GGML_TYPE_F32, k, m, rng);
        auto f1_b = make_weight_bytes(GGML_TYPE_F32, k, m, rng);
        auto f2_b = make_weight_bytes(GGML_TYPE_F32, k, m, rng);

        ggml_context_ptr ctx_c(ggml_init(params)), ctx_v(ggml_init(params));
        ggml_tensor * cw0 = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, k, m);
        ggml_tensor * cw1 = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, k, m);
        ggml_tensor * cw2 = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, k, m);
        ggml_tensor * cx  = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * cd0 = ggml_mul_mat(ctx_c.get(), cw0, cx);
        ggml_tensor * cd1 = ggml_mul_mat(ctx_c.get(), cw1, cx);
        ggml_tensor * cd2 = ggml_view_2d(ctx_c.get(), cw0, m, 1, (size_t) m * sizeof(float), 0);
        cd2->op = GGML_OP_MUL_MAT; cd2->src[0] = cw2; cd2->src[1] = cx;
        ggml_backend_buffer_ptr cbuf(alloc_ctx(ctx_c.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(cw0, f0_b.data(), 0, f0_b.size());
        ggml_backend_tensor_set(cw1, f1_b.data(), 0, f1_b.size());
        ggml_backend_tensor_set(cw2, f2_b.data(), 0, f2_b.size());
        ggml_backend_tensor_set(cx,  x0_f.data(), 0, x0_f.size() * sizeof(float));
        ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
        ggml_build_forward_expand(gf_c, cd0);
        ggml_build_forward_expand(gf_c, cd1);
        ggml_build_forward_expand(gf_c, cd2);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_c) == GGML_STATUS_SUCCESS);

        ggml_tensor * vw0 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, m);
        ggml_tensor * vw1 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, m);
        ggml_tensor * vw2 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, m);
        ggml_tensor * vx  = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * vd0 = ggml_mul_mat(ctx_v.get(), vw0, vx);
        ggml_tensor * vd1 = ggml_mul_mat(ctx_v.get(), vw1, vx);
        ggml_tensor * vd2 = ggml_view_2d(ctx_v.get(), vw0, m, 1, (size_t) m * sizeof(float), 0);
        vd2->op = GGML_OP_MUL_MAT; vd2->src[0] = vw2; vd2->src[1] = vx;
        ggml_backend_buffer_ptr vbuf(alloc_ctx(ctx_v.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vw0, f0_b.data(), 0, f0_b.size());
        ggml_backend_tensor_set(vw1, f1_b.data(), 0, f1_b.size());
        ggml_backend_tensor_set(vw2, f2_b.data(), 0, f2_b.size());
        ggml_backend_tensor_set(vx,  x0_f.data(), 0, x0_f.size() * sizeof(float));
        ggml_cgraph * gf_v = ggml_new_graph(ctx_v.get());
        ggml_build_forward_expand(gf_v, vd0);
        ggml_build_forward_expand(gf_v, vd1);
        ggml_build_forward_expand(gf_v, vd2);
        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(probe.count("QKV_MMV") == 0);

        std::vector<float> ref0(m), got0(m), ref1(m), got1(m), ref2(m), got2(m);
        ggml_backend_tensor_get(cd0, ref0.data(), 0, ref0.size() * sizeof(float));
        ggml_backend_tensor_get(vd0, got0.data(), 0, got0.size() * sizeof(float));
        ggml_backend_tensor_get(cd1, ref1.data(), 0, ref1.size() * sizeof(float));
        ggml_backend_tensor_get(vd1, got1.data(), 0, got1.size() * sizeof(float));
        ggml_backend_tensor_get(cd2, ref2.data(), 0, ref2.size() * sizeof(float));
        ggml_backend_tensor_get(vd2, got2.data(), 0, got2.size() * sizeof(float));
        check_vectors_close(got0, ref0, GGML_TYPE_F32, "neg_qkv_war_w0_d0");
        check_vectors_close(got1, ref1, GGML_TYPE_F32, "neg_qkv_war_w0_d1");
        check_vectors_close(got2, ref2, GGML_TYPE_F32, "neg_qkv_war_w0_d2");
        std::printf("[PASS] NEG qkv_op_none_w0_war (hits=0)\n");
    }

    // 3a. Mismatched weight types (Q4_0 + Q8_0 + Q4_0) -> must refuse QKV_MMV
    {
        ggml_context_ptr ctx_v(ggml_init(params));
        ggml_tensor * vw0 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vw1 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q8_0, k, m);
        ggml_tensor * vw2 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vx0 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * m0  = ggml_mul_mat(ctx_v.get(), vw0, vx0);
        ggml_tensor * m1  = ggml_mul_mat(ctx_v.get(), vw1, vx0);
        ggml_tensor * m2  = ggml_mul_mat(ctx_v.get(), vw2, vx0);
        ggml_backend_buffer_ptr vbuf(alloc_ctx(ctx_v.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vw0, w0_b.data(), 0, w0_b.size());
        ggml_backend_tensor_set(vw1, wq8_b.data(), 0, wq8_b.size());
        ggml_backend_tensor_set(vw2, w2_b.data(), 0, w2_b.size());
        ggml_backend_tensor_set(vx0, x0_f.data(), 0, x0_f.size() * sizeof(float));
        ggml_cgraph * gf_v = ggml_new_graph(ctx_v.get());
        ggml_build_forward_expand(gf_v, m0);
        ggml_build_forward_expand(gf_v, m1);
        ggml_build_forward_expand(gf_v, m2);
        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(probe.count("QKV_MMV") == 0);
    }

    // 3b. Mismatched src[1] activation vectors -> must refuse QKV_MMV
    {
        ggml_context_ptr ctx_v(ggml_init(params));
        ggml_tensor * vw0 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vw1 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vw2 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vx0 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * vx1 = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * p0  = ggml_mul_mat(ctx_v.get(), vw0, vx0);
        ggml_tensor * p1  = ggml_mul_mat(ctx_v.get(), vw1, vx0);
        ggml_tensor * p2  = ggml_mul_mat(ctx_v.get(), vw2, vx1);
        ggml_backend_buffer_ptr vbuf(alloc_ctx(ctx_v.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vw0, w0_b.data(), 0, w0_b.size());
        ggml_backend_tensor_set(vw1, w1_b.data(), 0, w1_b.size());
        ggml_backend_tensor_set(vw2, w2_b.data(), 0, w2_b.size());
        ggml_backend_tensor_set(vx0, x0_f.data(), 0, x0_f.size() * sizeof(float));
        ggml_backend_tensor_set(vx1, x1_f.data(), 0, x1_f.size() * sizeof(float));
        ggml_cgraph * gf_v = ggml_new_graph(ctx_v.get());
        ggml_build_forward_expand(gf_v, p0);
        ggml_build_forward_expand(gf_v, p1);
        ggml_build_forward_expand(gf_v, p2);
        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(probe.count("QKV_MMV") == 0);
    }

    // 3c. Non-SwiGLU (GEGLU) split GLU -> must refuse SWIGLU_MMV
    {
        ggml_context_ptr ctx_v(ggml_init(params));
        ggml_tensor * vw0   = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vw1   = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vx0   = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * g0    = ggml_mul_mat(ctx_v.get(), vw0, vx0);
        ggml_tensor * g1    = ggml_mul_mat(ctx_v.get(), vw1, vx0);
        ggml_tensor * geglu = ggml_geglu_split(ctx_v.get(), g0, g1);
        ggml_backend_buffer_ptr vbuf(alloc_ctx(ctx_v.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vw0, w0_b.data(), 0, w0_b.size());
        ggml_backend_tensor_set(vw1, w1_b.data(), 0, w1_b.size());
        ggml_backend_tensor_set(vx0, x0_f.data(), 0, x0_f.size() * sizeof(float));
        ggml_cgraph * gf_v = ggml_new_graph(ctx_v.get());
        ggml_build_forward_expand(gf_v, geglu);
        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(probe.count("QKV_MMV") == 0);
        GGML_ASSERT(probe.count("SWIGLU_MMV") == 0);
        std::printf("[PASS] NEG mixed_type + diff_src1 + geglu (hits=0)\n");
    }

    // 4. Non-contiguous X view (0-byte offset avoids driver alignment assert; nb[0] != sizeof(float) prevents fusion)
    {
        ggml_context_ptr ctx_v(ggml_init(params));
        ggml_tensor * vw0   = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, m);
        ggml_tensor * vw1   = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, m);
        ggml_tensor * vw2   = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, k, m);
        ggml_tensor * x_2d  = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, 2, k);
        ggml_tensor * x_col = ggml_view_2d(ctx_v.get(), x_2d, 1, k, x_2d->nb[1], 0);
        ggml_tensor * vx_nc = ggml_transpose(ctx_v.get(), x_col);

        ggml_tensor * d0 = ggml_mul_mat(ctx_v.get(), vw0, vx_nc);
        ggml_tensor * d1 = ggml_mul_mat(ctx_v.get(), vw1, vx_nc);
        ggml_tensor * d2 = ggml_mul_mat(ctx_v.get(), vw2, vx_nc);

        ggml_backend_buffer_ptr vbuf(alloc_ctx(ctx_v.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        auto f0 = make_weight_bytes(GGML_TYPE_F32, k, m, rng);
        auto f1 = make_weight_bytes(GGML_TYPE_F32, k, m, rng);
        auto f2 = make_weight_bytes(GGML_TYPE_F32, k, m, rng);
        auto fx = make_random_floats((size_t) (2 * k), 1.0f, rng);
        ggml_backend_tensor_set(vw0, f0.data(), 0, f0.size());
        ggml_backend_tensor_set(vw1, f1.data(), 0, f1.size());
        ggml_backend_tensor_set(vw2, f2.data(), 0, f2.size());
        ggml_backend_tensor_set(x_2d, fx.data(), 0, fx.size() * sizeof(float));

        ggml_cgraph * gf_v = ggml_new_graph(ctx_v.get());
        ggml_build_forward_expand(gf_v, d0);
        ggml_build_forward_expand(gf_v, d1);
        ggml_build_forward_expand(gf_v, d2);

        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(probe.count("QKV_MMV") == 0);

        std::vector<float> out0((size_t) m);
        ggml_backend_tensor_get(d0, out0.data(), 0, out0.size() * sizeof(float));
        const float * w0_f = reinterpret_cast<const float *>(f0.data());
        for (int64_t r = 0; r < m; ++r) {
            double ref = 0.0;
            for (int64_t c = 0; c < k; ++c) {
                ref += (double) w0_f[r * k + c] * (double) fx[(size_t) (2 * c)];
            }
            GGML_ASSERT(std::isfinite(out0[(size_t) r]));
            GGML_ASSERT(std::fabs((double) out0[(size_t) r] - ref) < 1e-2);
        }
        std::printf("[PASS] NEG noncontig_x_view (hits=0)\n");
    }

    // 5. Production ggml_backend_sched + graph_optimize + add_alloc_dep + gallocr parity test
    {
        ggml_context_ptr ctx_w(ggml_init(params)), ctx_c(ggml_init(params)), ctx_g(ggml_init(params));
        ggml_tensor * vw0 = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vw1 = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_Q4_0, k, m / 2);
        ggml_tensor * vw2 = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_Q4_0, k, m / 2);
        ggml_tensor * vwg = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * vwu = ggml_new_tensor_2d(ctx_w.get(), GGML_TYPE_Q4_0, k, m);
        ggml_backend_buffer_ptr vbuf_w(alloc_ctx(ctx_w.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));

        ggml_tensor * cw0 = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * cw1 = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_0, k, m / 2);
        ggml_tensor * cw2 = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_0, k, m / 2);
        ggml_tensor * cwg = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * cwu = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_Q4_0, k, m);
        ggml_tensor * cx  = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, k, 1);
        ggml_tensor * cd0 = ggml_mul_mat(ctx_c.get(), cw0, cx);
        ggml_tensor * cd1 = ggml_mul_mat(ctx_c.get(), cw1, cx);
        ggml_tensor * cd2 = ggml_mul_mat(ctx_c.get(), cw2, cx);
        ggml_tensor * csw = build_swiglu_subgraph(ctx_c.get(), SW_B2B, cwg, cwu, cx);
        ggml_backend_buffer_ptr cbuf(alloc_ctx(ctx_c.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));

        ggml_backend_tensor_set(vw0, w0_b.data(), 0, w0_b.size());
        ggml_backend_tensor_set(vw1, w1_b.data(), 0, w1_b.size() / 2);
        ggml_backend_tensor_set(vw2, w2_b.data(), 0, w2_b.size() / 2);
        ggml_backend_tensor_set(vwg, w0_b.data(), 0, w0_b.size());
        ggml_backend_tensor_set(vwu, w1_b.data(), 0, w1_b.size());

        ggml_backend_tensor_set(cw0, w0_b.data(), 0, w0_b.size());
        ggml_backend_tensor_set(cw1, w1_b.data(), 0, w1_b.size() / 2);
        ggml_backend_tensor_set(cw2, w2_b.data(), 0, w2_b.size() / 2);
        ggml_backend_tensor_set(cwg, w0_b.data(), 0, w0_b.size());
        ggml_backend_tensor_set(cwu, w1_b.data(), 0, w1_b.size());
        ggml_backend_tensor_set(cx,  x0_f.data(), 0, x0_f.size() * sizeof(float));

        ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
        ggml_build_forward_expand(gf_c, cd0);
        ggml_build_forward_expand(gf_c, cd1);
        ggml_build_forward_expand(gf_c, cd2);
        ggml_build_forward_expand(gf_c, csw);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_c) == GGML_STATUS_SUCCESS);

        ggml_tensor * x = ggml_new_tensor_2d(ctx_g.get(), GGML_TYPE_F32, k, 1);
        ggml_backend_buffer_ptr xbuf(alloc_ctx(ctx_g.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(x, x0_f.data(), 0, x0_f.size() * sizeof(float));

        ggml_tensor * d0 = ggml_mul_mat(ctx_g.get(), vw0, x);
        ggml_tensor * d1 = ggml_mul_mat(ctx_g.get(), vw1, x);
        ggml_tensor * d2 = ggml_mul_mat(ctx_g.get(), vw2, x);
        ggml_tensor * sw = build_swiglu_subgraph(ctx_g.get(), SW_B2B, vwg, vwu, x);
        ggml_set_output(d0);
        ggml_set_output(d1);
        ggml_set_output(d2);
        ggml_set_output(sw);

        ggml_cgraph * gf = ggml_new_graph(ctx_g.get());
        ggml_build_forward_expand(gf, d0);
        ggml_build_forward_expand(gf, d1);
        ggml_build_forward_expand(gf, d2);
        ggml_build_forward_expand(gf, sw);

        ggml_backend_t sched_backends[2] = { vk, cpu };
        ggml_backend_buffer_type_t sched_bufts[2] = { vk_buft, cpu_buft };
        ggml_backend_sched_t sched = ggml_backend_sched_new(sched_backends, sched_bufts, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
        GGML_ASSERT(sched != nullptr);
        ggml_backend_sched_set_tensor_backend(sched, d0, vk);
        ggml_backend_sched_set_tensor_backend(sched, d1, vk);
        ggml_backend_sched_set_tensor_backend(sched, d2, vk);
        ggml_backend_sched_set_tensor_backend(sched, sw, vk);
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int idx = 0; idx < n_nodes; ++idx) {
            ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(gf, idx), vk);
        }
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));

        probe.clear();
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(probe.count("QKV_MMV") == (expect_sched_qkv ? 1u : 0u));
        GGML_ASSERT(probe.count("SWIGLU_MMV") == (expect_sched_swiglu ? 1u : 0u));

        std::vector<float> r0(m), g0(m), r1(m / 2), g1(m / 2), r2(m / 2), g2(m / 2), rsw(m), gsw(m);
        ggml_backend_tensor_get(cd0, r0.data(),  0, r0.size()  * sizeof(float));
        ggml_backend_tensor_get(d0,  g0.data(),  0, g0.size()  * sizeof(float));
        ggml_backend_tensor_get(cd1, r1.data(),  0, r1.size()  * sizeof(float));
        ggml_backend_tensor_get(d1,  g1.data(),  0, g1.size()  * sizeof(float));
        ggml_backend_tensor_get(cd2, r2.data(),  0, r2.size()  * sizeof(float));
        ggml_backend_tensor_get(d2,  g2.data(),  0, g2.size()  * sizeof(float));
        ggml_backend_tensor_get(csw, rsw.data(), 0, rsw.size() * sizeof(float));
        ggml_backend_tensor_get(sw,  gsw.data(), 0, gsw.size() * sizeof(float));
        check_vectors_close(g0,  r0,  GGML_TYPE_Q4_0, "sched_qkv_d0");
        check_vectors_close(g1,  r1,  GGML_TYPE_Q4_0, "sched_qkv_d1");
        check_vectors_close(g2,  r2,  GGML_TYPE_Q4_0, "sched_qkv_d2");
        check_vectors_close(gsw, rsw, GGML_TYPE_Q4_0, "sched_swiglu");
        ggml_backend_sched_free(sched);
        std::printf("[PASS] SCHED + graph_optimize + alloc_dep parity (QKV=%llu SWIGLU=%llu)\n",
            (unsigned long long) probe.count("QKV_MMV"),
            (unsigned long long) probe.count("SWIGLU_MMV"));
    }
}

enum norm_fusion_test_kind {
    NFT_NORM_MUL = 0,
    NFT_NORM_MUL_SWAPPED = 1,
    NFT_NORM_MUL_ADD = 2,
    NFT_RMS_NORM_SCALE = 3,
};

const char * norm_fusion_probe_label(norm_fusion_test_kind kind) {
    switch (kind) {
        case NFT_NORM_MUL:
        case NFT_NORM_MUL_SWAPPED:
            return "NORM_MUL";
        case NFT_NORM_MUL_ADD:
            return "NORM_MUL_ADD";
        case NFT_RMS_NORM_SCALE:
            return "RMS_NORM_SCALE";
    }
    return "";
}

ggml_tensor * build_norm_fusion_graph(
        ggml_context * ctx,
        norm_fusion_test_kind kind,
        ggml_tensor * x,
        ggml_tensor * weight,
        ggml_tensor * bias,
        float eps,
        float scale) {
    ggml_tensor * n = nullptr;
    switch (kind) {
        case NFT_NORM_MUL:
            n = ggml_norm(ctx, x, eps);
            return ggml_mul(ctx, n, weight);
        case NFT_NORM_MUL_SWAPPED:
            n = ggml_norm(ctx, x, eps);
            return ggml_mul(ctx, weight, n);
        case NFT_NORM_MUL_ADD:
            n = ggml_norm(ctx, x, eps);
            return ggml_add(ctx, ggml_mul(ctx, n, weight), bias);
        case NFT_RMS_NORM_SCALE:
            n = ggml_rms_norm(ctx, x, eps);
            return ggml_scale(ctx, n, scale);
    }
    return nullptr;
}

void run_norm_fusion_case(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        const fusion_probe & probe,
        bool expect_fused,
        norm_fusion_test_kind kind,
        int64_t ncols,
        int64_t nrows,
        int weight_mode,
        bool constant_input,
        float fill_value,
        std::mt19937 & rng,
        const char * label) {
    const float eps = 1e-5f;
    const float scale = 0.5f;
    const int64_t nelem = ncols * nrows;

    int64_t w_ne1 = 1;
    if (weight_mode == 1) {
        w_ne1 = nrows;
    } else if (weight_mode == 2) {
        w_ne1 = nrows / 2;
        GGML_ASSERT(w_ne1 > 0);
    }

    std::vector<float> x_floats;
    if (constant_input) {
        x_floats.assign((size_t) nelem, fill_value);
    } else {
        x_floats = make_random_floats((size_t) nelem, 1.0f, rng);
    }
    auto w_floats = make_random_floats((size_t) (ncols * w_ne1), 0.5f, rng);
    auto b_floats = make_random_floats((size_t) ncols, 0.25f, rng);

    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };

    ggml_context_ptr ctx_c(ggml_init(params));
    ggml_tensor * cx = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, ncols, nrows);
    ggml_tensor * cw = w_ne1 == 1 ? ggml_new_tensor_1d(ctx_c.get(), GGML_TYPE_F32, ncols)
                                  : ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, ncols, w_ne1);
    ggml_tensor * cb = ggml_new_tensor_1d(ctx_c.get(), GGML_TYPE_F32, ncols);
    ggml_tensor * cd = build_norm_fusion_graph(ctx_c.get(), kind, cx, cw, cb, eps, scale);
    ggml_backend_buffer_ptr cbuf(alloc_ctx(ctx_c.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(cx, x_floats.data(), 0, x_floats.size() * sizeof(float));
    ggml_backend_tensor_set(cw, w_floats.data(), 0, w_floats.size() * sizeof(float));
    ggml_backend_tensor_set(cb, b_floats.data(), 0, b_floats.size() * sizeof(float));
    ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
    ggml_build_forward_expand(gf_c, cd);
    GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_c) == GGML_STATUS_SUCCESS);
    std::vector<float> ref((size_t) nelem);
    ggml_backend_tensor_get(cd, ref.data(), 0, ref.size() * sizeof(float));

    ggml_context_ptr ctx_v(ggml_init(params));
    ggml_tensor * vx = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, ncols, nrows);
    ggml_tensor * vw = w_ne1 == 1 ? ggml_new_tensor_1d(ctx_v.get(), GGML_TYPE_F32, ncols)
                                  : ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, ncols, w_ne1);
    ggml_tensor * vb = ggml_new_tensor_1d(ctx_v.get(), GGML_TYPE_F32, ncols);
    ggml_tensor * vd = build_norm_fusion_graph(ctx_v.get(), kind, vx, vw, vb, eps, scale);
    ggml_backend_buffer_ptr vbuf(alloc_ctx(ctx_v.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
    ggml_backend_tensor_set(vx, x_floats.data(), 0, x_floats.size() * sizeof(float));
    ggml_backend_tensor_set(vw, w_floats.data(), 0, w_floats.size() * sizeof(float));
    ggml_backend_tensor_set(vb, b_floats.data(), 0, b_floats.size() * sizeof(float));
    ggml_cgraph * gf_v = ggml_new_graph(ctx_v.get());
    ggml_build_forward_expand(gf_v, vd);

    probe.clear();
    GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
    const char * probe_label = norm_fusion_probe_label(kind);
    const uint64_t hits = probe.count(probe_label);
    if (expect_fused && hits != 1) {
        std::fprintf(stderr, "FAIL [%s] expected %s=1, got %llu\n", label, probe_label, (unsigned long long) hits);
        std::abort();
    }
    if (!expect_fused && hits != 0) {
        std::fprintf(stderr, "FAIL [%s] expected %s=0, got %llu\n", label, probe_label, (unsigned long long) hits);
        std::abort();
    }

    std::vector<float> got((size_t) nelem);
    ggml_backend_tensor_get(vd, got.data(), 0, got.size() * sizeof(float));
    check_vectors_close(got, ref, GGML_TYPE_F32, label);
    std::printf("[PASS] NORM FUSION %s (%s %s hits=%llu)\n",
        label, expect_fused ? "fused" : "unfused", probe_label, (unsigned long long) hits);
}

void run_norm_fusion_negative_tests(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        const fusion_probe & probe,
        std::mt19937 & rng) {
    const int64_t ncols = 256;
    const int64_t nrows = 4;
    const int64_t nelem = ncols * nrows;
    const float eps = 1e-5f;
    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };

    // 1. Multi-consumer norm intermediate must refuse NORM_MUL / NORM_MUL_ADD.
    {
        auto x_floats = make_random_floats((size_t) nelem, 1.0f, rng);
        auto w_floats = make_random_floats((size_t) ncols, 0.5f, rng);

        ggml_context_ptr ctx_c(ggml_init(params));
        ggml_tensor * cx = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, ncols, nrows);
        ggml_tensor * cw = ggml_new_tensor_1d(ctx_c.get(), GGML_TYPE_F32, ncols);
        ggml_tensor * cn = ggml_norm(ctx_c.get(), cx, eps);
        ggml_tensor * c0 = ggml_mul(ctx_c.get(), cn, cw);
        ggml_tensor * c1 = ggml_scale(ctx_c.get(), cn, 0.5f);
        ggml_backend_buffer_ptr cbuf(alloc_ctx(ctx_c.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(cx, x_floats.data(), 0, x_floats.size() * sizeof(float));
        ggml_backend_tensor_set(cw, w_floats.data(), 0, w_floats.size() * sizeof(float));
        ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
        ggml_build_forward_expand(gf_c, c0);
        ggml_build_forward_expand(gf_c, c1);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_c) == GGML_STATUS_SUCCESS);
        std::vector<float> ref0((size_t) nelem), ref1((size_t) nelem);
        ggml_backend_tensor_get(c0, ref0.data(), 0, ref0.size() * sizeof(float));
        ggml_backend_tensor_get(c1, ref1.data(), 0, ref1.size() * sizeof(float));

        ggml_context_ptr ctx_v(ggml_init(params));
        ggml_tensor * vx = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, ncols, nrows);
        ggml_tensor * vw = ggml_new_tensor_1d(ctx_v.get(), GGML_TYPE_F32, ncols);
        ggml_tensor * vn = ggml_norm(ctx_v.get(), vx, eps);
        ggml_tensor * v0 = ggml_mul(ctx_v.get(), vn, vw);
        ggml_tensor * v1 = ggml_scale(ctx_v.get(), vn, 0.5f);
        ggml_backend_buffer_ptr vbuf(alloc_ctx(ctx_v.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vx, x_floats.data(), 0, x_floats.size() * sizeof(float));
        ggml_backend_tensor_set(vw, w_floats.data(), 0, w_floats.size() * sizeof(float));
        ggml_cgraph * gf_v = ggml_new_graph(ctx_v.get());
        ggml_build_forward_expand(gf_v, v0);
        ggml_build_forward_expand(gf_v, v1);
        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(probe.count("NORM_MUL") == 0);
        GGML_ASSERT(probe.count("NORM_MUL_ADD") == 0);
        std::vector<float> got0((size_t) nelem), got1((size_t) nelem);
        ggml_backend_tensor_get(v0, got0.data(), 0, got0.size() * sizeof(float));
        ggml_backend_tensor_get(v1, got1.data(), 0, got1.size() * sizeof(float));
        check_vectors_close(got0, ref0, GGML_TYPE_F32, "neg_norm_mul_consumer_0");
        check_vectors_close(got1, ref1, GGML_TYPE_F32, "neg_norm_mul_consumer_1");
        std::printf("[PASS] NEG norm_mul_multi_consumer (hits=0)\n");
    }

    // 2. SCALE with a non-zero bias term must refuse RMS_NORM_SCALE.
    {
        auto x_floats = make_random_floats((size_t) nelem, 1.0f, rng);

        ggml_context_ptr ctx_c(ggml_init(params));
        ggml_tensor * cx = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, ncols, nrows);
        ggml_tensor * cr = ggml_rms_norm(ctx_c.get(), cx, eps);
        ggml_tensor * cd = ggml_scale_bias(ctx_c.get(), cr, 0.5f, 0.25f);
        ggml_backend_buffer_ptr cbuf(alloc_ctx(ctx_c.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(cx, x_floats.data(), 0, x_floats.size() * sizeof(float));
        ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
        ggml_build_forward_expand(gf_c, cd);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_c) == GGML_STATUS_SUCCESS);
        std::vector<float> ref((size_t) nelem);
        ggml_backend_tensor_get(cd, ref.data(), 0, ref.size() * sizeof(float));

        ggml_context_ptr ctx_v(ggml_init(params));
        ggml_tensor * vx = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, ncols, nrows);
        ggml_tensor * vr = ggml_rms_norm(ctx_v.get(), vx, eps);
        ggml_tensor * vd = ggml_scale_bias(ctx_v.get(), vr, 0.5f, 0.25f);
        ggml_backend_buffer_ptr vbuf(alloc_ctx(ctx_v.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vx, x_floats.data(), 0, x_floats.size() * sizeof(float));
        ggml_cgraph * gf_v = ggml_new_graph(ctx_v.get());
        ggml_build_forward_expand(gf_v, vd);
        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(probe.count("RMS_NORM_SCALE") == 0);
        std::vector<float> got((size_t) nelem);
        ggml_backend_tensor_get(vd, got.data(), 0, got.size() * sizeof(float));
        check_vectors_close(got, ref, GGML_TYPE_F32, "neg_rms_norm_scale_bias");
        std::printf("[PASS] NEG rms_norm_scale_bias (hits=0)\n");
    }

    // 3. Non-F32 weight dtype must refuse NORM_MUL.
    {
        auto x_floats = make_random_floats((size_t) nelem, 1.0f, rng);
        auto w_floats = make_random_floats((size_t) ncols, 0.5f, rng);
        std::vector<ggml_fp16_t> w_f16((size_t) ncols);
        for (int64_t i = 0; i < ncols; ++i) {
            w_f16[(size_t) i] = ggml_fp32_to_fp16(w_floats[(size_t) i]);
        }

        // CPU reference: LayerNorm only; the mixed F32 x F16 multiply is done in C.
        ggml_context_ptr ctx_c(ggml_init(params));
        ggml_tensor * cx = ggml_new_tensor_2d(ctx_c.get(), GGML_TYPE_F32, ncols, nrows);
        ggml_tensor * cn = ggml_norm(ctx_c.get(), cx, eps);
        ggml_backend_buffer_ptr cbuf(alloc_ctx(ctx_c.get(), cpu_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(cx, x_floats.data(), 0, x_floats.size() * sizeof(float));
        ggml_cgraph * gf_c = ggml_new_graph(ctx_c.get());
        ggml_build_forward_expand(gf_c, cn);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf_c) == GGML_STATUS_SUCCESS);
        std::vector<float> norm_ref((size_t) nelem);
        ggml_backend_tensor_get(cn, norm_ref.data(), 0, norm_ref.size() * sizeof(float));
        std::vector<float> ref((size_t) nelem);
        for (int64_t r = 0; r < nrows; ++r) {
            for (int64_t c = 0; c < ncols; ++c) {
                ref[(size_t) (r * ncols + c)] =
                    norm_ref[(size_t) (r * ncols + c)] * ggml_fp16_to_fp32(w_f16[(size_t) c]);
            }
        }

        ggml_context_ptr ctx_v(ggml_init(params));
        ggml_tensor * vx = ggml_new_tensor_2d(ctx_v.get(), GGML_TYPE_F32, ncols, nrows);
        ggml_tensor * vw = ggml_new_tensor_1d(ctx_v.get(), GGML_TYPE_F16, ncols);
        ggml_tensor * vn = ggml_norm(ctx_v.get(), vx, eps);
        ggml_tensor * vd = ggml_mul(ctx_v.get(), vn, vw);
        ggml_backend_buffer_ptr vbuf(alloc_ctx(ctx_v.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_backend_tensor_set(vx, x_floats.data(), 0, x_floats.size() * sizeof(float));
        ggml_backend_tensor_set(vw, w_f16.data(), 0, w_f16.size() * sizeof(ggml_fp16_t));
        ggml_cgraph * gf_v = ggml_new_graph(ctx_v.get());
        ggml_build_forward_expand(gf_v, vd);
        probe.clear();
        GGML_ASSERT(ggml_backend_graph_compute(vk, gf_v) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(probe.count("NORM_MUL") == 0);
        std::vector<float> got((size_t) nelem);
        ggml_backend_tensor_get(vd, got.data(), 0, got.size() * sizeof(float));
        check_vectors_close(got, ref, GGML_TYPE_F32, "neg_norm_mul_dtype");
        std::printf("[PASS] NEG norm_mul_f16_weight (hits=0)\n");
    }
}

void run_norm_fusion_tests(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        const fusion_probe & probe,
        bool expect_fused,
        std::mt19937 & rng) {
    run_norm_fusion_case(vk, cpu, vk_buft, cpu_buft, probe, expect_fused,
        NFT_NORM_MUL, 320, 6, 0, false, 0.0f, rng, "norm_mul_bcast_320x6");
    run_norm_fusion_case(vk, cpu, vk_buft, cpu_buft, probe, expect_fused,
        NFT_NORM_MUL_SWAPPED, 1024, 3, 1, false, 0.0f, rng, "norm_mul_swapped_1024x3");
    run_norm_fusion_case(vk, cpu, vk_buft, cpu_buft, probe, expect_fused,
        NFT_NORM_MUL_ADD, 320, 6, 0, false, 0.0f, rng, "norm_mul_add_bcast_320x6");
    run_norm_fusion_case(vk, cpu, vk_buft, cpu_buft, probe, expect_fused,
        NFT_NORM_MUL_ADD, 1024, 4, 2, false, 0.0f, rng, "norm_mul_add_outer_bcast_1024x4");
    run_norm_fusion_case(vk, cpu, vk_buft, cpu_buft, probe, expect_fused,
        NFT_NORM_MUL_ADD, 256, 2, 0, true, 2.0f, rng, "norm_mul_add_zero_var_256x2");
    run_norm_fusion_case(vk, cpu, vk_buft, cpu_buft, probe, expect_fused,
        NFT_RMS_NORM_SCALE, 320, 6, 0, false, 0.0f, rng, "rms_norm_scale_320x6");
    run_norm_fusion_case(vk, cpu, vk_buft, cpu_buft, probe, expect_fused,
        NFT_RMS_NORM_SCALE, 1024, 3, 0, false, 0.0f, rng, "rms_norm_scale_1024x3");

    run_norm_fusion_negative_tests(vk, cpu, vk_buft, cpu_buft, probe, rng);
    std::printf("ALL NORM FUSION PARITY & SAFETY TESTS PASSED\n");
}

void run_situ_and_loop_ctrl_fusion_tests(
        ggml_backend_t vk,
        ggml_backend_t cpu,
        ggml_backend_buffer_type_t vk_buft,
        ggml_backend_buffer_type_t cpu_buft,
        const fusion_probe & probe,
        bool expect_fused,
        std::mt19937 & rng) {
    GGML_UNUSED(vk_buft);
    GGML_UNUSED(cpu_buft);
    const int64_t n_ff = 64;
    const int64_t n_exp = 4;
    const int64_t n_tok = 3;
    const int64_t ne = n_ff * n_exp * n_tok;

    auto eval_sched = [&](ggml_backend_t backend, const std::function<ggml_tensor *(ggml_context *, ggml_cgraph *, std::vector<ggml_tensor *> &)> & build,
                          const std::vector<std::vector<float>> & inputs, bool clear_probe) -> std::vector<float> {
        ggml_init_params ip { 16u << 20, nullptr, true };
        ggml_context_ptr ctx(ggml_init(ip));
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        std::vector<ggml_tensor *> ins;
        ggml_tensor * out = build(ctx.get(), gf, ins);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_ptr in_buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        GGML_ASSERT(in_buf.get() != nullptr);
        GGML_ASSERT(ins.size() == inputs.size());
        for (size_t i = 0; i < ins.size(); ++i) {
            ggml_backend_tensor_set(ins[i], inputs[i].data(), 0, inputs[i].size() * sizeof(float));
        }

        std::vector<float> got((size_t) ggml_nelements(out));
        if (backend == vk) {
            ggml_backend_t backends[2] = { vk, cpu };
            ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
            GGML_ASSERT(sched != nullptr);
            GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
            if (clear_probe) {
                probe.clear();
            }
            GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
            ggml_backend_sched_free(sched);
        } else {
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
        }
        return got;
    };

    auto gu_a = make_random_floats((size_t) (ne * 2), 0.3f, rng);
    auto gu_b = make_random_floats((size_t) (ne * 2), 0.3f, rng);
    auto g_in = make_random_floats((size_t) ne, 0.5f, rng);
    auto u_in = make_random_floats((size_t) ne, 0.5f, rng);
    auto c_in = make_random_floats((size_t) ne, 0.5f, rng);
    auto f_in = make_random_floats((size_t) ne, 0.8f, rng);
    auto gn_in = make_random_floats((size_t) ne, 0.8f, rng);
    auto m_in = make_random_floats((size_t) ne, 0.5f, rng);

    const float beta = 2.0f;
    const float lb = 4.0f;

    // 1. Positive: SITU with contiguous inputs via gallocr/sched (intermediate slot reuse).
    {
        auto build = [&](ggml_context * ctx, ggml_cgraph * gf, std::vector<ggml_tensor *> & ins) {
            GGML_UNUSED(gf);
            ggml_tensor * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ggml_tensor * up   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ins = { gate, up };
            ggml_tensor * act = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, gate, 1.0f / beta)), beta);
            act = ggml_mul(ctx, act, ggml_sigmoid(ctx, gate));
            ggml_tensor * uact = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f / lb)), lb);
            return ggml_mul(ctx, act, uact);
        };
        auto ref = eval_sched(cpu, build, { g_in, u_in }, false);
        auto got = eval_sched(vk,  build, { g_in, u_in }, true);
        const uint64_t hits = probe.count("SITU");
        check_vectors_close(got, ref, GGML_TYPE_F32, "situ_contig_sched");
        if (probe.available && expect_fused) {
            GGML_ASSERT(hits > 0);
        } else if (probe.available) {
            GGML_ASSERT(hits == 0);
        }
        std::printf("[PASS] situ_contig_sched (hits=%llu)\n", (unsigned long long) hits);
    }

    // 2. Positive: SITU with row-contiguous gate/up view_3d sliced from predecessor gate_up.
    {
        auto build = [&](ggml_context * ctx, ggml_cgraph * gf, std::vector<ggml_tensor *> & ins) {
            GGML_UNUSED(gf);
            ggml_tensor * in0 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff * 2, n_exp, n_tok);
            ggml_tensor * in1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff * 2, n_exp, n_tok);
            ins = { in0, in1 };
            ggml_tensor * gate_up = ggml_add(ctx, in0, in1);
            ggml_tensor * gate = ggml_view_3d(ctx, gate_up, n_ff, n_exp, n_tok, gate_up->nb[1], gate_up->nb[2], 0);
            ggml_tensor * up   = ggml_view_3d(ctx, gate_up, n_ff, n_exp, n_tok, gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            ggml_tensor * act = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, gate, 1.0f / beta)), beta);
            act = ggml_mul(ctx, act, ggml_sigmoid(ctx, gate));
            ggml_tensor * uact = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f / lb)), lb);
            return ggml_mul(ctx, act, uact);
        };
        auto ref = eval_sched(cpu, build, { gu_a, gu_b }, false);
        auto got = eval_sched(vk,  build, { gu_a, gu_b }, true);
        const uint64_t hits = probe.count("SITU");
        check_vectors_close(got, ref, GGML_TYPE_F32, "situ_view_sched");
        if (probe.available && expect_fused) {
            GGML_ASSERT(hits > 0);
        } else if (probe.available) {
            GGML_ASSERT(hits == 0);
        }
        std::printf("[PASS] situ_view_sched (hits=%llu)\n", (unsigned long long) hits);
    }

    // 3. Positive: LOOP_CTRL_TANH with contiguous predecessor nodes via gallocr/sched.
    {
        auto build = [&](ggml_context * ctx, ggml_cgraph * gf, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ggml_tensor * f0  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ggml_tensor * g0  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ggml_tensor * msg = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ins = { cur, f0, g0, msg };
            ggml_tensor * gain_raw   = ggml_scale(ctx, g0, 0.8f);
            ggml_tensor * forget_raw = ggml_scale(ctx, f0, 1.1f);
            ggml_build_forward_expand(gf, gain_raw);
            ggml_build_forward_expand(gf, forget_raw);
            ggml_tensor * t0 = ggml_tanh(ctx, forget_raw);
            ggml_tensor * t1 = ggml_mul(ctx, t0, cur);
            ggml_tensor * t2 = ggml_sub(ctx, cur, t1);
            ggml_tensor * t3 = ggml_tanh(ctx, gain_raw);
            ggml_tensor * t4 = ggml_mul(ctx, t3, msg);
            return ggml_add(ctx, t2, t4);
        };
        auto ref = eval_sched(cpu, build, { c_in, f_in, gn_in, m_in }, false);
        auto got = eval_sched(vk,  build, { c_in, f_in, gn_in, m_in }, true);
        const uint64_t hits = probe.count("LOOP_CTRL_TANH");
        check_vectors_close(got, ref, GGML_TYPE_F32, "loop_ctrl_tanh_sched");
        if (probe.available && expect_fused) {
            GGML_ASSERT(hits > 0);
        } else if (probe.available) {
            GGML_ASSERT(hits == 0);
        }
        std::printf("[PASS] loop_ctrl_tanh_sched (hits=%llu)\n", (unsigned long long) hits);
    }

    // 4. Positive: LOOP_CTRL_TANH with ne[1]==1 view_2d msg slice matching inkling2_loop decode.
    {
        const int64_t n_embd = 128;
        auto c1 = make_random_floats((size_t) n_embd, 0.5f, rng);
        auto f1 = make_random_floats((size_t) n_embd, 0.8f, rng);
        auto g1 = make_random_floats((size_t) n_embd, 0.8f, rng);
        auto mb = make_random_floats((size_t) (n_embd * 4), 0.5f, rng);
        auto build = [&](ggml_context * ctx, ggml_cgraph * gf, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * cur  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
            ggml_tensor * f0   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
            ggml_tensor * g0   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
            ggml_tensor * msgs = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 4, 1);
            ins = { cur, f0, g0, msgs };
            ggml_tensor * msg = ggml_view_2d(ctx, msgs, n_embd, 1, msgs->nb[2], 2 * msgs->nb[1]);
            // Mirror inkling2.cpp::control(), which reads msg in gate=concat(cur, msg) before gain/forget/tanh.
            ggml_build_forward_expand(gf, msg);
            ggml_tensor * gain_raw   = ggml_scale(ctx, g0, 0.7f);
            ggml_tensor * forget_raw = ggml_scale(ctx, f0, 0.9f);
            ggml_build_forward_expand(gf, gain_raw);
            ggml_build_forward_expand(gf, forget_raw);
            ggml_tensor * t0 = ggml_tanh(ctx, forget_raw);
            ggml_tensor * t1 = ggml_mul(ctx, t0, cur);
            ggml_tensor * t2 = ggml_sub(ctx, cur, t1);
            ggml_tensor * t3 = ggml_tanh(ctx, gain_raw);
            ggml_tensor * t4 = ggml_mul(ctx, t3, msg);
            return ggml_add(ctx, t2, t4);
        };
        auto ref = eval_sched(cpu, build, { c1, f1, g1, mb }, false);
        auto got = eval_sched(vk,  build, { c1, f1, g1, mb }, true);
        const uint64_t hits = probe.count("LOOP_CTRL_TANH");
        check_vectors_close(got, ref, GGML_TYPE_F32, "loop_ctrl_tanh_msg_view2d_sched");
        if (probe.available && expect_fused) {
            GGML_ASSERT(hits > 0);
        } else if (probe.available) {
            GGML_ASSERT(hits == 0);
        }
        std::printf("[PASS] loop_ctrl_tanh_msg_view2d_sched (hits=%llu)\n", (unsigned long long) hits);
    }

    // 5. Negative: SITU with up bound to an eliminated intermediate (n2) must refuse fusion.
    {
        auto build = [&](ggml_context * ctx, ggml_cgraph * gf, std::vector<ggml_tensor *> & ins) {
            GGML_UNUSED(gf);
            ggml_tensor * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ins = { gate };
            ggml_tensor * n0 = ggml_scale(ctx, gate, 1.0f / beta);
            ggml_tensor * n1 = ggml_tanh(ctx, n0);
            ggml_tensor * n2 = ggml_scale(ctx, n1, beta);
            ggml_tensor * n3 = ggml_sigmoid(ctx, gate);
            ggml_tensor * n4 = ggml_mul(ctx, n2, n3);
            ggml_tensor * n5 = ggml_scale(ctx, n2, 1.0f / lb);
            ggml_tensor * n6 = ggml_tanh(ctx, n5);
            ggml_tensor * n7 = ggml_scale(ctx, n6, lb);
            return ggml_mul(ctx, n4, n7);
        };
        auto ref = eval_sched(cpu, build, { g_in }, false);
        auto got = eval_sched(vk,  build, { g_in }, true);
        const uint64_t hits = probe.count("SITU");
        if (probe.available) {
            GGML_ASSERT(hits == 0);
        }
        check_vectors_close(got, ref, GGML_TYPE_F32, "neg_situ_bound_eliminated");
        std::printf("[PASS] NEG situ_bound_eliminated (hits=0)\n");
    }

    // 6. Negative: LOOP_CTRL_TANH with gain_raw bound to an eliminated intermediate (n1) must refuse fusion.
    {
        auto build = [&](ggml_context * ctx, ggml_cgraph * gf, std::vector<ggml_tensor *> & ins) {
            GGML_UNUSED(gf);
            ggml_tensor * cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ggml_tensor * f0  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ggml_tensor * msg = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ins = { cur, f0, msg };
            ggml_tensor * t0 = ggml_tanh(ctx, f0);
            ggml_tensor * t1 = ggml_mul(ctx, t0, cur);
            ggml_tensor * t2 = ggml_sub(ctx, cur, t1);
            ggml_tensor * t3 = ggml_tanh(ctx, t1);
            ggml_tensor * t4 = ggml_mul(ctx, t3, msg);
            return ggml_add(ctx, t2, t4);
        };
        auto ref = eval_sched(cpu, build, { c_in, f_in, m_in }, false);
        auto got = eval_sched(vk,  build, { c_in, f_in, m_in }, true);
        const uint64_t hits = probe.count("LOOP_CTRL_TANH");
        if (probe.available) {
            GGML_ASSERT(hits == 0);
        }
        check_vectors_close(got, ref, GGML_TYPE_F32, "neg_loop_ctrl_bound_eliminated");
        std::printf("[PASS] NEG loop_ctrl_bound_eliminated (hits=0)\n");
    }

    // 7. Negative: SITU with shifted partial overlap between up view and dst must refuse fusion.
    {
        const int64_t total_len = ne + n_ff;
        auto base_g = make_random_floats((size_t) ne, 0.5f, rng);
        auto base_u = make_random_floats((size_t) total_len, 0.5f, rng);
        auto eval_overlap = [&](ggml_backend_t backend, bool clear_probe) -> std::vector<float> {
            ggml_init_params ip { 16u << 20, nullptr, true };
            ggml_context_ptr ctx(ggml_init(ip));
            ggml_tensor * gate = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ggml_tensor * stor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, total_len);
            ggml_tensor * up   = ggml_view_3d(ctx.get(), stor, n_ff, n_exp, n_tok,
                                              n_ff * sizeof(float), n_ff * n_exp * sizeof(float), n_ff * sizeof(float));
            ggml_tensor * act  = ggml_scale(ctx.get(), ggml_tanh(ctx.get(), ggml_scale(ctx.get(), gate, 1.0f / beta)), beta);
            act = ggml_mul(ctx.get(), act, ggml_sigmoid(ctx.get(), gate));
            ggml_tensor * uact = ggml_scale(ctx.get(), ggml_tanh(ctx.get(), ggml_scale(ctx.get(), up, 1.0f / lb)), lb);
            ggml_tensor * raw_out = ggml_mul(ctx.get(), act, uact);
            ggml_tensor * dst  = ggml_view_3d(ctx.get(), stor, n_ff, n_exp, n_tok,
                                              n_ff * sizeof(float), n_ff * n_exp * sizeof(float), 0);
            raw_out->view_src = stor;
            raw_out->view_offs = 0;
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
            GGML_ASSERT(buf.get() != nullptr);
            ggml_backend_tensor_set(gate, base_g.data(), 0, base_g.size() * sizeof(float));
            ggml_backend_tensor_set(stor, base_u.data(), 0, base_u.size() * sizeof(float));
            raw_out->buffer = stor->buffer;
            raw_out->data   = dst->data;
            ggml_cgraph * gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, raw_out);
            if (backend == vk && clear_probe) {
                probe.clear();
            }
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            std::vector<float> out((size_t) ne);
            ggml_backend_tensor_get(raw_out, out.data(), 0, out.size() * sizeof(float));
            return out;
        };
        auto ref = eval_overlap(cpu, false);
        auto got = eval_overlap(vk, true);
        if (probe.available) {
            GGML_ASSERT(probe.count("SITU") == 0);
        }
        check_vectors_close(got, ref, GGML_TYPE_F32, "neg_situ_partial_overlap");
        std::printf("[PASS] NEG situ_partial_overlap (hits=0)\n");
    }

    // 8. Negative: SITU with strided non-contiguous up view overlapping dst must refuse fusion.
    {
        const int64_t row_stride = n_ff * 2;
        const int64_t total_len = row_stride * n_exp * n_tok;
        auto base_g = make_random_floats((size_t) ne, 0.5f, rng);
        auto base_s = make_random_floats((size_t) total_len, 0.5f, rng);
        auto eval_strided = [&](ggml_backend_t backend, bool clear_probe) -> std::vector<float> {
            ggml_init_params ip { 16u << 20, nullptr, true };
            ggml_context_ptr ctx(ggml_init(ip));
            ggml_tensor * gate = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_ff, n_exp, n_tok);
            ggml_tensor * stor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, total_len);
            ggml_tensor * up   = ggml_view_3d(ctx.get(), stor, n_ff, n_exp, n_tok,
                                              row_stride * sizeof(float), row_stride * n_exp * sizeof(float), 0);
            ggml_tensor * act  = ggml_scale(ctx.get(), ggml_tanh(ctx.get(), ggml_scale(ctx.get(), gate, 1.0f / beta)), beta);
            act = ggml_mul(ctx.get(), act, ggml_sigmoid(ctx.get(), gate));
            ggml_tensor * uact = ggml_scale(ctx.get(), ggml_tanh(ctx.get(), ggml_scale(ctx.get(), up, 1.0f / lb)), lb);
            ggml_tensor * raw_out = ggml_mul(ctx.get(), act, uact);
            raw_out->view_src = stor;
            raw_out->view_offs = 0;
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
            GGML_ASSERT(buf.get() != nullptr);
            ggml_backend_tensor_set(gate, base_g.data(), 0, base_g.size() * sizeof(float));
            ggml_backend_tensor_set(stor, base_s.data(), 0, base_s.size() * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, raw_out);
            if (backend == vk && clear_probe) {
                probe.clear();
            }
            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            std::vector<float> out((size_t) ne);
            ggml_backend_tensor_get(raw_out, out.data(), 0, out.size() * sizeof(float));
            return out;
        };
        auto ref = eval_strided(cpu, false);
        auto got = eval_strided(vk, true);
        if (probe.available) {
            GGML_ASSERT(probe.count("SITU") == 0);
        }
        check_vectors_close(got, ref, GGML_TYPE_F32, "neg_situ_strided_overlap");
        std::printf("[PASS] NEG situ_strided_overlap (hits=0)\n");
    }

    std::printf("ALL SITU & LOOP_CTRL_TANH FUSION PARITY & SAFETY TESTS PASSED\n");
}

void run_bench(ggml_backend_t vk, ggml_backend_buffer_type_t vk_buft, const fusion_probe & probe, std::mt19937 & rng, const std::string & filter = "") {
    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(vk), &free_mem, &total_mem);
    const bool compact_vram = (free_mem > 0 && free_mem < (1024ull << 20));
    std::printf("[INFO] Bench free_mem=%.1f MiB total_mem=%.1f MiB (compact_vram=%d)\n",
        (double) free_mem / (1024.0 * 1024.0), (double) total_mem / (1024.0 * 1024.0), compact_vram ? 1 : 0);

    struct bench_qkv_cfg {
        const char * name;
        ggml_type type;
        int64_t k, m0, m1, m2;
    };
    const bench_qkv_cfg qkv_cfgs_full[] = {
        { "QKV_Q4_0_4096_1024_1024",   GGML_TYPE_Q4_0,   4096, 4096, 1024, 1024 },
        { "QKV_Q8_0_4096_1024_1024",   GGML_TYPE_Q8_0,   4096, 4096, 1024, 1024 },
        { "QKV_Q4_K_4096_1024_1024",   GGML_TYPE_Q4_K,   4096, 4096, 1024, 1024 },
        { "QKV_Q5_K_4096_1024_1024",   GGML_TYPE_Q5_K,   4096, 4096, 1024, 1024 },
        { "QKV_Q6_K_4096_1024_1024",   GGML_TYPE_Q6_K,   4096, 4096, 1024, 1024 },
        { "QKV_IQ4_NL_4096_1024_1024", GGML_TYPE_IQ4_NL, 4096, 4096, 1024, 1024 },
        { "QKV_F16_4096_1024_1024",    GGML_TYPE_F16,    4096, 4096, 1024, 1024 },
    };
    const bench_qkv_cfg qkv_cfgs_compact[] = {
        { "QKV_Q4_0_2048_512_512",     GGML_TYPE_Q4_0,   2048, 2048, 512, 512 },
        { "QKV_Q8_0_2048_512_512",     GGML_TYPE_Q8_0,   2048, 2048, 512, 512 },
        { "QKV_Q4_K_2048_512_512",     GGML_TYPE_Q4_K,   2048, 2048, 512, 512 },
        { "QKV_Q5_K_2048_512_512",     GGML_TYPE_Q5_K,   2048, 2048, 512, 512 },
        { "QKV_Q6_K_2048_512_512",     GGML_TYPE_Q6_K,   2048, 2048, 512, 512 },
        { "QKV_IQ4_NL_2048_512_512",   GGML_TYPE_IQ4_NL, 2048, 2048, 512, 512 },
        { "QKV_F16_2048_512_512",      GGML_TYPE_F16,    2048, 2048, 512, 512 },
    };
    const auto & qkv_cfgs = compact_vram ? qkv_cfgs_compact : qkv_cfgs_full;
    ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
    const int warmup = 20;
    const int n_batches = 5;
    const int batch_iters = 40;

    for (const auto & c : qkv_cfgs) {
        if (!filter.empty() && std::string(c.name).find(filter) == std::string::npos) {
            continue;
        }
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * w0 = ggml_new_tensor_2d(ctx.get(), c.type, c.k, c.m0);
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx.get(), c.type, c.k, c.m1);
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx.get(), c.type, c.k, c.m2);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, c.k, 1);
        ggml_backend_buffer_ptr wbuf(alloc_ctx(ctx.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
        auto b0 = make_weight_bytes(c.type, c.k, c.m0, rng);
        auto b1 = make_weight_bytes(c.type, c.k, c.m1, rng);
        auto b2 = make_weight_bytes(c.type, c.k, c.m2, rng);
        auto bx = make_random_floats((size_t) c.k, 1.0f, rng);
        ggml_backend_tensor_set(w0, b0.data(), 0, b0.size());
        ggml_backend_tensor_set(w1, b1.data(), 0, b1.size());
        ggml_backend_tensor_set(w2, b2.data(), 0, b2.size());
        ggml_backend_tensor_set(x,  bx.data(), 0, bx.size() * sizeof(float));

        ggml_context_ptr gctx(ggml_init(params));
        ggml_tensor * d0 = ggml_mul_mat(gctx.get(), w0, x);
        ggml_tensor * d1 = ggml_mul_mat(gctx.get(), w1, x);
        ggml_tensor * d2 = ggml_mul_mat(gctx.get(), w2, x);
        ggml_backend_buffer_ptr obuf(alloc_ctx(gctx.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_cgraph * gf = ggml_new_graph(gctx.get());
        ggml_build_forward_expand(gf, d0);
        ggml_build_forward_expand(gf, d1);
        ggml_build_forward_expand(gf, d2);

        for (int i = 0; i < warmup; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);
        }
        probe.clear();
        std::vector<double> samples;
        for (int b = 0; b < n_batches; ++b) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < batch_iters; ++i) {
                GGML_ASSERT(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(vk);
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / batch_iters;
            samples.push_back(us);
        }
        std::sort(samples.begin(), samples.end());
        std::printf("BENCH %-28s median_us=%.2f QKV_hits=%llu\n",
            c.name, samples[samples.size() / 2], (unsigned long long) probe.count("QKV_MMV"));
    }

    struct bench_sw_cfg {
        const char * name;
        ggml_type type;
        int64_t k, m;
    };
    const bench_sw_cfg sw_cfgs_full[] = {
        { "SWIGLU_Q4_0_4096_8192",   GGML_TYPE_Q4_0,   4096, 8192 },
        { "SWIGLU_Q8_0_4096_8192",   GGML_TYPE_Q8_0,   4096, 8192 },
        { "SWIGLU_Q4_K_4096_8192",   GGML_TYPE_Q4_K,   4096, 8192 },
        { "SWIGLU_Q5_K_4096_8192",   GGML_TYPE_Q5_K,   4096, 8192 },
        { "SWIGLU_Q6_K_4096_8192",   GGML_TYPE_Q6_K,   4096, 8192 },
        { "SWIGLU_IQ4_NL_4096_8192", GGML_TYPE_IQ4_NL, 4096, 8192 },
        { "SWIGLU_F16_2048_6144",    GGML_TYPE_F16,    2048, 6144 },
    };
    const bench_sw_cfg sw_cfgs_compact[] = {
        { "SWIGLU_Q4_0_2048_4096",   GGML_TYPE_Q4_0,   2048, 4096 },
        { "SWIGLU_Q8_0_2048_4096",   GGML_TYPE_Q8_0,   2048, 4096 },
        { "SWIGLU_Q4_K_2048_4096",   GGML_TYPE_Q4_K,   2048, 4096 },
        { "SWIGLU_Q5_K_2048_4096",   GGML_TYPE_Q5_K,   2048, 4096 },
        { "SWIGLU_Q6_K_2048_4096",   GGML_TYPE_Q6_K,   2048, 4096 },
        { "SWIGLU_IQ4_NL_2048_4096", GGML_TYPE_IQ4_NL, 2048, 4096 },
        { "SWIGLU_F16_2048_4096",    GGML_TYPE_F16,    2048, 4096 },
    };
    const auto & sw_cfgs = compact_vram ? sw_cfgs_compact : sw_cfgs_full;
    for (const auto & c : sw_cfgs) {
        if (!filter.empty() && std::string(c.name).find(filter) == std::string::npos) {
            continue;
        }
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * wg = ggml_new_tensor_2d(ctx.get(), c.type, c.k, c.m);
        ggml_tensor * wu = ggml_new_tensor_2d(ctx.get(), c.type, c.k, c.m);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, c.k, 1);
        ggml_backend_buffer_ptr wbuf(alloc_ctx(ctx.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS));
        auto bg = make_weight_bytes(c.type, c.k, c.m, rng);
        auto bu = make_weight_bytes(c.type, c.k, c.m, rng);
        auto bx = make_random_floats((size_t) c.k, 1.0f, rng);
        ggml_backend_tensor_set(wg, bg.data(), 0, bg.size());
        ggml_backend_tensor_set(wu, bu.data(), 0, bu.size());
        ggml_backend_tensor_set(x,  bx.data(), 0, bx.size() * sizeof(float));

        ggml_context_ptr gctx(ggml_init(params));
        ggml_tensor * out = build_swiglu_subgraph(gctx.get(), SW_B1_GLU_GU, wg, wu, x);
        ggml_backend_buffer_ptr obuf(alloc_ctx(gctx.get(), vk_buft, GGML_BACKEND_BUFFER_USAGE_ANY));
        ggml_cgraph * gf = ggml_new_graph(gctx.get());
        ggml_build_forward_expand(gf, out);

        for (int i = 0; i < warmup; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);
        }
        probe.clear();
        std::vector<double> samples;
        for (int b = 0; b < n_batches; ++b) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < batch_iters; ++i) {
                GGML_ASSERT(ggml_backend_graph_compute(vk, gf) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(vk);
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / batch_iters;
            samples.push_back(us);
        }
        std::sort(samples.begin(), samples.end());
        std::printf("BENCH %-28s median_us=%.2f SWIGLU_hits=%llu\n",
            c.name, samples[samples.size() / 2], (unsigned long long) probe.count("SWIGLU_MMV"));
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    std::string dev_name = "Vulkan0";
    std::string mode = "all";
    std::string bench_filter;
    bool default_env = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            std::string arg = argv[++i];
            if (arg.rfind("Vulkan", 0) == 0) {
                dev_name = arg;
            } else {
                dev_name = "Vulkan" + arg;
            }
        } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            mode = "bench";
        } else if (std::strcmp(argv[i], "--parity") == 0) {
            mode = "parity";
        } else if (std::strcmp(argv[i], "--default-env") == 0) {
            default_env = true;
        } else if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            bench_filter = argv[++i];
        } else if (argv[i][0] != '-') {
            dev_name = argv[i];
        }
    }

    // Default to enabled when running this test standalone unless caller explicitly set 0/1 or --default-env.
    if (!default_env) {
        if (std::getenv("GGML_VK_FUSE_QKV_MMV") == nullptr) {
            setenv("GGML_VK_FUSE_QKV_MMV", "1", 0);
        }
        if (std::getenv("GGML_VK_FUSE_SWIGLU_MMV") == nullptr) {
            setenv("GGML_VK_FUSE_SWIGLU_MMV", "1", 0);
        }
    }
    const char * env_qkv = std::getenv("GGML_VK_FUSE_QKV_MMV");
    const char * env_sw  = std::getenv("GGML_VK_FUSE_SWIGLU_MMV");
    const bool disable_fusion = std::getenv("GGML_VK_DISABLE_FUSION") != nullptr;

    ggml_backend_load_all();
    ggml_backend_ptr vk(ggml_backend_init_by_name(dev_name.c_str(), nullptr));
    if (!vk) {
        std::printf("[SKIP] %s not found\n", dev_name.c_str());
        return 0;
    }
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    GGML_ASSERT(cpu);

    ggml_backend_dev_t vk_dev = ggml_backend_get_device(vk.get());
    fusion_probe probe(vk_dev);
    ggml_backend_buffer_type_t vk_buft  = ggml_backend_get_default_buffer_type(vk.get());
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(cpu.get());

    const std::string dev_desc = ggml_backend_dev_description(vk_dev) ? ggml_backend_dev_description(vk_dev) : "";
    const bool agx_tuning_off = std::getenv("GGML_VK_DISABLE_AGX_TUNING") != nullptr &&
                                std::atoi(std::getenv("GGML_VK_DISABLE_AGX_TUNING")) != 0;
    const bool is_intel_gen9 = !agx_tuning_off &&
                               dev_desc.find("Intel") != std::string::npos &&
                               dev_desc.find("Arc") == std::string::npos &&
                               dev_desc.find("Iris Xe") == std::string::npos &&
                               (dev_desc.find("UHD") != std::string::npos || dev_desc.find("HD Graphics") != std::string::npos);
    const bool int_dot_off = std::getenv("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT") != nullptr &&
                             std::atoi(std::getenv("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT")) != 0;
    const bool mmvq_off    = std::getenv("GGML_VK_DISABLE_MMVQ") != nullptr &&
                             std::atoi(std::getenv("GGML_VK_DISABLE_MMVQ")) != 0;
    const bool is_nv_turing = !agx_tuning_off && !int_dot_off && !mmvq_off &&
                              dev_desc.find("NVIDIA") != std::string::npos &&
                              (dev_desc.find("RTX 20") != std::string::npos ||
                               dev_desc.find("GTX 16") != std::string::npos ||
                               dev_desc.find("TITAN RTX") != std::string::npos ||
                               dev_desc.find("Quadro RTX") != std::string::npos ||
                               dev_desc.find("Tesla T4") != std::string::npos);
    const bool is_apple_dev = !agx_tuning_off && dev_desc.find("Apple") != std::string::npos;
#if defined(__APPLE__)
    const bool m4_exp_on    = std::getenv("GGML_VK_ENABLE_M4_TUNING") != nullptr &&
                              std::atoi(std::getenv("GGML_VK_ENABLE_M4_TUNING")) != 0;
    const bool is_apple_m4  = is_apple_dev && dev_desc.find("M4") != std::string::npos;
    const bool is_kk_env    = dev_desc.find("KosmicKrisp") != std::string::npos ||
                              (std::getenv("VK_DRIVER_FILES") != nullptr &&
                               std::strstr(std::getenv("VK_DRIVER_FILES"), "kosmickrisp") != nullptr) ||
                              (std::getenv("VK_ICD_FILENAMES") != nullptr &&
                               std::strstr(std::getenv("VK_ICD_FILENAMES"), "kosmickrisp") != nullptr);
#endif

    auto expected_fused_for = [&](bool is_qkv, ggml_type wt) -> bool {
        if (disable_fusion) {
            return false;
        }
        const char * env_v = is_qkv ? env_qkv : env_sw;
        if (env_v != nullptr) {
            return env_v[0] != '\0' && std::strcmp(env_v, "0") != 0;
        }
        // Unset env (--default-env): mirror verified per-(vendor, op, quant) defaults in ggml-vulkan.cpp.
        if (is_intel_gen9) {
            if (is_qkv) {
                return wt == GGML_TYPE_Q4_0 || wt == GGML_TYPE_Q8_0 || wt == GGML_TYPE_IQ4_NL || wt == GGML_TYPE_F16;
            }
            return wt == GGML_TYPE_Q4_0 || wt == GGML_TYPE_IQ4_NL || wt == GGML_TYPE_F16;
        }
        if (is_nv_turing) {
            if (is_qkv) {
                return false;
            }
            return wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_F16;
        }
        if (is_apple_dev) {
#if defined(__linux__)
            return true;
#elif defined(__APPLE__)
            if (is_qkv) {
                return false;
            }
            if (is_kk_env) {
                if (is_apple_m4 && !m4_exp_on) {
                    return false;
                }
                return wt != GGML_TYPE_Q6_K;
            }
            if (is_apple_m4 && !m4_exp_on && (wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_IQ4_NL)) {
                return false;
            }
            return true;
#endif
        }
        return false;
    };

    std::printf("Testing QKV+SwiGLU decode fusion on %s (%s) [qkv_env=%s swiglu_env=%s default_env=%d mode=%s]\n",
        ggml_backend_dev_name(vk_dev), dev_desc.c_str(),
        env_qkv ? env_qkv : "unset", env_sw ? env_sw : "unset", default_env ? 1 : 0, mode.c_str());

    std::mt19937 rng(20261214u);

    if (mode == "all" || mode == "parity") {
        // Part A: QKV symmetric, asymmetric GQA, and odd-tail shapes across AoS + SoA layouts
        for (ggml_type wt : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL }) {
            std::string tname = ggml_type_name(wt);
            const bool eq = expected_fused_for(true, wt);
            run_qkv_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, eq, wt, GGML_BACKEND_BUFFER_USAGE_ANY,
                         512, 512, 128, 128, rng, (tname + "_gqa_512").c_str());
            run_qkv_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, eq, wt, GGML_BACKEND_BUFFER_USAGE_ANY,
                         512, 513, 129, 65, rng, (tname + "_odd_513_129_65").c_str());
            run_qkv_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, eq, wt, GGML_BACKEND_BUFFER_USAGE_ANY,
                         256, 17, 3, 1, rng, (tname + "_odd_17_3_1").c_str());
        }
        // SoA weight buffers (Q4_0_SB8, Q8_0_SB8, Q6_K_SB8, IQ4_NL_SB8 when eligible)
        for (ggml_type wt : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL }) {
            std::string tname = std::string(ggml_type_name(wt)) + "_weights";
            run_qkv_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, expected_fused_for(true, wt), wt, GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
                         1024, 256, 64, 64, rng, (tname + "_sb8_1024").c_str());
        }
        // Short-K coverage (K=32 for Q4_0/Q8_0/IQ4_NL, K=20 for F32/F16)
        run_qkv_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, expected_fused_for(true, GGML_TYPE_Q4_0), GGML_TYPE_Q4_0, GGML_BACKEND_BUFFER_USAGE_ANY,
                     32, 33, 19, 7, rng, "q4_0_shortk32");
        run_qkv_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, expected_fused_for(true, GGML_TYPE_Q8_0), GGML_TYPE_Q8_0, GGML_BACKEND_BUFFER_USAGE_ANY,
                     32, 33, 19, 7, rng, "q8_0_shortk32");
        run_qkv_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, expected_fused_for(true, GGML_TYPE_IQ4_NL), GGML_TYPE_IQ4_NL, GGML_BACKEND_BUFFER_USAGE_ANY,
                     32, 33, 19, 7, rng, "iq4_nl_shortk32");
        run_qkv_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, expected_fused_for(true, GGML_TYPE_F32), GGML_TYPE_F32, GGML_BACKEND_BUFFER_USAGE_ANY,
                     20, 19, 11, 5, rng, "f32_shortk20");
        run_qkv_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, expected_fused_for(true, GGML_TYPE_F16), GGML_TYPE_F16, GGML_BACKEND_BUFFER_USAGE_ANY,
                     20, 19, 11, 5, rng, "f16_shortk20");

        // Part B: SwiGLU B1/B2a/B2b + operand order permutations across all types
        for (ggml_type wt : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL }) {
            std::string tname = ggml_type_name(wt);
            const bool es = expected_fused_for(false, wt);
            run_swiglu_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, es, SW_B1_GLU_GU, wt,
                            GGML_BACKEND_BUFFER_USAGE_ANY, 512, 512, rng, (tname + "_b1_gu_512").c_str());
            run_swiglu_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, es, SW_B1_GLU_UG, wt,
                            GGML_BACKEND_BUFFER_USAGE_ANY, 512, 513, rng, (tname + "_b1_ug_513").c_str());
            run_swiglu_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, es, SW_B2A_GU, wt,
                            GGML_BACKEND_BUFFER_USAGE_ANY, 512, 513, rng, (tname + "_b2a_gu_513").c_str());
            run_swiglu_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, es, SW_B2A_UG, wt,
                            GGML_BACKEND_BUFFER_USAGE_ANY, 512, 257, rng, (tname + "_b2a_ug_257").c_str());
            run_swiglu_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, es, SW_B2B, wt,
                            GGML_BACKEND_BUFFER_USAGE_ANY, 512, 513, rng, (tname + "_b2b_513").c_str());
        }
        // SoA SB8 SwiGLU tests
        for (ggml_type wt : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL }) {
            std::string tname = std::string(ggml_type_name(wt)) + "_weights";
            const bool es = expected_fused_for(false, wt);
            run_swiglu_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, es, SW_B1_GLU_GU, wt,
                            GGML_BACKEND_BUFFER_USAGE_WEIGHTS, 1024, 256, rng, (tname + "_sb8_b1_1024").c_str());
            run_swiglu_case(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, es, SW_B2B, wt,
                            GGML_BACKEND_BUFFER_USAGE_WEIGHTS, 1024, 256, rng, (tname + "_sb8_b2b_1024").c_str());
        }
        run_q4k_outlier_swiglu_test(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, expected_fused_for(false, GGML_TYPE_Q4_K));
        run_q5k_iq4nl_outlier_swiglu_test(vk.get(), cpu.get(), vk_buft, cpu_buft, probe,
                                          expected_fused_for(false, GGML_TYPE_Q5_K),
                                          expected_fused_for(false, GGML_TYPE_IQ4_NL),
                                          expected_fused_for(false, GGML_TYPE_Q4_K));
        run_agx_precision_regression_tests(vk.get(), vk_dev, vk_buft, probe,
                                           [&](ggml_type wt) { return expected_fused_for(true, wt); });

        run_negative_safety_tests(vk.get(), cpu.get(), vk_buft, cpu_buft, probe, rng,
                                  expected_fused_for(true, GGML_TYPE_Q4_0),
                                  expected_fused_for(false, GGML_TYPE_Q4_0));
        const char * env_norm = std::getenv("GGML_VK_DISABLE_FUSE_NORM_PARITY");
        const bool norm_fusion_disabled = env_norm != nullptr && std::strcmp(env_norm, "1") == 0;
        run_norm_fusion_tests(vk.get(), cpu.get(), vk_buft, cpu_buft, probe,
                              !disable_fusion && !norm_fusion_disabled, rng);
        run_situ_and_loop_ctrl_fusion_tests(vk.get(), cpu.get(), vk_buft, cpu_buft, probe,
                                            !disable_fusion, rng);
        std::printf("ALL VK FUSION PARITY & SAFETY TESTS PASSED\n");
    }

    if (mode == "all" || mode == "bench") {
        run_bench(vk.get(), vk_buft, probe, rng, bench_filter);
    }

    return 0;
}
