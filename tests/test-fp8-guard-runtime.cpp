// Standalone runtime verification test for QT-06 FP8/MXFP8 guard header.
// Zero raw C assert macros; zero external dependencies beyond C++17 stdlib.

#include "ggml-vulkan-fp8-guard.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace ggml_vk_fp8;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char * expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

device_caps_t make_caps(vendor_t vendor,
                        uint32_t arch,
                        bool nv_cm2,
                        bool fp8_cm,
                        bool mxfp8_b32,
                        bool int8_cm,
                        bool bf16,
                        bool hk_agx = false) {
    device_caps_t c;
    c.vendor            = vendor;
    c.arch_version      = arch;
    c.has_nv_coopmat2   = nv_cm2;
    c.has_fp8_coopmat   = fp8_cm;
    c.has_mxfp8_block32 = mxfp8_b32;
    c.has_int8_coopmat  = int8_cm;
    c.has_bf16_support  = bf16;
    c.is_honeykrisp_agx = hk_agx;
    return c;
}

config_t make_cfg(gemm_mode_t mode, bool enabled = true) {
    config_t cfg;
    cfg.enabled        = enabled;
    cfg.requested_mode = mode;
    cfg.min_n          = 32u;
    cfg.align_m        = 16u;
    cfg.align_n        = 16u;
    cfg.align_k        = 32u;
    cfg.max_rel_err    = 0.05;
    cfg.max_activation_abs = 1.0e6;
    return cfg;
}

double vec_cosine(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 && nb == 0.0) {
        return 1.0;
    }
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_e4m3_and_e8m0_exhaustive() {
    for (uint32_t code = 0u; code < 256u; ++code) {
        const float v = fp8_e4m3_to_float(static_cast<uint8_t>(code));
        CHECK(std::isfinite(v));
        if (code == 0x7Fu || code == 0xFFu) {
            CHECK(v == 0.0f);
        }
    }
    CHECK(fp8_e4m3_to_float(0x7Eu) == 448.0f);
    CHECK(fp8_e4m3_to_float(0xFEu) == -448.0f);

    bool san = false;
    bool sat = false;
    bool unf = false;
    CHECK(float_to_fp8_e4m3(std::numeric_limits<float>::quiet_NaN(), &san, &sat, &unf) == 0x00u);
    CHECK(san && !sat && !unf);
    CHECK(float_to_fp8_e4m3(std::numeric_limits<float>::infinity(), &san, &sat, &unf) == 0x7Eu);
    CHECK(san && sat);
    CHECK(float_to_fp8_e4m3(-std::numeric_limits<float>::infinity(), &san, &sat, &unf) == 0xFEu);
    CHECK(san && sat);
    CHECK(float_to_fp8_e4m3(1000.0f, &san, &sat, &unf) == 0x7Eu);
    CHECK(!san && sat);
    CHECK(float_to_fp8_e4m3(1.0e-9f, &san, &sat, &unf) == 0x00u);
    CHECK(unf);

    for (uint32_t e = 0u; e < 256u; ++e) {
        const float s = e8m0_to_float(static_cast<uint8_t>(e));
        CHECK(std::isfinite(s));
        if (e == 255u) {
            CHECK(s == 0.0f);
        } else {
            CHECK(s > 0.0f);
        }
    }
    CHECK(compute_e8m0_scale_exp(0.0) == k_e8m0_bias);
    CHECK(compute_e8m0_scale_exp(std::numeric_limits<double>::quiet_NaN()) == k_e8m0_bias);
    CHECK(compute_e8m0_scale_exp(std::numeric_limits<double>::infinity()) == k_e8m0_bias);
    CHECK(compute_e8m0_scale_exp(1.0e300) <= k_e8m0_max_biased);
    CHECK(compute_e8m0_scale_exp(1.0) <= compute_e8m0_scale_exp(1024.0));
}

void test_roundtrip_accuracy_and_emulation_ci() {
    std::mt19937 rng(20261220u);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    const size_t n_rows = 32u;
    const size_t k = 128u;
    std::vector<float> x(n_rows * k);
    for (float & v : x) {
        v = dist(rng);
    }

    // Per-channel E4M3FN round-trip
    const quant_per_channel_t qpc = quantize_activations_e4m3_per_channel(x.data(), n_rows, k);
    CHECK(qpc.ok);
    CHECK(qpc.sanitized_nonfinite == 0u);
    std::vector<float> deq_pc;
    CHECK(dequantize_activations_e4m3_per_channel(qpc, deq_pc));
    double max_abs_pc = 0.0;
    for (size_t i = 0u; i < x.size(); ++i) {
        CHECK(std::isfinite(deq_pc[i]));
        const double d = std::fabs(static_cast<double>(deq_pc[i]) - static_cast<double>(x[i]));
        if (d > max_abs_pc) {
            max_abs_pc = d;
        }
    }
    const double cos_pc = vec_cosine(x, deq_pc);
    CHECK(cos_pc > 0.995);
    CHECK(max_abs_pc < 0.5);

    // Block-32 MXFP8 E8M0 round-trip
    const quant_mxfp8_block32_t qmx = quantize_activations_mxfp8_block32(x.data(), n_rows, k);
    CHECK(qmx.ok);
    CHECK(qmx.blocks_per_row == 4u);
    CHECK(qmx.sanitized_nonfinite == 0u);
    std::vector<float> deq_mx;
    CHECK(dequantize_activations_mxfp8_block32(qmx, deq_mx));
    double max_abs_mx = 0.0;
    for (size_t i = 0u; i < x.size(); ++i) {
        CHECK(std::isfinite(deq_mx[i]));
        const double d = std::fabs(static_cast<double>(deq_mx[i]) - static_cast<double>(x[i]));
        if (d > max_abs_mx) {
            max_abs_mx = d;
        }
    }
    const double cos_mx = vec_cosine(x, deq_mx);
    CHECK(cos_mx > 0.995);
    CHECK(max_abs_mx < 0.5);

    // Partial tail block handling (k = 37 -> 2 blocks per row)
    std::vector<float> x_tail(4u * 37u);
    for (size_t i = 0u; i < x_tail.size(); ++i) {
        x_tail[i] = dist(rng);
    }
    const quant_mxfp8_block32_t qtail = quantize_activations_mxfp8_block32(x_tail.data(), 4u, 37u);
    CHECK(qtail.ok && qtail.blocks_per_row == 2u);
    std::vector<float> deq_tail;
    CHECK(dequantize_activations_mxfp8_block32(qtail, deq_tail));
    CHECK(vec_cosine(x_tail, deq_tail) > 0.995);

    // Emulation CI helper (FP8 + MXFP8 pass)
    const emulation_ci_report_t r_fp8 =
        verify_fp8_mxfp8_roundtrip_emulation(x.data(), n_rows, k, gemm_mode_t::FP8_E4M3, 0.995, 0.5);
    CHECK(r_fp8.ok && r_fp8.passed && r_fp8.reason == fallback_reason_t::NONE);
    CHECK(r_fp8.cosine_similarity > 0.995);

    const emulation_ci_report_t r_mx =
        verify_fp8_mxfp8_roundtrip_emulation(x.data(), n_rows, k, gemm_mode_t::MXFP8_E4M3, 0.995, 0.5);
    CHECK(r_mx.ok && r_mx.passed && r_mx.reason == fallback_reason_t::NONE);
    CHECK(r_mx.cosine_similarity > 0.995);
    std::fprintf(stdout,
                 "QT-06 roundtrip: FP8 cos=%.6f max_abs=%.5f rel_l2=%.5f | MXFP8 cos=%.6f max_abs=%.5f rel_l2=%.5f\n",
                 r_fp8.cosine_similarity, r_fp8.max_abs_err, r_fp8.rel_l2,
                 r_mx.cosine_similarity, r_mx.max_abs_err, r_mx.rel_l2);

    // Strict max_abs_err failure must fail closed
    const emulation_ci_report_t r_strict =
        verify_fp8_mxfp8_roundtrip_emulation(x.data(), n_rows, k, gemm_mode_t::FP8_E4M3, 0.995, 1.0e-6);
    CHECK(r_strict.ok && !r_strict.passed && r_strict.reason == fallback_reason_t::PARITY_GATE_FAILED);
}

void test_nan_inf_zero_scale_fail_closed() {
    std::vector<float> bad(2u * 64u, 1.0f);
    bad[5] = std::numeric_limits<float>::quiet_NaN();
    bad[19] = std::numeric_limits<float>::infinity();
    bad[64 + 7] = -std::numeric_limits<float>::infinity();

    const quant_per_channel_t qpc = quantize_activations_e4m3_per_channel(bad.data(), 2u, 64u);
    CHECK(qpc.ok);
    CHECK(qpc.sanitized_nonfinite == 3u);
    for (float s : qpc.scales) {
        CHECK(std::isfinite(s) && s > 0.0f);
    }
    std::vector<float> deq_pc;
    CHECK(dequantize_activations_e4m3_per_channel(qpc, deq_pc));
    for (float v : deq_pc) {
        CHECK(std::isfinite(v));
    }
    // Non-finite elements must not poison neighboring finite values.
    CHECK(std::fabs(deq_pc[0] - 1.0f) < 0.05f);

    const quant_mxfp8_block32_t qmx = quantize_activations_mxfp8_block32(bad.data(), 2u, 64u);
    CHECK(qmx.ok);
    CHECK(qmx.sanitized_nonfinite == 3u);
    for (uint8_t e : qmx.exp_e8m0) {
        CHECK(e <= k_e8m0_max_biased);
        CHECK(e8m0_to_float(e) > 0.0f);
    }
    std::vector<float> deq_mx;
    CHECK(dequantize_activations_mxfp8_block32(qmx, deq_mx));
    for (float v : deq_mx) {
        CHECK(std::isfinite(v));
    }

    // All-zero input must keep strictly positive finite scales and produce zeros.
    std::vector<float> zeros(2u * 32u, 0.0f);
    const quant_per_channel_t qz = quantize_activations_e4m3_per_channel(zeros.data(), 2u, 32u);
    CHECK(qz.ok);
    CHECK(qz.scales[0] == 1.0f && qz.scales[1] == 1.0f);
    const emulation_ci_report_t rz =
        verify_fp8_mxfp8_roundtrip_emulation(zeros.data(), 2u, 32u, gemm_mode_t::MXFP8_E4M3);
    CHECK(rz.ok && rz.passed && rz.zero_scales == 0u && rz.cosine_similarity == 1.0);

    // Emulation CI must fail closed on NaN/Inf inputs.
    const emulation_ci_report_t r_bad =
        verify_fp8_mxfp8_roundtrip_emulation(bad.data(), 2u, 64u, gemm_mode_t::FP8_E4M3);
    CHECK(r_bad.ok && !r_bad.passed && r_bad.nonfinite_inputs == 3u &&
          r_bad.reason == fallback_reason_t::PARITY_GATE_FAILED);

    // Null / zero / invalid config guards.
    CHECK(!quantize_activations_e4m3_per_channel(nullptr, 2u, 32u).ok);
    CHECK(!quantize_activations_mxfp8_block32(zeros.data(), 0u, 32u).ok);
    const emulation_ci_report_t r_null =
        verify_fp8_mxfp8_roundtrip_emulation(nullptr, 2u, 32u, gemm_mode_t::FP8_E4M3);
    CHECK(!r_null.ok && r_null.reason == fallback_reason_t::INVALID_SHAPE);
    const emulation_ci_report_t r_badcfg =
        verify_fp8_mxfp8_roundtrip_emulation(zeros.data(), 2u, 32u, gemm_mode_t::W8A8_INT8);
    CHECK(!r_badcfg.ok && r_badcfg.reason == fallback_reason_t::INVALID_CONFIG);

    // End-to-end GEMM parity verifier fails closed on NaN inputs.
    std::vector<float> w_ok(16u * 32u, 0.25f);
    std::vector<float> x_bad(16u * 32u, 0.25f);
    x_bad[3] = std::numeric_limits<float>::quiet_NaN();
    const config_t pcfg = make_cfg(gemm_mode_t::MXFP8_E4M3);
    const parity_result_t pr = verify_w8a8_gemm_parity(w_ok.data(), 16u, 32u, x_bad.data(), 16u, pcfg, true);
    CHECK(pr.ok && !pr.passed && pr.reason == fallback_reason_t::PARITY_GATE_FAILED);
    CHECK(pr.recommended_mode == gemm_mode_t::FALLBACK_F16);

    // Clean GEMM parity pass with BF16 fallback preference when failing.
    std::vector<float> x_ok(16u * 32u, 0.5f);
    const parity_result_t pr_ok = verify_w8a8_gemm_parity(w_ok.data(), 16u, 32u, x_ok.data(), 16u, pcfg, true);
    CHECK(pr_ok.ok && pr_ok.passed && pr_ok.reason == fallback_reason_t::NONE);
    CHECK(pr_ok.recommended_mode == gemm_mode_t::MXFP8_E4M3);

    config_t bf16_cfg = make_cfg(gemm_mode_t::FP8_E4M3);
    bf16_cfg.prefer_bf16_fallback = true;
    bf16_cfg.max_activation_abs = 0.1;
    const parity_result_t pr_out = verify_w8a8_gemm_parity(w_ok.data(), 16u, 32u, x_ok.data(), 16u, bf16_cfg, true);
    CHECK(pr_out.ok && !pr_out.passed && pr_out.recommended_mode == gemm_mode_t::FALLBACK_BF16);
}

void test_hardware_capability_gating() {
    const gemm_shape_t prefill{1024u, 64u, 2048u};
    const gemm_shape_t decode{1024u, 1u, 2048u};
    const gemm_shape_t unaligned_k{1024u, 64u, 2064u};

    // Allowed: Ada (sm_89) FP8, Blackwell (sm_100/120) FP8+MXFP8, RDNA4 (gfx1200) FP8+MXFP8
    const auto ada       = make_caps(vendor_t::NVIDIA, 89u, true, true, false, true, true);
    const auto blackwell = make_caps(vendor_t::NVIDIA, 100u, true, true, true, true, true);
    const auto rdna4     = make_caps(vendor_t::AMD, 1200u, false, true, true, true, true);
    const auto xe2       = make_caps(vendor_t::INTEL, 20u, false, true, true, true, true);

    // Default opt-in OFF fails closed even on Blackwell.
    const auto d_off = ggml_vk_select_fp8_gemm_mode(blackwell, prefill, make_cfg(gemm_mode_t::FP8_E4M3, false));
    CHECK(!d_off.use_quant_gemm && d_off.mode == gemm_mode_t::FALLBACK_F16 &&
          d_off.reason == fallback_reason_t::DISABLED_OPT_IN);

    const auto d_ada = ggml_vk_select_fp8_gemm_mode(ada, prefill, make_cfg(gemm_mode_t::FP8_E4M3));
    CHECK(d_ada.use_quant_gemm && d_ada.mode == gemm_mode_t::FP8_E4M3);
    const auto d_ada_mx = ggml_vk_select_fp8_gemm_mode(ada, prefill, make_cfg(gemm_mode_t::MXFP8_E4M3));
    CHECK(!d_ada_mx.use_quant_gemm && d_ada_mx.reason == fallback_reason_t::MISSING_CAPABILITY);

    const auto d_bw = ggml_vk_select_fp8_gemm_mode(blackwell, prefill, make_cfg(gemm_mode_t::MXFP8_E4M3));
    CHECK(d_bw.use_quant_gemm && d_bw.mode == gemm_mode_t::MXFP8_E4M3);

    const auto d_r4 = ggml_vk_select_fp8_gemm_mode(rdna4, prefill, make_cfg(gemm_mode_t::MXFP8_E4M3));
    CHECK(d_r4.use_quant_gemm && d_r4.mode == gemm_mode_t::MXFP8_E4M3);

    const auto d_xe2 = ggml_vk_select_fp8_gemm_mode(xe2, prefill, make_cfg(gemm_mode_t::FP8_E4M3));
    CHECK(d_xe2.use_quant_gemm && d_xe2.mode == gemm_mode_t::FP8_E4M3);

    // Unsupported -> safe fallback: Turing, Orin (sm_87), Apple M1, RDNA2, Intel Gen9
    const auto turing   = make_caps(vendor_t::NVIDIA, 75u, false, true, false, true, false);
    const auto orin     = make_caps(vendor_t::NVIDIA, 87u, false, true, false, true, true);
    const auto apple_m1 = make_caps(vendor_t::APPLE, 0u, false, true, true, true, false, true);
    const auto spoof_hk = make_caps(vendor_t::NVIDIA, 100u, true, true, true, true, true, true);
    const auto rdna2    = make_caps(vendor_t::AMD, 1030u, false, true, false, true, false);
    const auto gen9     = make_caps(vendor_t::INTEL, 9u, false, true, false, true, false);

    for (const auto & dev : {turing, orin, rdna2, gen9}) {
        const auto d = ggml_vk_select_fp8_gemm_mode(dev, prefill, make_cfg(gemm_mode_t::FP8_E4M3));
        CHECK(!d.use_quant_gemm && d.mode == gemm_mode_t::FALLBACK_F16 &&
              d.reason == fallback_reason_t::UNSUPPORTED_ARCH);
    }
    for (const auto & dev : {apple_m1, spoof_hk}) {
        const auto d = ggml_vk_select_fp8_gemm_mode(dev, prefill, make_cfg(gemm_mode_t::FP8_E4M3));
        CHECK(!d.use_quant_gemm && d.mode == gemm_mode_t::FALLBACK_F16 &&
              d.reason == fallback_reason_t::UNSUPPORTED_VENDOR);
    }

    // Decode batch too small & unaligned K tile
    const auto d_dec = ggml_vk_select_fp8_gemm_mode(blackwell, decode, make_cfg(gemm_mode_t::FP8_E4M3));
    CHECK(!d_dec.use_quant_gemm && d_dec.reason == fallback_reason_t::DECODE_BATCH_TOO_SMALL);
    const auto d_un = ggml_vk_select_fp8_gemm_mode(blackwell, unaligned_k, make_cfg(gemm_mode_t::MXFP8_E4M3));
    CHECK(!d_un.use_quant_gemm && d_un.reason == fallback_reason_t::UNALIGNED_TILE);
}

} // namespace

int main() {
    test_e4m3_and_e8m0_exhaustive();
    test_roundtrip_accuracy_and_emulation_ci();
    test_nan_inf_zero_scale_fail_closed();
    test_hardware_capability_gating();

    std::fprintf(stdout, "test-fp8-guard-runtime: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
