#include "testing.h"

#include "../ggml/src/ggml-vulkan/ggml-vulkan-fp8-guard.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

using namespace ggml_vk_fp8;

namespace {

device_caps_t make_nvidia_ada() {
    device_caps_t c;
    c.vendor           = vendor_t::NVIDIA;
    c.arch_version     = 89u;
    c.has_nv_coopmat2  = true;
    c.has_fp8_coopmat  = true;
    c.has_mxfp8_block32 = false;
    c.has_int8_coopmat = true;
    c.has_bf16_support = true;
    return c;
}

device_caps_t make_nvidia_blackwell() {
    device_caps_t c = make_nvidia_ada();
    c.arch_version      = 100u;
    c.has_mxfp8_block32 = true;
    return c;
}

device_caps_t make_nvidia_turing() {
    device_caps_t c;
    c.vendor           = vendor_t::NVIDIA;
    c.arch_version     = 75u;
    c.has_fp8_coopmat  = true;
    c.has_int8_coopmat = true;
    c.has_bf16_support = false;
    return c;
}

device_caps_t make_amd_rdna3() {
    device_caps_t c;
    c.vendor            = vendor_t::AMD;
    c.arch_version      = 1100u;
    c.has_fp8_coopmat   = true;
    c.has_mxfp8_block32 = true;
    c.has_int8_coopmat  = true;
    c.has_bf16_support  = true;
    return c;
}

device_caps_t make_amd_rdna4() {
    device_caps_t c = make_amd_rdna3();
    c.arch_version = 1200u;
    return c;
}

device_caps_t make_amd_rdna2() {
    device_caps_t c;
    c.vendor           = vendor_t::AMD;
    c.arch_version     = 1030u;
    c.has_fp8_coopmat  = true;
    c.has_int8_coopmat = true;
    c.has_bf16_support = false;
    return c;
}

device_caps_t make_intel_xe2() {
    device_caps_t c;
    c.vendor            = vendor_t::INTEL;
    c.arch_version      = 20u;
    c.has_fp8_coopmat   = true;
    c.has_mxfp8_block32 = true;
    c.has_int8_coopmat  = true;
    c.has_bf16_support  = true;
    return c;
}

device_caps_t make_intel_gen9() {
    device_caps_t c;
    c.vendor           = vendor_t::INTEL;
    c.arch_version     = 9u;
    c.has_fp8_coopmat  = true;
    c.has_int8_coopmat = true;
    c.has_bf16_support = false;
    return c;
}

device_caps_t make_apple_agx() {
    device_caps_t c;
    c.vendor            = vendor_t::APPLE;
    c.arch_version      = 0u;
    c.has_fp8_coopmat   = true;
    c.has_mxfp8_block32 = true;
    c.has_int8_coopmat  = true;
    c.has_bf16_support  = false;
    c.is_honeykrisp_agx = true;
    return c;
}

config_t make_enabled_cfg(gemm_mode_t mode) {
    config_t cfg;
    cfg.enabled        = true;
    cfg.requested_mode = mode;
    cfg.min_n          = 32u;
    cfg.align_m        = 16u;
    cfg.align_n        = 16u;
    cfg.align_k        = 32u;
    cfg.max_rel_err    = 0.05;
    return cfg;
}

double compute_rel_l2(const std::vector<float> & ref, const std::vector<float> & got) {
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0u; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        err_sq += d * d;
        ref_sq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return (ref_sq > 1.0e-12) ? (std::sqrt(err_sq) / std::sqrt(ref_sq)) : std::sqrt(err_sq);
}

bool all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

void test_dispatch_vendor_matrix(testing & t) {
    const gemm_shape_t prefill{4096u, 128u, 4096u};
    const gemm_shape_t decode{4096u, 1u, 4096u};

    t.test("opt-in default disabled always falls back", [&](testing & t) {
        config_t cfg; // enabled defaults to false
        const auto d = ggml_vk_select_fp8_gemm_mode(make_nvidia_blackwell(), prefill, cfg);
        t.assert_true("not quant path", !d.use_quant_gemm);
        t.assert_equal("fallback f16", static_cast<int>(gemm_mode_t::FALLBACK_F16), static_cast<int>(d.mode));
        t.assert_equal("reason disabled", static_cast<int>(fallback_reason_t::DISABLED_OPT_IN), static_cast<int>(d.reason));
    });

    t.test("supported targets enable FP8/MXFP8/W8A8 on aligned prefill", [&](testing & t) {
        const auto cfg_fp8  = make_enabled_cfg(gemm_mode_t::FP8_E4M3);
        const auto cfg_mx   = make_enabled_cfg(gemm_mode_t::MXFP8_E4M3);
        const auto cfg_int8 = make_enabled_cfg(gemm_mode_t::W8A8_INT8);

        const auto d_ada = ggml_vk_select_fp8_gemm_mode(make_nvidia_ada(), prefill, cfg_fp8);
        t.assert_true("ada fp8 enabled", d_ada.use_quant_gemm);
        t.assert_equal("ada mode", static_cast<int>(gemm_mode_t::FP8_E4M3), static_cast<int>(d_ada.mode));

        // Ada lacks mxfp8_block32 -> safe fallback.
        const auto d_ada_mx = ggml_vk_select_fp8_gemm_mode(make_nvidia_ada(), prefill, cfg_mx);
        t.assert_true("ada mxfp8 fallback", !d_ada_mx.use_quant_gemm);
        t.assert_equal("ada mxfp8 reason", static_cast<int>(fallback_reason_t::MISSING_CAPABILITY), static_cast<int>(d_ada_mx.reason));

        const auto d_bw_mx = ggml_vk_select_fp8_gemm_mode(make_nvidia_blackwell(), prefill, cfg_mx);
        t.assert_true("blackwell mxfp8 enabled", d_bw_mx.use_quant_gemm);
        t.assert_equal("blackwell mode", static_cast<int>(gemm_mode_t::MXFP8_E4M3), static_cast<int>(d_bw_mx.mode));

        const auto d_rdna3 = ggml_vk_select_fp8_gemm_mode(make_amd_rdna3(), prefill, cfg_fp8);
        t.assert_true("rdna3 fp8 enabled", d_rdna3.use_quant_gemm);

        const auto d_rdna4_mx = ggml_vk_select_fp8_gemm_mode(make_amd_rdna4(), prefill, cfg_mx);
        t.assert_true("rdna4 mxfp8 enabled", d_rdna4_mx.use_quant_gemm);

        const auto d_xe2_int8 = ggml_vk_select_fp8_gemm_mode(make_intel_xe2(), prefill, cfg_int8);
        t.assert_true("xe2 int8 enabled", d_xe2_int8.use_quant_gemm);
        t.assert_equal("xe2 mode", static_cast<int>(gemm_mode_t::W8A8_INT8), static_cast<int>(d_xe2_int8.mode));

        const auto d_xe2_mx = ggml_vk_select_fp8_gemm_mode(make_intel_xe2(), prefill, cfg_mx);
        t.assert_true("xe2 mxfp8 enabled", d_xe2_mx.use_quant_gemm);
    });

    t.test("unsupported targets always fall back safely", [&](testing & t) {
        const auto cfg = make_enabled_cfg(gemm_mode_t::FP8_E4M3);
        const auto d_agx = ggml_vk_select_fp8_gemm_mode(make_apple_agx(), prefill, cfg);
        t.assert_true("agx fallback", !d_agx.use_quant_gemm);
        t.assert_equal("agx mode f16", static_cast<int>(gemm_mode_t::FALLBACK_F16), static_cast<int>(d_agx.mode));
        t.assert_equal("agx reason", static_cast<int>(fallback_reason_t::UNSUPPORTED_VENDOR), static_cast<int>(d_agx.reason));

        // Even if a caller mislabels vendor as NVIDIA while flagging is_honeykrisp_agx.
        device_caps_t spoof_agx = make_nvidia_blackwell();
        spoof_agx.is_honeykrisp_agx = true;
        t.assert_true("honeykrisp flag overrides vendor", !ggml_vk_select_fp8_gemm_mode(spoof_agx, prefill, cfg).use_quant_gemm);

        const auto d_turing = ggml_vk_select_fp8_gemm_mode(make_nvidia_turing(), prefill, cfg);
        t.assert_true("turing fallback", !d_turing.use_quant_gemm);
        t.assert_equal("turing reason", static_cast<int>(fallback_reason_t::UNSUPPORTED_ARCH), static_cast<int>(d_turing.reason));

        const auto d_rdna2 = ggml_vk_select_fp8_gemm_mode(make_amd_rdna2(), prefill, cfg);
        t.assert_true("rdna2 fallback", !d_rdna2.use_quant_gemm);
        t.assert_equal("rdna2 reason", static_cast<int>(fallback_reason_t::UNSUPPORTED_ARCH), static_cast<int>(d_rdna2.reason));

        const auto d_gen9 = ggml_vk_select_fp8_gemm_mode(make_intel_gen9(), prefill, cfg);
        t.assert_true("gen9 fallback", !d_gen9.use_quant_gemm);
        t.assert_equal("gen9 reason", static_cast<int>(fallback_reason_t::UNSUPPORTED_ARCH), static_cast<int>(d_gen9.reason));
    });

    t.test("decode batch n=1 and unaligned tiles always fall back", [&](testing & t) {
        auto cfg = make_enabled_cfg(gemm_mode_t::FP8_E4M3);
        cfg.prefer_bf16_fallback = true;

        const auto d_dec_bw = ggml_vk_select_fp8_gemm_mode(make_nvidia_blackwell(), decode, cfg);
        t.assert_true("decode fallback", !d_dec_bw.use_quant_gemm);
        t.assert_equal("decode prefers bf16", static_cast<int>(gemm_mode_t::FALLBACK_BF16), static_cast<int>(d_dec_bw.mode));
        t.assert_equal("decode reason", static_cast<int>(fallback_reason_t::DECODE_BATCH_TOO_SMALL), static_cast<int>(d_dec_bw.reason));

        const auto d_dec_agx = ggml_vk_select_fp8_gemm_mode(make_apple_agx(), decode, cfg);
        t.assert_equal("agx without bf16 falls back to f16", static_cast<int>(gemm_mode_t::FALLBACK_F16), static_cast<int>(d_dec_agx.mode));

        const gemm_shape_t bad_k{4096u, 64u, 4097u};
        const auto d_unalign_k = ggml_vk_select_fp8_gemm_mode(make_nvidia_blackwell(), bad_k, cfg);
        t.assert_true("unaligned k fallback", !d_unalign_k.use_quant_gemm);
        t.assert_equal("unaligned reason", static_cast<int>(fallback_reason_t::UNALIGNED_TILE), static_cast<int>(d_unalign_k.reason));

        const gemm_shape_t bad_n{4096u, 33u, 4096u};
        const auto d_unalign_n = ggml_vk_select_fp8_gemm_mode(make_amd_rdna3(), bad_n, cfg);
        t.assert_true("unaligned n fallback", !d_unalign_n.use_quant_gemm);

        // MXFP8 forces K alignment >= 32 even if caller sets align_k=8.
        auto cfg_mx = make_enabled_cfg(gemm_mode_t::MXFP8_E4M3);
        cfg_mx.align_k = 8u;
        const gemm_shape_t k16{4096u, 64u, 16u};
        t.assert_true("mxfp8 enforces k%32==0", !ggml_vk_select_fp8_gemm_mode(make_nvidia_blackwell(), k16, cfg_mx).use_quant_gemm);
    });

    t.test("vendor pci id helper", [&](testing & t) {
        t.assert_equal("nvidia", static_cast<int>(vendor_t::NVIDIA), static_cast<int>(vendor_from_pci_id(0x10DEu)));
        t.assert_equal("amd", static_cast<int>(vendor_t::AMD), static_cast<int>(vendor_from_pci_id(0x1002u)));
        t.assert_equal("intel", static_cast<int>(vendor_t::INTEL), static_cast<int>(vendor_from_pci_id(0x8086u)));
        t.assert_equal("apple", static_cast<int>(vendor_t::APPLE), static_cast<int>(vendor_from_pci_id(0x106Bu)));
        t.assert_equal("unknown", static_cast<int>(vendor_t::UNKNOWN), static_cast<int>(vendor_from_pci_id(0xFFFFu)));
    });
}

void test_e4m3_codec_and_mxfp8_accuracy(testing & t) {
    t.test("E4M3FN exact corner encoding and decoding", [&](testing & t) {
        t.assert_equal("zero", 0x00u, static_cast<unsigned>(float_to_fp8_e4m3(0.0f)));
        t.assert_equal("one", 0x38u, static_cast<unsigned>(float_to_fp8_e4m3(1.0f)));
        t.assert_equal("max +448", 0x7Eu, static_cast<unsigned>(float_to_fp8_e4m3(448.0f)));
        t.assert_equal("max -448", 0xFEu, static_cast<unsigned>(float_to_fp8_e4m3(-448.0f)));
        t.assert_true("overflow clamps to 448", fp8_e4m3_to_float(float_to_fp8_e4m3(9999.0f)) == 448.0f);
        t.assert_true("neg overflow clamps to -448", fp8_e4m3_to_float(float_to_fp8_e4m3(-9999.0f)) == -448.0f);
        t.assert_true("nan code 0x7F sanitizes to 0", fp8_e4m3_to_float(0x7Fu) == 0.0f);
        t.assert_true("nan code 0xFF sanitizes to 0", fp8_e4m3_to_float(0xFFu) == 0.0f);
        t.assert_true("e8m0 nan code 0xFF sanitizes to 0", e8m0_to_float(0xFFu) == 0.0f);

        // Every byte 0..255 decodes to a finite float32.
        for (int b = 0; b < 256; ++b) {
            t.assert_true("all e4m3 bytes finite", std::isfinite(fp8_e4m3_to_float(static_cast<uint8_t>(b))));
        }

        // Exact round-trip for every finite representable E4M3FN code (except -0.0 and NaN).
        for (int b = 0; b < 256; ++b) {
            const uint8_t code = static_cast<uint8_t>(b);
            if (code == 0x7Fu || code == 0xFFu || code == 0x80u) {
                continue;
            }
            const float f = fp8_e4m3_to_float(code);
            t.assert_equal("e4m3 roundtrip", static_cast<unsigned>(code), static_cast<unsigned>(float_to_fp8_e4m3(f)));
        }
    });

    t.test("normal activations quant/dequant accuracy", [&](testing & t) {
        std::mt19937 rng(42u);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        const size_t rows = 8u;
        const size_t k = 256u;
        std::vector<float> x(rows * k);
        for (float & v : x) {
            v = dist(rng);
        }

        const auto qe = quantize_activations_e4m3_per_channel(x.data(), rows, k);
        std::vector<float> de;
        t.assert_true("e4m3 quant ok", qe.ok);
        t.assert_true("e4m3 dequant ok", dequantize_activations_e4m3_per_channel(qe, de));
        t.assert_true("e4m3 finite", all_finite(de));
        t.assert_true("e4m3 rel_l2 < 0.05", compute_rel_l2(x, de) < 0.05);

        const auto qm = quantize_activations_mxfp8_block32(x.data(), rows, k);
        std::vector<float> dm;
        t.assert_true("mxfp8 quant ok", qm.ok);
        t.assert_true("mxfp8 dequant ok", dequantize_activations_mxfp8_block32(qm, dm));
        t.assert_true("mxfp8 finite", all_finite(dm));
        t.assert_true("mxfp8 rel_l2 < 0.05", compute_rel_l2(x, dm) < 0.05);
    });

    t.test("MXFP8 block-32 beats per-channel E4M3 on heavy-tailed outlier activations", [&](testing & t) {
        std::mt19937 rng(1337u);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        const size_t rows = 16u;
        const size_t k = 256u;
        std::vector<float> x(rows * k);
        for (float & v : x) {
            v = dist(rng);
        }
        // Inject massive outlier into a single channel per row (e.g. col 7).
        for (size_t r = 0u; r < rows; ++r) {
            x[r * k + 7u] = (r % 2u == 0u) ? 50000.0f : -50000.0f;
        }

        const auto qe = quantize_activations_e4m3_per_channel(x.data(), rows, k);
        const auto qm = quantize_activations_mxfp8_block32(x.data(), rows, k);
        std::vector<float> de, dm;
        t.assert_true("e4m3 dequant ok", dequantize_activations_e4m3_per_channel(qe, de));
        t.assert_true("mxfp8 dequant ok", dequantize_activations_mxfp8_block32(qm, dm));

        // Compare error on non-outlier columns (all blocks except block 0).
        std::vector<float> x_tail, de_tail, dm_tail;
        for (size_t r = 0u; r < rows; ++r) {
            for (size_t c = 32u; c < k; ++c) {
                x_tail.push_back(x[r * k + c]);
                de_tail.push_back(de[r * k + c]);
                dm_tail.push_back(dm[r * k + c]);
            }
        }
        const double err_e4m3_tail = compute_rel_l2(x_tail, de_tail);
        const double err_mxfp8_tail = compute_rel_l2(x_tail, dm_tail);
        t.assert_true("mxfp8 isolates outlier block and strictly beats per-channel e4m3",
                      err_mxfp8_tail < 0.05 && err_e4m3_tail > 0.10 && err_mxfp8_tail * 4.0 < err_e4m3_tail);
    });

    t.test("partial tail block in MXFP8 block-32 works without OOB", [&](testing & t) {
        std::vector<float> x(3u * 45u, 1.25f);
        x[44u] = -3.5f;
        const auto qm = quantize_activations_mxfp8_block32(x.data(), 3u, 45u);
        std::vector<float> dm;
        t.assert_true("tail quant ok", qm.ok);
        t.assert_equal("tail blocks per row", static_cast<size_t>(2u), qm.blocks_per_row);
        t.assert_true("tail dequant ok", dequantize_activations_mxfp8_block32(qm, dm));
        t.assert_true("tail finite", all_finite(dm));
        t.assert_true("tail rel_l2 < 0.05", compute_rel_l2(x, dm) < 0.05);
    });
}

void test_parity_gate_and_fallbacks(testing & t) {
    const size_t m = 32u;
    const size_t n = 32u;
    const size_t k = 128u;
    std::mt19937 rng(77u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> w(m * k), x(n * k);
    for (float & v : w) {
        v = dist(rng);
    }
    for (float & v : x) {
        v = dist(rng);
    }

    t.test("parity passes for FP8/MXFP8/W8A8 on well-behaved inputs", [&](testing & t) {
        for (gemm_mode_t mode : {gemm_mode_t::FP8_E4M3, gemm_mode_t::MXFP8_E4M3, gemm_mode_t::W8A8_INT8}) {
            const auto cfg = make_enabled_cfg(mode);
            const auto res = verify_w8a8_gemm_parity(w.data(), m, k, x.data(), n, cfg, true);
            t.assert_true("parity ok", res.ok);
            t.assert_true("parity passed", res.passed);
            t.assert_equal("recommended matches requested", static_cast<int>(mode), static_cast<int>(res.recommended_mode));
            t.assert_true("rel_l2 under gate", res.rel_l2 <= cfg.max_rel_err);
        }
    });

    t.test("extreme outlier breaches error gate and triggers F16 fallback", [&](testing & t) {
        std::vector<float> x_out = x;
        // Inject huge outlier on a channel where W is zeroed in row 0..m-1 or huge across block.
        for (size_t r = 0u; r < n; ++r) {
            x_out[r * k + 0u] = 1.0e8f;
        }
        auto cfg = make_enabled_cfg(gemm_mode_t::FP8_E4M3);
        const auto res = verify_w8a8_gemm_parity(w.data(), m, k, x_out.data(), n, cfg, false);
        t.assert_true("parity ran ok", res.ok);
        t.assert_true("parity failed closed", !res.passed);
        t.assert_equal("fallback f16", static_cast<int>(gemm_mode_t::FALLBACK_F16), static_cast<int>(res.recommended_mode));
        t.assert_equal("reason parity failed", static_cast<int>(fallback_reason_t::PARITY_GATE_FAILED), static_cast<int>(res.reason));

        // Even with max_activation_abs disabled, an outlier channel that destroys
        // precision on non-outlier weights breaches rel_l2 directly.
        std::vector<float> w_zero_col0 = w;
        for (size_t mi = 0u; mi < m; ++mi) {
            w_zero_col0[mi * k + 0u] = 0.0f;
        }
        cfg.max_activation_abs = 0.0;
        const auto res_l2 = verify_w8a8_gemm_parity(w_zero_col0.data(), m, k, x_out.data(), n, cfg, false);
        t.assert_true("rel_l2 alone triggers fallback", !res_l2.passed);
        t.assert_equal("rel_l2 fallback f16", static_cast<int>(gemm_mode_t::FALLBACK_F16), static_cast<int>(res_l2.recommended_mode));
        t.assert_true("rel_l2 > max_rel_err", res_l2.rel_l2 > cfg.max_rel_err);
    });
}

void test_edge_cases_and_sanitization(testing & t) {
    t.test("subnormals, huge values, NaN/Inf, zero tensors produce zero NaN/Inf leaks", [&](testing & t) {
        const std::vector<float> specials = {
            0.0f,
            -0.0f,
            static_cast<float>(5e-324),
            std::numeric_limits<float>::denorm_min(),
            std::numeric_limits<float>::min(),
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::lowest(),
            static_cast<float>(1e200),
            static_cast<float>(-1e200),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::signaling_NaN(),
            1.0f,
            -2.5f,
            448.0f,
            -448.0f,
            0.001f,
            0.002f,
            0.015625f,
            1e-20f,
            -1e-20f,
            1e20f,
            -1e20f,
            3.1415926f,
            -3.1415926f,
            7.0f,
            -7.0f,
            16.0f,
            -16.0f,
            64.0f,
            -64.0f,
        };

        const auto qe = quantize_activations_e4m3_per_channel(specials.data(), 1u, specials.size());
        std::vector<float> de;
        t.assert_true("specials e4m3 ok", qe.ok);
        t.assert_true("specials e4m3 sanitized nonfinite > 0", qe.sanitized_nonfinite > 0u);
        t.assert_true("specials e4m3 dequant ok", dequantize_activations_e4m3_per_channel(qe, de));
        t.assert_true("specials e4m3 zero NaN/Inf leak", all_finite(de));

        const auto qm = quantize_activations_mxfp8_block32(specials.data(), 1u, specials.size());
        std::vector<float> dm;
        t.assert_true("specials mxfp8 ok", qm.ok);
        t.assert_true("specials mxfp8 sanitized nonfinite > 0", qm.sanitized_nonfinite > 0u);
        t.assert_true("specials mxfp8 dequant ok", dequantize_activations_mxfp8_block32(qm, dm));
        t.assert_true("specials mxfp8 zero NaN/Inf leak", all_finite(dm));

        // Parity fails closed on NaN/Inf inputs.
        const std::vector<float> ones(32u, 1.0f);
        const auto cfg = make_enabled_cfg(gemm_mode_t::FP8_E4M3);
        const auto res = verify_w8a8_gemm_parity(ones.data(), 1u, 32u, specials.data(), 1u, cfg, false);
        t.assert_true("parity rejects nonfinite", !res.passed);
        t.assert_true("nonfinite counted", res.nonfinite_inputs > 0u);
        t.assert_equal("nonfinite falls back to f16", static_cast<int>(gemm_mode_t::FALLBACK_F16), static_cast<int>(res.recommended_mode));

        // Zero tensors quantize cleanly to zero with finite positive scales.
        const std::vector<float> zeros(64u, 0.0f);
        const auto qz_e = quantize_activations_e4m3_per_channel(zeros.data(), 2u, 32u);
        std::vector<float> dz_e;
        t.assert_true("zeros e4m3 ok", qz_e.ok);
        t.assert_true("zeros e4m3 dequant ok", dequantize_activations_e4m3_per_channel(qz_e, dz_e));
        t.assert_true("zeros e4m3 all finite", all_finite(dz_e));

        const auto qz_m = quantize_activations_mxfp8_block32(zeros.data(), 2u, 32u);
        std::vector<float> dz_m;
        t.assert_true("zeros mxfp8 ok", qz_m.ok);
        t.assert_true("zeros mxfp8 dequant ok", dequantize_activations_mxfp8_block32(qz_m, dz_m));
        t.assert_true("zeros mxfp8 all finite", all_finite(dz_m));
    });

    t.test("invalid dims, null pointers, and overflows fail cleanly without crashing", [&](testing & t) {
        std::vector<float> dummy(4u, 1.0f);
        t.assert_true("null e4m3", !quantize_activations_e4m3_per_channel(nullptr, 2u, 2u).ok);
        t.assert_true("zero rows e4m3", !quantize_activations_e4m3_per_channel(dummy.data(), 0u, 2u).ok);
        t.assert_true("zero k e4m3", !quantize_activations_e4m3_per_channel(dummy.data(), 2u, 0u).ok);
        t.assert_true("overflow e4m3", !quantize_activations_e4m3_per_channel(dummy.data(), std::numeric_limits<size_t>::max(), 2u).ok);

        t.assert_true("null mxfp8", !quantize_activations_mxfp8_block32(nullptr, 2u, 2u).ok);
        t.assert_true("zero rows mxfp8", !quantize_activations_mxfp8_block32(dummy.data(), 0u, 2u).ok);
        t.assert_true("zero k mxfp8", !quantize_activations_mxfp8_block32(dummy.data(), 2u, 0u).ok);
        t.assert_true("overflow mxfp8", !quantize_activations_mxfp8_block32(dummy.data(), std::numeric_limits<size_t>::max(), 2u).ok);

        const auto cfg = make_enabled_cfg(gemm_mode_t::FP8_E4M3);
        const auto d_zero = ggml_vk_select_fp8_gemm_mode(make_nvidia_blackwell(), gemm_shape_t{0u, 64u, 64u}, cfg);
        t.assert_true("zero shape rejected", !d_zero.use_quant_gemm);
        t.assert_equal("zero shape reason", static_cast<int>(fallback_reason_t::INVALID_SHAPE), static_cast<int>(d_zero.reason));

        const auto d_ovf = ggml_vk_select_fp8_gemm_mode(
            make_nvidia_blackwell(),
            gemm_shape_t{std::numeric_limits<uint64_t>::max(), 64u, 64u},
            cfg);
        t.assert_true("overflow shape rejected", !d_ovf.use_quant_gemm);

        auto bad_cfg = cfg;
        bad_cfg.max_rel_err = std::numeric_limits<double>::quiet_NaN();
        t.assert_true("nan max_rel_err rejected", !ggml_vk_select_fp8_gemm_mode(make_nvidia_blackwell(), gemm_shape_t{64u, 64u, 64u}, bad_cfg).use_quant_gemm);

        auto nan_act_cfg = cfg;
        nan_act_cfg.max_activation_abs = std::numeric_limits<double>::quiet_NaN();
        const auto d_nan_act = ggml_vk_select_fp8_gemm_mode(make_nvidia_blackwell(), gemm_shape_t{64u, 64u, 64u}, nan_act_cfg);
        t.assert_true("nan max_activation_abs dispatch rejected", !d_nan_act.use_quant_gemm);
        t.assert_equal("nan max_activation_abs dispatch reason", static_cast<int>(fallback_reason_t::INVALID_CONFIG), static_cast<int>(d_nan_act.reason));
        const auto p_nan_act = verify_w8a8_gemm_parity(dummy.data(), 2u, 2u, dummy.data(), 2u, nan_act_cfg);
        t.assert_true("nan max_activation_abs parity rejected", !p_nan_act.ok && !p_nan_act.passed);
        t.assert_equal("nan max_activation_abs parity reason", static_cast<int>(fallback_reason_t::INVALID_CONFIG), static_cast<int>(p_nan_act.reason));

        auto neg_act_cfg = cfg;
        neg_act_cfg.max_activation_abs = -1.0;
        const auto d_neg_act = ggml_vk_select_fp8_gemm_mode(make_nvidia_blackwell(), gemm_shape_t{64u, 64u, 64u}, neg_act_cfg);
        t.assert_true("neg max_activation_abs dispatch rejected", !d_neg_act.use_quant_gemm);
        t.assert_equal("neg max_activation_abs dispatch reason", static_cast<int>(fallback_reason_t::INVALID_CONFIG), static_cast<int>(d_neg_act.reason));
        const auto p_neg_act = verify_w8a8_gemm_parity(dummy.data(), 2u, 2u, dummy.data(), 2u, neg_act_cfg);
        t.assert_true("neg max_activation_abs parity rejected", !p_neg_act.ok && !p_neg_act.passed);
        t.assert_equal("neg max_activation_abs parity reason", static_cast<int>(fallback_reason_t::INVALID_CONFIG), static_cast<int>(p_neg_act.reason));

        const auto p_null = verify_w8a8_gemm_parity(nullptr, 2u, 2u, dummy.data(), 2u, cfg);
        t.assert_true("null parity ok=false", !p_null.ok && !p_null.passed);
    });
}

} // namespace

int main() {
    testing t;
    test_dispatch_vendor_matrix(t);
    test_e4m3_codec_and_mxfp8_accuracy(t);
    test_parity_gate_and_fallbacks(t);
    test_edge_cases_and_sanitization(t);
    return t.summary();
}
