#pragma once

// QT-06: W8A8 / FP8 (E4M3FN) / MXFP8 (block-32 E8M0) tensor-core GEMM dispatch
// guard, per-channel and block-32 activation quantizers, and F32 parity
// verifier.
//
// Design invariants:
// - Header-only C++17 with zero external dependencies.
// - Strict opt-in (cfg.enabled defaults to false).
// - Fail closed to F16/BF16 fallback on unsupported vendors/architectures
//   (Apple Honeykrisp/AGX, Turing, RDNA2, Intel Gen9/Xe1), decode batches
//   (n < min_n), unaligned M/N/K tiles, non-finite inputs, or parity failure.
// - Zero NaN/Inf leaks from E4M3FN/E8M0/INT8 encode or decode paths.
// - Zero raw assert calls; all invalid shapes/pointers return ok = false.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ggml_vk_fp8 {

constexpr size_t k_mxfp8_block_size   = 32u;
constexpr float  k_fp8_e4m3_max       = 448.0f;
constexpr float  k_fp8_e4m3_min_norm  = 0.015625f;      // 2^-6
constexpr float  k_fp8_e4m3_min_sub   = 0.001953125f;   // 2^-9
constexpr int    k_fp8_e4m3_bias      = 7;
constexpr int    k_e8m0_bias          = 127;
constexpr uint8_t k_e8m0_max_biased   = 254u;           // 255 is reserved NaN
constexpr uint8_t k_e8m0_nan_code     = 255u;
constexpr float  k_int8_sym_max       = 127.0f;

enum class vendor_t : uint32_t {
    UNKNOWN  = 0,
    NVIDIA   = 1,
    AMD      = 2,
    INTEL    = 3,
    APPLE    = 4,
    QUALCOMM = 5,
    OTHER    = 6,
};

enum class gemm_mode_t : uint32_t {
    FALLBACK_F16  = 0,
    FALLBACK_BF16 = 1,
    FP8_E4M3      = 2,
    MXFP8_E4M3    = 3,
    W8A8_INT8     = 4,
};

enum class fallback_reason_t : uint32_t {
    NONE                   = 0,
    DISABLED_OPT_IN        = 1,
    UNSUPPORTED_VENDOR     = 2,
    UNSUPPORTED_ARCH       = 3,
    MISSING_CAPABILITY     = 4,
    INVALID_SHAPE          = 5,
    DECODE_BATCH_TOO_SMALL = 6,
    UNALIGNED_TILE         = 7,
    PARITY_GATE_FAILED     = 8,
    INVALID_CONFIG         = 9,
};

struct device_caps_t {
    vendor_t vendor = vendor_t::UNKNOWN;
    // Architecture generation identifier:
    // - NVIDIA: SM integer (75=Turing, 80/86=Ampere, 89=Ada, 90=Hopper, 100/120=Blackwell)
    // - AMD:    gfx target integer (1010=RDNA1, 1030=RDNA2, 1100=RDNA3, 1200=RDNA4)
    // - Intel:  Xe generation (9=Gen9, 12=Xe1/Alchemist, 20=Xe2/Battlemage+)
    // - Apple:  0 (Honeykrisp/AGX always falls back)
    uint32_t arch_version      = 0u;
    bool has_nv_coopmat2       = false; // VK_NV_cooperative_matrix2
    bool has_fp8_coopmat       = false; // FP8 E4M3 cooperative matrix support
    bool has_mxfp8_block32     = false; // MXFP8 block-32 E8M0 support
    bool has_int8_coopmat      = false; // W8A8 INT8 cooperative matrix support
    bool has_bf16_support      = false; // Safe BF16 fallback path available
    bool is_honeykrisp_agx     = false; // Explicit guard for Apple Silicon Mesa Honeykrisp
};

struct gemm_shape_t {
    uint64_t m = 0u; // Output channels (rows of W)
    uint64_t n = 0u; // Token / batch count (rows of X)
    uint64_t k = 0u; // Reduction / input feature dim
};

struct config_t {
    bool        enabled              = false;
    gemm_mode_t requested_mode       = gemm_mode_t::FP8_E4M3;
    bool        prefer_bf16_fallback = false;
    uint64_t    min_n                = 32u;
    uint64_t    align_m              = 16u;
    uint64_t    align_n              = 16u;
    uint64_t    align_k              = 32u;
    double      max_rel_err          = 0.05;
    double      max_activation_abs   = 1.0e6;
};

struct dispatch_decision_t {
    gemm_mode_t       mode          = gemm_mode_t::FALLBACK_F16;
    gemm_mode_t       fallback_mode = gemm_mode_t::FALLBACK_F16;
    fallback_reason_t reason        = fallback_reason_t::DISABLED_OPT_IN;
    bool              use_quant_gemm = false;
};

struct quant_per_channel_t {
    bool                 ok                  = false;
    size_t               n_rows              = 0u;
    size_t               k                   = 0u;
    size_t               sanitized_nonfinite = 0u;
    size_t               saturated           = 0u;
    size_t               zero_underflow      = 0u;
    std::vector<uint8_t> data;   // [n_rows * k] encoded E4M3FN bytes
    std::vector<float>   scales; // [n_rows] strictly finite positive scales
};

struct quant_mxfp8_block32_t {
    bool                 ok                  = false;
    size_t               n_rows              = 0u;
    size_t               k                   = 0u;
    size_t               blocks_per_row      = 0u;
    size_t               sanitized_nonfinite = 0u;
    size_t               saturated           = 0u;
    size_t               zero_underflow      = 0u;
    std::vector<uint8_t> data;      // [n_rows * k] encoded E4M3FN bytes
    std::vector<uint8_t> exp_e8m0;  // [n_rows * blocks_per_row] E8M0 biased exponents (0..254)
};

struct parity_result_t {
    bool              ok                  = false;
    bool              passed              = false;
    gemm_mode_t       evaluated_mode      = gemm_mode_t::FALLBACK_F16;
    gemm_mode_t       recommended_mode    = gemm_mode_t::FALLBACK_F16;
    fallback_reason_t reason              = fallback_reason_t::PARITY_GATE_FAILED;
    double            rel_l2              = std::numeric_limits<double>::infinity();
    double            max_abs_err         = std::numeric_limits<double>::infinity();
    double            max_activation_abs  = 0.0;
    size_t            nonfinite_inputs    = 0u;
    size_t            nonfinite_outputs   = 0u;
};

inline vendor_t vendor_from_pci_id(uint32_t vendor_id) noexcept {
    switch (vendor_id) {
        case 0x10DEu: return vendor_t::NVIDIA;
        case 0x1002u: return vendor_t::AMD;
        case 0x8086u: return vendor_t::INTEL;
        case 0x106Bu: return vendor_t::APPLE;
        case 0x5143u: return vendor_t::QUALCOMM;
        default:      return vendor_t::UNKNOWN;
    }
}

inline const char * mode_name(gemm_mode_t mode) noexcept {
    switch (mode) {
        case gemm_mode_t::FALLBACK_F16:  return "FALLBACK_F16";
        case gemm_mode_t::FALLBACK_BF16: return "FALLBACK_BF16";
        case gemm_mode_t::FP8_E4M3:      return "FP8_E4M3";
        case gemm_mode_t::MXFP8_E4M3:    return "MXFP8_E4M3";
        case gemm_mode_t::W8A8_INT8:     return "W8A8_INT8";
    }
    return "UNKNOWN";
}

inline const char * reason_name(fallback_reason_t reason) noexcept {
    switch (reason) {
        case fallback_reason_t::NONE:                   return "NONE";
        case fallback_reason_t::DISABLED_OPT_IN:        return "DISABLED_OPT_IN";
        case fallback_reason_t::UNSUPPORTED_VENDOR:     return "UNSUPPORTED_VENDOR";
        case fallback_reason_t::UNSUPPORTED_ARCH:       return "UNSUPPORTED_ARCH";
        case fallback_reason_t::MISSING_CAPABILITY:     return "MISSING_CAPABILITY";
        case fallback_reason_t::INVALID_SHAPE:          return "INVALID_SHAPE";
        case fallback_reason_t::DECODE_BATCH_TOO_SMALL: return "DECODE_BATCH_TOO_SMALL";
        case fallback_reason_t::UNALIGNED_TILE:         return "UNALIGNED_TILE";
        case fallback_reason_t::PARITY_GATE_FAILED:     return "PARITY_GATE_FAILED";
        case fallback_reason_t::INVALID_CONFIG:         return "INVALID_CONFIG";
    }
    return "UNKNOWN";
}

namespace detail {

inline bool mul_overflow_size_t(size_t a, size_t b, size_t & out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return false;
    }
    if (a > std::numeric_limits<size_t>::max() / b) {
        out = 0u;
        return true;
    }
    out = a * b;
    return false;
}

inline bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return false;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        out = 0u;
        return true;
    }
    out = a * b;
    return false;
}

// Deterministic round-to-nearest ties-to-even for non-negative values in exact
// representable double range. Independent of fesetround().
inline uint32_t round_ties_to_even_nonneg(double v) noexcept {
    if (!(v > 0.0)) {
        return 0u;
    }
    const double fl = std::floor(v);
    const double fr = v - fl;
    const uint32_t base = static_cast<uint32_t>(fl);
    if (fr > 0.5) {
        return base + 1u;
    }
    if (fr < 0.5) {
        return base;
    }
    return (base & 1u) != 0u ? (base + 1u) : base;
}

inline float clamp_to_finite_f32(double v) noexcept {
    constexpr double k_fmax = static_cast<double>(std::numeric_limits<float>::max());
    if (!std::isfinite(v)) {
        if (std::isnan(v)) {
            return 0.0f;
        }
        return v > 0.0 ? std::numeric_limits<float>::max() : -std::numeric_limits<float>::max();
    }
    if (v > k_fmax) {
        return std::numeric_limits<float>::max();
    }
    if (v < -k_fmax) {
        return -std::numeric_limits<float>::max();
    }
    return static_cast<float>(v);
}

inline gemm_mode_t resolve_fallback(const device_caps_t & caps, const config_t & cfg) noexcept {
    if (cfg.prefer_bf16_fallback && caps.has_bf16_support) {
        return gemm_mode_t::FALLBACK_BF16;
    }
    return gemm_mode_t::FALLBACK_F16;
}

inline bool is_quant_mode(gemm_mode_t mode) noexcept {
    return mode == gemm_mode_t::FP8_E4M3 ||
           mode == gemm_mode_t::MXFP8_E4M3 ||
           mode == gemm_mode_t::W8A8_INT8;
}

} // namespace detail

// Encode float32 to OCP E4M3FN (1 sign, 4 exp bias 7, 3 mant, max=448.0, no Inf).
// Sanitizes NaN -> 0x00 and saturates Inf/overflow -> +/-448.0 (0x7E / 0xFE).
inline uint8_t float_to_fp8_e4m3(float x,
                                 bool * out_sanitized = nullptr,
                                 bool * out_saturated = nullptr,
                                 bool * out_underflow = nullptr) noexcept {
    if (out_sanitized != nullptr) {
        *out_sanitized = false;
    }
    if (out_saturated != nullptr) {
        *out_saturated = false;
    }
    if (out_underflow != nullptr) {
        *out_underflow = false;
    }

    if (std::isnan(x)) {
        if (out_sanitized != nullptr) {
            *out_sanitized = true;
        }
        return 0x00u;
    }

    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    if (std::isinf(x)) {
        if (out_sanitized != nullptr) {
            *out_sanitized = true;
        }
        if (out_saturated != nullptr) {
            *out_saturated = true;
        }
        return static_cast<uint8_t>(sign | 0x7Eu);
    }

    const double ax = std::fabs(static_cast<double>(x));
    if (ax == 0.0) {
        return 0x00u;
    }
    if (ax >= static_cast<double>(k_fp8_e4m3_max)) {
        if (ax > static_cast<double>(k_fp8_e4m3_max) && out_saturated != nullptr) {
            *out_saturated = true;
        }
        return static_cast<uint8_t>(sign | 0x7Eu);
    }

    // Subnormal range: [0, 2^-6). Quantum is 2^-9 (1/512).
    if (ax < static_cast<double>(k_fp8_e4m3_min_norm)) {
        const uint32_t m = detail::round_ties_to_even_nonneg(ax * 512.0);
        if (m == 0u) {
            if (out_underflow != nullptr) {
                *out_underflow = true;
            }
            return 0x00u;
        }
        if (m >= 8u) {
            // Rounds up into smallest normal (exp=1, mant=0 -> 2^-6).
            return static_cast<uint8_t>(sign | 0x08u);
        }
        return static_cast<uint8_t>(sign | (m & 0x07u));
    }

    // Normal range: [2^-6, 448.0).
    int exp_unbiased = 0;
    const double frac = std::frexp(ax, &exp_unbiased); // ax = frac * 2^exp_unbiased, frac in [0.5, 1.0)
    int biased_exp = (exp_unbiased - 1) + k_fp8_e4m3_bias;
    const double sig = frac * 2.0; // [1.0, 2.0)
    uint32_t mant = detail::round_ties_to_even_nonneg((sig - 1.0) * 8.0);
    if (mant >= 8u) {
        mant = 0u;
        ++biased_exp;
    }
    if (biased_exp > 15 || (biased_exp == 15 && mant >= 7u)) {
        // Clamp before E4M3FN NaN encoding (exp=15, mant=7).
        if (out_saturated != nullptr) {
            *out_saturated = true;
        }
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(
        sign |
        static_cast<uint8_t>((static_cast<uint32_t>(biased_exp) & 0x0Fu) << 3u) |
        static_cast<uint8_t>(mant & 0x07u));
}

// Decode OCP E4M3FN byte to finite float32. Reserved NaN codes (0x7F/0xFF) -> 0.0f.
inline float fp8_e4m3_to_float(uint8_t code) noexcept {
    const uint32_t exp  = (static_cast<uint32_t>(code) >> 3u) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(code) & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return 0.0f;
    }
    const float sign = (code & 0x80u) != 0u ? -1.0f : 1.0f;
    if (exp == 0u) {
        return sign * static_cast<float>(mant) * k_fp8_e4m3_min_sub;
    }
    const float sig = 1.0f + static_cast<float>(mant) * 0.125f;
    return sign * std::ldexp(sig, static_cast<int>(exp) - k_fp8_e4m3_bias);
}

// Compute biased E8M0 shared exponent (0..254) for an MXFP8 block max abs value
// such that amax / 2^(e - 127) <= 448.0 whenever representable.
inline uint8_t compute_e8m0_scale_exp(double amax) noexcept {
    if (!(amax > 0.0) || !std::isfinite(amax)) {
        return static_cast<uint8_t>(k_e8m0_bias); // scale = 1.0f
    }
    const double ratio = amax / static_cast<double>(k_fp8_e4m3_max);
    if (!(ratio > 0.0) || !std::isfinite(ratio)) {
        return static_cast<uint8_t>(k_e8m0_bias);
    }
    const double e_real = std::ceil(std::log2(ratio));
    const double biased = e_real + static_cast<double>(k_e8m0_bias);
    if (biased <= 0.0) {
        return 0u;
    }
    if (biased >= static_cast<double>(k_e8m0_max_biased)) {
        return k_e8m0_max_biased;
    }
    return static_cast<uint8_t>(biased);
}

// Decode E8M0 biased exponent byte to finite float32 power-of-two scale.
// Reserved NaN code 255 decodes safely to 0.0f.
inline float e8m0_to_float(uint8_t biased_exp) noexcept {
    if (biased_exp == k_e8m0_nan_code) {
        return 0.0f;
    }
    return std::ldexp(1.0f, static_cast<int>(biased_exp) - k_e8m0_bias);
}

// Symmetric INT8 quantization in [-127, 127] (never emits -128).
inline int8_t float_to_int8_sym(float scaled,
                                bool * out_sanitized = nullptr,
                                bool * out_saturated = nullptr) noexcept {
    if (out_sanitized != nullptr) {
        *out_sanitized = false;
    }
    if (out_saturated != nullptr) {
        *out_saturated = false;
    }
    if (std::isnan(scaled)) {
        if (out_sanitized != nullptr) {
            *out_sanitized = true;
        }
        return 0;
    }
    if (std::isinf(scaled)) {
        if (out_sanitized != nullptr) {
            *out_sanitized = true;
        }
        if (out_saturated != nullptr) {
            *out_saturated = true;
        }
        return scaled > 0.0f ? int8_t{127} : int8_t{-127};
    }
    const double ax = std::fabs(static_cast<double>(scaled));
    if (ax >= static_cast<double>(k_int8_sym_max)) {
        if (ax > static_cast<double>(k_int8_sym_max) && out_saturated != nullptr) {
            *out_saturated = true;
        }
        return scaled >= 0.0f ? int8_t{127} : int8_t{-127};
    }
    const uint32_t mag = detail::round_ties_to_even_nonneg(ax);
    const int32_t clamped = static_cast<int32_t>(std::min<uint32_t>(mag, 127u));
    return static_cast<int8_t>(std::signbit(scaled) ? -clamped : clamped);
}

// Vendor / capability / shape dispatch guard for W8A8 / FP8 / MXFP8 GEMMs.
inline dispatch_decision_t ggml_vk_select_fp8_gemm_mode(
    const device_caps_t & caps,
    const gemm_shape_t  & shape,
    const config_t      & cfg) noexcept {
    dispatch_decision_t d;
    d.fallback_mode = detail::resolve_fallback(caps, cfg);
    d.mode          = d.fallback_mode;
    d.use_quant_gemm = false;

    if (!cfg.enabled) {
        d.reason = fallback_reason_t::DISABLED_OPT_IN;
        return d;
    }

    if (!detail::is_quant_mode(cfg.requested_mode)) {
        d.mode   = cfg.requested_mode;
        d.reason = fallback_reason_t::NONE;
        return d;
    }

    if (!(cfg.max_rel_err > 0.0) || !std::isfinite(cfg.max_rel_err) ||
        !std::isfinite(cfg.max_activation_abs) || cfg.max_activation_abs < 0.0 ||
        cfg.min_n == 0u || cfg.align_m == 0u || cfg.align_n == 0u || cfg.align_k == 0u) {
        d.reason = fallback_reason_t::INVALID_CONFIG;
        return d;
    }

    // Explicit Honeykrisp / Apple Silicon exclusion.
    if (caps.is_honeykrisp_agx || caps.vendor == vendor_t::APPLE) {
        d.reason = fallback_reason_t::UNSUPPORTED_VENDOR;
        return d;
    }

    // Strictly gate vendor and architecture generations.
    switch (caps.vendor) {
        case vendor_t::NVIDIA:
            // Ada (sm_89), Hopper (sm_90), Blackwell (sm_100 / sm_120).
            if (caps.arch_version < 89u) {
                d.reason = fallback_reason_t::UNSUPPORTED_ARCH;
                return d;
            }
            break;
        case vendor_t::AMD:
            // RDNA3 (gfx11xx) and RDNA4 (gfx12xx).
            if (caps.arch_version < 1100u) {
                d.reason = fallback_reason_t::UNSUPPORTED_ARCH;
                return d;
            }
            break;
        case vendor_t::INTEL:
            // Xe2 (Battlemage / BMG+) and newer.
            if (caps.arch_version < 20u) {
                d.reason = fallback_reason_t::UNSUPPORTED_ARCH;
                return d;
            }
            break;
        case vendor_t::UNKNOWN:
        case vendor_t::APPLE:
        case vendor_t::QUALCOMM:
        case vendor_t::OTHER:
            d.reason = fallback_reason_t::UNSUPPORTED_VENDOR;
            return d;
    }

    // Hardware feature capability gate for the requested mode.
    bool cap_ok = false;
    switch (cfg.requested_mode) {
        case gemm_mode_t::FP8_E4M3:
            if (caps.vendor == vendor_t::NVIDIA) {
                cap_ok = caps.has_nv_coopmat2 || caps.has_fp8_coopmat;
            } else {
                cap_ok = caps.has_fp8_coopmat;
            }
            break;
        case gemm_mode_t::MXFP8_E4M3:
            if (caps.vendor == vendor_t::NVIDIA) {
                cap_ok = caps.has_mxfp8_block32 && (caps.has_nv_coopmat2 || caps.has_fp8_coopmat);
            } else {
                cap_ok = caps.has_mxfp8_block32 && caps.has_fp8_coopmat;
            }
            break;
        case gemm_mode_t::W8A8_INT8:
            cap_ok = caps.has_int8_coopmat;
            break;
        case gemm_mode_t::FALLBACK_F16:
        case gemm_mode_t::FALLBACK_BF16:
            cap_ok = false;
            break;
    }
    if (!cap_ok) {
        d.reason = fallback_reason_t::MISSING_CAPABILITY;
        return d;
    }

    // Shape validity and overflow check.
    uint64_t tmp = 0u;
    if (shape.m == 0u || shape.n == 0u || shape.k == 0u ||
        detail::mul_overflow_u64(shape.m, shape.k, tmp) ||
        detail::mul_overflow_u64(shape.n, shape.k, tmp) ||
        detail::mul_overflow_u64(shape.m, shape.n, tmp)) {
        d.reason = fallback_reason_t::INVALID_SHAPE;
        return d;
    }

    // Small decode batches stay on F16/BF16 fallback.
    if (shape.n < cfg.min_n) {
        d.reason = fallback_reason_t::DECODE_BATCH_TOO_SMALL;
        return d;
    }

    // Tile alignment gate (MXFP8 always requires K divisible by 32).
    const uint64_t req_align_k =
        (cfg.requested_mode == gemm_mode_t::MXFP8_E4M3)
            ? std::max<uint64_t>(cfg.align_k, static_cast<uint64_t>(k_mxfp8_block_size))
            : cfg.align_k;
    if ((shape.m % cfg.align_m) != 0u ||
        (shape.n % cfg.align_n) != 0u ||
        (shape.k % req_align_k) != 0u) {
        d.reason = fallback_reason_t::UNALIGNED_TILE;
        return d;
    }

    d.mode           = cfg.requested_mode;
    d.reason         = fallback_reason_t::NONE;
    d.use_quant_gemm = true;
    return d;
}

// Per-channel (per-row) E4M3FN activation quantization for X[n_rows, k].
// Each row r gets its own finite positive scale = max_abs(finite(X[r,:])) / 448.0.
// Non-finite elements are sanitized and skipped when computing amax so they
// cannot poison finite elements in the same row.
inline quant_per_channel_t quantize_activations_e4m3_per_channel(
    const float * src,
    size_t        n_rows,
    size_t        k) {
    quant_per_channel_t out;
    size_t total = 0u;
    if (src == nullptr || n_rows == 0u || k == 0u ||
        detail::mul_overflow_size_t(n_rows, k, total)) {
        return out;
    }

    out.n_rows = n_rows;
    out.k      = k;
    out.data.resize(total, 0u);
    out.scales.resize(n_rows, 1.0f);

    for (size_t r = 0u; r < n_rows; ++r) {
        const float * row_in = src + r * k;
        uint8_t *     row_out = out.data.data() + r * k;

        double amax = 0.0;
        for (size_t c = 0u; c < k; ++c) {
            const float v = row_in[c];
            if (std::isfinite(v)) {
                const double av = std::fabs(static_cast<double>(v));
                if (av > amax) {
                    amax = av;
                }
            }
        }

        double scale_d = (amax > 0.0) ? (amax / static_cast<double>(k_fp8_e4m3_max)) : 1.0;
        if (!(scale_d > 0.0) || !std::isfinite(scale_d)) {
            scale_d = 1.0;
        }
        // Keep scale strictly representable and positive in float32.
        float scale_f = static_cast<float>(scale_d);
        if (!(scale_f > 0.0f) || !std::isfinite(scale_f)) {
            scale_f = (scale_d < static_cast<double>(std::numeric_limits<float>::min()))
                ? std::numeric_limits<float>::min()
                : 1.0f;
        }
        out.scales[r] = scale_f;
        const double inv_scale = 1.0 / static_cast<double>(scale_f);

        for (size_t c = 0u; c < k; ++c) {
            const float v = row_in[c];
            bool sanitized = false;
            bool saturated = false;
            bool underflow = false;
            if (!std::isfinite(v)) {
                row_out[c] = float_to_fp8_e4m3(v, &sanitized, &saturated, &underflow);
            } else {
                const float scaled = detail::clamp_to_finite_f32(static_cast<double>(v) * inv_scale);
                row_out[c] = float_to_fp8_e4m3(scaled, &sanitized, &saturated, &underflow);
            }
            if (sanitized) {
                ++out.sanitized_nonfinite;
            }
            if (saturated) {
                ++out.saturated;
            }
            if (underflow) {
                ++out.zero_underflow;
            }
        }
    }

    out.ok = true;
    return out;
}

inline bool dequantize_activations_e4m3_per_channel(
    const quant_per_channel_t & q,
    std::vector<float>        & dst) {
    size_t total = 0u;
    if (!q.ok || q.n_rows == 0u || q.k == 0u ||
        detail::mul_overflow_size_t(q.n_rows, q.k, total) ||
        q.data.size() != total || q.scales.size() != q.n_rows) {
        dst.clear();
        return false;
    }

    dst.resize(total);
    for (size_t r = 0u; r < q.n_rows; ++r) {
        const double scale = std::isfinite(q.scales[r]) ? static_cast<double>(q.scales[r]) : 0.0;
        const size_t base = r * q.k;
        for (size_t c = 0u; c < q.k; ++c) {
            const double val = static_cast<double>(fp8_e4m3_to_float(q.data[base + c])) * scale;
            dst[base + c] = detail::clamp_to_finite_f32(val);
        }
    }
    return true;
}

// MXFP8 block-32 activation quantization for X[n_rows, k].
// Each contiguous block of up to 32 elements along k shares one E8M0 power-of-two
// exponent (0..254). Partial tail blocks are handled cleanly without OOB access.
inline quant_mxfp8_block32_t quantize_activations_mxfp8_block32(
    const float * src,
    size_t        n_rows,
    size_t        k) {
    quant_mxfp8_block32_t out;
    size_t total = 0u;
    size_t total_blocks = 0u;
    if (src == nullptr || n_rows == 0u || k == 0u ||
        detail::mul_overflow_size_t(n_rows, k, total)) {
        return out;
    }
    const size_t blocks_per_row = (k - 1u) / k_mxfp8_block_size + 1u;
    if (detail::mul_overflow_size_t(n_rows, blocks_per_row, total_blocks)) {
        return out;
    }

    out.n_rows         = n_rows;
    out.k              = k;
    out.blocks_per_row = blocks_per_row;
    out.data.resize(total, 0u);
    out.exp_e8m0.resize(total_blocks, static_cast<uint8_t>(k_e8m0_bias));

    for (size_t r = 0u; r < n_rows; ++r) {
        const float * row_in  = src + r * k;
        uint8_t *     row_out = out.data.data() + r * k;
        uint8_t *     row_exp = out.exp_e8m0.data() + r * blocks_per_row;

        for (size_t b = 0u; b < blocks_per_row; ++b) {
            const size_t c0 = b * k_mxfp8_block_size;
            const size_t c1 = std::min(c0 + k_mxfp8_block_size, k);

            double amax = 0.0;
            for (size_t c = c0; c < c1; ++c) {
                const float v = row_in[c];
                if (std::isfinite(v)) {
                    const double av = std::fabs(static_cast<double>(v));
                    if (av > amax) {
                        amax = av;
                    }
                }
            }

            const uint8_t e8m0 = compute_e8m0_scale_exp(amax);
            row_exp[b] = e8m0;
            const double inv_scale = std::ldexp(1.0, k_e8m0_bias - static_cast<int>(e8m0));

            for (size_t c = c0; c < c1; ++c) {
                const float v = row_in[c];
                bool sanitized = false;
                bool saturated = false;
                bool underflow = false;
                if (!std::isfinite(v)) {
                    row_out[c] = float_to_fp8_e4m3(v, &sanitized, &saturated, &underflow);
                } else {
                    const float scaled = detail::clamp_to_finite_f32(static_cast<double>(v) * inv_scale);
                    row_out[c] = float_to_fp8_e4m3(scaled, &sanitized, &saturated, &underflow);
                }
                if (sanitized) {
                    ++out.sanitized_nonfinite;
                }
                if (saturated) {
                    ++out.saturated;
                }
                if (underflow) {
                    ++out.zero_underflow;
                }
            }
        }
    }

    out.ok = true;
    return out;
}

inline bool dequantize_activations_mxfp8_block32(
    const quant_mxfp8_block32_t & q,
    std::vector<float>          & dst) {
    size_t total = 0u;
    size_t total_blocks = 0u;
    if (!q.ok || q.n_rows == 0u || q.k == 0u || q.blocks_per_row == 0u) {
        dst.clear();
        return false;
    }
    const size_t expected_bpr = (q.k - 1u) / k_mxfp8_block_size + 1u;
    if (q.blocks_per_row != expected_bpr ||
        detail::mul_overflow_size_t(q.n_rows, q.k, total) ||
        detail::mul_overflow_size_t(q.n_rows, q.blocks_per_row, total_blocks) ||
        q.data.size() != total || q.exp_e8m0.size() != total_blocks) {
        dst.clear();
        return false;
    }

    dst.resize(total);
    for (size_t r = 0u; r < q.n_rows; ++r) {
        const size_t row_base = r * q.k;
        const size_t exp_base = r * q.blocks_per_row;
        for (size_t b = 0u; b < q.blocks_per_row; ++b) {
            const size_t c0 = b * k_mxfp8_block_size;
            const size_t c1 = std::min(c0 + k_mxfp8_block_size, q.k);
            const double scale = static_cast<double>(e8m0_to_float(q.exp_e8m0[exp_base + b]));
            for (size_t c = c0; c < c1; ++c) {
                const double val = static_cast<double>(fp8_e4m3_to_float(q.data[row_base + c])) * scale;
                dst[row_base + c] = detail::clamp_to_finite_f32(val);
            }
        }
    }
    return true;
}

// Helper for symmetric per-row W8A8 INT8 quant+dequant used by parity verifier.
inline bool quant_dequant_int8_per_channel(
    const float        * src,
    size_t               n_rows,
    size_t               k,
    std::vector<float> & dst,
    size_t             & out_sanitized) {
    out_sanitized = 0u;
    size_t total = 0u;
    if (src == nullptr || n_rows == 0u || k == 0u ||
        detail::mul_overflow_size_t(n_rows, k, total)) {
        dst.clear();
        return false;
    }

    dst.resize(total);
    for (size_t r = 0u; r < n_rows; ++r) {
        const float * row_in = src + r * k;
        double amax = 0.0;
        for (size_t c = 0u; c < k; ++c) {
            if (std::isfinite(row_in[c])) {
                const double av = std::fabs(static_cast<double>(row_in[c]));
                if (av > amax) {
                    amax = av;
                }
            }
        }
        double scale_d = (amax > 0.0) ? (amax / static_cast<double>(k_int8_sym_max)) : 1.0;
        if (!(scale_d > 0.0) || !std::isfinite(scale_d)) {
            scale_d = 1.0;
        }
        float scale_f = static_cast<float>(scale_d);
        if (!(scale_f > 0.0f) || !std::isfinite(scale_f)) {
            scale_f = (scale_d < static_cast<double>(std::numeric_limits<float>::min()))
                ? std::numeric_limits<float>::min()
                : 1.0f;
        }
        const double inv_scale = 1.0 / static_cast<double>(scale_f);
        for (size_t c = 0u; c < k; ++c) {
            bool sanitized = false;
            const float scaled = std::isfinite(row_in[c])
                ? detail::clamp_to_finite_f32(static_cast<double>(row_in[c]) * inv_scale)
                : row_in[c];
            const int8_t qv = float_to_int8_sym(scaled, &sanitized, nullptr);
            if (sanitized) {
                ++out_sanitized;
            }
            dst[r * k + c] = detail::clamp_to_finite_f32(
                static_cast<double>(qv) * static_cast<double>(scale_f));
        }
    }
    return true;
}

// Reference parity verifier for Y = X * W^T where:
// - W is row-major [m, k]
// - X is row-major [n, k]
// - Y is row-major [n, m]
// Compares the requested quantized GEMM mode against an F32 (double-accumulated)
// reference and fails closed to F16/BF16 fallback if inputs are non-finite,
// activation outliers breach cfg.max_activation_abs, or rel_l2 > cfg.max_rel_err.
inline parity_result_t verify_w8a8_gemm_parity(
    const float    * w_data,
    size_t           m,
    size_t           k,
    const float    * x_data,
    size_t           n,
    const config_t & cfg,
    bool             bf16_fallback_supported = false) {
    parity_result_t res;
    res.evaluated_mode = cfg.requested_mode;
    const gemm_mode_t fb = (cfg.prefer_bf16_fallback && bf16_fallback_supported)
        ? gemm_mode_t::FALLBACK_BF16
        : gemm_mode_t::FALLBACK_F16;
    res.recommended_mode = fb;

    size_t w_total = 0u;
    size_t x_total = 0u;
    size_t y_total = 0u;
    if (w_data == nullptr || x_data == nullptr || m == 0u || n == 0u || k == 0u ||
        detail::mul_overflow_size_t(m, k, w_total) ||
        detail::mul_overflow_size_t(n, k, x_total) ||
        detail::mul_overflow_size_t(n, m, y_total)) {
        res.reason = fallback_reason_t::INVALID_SHAPE;
        return res;
    }

    if (!(cfg.max_rel_err > 0.0) || !std::isfinite(cfg.max_rel_err) ||
        !std::isfinite(cfg.max_activation_abs) || cfg.max_activation_abs < 0.0) {
        res.reason = fallback_reason_t::INVALID_CONFIG;
        return res;
    }

    // If caller asks directly for fallback, report clean pass.
    if (!detail::is_quant_mode(cfg.requested_mode)) {
        res.ok               = true;
        res.passed           = true;
        res.recommended_mode = cfg.requested_mode;
        res.reason           = fallback_reason_t::NONE;
        res.rel_l2           = 0.0;
        res.max_abs_err      = 0.0;
        return res;
    }

    // Check finiteness and track max activation magnitude.
    for (size_t i = 0u; i < w_total; ++i) {
        if (!std::isfinite(w_data[i])) {
            ++res.nonfinite_inputs;
        }
    }
    double max_act = 0.0;
    for (size_t i = 0u; i < x_total; ++i) {
        if (!std::isfinite(x_data[i])) {
            ++res.nonfinite_inputs;
        } else {
            const double av = std::fabs(static_cast<double>(x_data[i]));
            if (av > max_act) {
                max_act = av;
            }
        }
    }
    res.max_activation_abs = max_act;

    std::vector<float> w_deq;
    std::vector<float> x_deq;
    bool q_ok = false;

    switch (cfg.requested_mode) {
        case gemm_mode_t::FP8_E4M3: {
            const quant_per_channel_t qw = quantize_activations_e4m3_per_channel(w_data, m, k);
            const quant_per_channel_t qx = quantize_activations_e4m3_per_channel(x_data, n, k);
            q_ok = dequantize_activations_e4m3_per_channel(qw, w_deq) &&
                   dequantize_activations_e4m3_per_channel(qx, x_deq);
            break;
        }
        case gemm_mode_t::MXFP8_E4M3: {
            const quant_mxfp8_block32_t qw = quantize_activations_mxfp8_block32(w_data, m, k);
            const quant_mxfp8_block32_t qx = quantize_activations_mxfp8_block32(x_data, n, k);
            q_ok = dequantize_activations_mxfp8_block32(qw, w_deq) &&
                   dequantize_activations_mxfp8_block32(qx, x_deq);
            break;
        }
        case gemm_mode_t::W8A8_INT8: {
            size_t s_w = 0u;
            size_t s_x = 0u;
            q_ok = quant_dequant_int8_per_channel(w_data, m, k, w_deq, s_w) &&
                   quant_dequant_int8_per_channel(x_data, n, k, x_deq, s_x);
            break;
        }
        case gemm_mode_t::FALLBACK_F16:
        case gemm_mode_t::FALLBACK_BF16:
            q_ok = false;
            break;
    }

    if (!q_ok) {
        res.reason = fallback_reason_t::INVALID_SHAPE;
        return res;
    }

    res.ok = true;

    // Verify quantized buffers contain zero NaN/Inf.
    for (size_t i = 0u; i < w_total; ++i) {
        if (!std::isfinite(w_deq[i])) {
            ++res.nonfinite_outputs;
        }
    }
    for (size_t i = 0u; i < x_total; ++i) {
        if (!std::isfinite(x_deq[i])) {
            ++res.nonfinite_outputs;
        }
    }

    // Fail closed immediately on non-finite inputs or quantized outputs.
    if (res.nonfinite_inputs > 0u || res.nonfinite_outputs > 0u) {
        res.passed           = false;
        res.recommended_mode = fb;
        res.reason           = fallback_reason_t::PARITY_GATE_FAILED;
        return res;
    }

    double err_sq   = 0.0;
    double ref_sq   = 0.0;
    double max_abs  = 0.0;

    for (size_t ni = 0u; ni < n; ++ni) {
        const float * x_ref_row = x_data + ni * k;
        const float * x_q_row   = x_deq.data() + ni * k;
        for (size_t mi = 0u; mi < m; ++mi) {
            const float * w_ref_row = w_data + mi * k;
            const float * w_q_row   = w_deq.data() + mi * k;

            double acc_ref = 0.0;
            double acc_q   = 0.0;
            for (size_t ki = 0u; ki < k; ++ki) {
                acc_ref += static_cast<double>(x_ref_row[ki]) * static_cast<double>(w_ref_row[ki]);
                acc_q   += static_cast<double>(x_q_row[ki])   * static_cast<double>(w_q_row[ki]);
            }

            if (!std::isfinite(acc_ref) || !std::isfinite(acc_q)) {
                ++res.nonfinite_outputs;
            }
            const double diff = std::fabs(acc_q - acc_ref);
            if (diff > max_abs) {
                max_abs = diff;
            }
            err_sq += diff * diff;
            ref_sq += acc_ref * acc_ref;
        }
    }

    const double err_l2 = std::sqrt(err_sq);
    const double ref_l2 = std::sqrt(ref_sq);
    const double rel_l2 = (ref_l2 > 1.0e-12) ? (err_l2 / ref_l2) : err_l2;

    res.rel_l2      = rel_l2;
    res.max_abs_err = max_abs;

    const bool outlier_breach =
        (cfg.max_activation_abs > 0.0) && (max_act > cfg.max_activation_abs);
    const bool finite_ok =
        (res.nonfinite_outputs == 0u) && std::isfinite(rel_l2) && std::isfinite(max_abs);
    const bool err_ok = finite_ok && (rel_l2 <= cfg.max_rel_err);

    if (err_ok && !outlier_breach) {
        res.passed           = true;
        res.recommended_mode = cfg.requested_mode;
        res.reason           = fallback_reason_t::NONE;
    } else {
        res.passed           = false;
        res.recommended_mode = fb;
        res.reason           = fallback_reason_t::PARITY_GATE_FAILED;
    }

    return res;
}

struct emulation_ci_report_t {
    bool              ok                  = false;
    bool              passed              = false;
    gemm_mode_t       mode                = gemm_mode_t::FALLBACK_F16;
    fallback_reason_t reason              = fallback_reason_t::PARITY_GATE_FAILED;
    double            max_abs_err         = std::numeric_limits<double>::infinity();
    double            rel_l2              = std::numeric_limits<double>::infinity();
    double            cosine_similarity   = 0.0;
    size_t            sanitized_nonfinite = 0u;
    size_t            saturated           = 0u;
    size_t            nonfinite_inputs    = 0u;
    size_t            nonfinite_outputs   = 0u;
    size_t            zero_scales         = 0u;
};

// Standalone CI/emulation verification helper for FP8 E4M3FN and MXFP8 block-32 E8M0
// round-trip quantization accuracy. Fails closed on non-finite inputs, zero/non-finite
// scales, non-finite outputs, cosine below min_cosine, or max_abs_err above limit.
inline emulation_ci_report_t verify_fp8_mxfp8_roundtrip_emulation(
    const float * src,
    size_t        n_rows,
    size_t        k,
    gemm_mode_t   mode,
    double        min_cosine        = 0.995,
    double        max_abs_err_limit = 1.0e6) {
    emulation_ci_report_t rep;
    rep.mode = mode;

    size_t total = 0u;
    if (src == nullptr || n_rows == 0u || k == 0u ||
        detail::mul_overflow_size_t(n_rows, k, total)) {
        rep.reason = fallback_reason_t::INVALID_SHAPE;
        return rep;
    }
    if ((mode != gemm_mode_t::FP8_E4M3 && mode != gemm_mode_t::MXFP8_E4M3) ||
        !std::isfinite(min_cosine) || min_cosine <= 0.0 || min_cosine > 1.0 ||
        !std::isfinite(max_abs_err_limit) || max_abs_err_limit < 0.0) {
        rep.reason = fallback_reason_t::INVALID_CONFIG;
        return rep;
    }

    for (size_t i = 0u; i < total; ++i) {
        if (!std::isfinite(src[i])) {
            ++rep.nonfinite_inputs;
        }
    }

    std::vector<float> deq;
    bool q_ok = false;
    if (mode == gemm_mode_t::FP8_E4M3) {
        const quant_per_channel_t q = quantize_activations_e4m3_per_channel(src, n_rows, k);
        rep.sanitized_nonfinite = q.sanitized_nonfinite;
        rep.saturated           = q.saturated;
        for (float s : q.scales) {
            if (!std::isfinite(s) || !(s > 0.0f)) {
                ++rep.zero_scales;
            }
        }
        q_ok = q.ok && dequantize_activations_e4m3_per_channel(q, deq);
    } else {
        const quant_mxfp8_block32_t q = quantize_activations_mxfp8_block32(src, n_rows, k);
        rep.sanitized_nonfinite = q.sanitized_nonfinite;
        rep.saturated           = q.saturated;
        for (uint8_t e : q.exp_e8m0) {
            const float s = e8m0_to_float(e);
            if (!std::isfinite(s) || !(s > 0.0f)) {
                ++rep.zero_scales;
            }
        }
        q_ok = q.ok && dequantize_activations_mxfp8_block32(q, deq);
    }

    if (!q_ok || deq.size() != total) {
        rep.reason = fallback_reason_t::INVALID_SHAPE;
        return rep;
    }

    rep.ok = true;
    for (size_t i = 0u; i < total; ++i) {
        if (!std::isfinite(deq[i])) {
            ++rep.nonfinite_outputs;
        }
    }

    if (rep.nonfinite_inputs > 0u || rep.nonfinite_outputs > 0u || rep.zero_scales > 0u) {
        rep.passed = false;
        rep.reason = fallback_reason_t::PARITY_GATE_FAILED;
        return rep;
    }

    double dot     = 0.0;
    double ref_sq  = 0.0;
    double deq_sq  = 0.0;
    double err_sq  = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0u; i < total; ++i) {
        const double a = static_cast<double>(src[i]);
        const double b = static_cast<double>(deq[i]);
        const double d = std::fabs(b - a);
        if (d > max_abs) {
            max_abs = d;
        }
        dot    += a * b;
        ref_sq += a * a;
        deq_sq += b * b;
        err_sq += d * d;
    }

    const double ref_norm = std::sqrt(ref_sq);
    const double deq_norm = std::sqrt(deq_sq);
    const double err_norm = std::sqrt(err_sq);
    rep.max_abs_err = max_abs;
    rep.rel_l2 = (ref_norm > 1.0e-12) ? (err_norm / ref_norm) : err_norm;
    if (ref_norm == 0.0 && deq_norm == 0.0) {
        rep.cosine_similarity = 1.0;
    } else if (ref_norm > 0.0 && deq_norm > 0.0) {
        rep.cosine_similarity = dot / (ref_norm * deq_norm);
    } else {
        rep.cosine_similarity = 0.0;
    }

    const bool metrics_ok =
        std::isfinite(rep.max_abs_err) &&
        std::isfinite(rep.rel_l2) &&
        std::isfinite(rep.cosine_similarity) &&
        rep.cosine_similarity >= min_cosine &&
        rep.max_abs_err <= max_abs_err_limit;
    if (metrics_ok) {
        rep.passed = true;
        rep.reason = fallback_reason_t::NONE;
    } else {
        rep.passed = false;
        rep.reason = fallback_reason_t::PARITY_GATE_FAILED;
    }
    return rep;
}

} // namespace ggml_vk_fp8
