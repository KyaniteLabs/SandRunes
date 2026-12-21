#pragma once

#include <cstdint>
#include <limits>

namespace ggml_vk_tc {

enum class tc_vendor : uint32_t {
    UNKNOWN   = 0,
    APPLE_AGX = 1,
    NVIDIA    = 2,
    AMD       = 3,
    INTEL     = 4,
};

enum class tc_arch_gen : uint32_t {
    UNKNOWN      = 0,
    AGX_G13_G14  = 1,
    AGX_G15_G16  = 2,
    NV_TURING    = 3,
    NV_AMPERE    = 4,
    NV_ADA       = 5,
    NV_BLACKWELL = 6,
    AMD_RDNA2    = 7,
    AMD_RDNA3    = 8,
    AMD_RDNA4    = 9,
    INTEL_XE_HPG = 10,
    INTEL_XE2    = 11,
};

enum class tc_shader_path : uint32_t {
    SCALAR_FALLBACK = 0,
    KHR_COOPMAT_F16 = 1,
    KHR_COOPMAT_I8  = 2,
    KHR_COOPMAT_FP8 = 3,
    NV_COOPMAT2_F16 = 4,
    NV_COOPMAT2_FP8 = 5,
    NV_COOPMAT2_FP4 = 6,
    AMD_WMMA_F16    = 7,
    AMD_WMMA_BF16   = 8,
    AMD_WMMA_FP8    = 9,
    INTEL_DPAS_F16  = 10,
    INTEL_DPAS_INT8 = 11,
    AGX_0X6F_F16    = 12,
};

enum class tc_op_dtype : uint32_t {
    F16      = 0,
    BF16     = 1,
    INT8     = 2,
    FP8_E4M3 = 3,
    FP4_E2M1 = 4,
    Q4_K     = 5,
    Q8_0     = 6,
};

enum class tc_status : uint32_t {
    OK                       = 0,
    INVALID_ARGUMENT         = 1,
    UNSUPPORTED_EXTENSION    = 2,
    SHMEM_EXCEEDED           = 3,
    ALIGNMENT_MISMATCH       = 4,
    FALSIFIED_GUARD_REJECTED = 5,
};

struct tc_device_caps {
    tc_vendor   vendor                  = tc_vendor::UNKNOWN;
    tc_arch_gen arch                    = tc_arch_gen::UNKNOWN;
    bool        has_khr_coopmat         = false;
    bool        has_nv_coopmat2         = false;
    bool        has_khr_float8          = false;
    bool        has_fp4                 = false;
    bool        has_bf16_coopmat        = false;
    bool        has_int8_coopmat        = false;
    uint32_t    subgroup_size           = 0;
    uint32_t    max_shmem_bytes         = 0;
    uint32_t    driver_major            = 0;
    uint32_t    driver_minor            = 0;
    bool        hk_enable_coopmat_optin = false;
};

struct tc_matmul_shape {
    int64_t     m         = 0;
    int64_t     n         = 0;
    int64_t     k         = 0;
    tc_op_dtype a_dtype   = tc_op_dtype::F16;
    tc_op_dtype b_dtype   = tc_op_dtype::F16;
    bool        acc_f32   = false;
    bool        is_moe_id = false;
};

struct tc_tile_plan {
    tc_status      status           = tc_status::INVALID_ARGUMENT;
    tc_shader_path path             = tc_shader_path::SCALAR_FALLBACK;
    uint32_t       tm               = 0;
    uint32_t       tn               = 0;
    uint32_t       tk               = 0;
    uint32_t       bm               = 0;
    uint32_t       bn               = 0;
    uint32_t       bk               = 0;
    uint32_t       num_warps        = 0;
    uint32_t       est_shmem_bytes  = 0;
    bool           requires_f32_acc = false;
    const char *   reason           = "";
};

constexpr uint32_t kMinShmemBytes   = 16384u;
constexpr uint32_t kAgxMaxShmem     = 32768u;
constexpr uint32_t kMaxThreadsPerWg = 1024u;

inline constexpr bool is_valid_vendor(tc_vendor v) {
    switch (v) {
        case tc_vendor::UNKNOWN:
        case tc_vendor::APPLE_AGX:
        case tc_vendor::NVIDIA:
        case tc_vendor::AMD:
        case tc_vendor::INTEL:
            return true;
    }
    return false;
}

inline constexpr bool is_valid_arch(tc_arch_gen a) {
    switch (a) {
        case tc_arch_gen::UNKNOWN:
        case tc_arch_gen::AGX_G13_G14:
        case tc_arch_gen::AGX_G15_G16:
        case tc_arch_gen::NV_TURING:
        case tc_arch_gen::NV_AMPERE:
        case tc_arch_gen::NV_ADA:
        case tc_arch_gen::NV_BLACKWELL:
        case tc_arch_gen::AMD_RDNA2:
        case tc_arch_gen::AMD_RDNA3:
        case tc_arch_gen::AMD_RDNA4:
        case tc_arch_gen::INTEL_XE_HPG:
        case tc_arch_gen::INTEL_XE2:
            return true;
    }
    return false;
}

inline constexpr bool is_valid_dtype(tc_op_dtype d) {
    switch (d) {
        case tc_op_dtype::F16:
        case tc_op_dtype::BF16:
        case tc_op_dtype::INT8:
        case tc_op_dtype::FP8_E4M3:
        case tc_op_dtype::FP4_E2M1:
        case tc_op_dtype::Q4_K:
        case tc_op_dtype::Q8_0:
            return true;
    }
    return false;
}

inline constexpr bool is_valid_shader_path(tc_shader_path p) {
    switch (p) {
        case tc_shader_path::SCALAR_FALLBACK:
        case tc_shader_path::KHR_COOPMAT_F16:
        case tc_shader_path::KHR_COOPMAT_I8:
        case tc_shader_path::KHR_COOPMAT_FP8:
        case tc_shader_path::NV_COOPMAT2_F16:
        case tc_shader_path::NV_COOPMAT2_FP8:
        case tc_shader_path::NV_COOPMAT2_FP4:
        case tc_shader_path::AMD_WMMA_F16:
        case tc_shader_path::AMD_WMMA_BF16:
        case tc_shader_path::AMD_WMMA_FP8:
        case tc_shader_path::INTEL_DPAS_F16:
        case tc_shader_path::INTEL_DPAS_INT8:
        case tc_shader_path::AGX_0X6F_F16:
            return true;
    }
    return false;
}

inline constexpr bool is_valid_subgroup_size(uint32_t sg) {
    return sg == 8u || sg == 16u || sg == 32u || sg == 64u;
}

inline constexpr bool arch_matches_vendor(tc_vendor v, tc_arch_gen a) {
    if (v == tc_vendor::UNKNOWN || a == tc_arch_gen::UNKNOWN) {
        return true;
    }
    switch (v) {
        case tc_vendor::APPLE_AGX:
            return a == tc_arch_gen::AGX_G13_G14 || a == tc_arch_gen::AGX_G15_G16;
        case tc_vendor::NVIDIA:
            return a == tc_arch_gen::NV_TURING || a == tc_arch_gen::NV_AMPERE ||
                   a == tc_arch_gen::NV_ADA || a == tc_arch_gen::NV_BLACKWELL;
        case tc_vendor::AMD:
            return a == tc_arch_gen::AMD_RDNA2 || a == tc_arch_gen::AMD_RDNA3 ||
                   a == tc_arch_gen::AMD_RDNA4;
        case tc_vendor::INTEL:
            return a == tc_arch_gen::INTEL_XE_HPG || a == tc_arch_gen::INTEL_XE2;
        case tc_vendor::UNKNOWN:
            return true;
    }
    return false;
}

inline constexpr uint32_t effective_max_shmem_bytes(const tc_device_caps & caps) {
    if (caps.vendor == tc_vendor::APPLE_AGX && caps.max_shmem_bytes > kAgxMaxShmem) {
        return kAgxMaxShmem;
    }
    return caps.max_shmem_bytes;
}

// Staged operand byte width doubled so FP4_E2M1 is represented exactly as 1 (0.5 byte).
// Quantized weights (Q4_K, Q8_0) are staged unpacked as FP16 in shared memory.
inline constexpr uint64_t staged_elem_bytes_x2(tc_op_dtype d) {
    switch (d) {
        case tc_op_dtype::FP4_E2M1:
            return 1u;
        case tc_op_dtype::INT8:
        case tc_op_dtype::FP8_E4M3:
            return 2u;
        case tc_op_dtype::F16:
        case tc_op_dtype::BF16:
        case tc_op_dtype::Q4_K:
        case tc_op_dtype::Q8_0:
            return 4u;
    }
    return 0u;
}

inline constexpr bool is_f16_or_quant_pair(tc_op_dtype a, tc_op_dtype b) {
    const bool a_ok = (a == tc_op_dtype::F16 || a == tc_op_dtype::Q4_K || a == tc_op_dtype::Q8_0);
    const bool b_ok = (b == tc_op_dtype::F16 || b == tc_op_dtype::Q8_0);
    return a_ok && b_ok;
}

inline constexpr bool is_bf16_pair(tc_op_dtype a, tc_op_dtype b) {
    return (a == tc_op_dtype::BF16 && (b == tc_op_dtype::BF16 || b == tc_op_dtype::F16)) ||
           (b == tc_op_dtype::BF16 && a == tc_op_dtype::F16);
}

inline constexpr bool is_fp8_pair(tc_op_dtype a, tc_op_dtype b) {
    return (a == tc_op_dtype::FP8_E4M3 && (b == tc_op_dtype::FP8_E4M3 || b == tc_op_dtype::F16)) ||
           (b == tc_op_dtype::FP8_E4M3 && a == tc_op_dtype::F16);
}

inline constexpr bool is_fp4_pair(tc_op_dtype a, tc_op_dtype b) {
    return a == tc_op_dtype::FP4_E2M1 && (b == tc_op_dtype::FP4_E2M1 || b == tc_op_dtype::F16);
}

inline constexpr bool is_int8_pair(tc_op_dtype a, tc_op_dtype b) {
    return a == tc_op_dtype::INT8 && b == tc_op_dtype::INT8;
}

inline bool checked_mul_i64(int64_t a, int64_t b, int64_t & out) {
    if (a <= 0 || b <= 0) {
        return false;
    }
    if (a > std::numeric_limits<int64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool estimate_shmem_bytes(
    tc_shader_path path,
    tc_op_dtype    a_dtype,
    tc_op_dtype    b_dtype,
    uint32_t       tm,
    uint32_t       tn,
    uint32_t       bm,
    uint32_t       bn,
    uint32_t       bk,
    uint32_t       num_warps,
    bool           requires_f32_acc,
    uint32_t &     out_bytes) {
    const uint64_t a_x2 = staged_elem_bytes_x2(a_dtype);
    const uint64_t b_x2 = staged_elem_bytes_x2(b_dtype);
    if (a_x2 == 0u || b_x2 == 0u) {
        return false;
    }

    uint64_t a_elems = 0u;
    uint64_t b_elems = 0u;
    uint64_t a_num   = 0u;
    uint64_t b_num   = 0u;
    if (!checked_mul_u64(bm, bk, a_elems) ||
        !checked_mul_u64(a_elems, a_x2, a_num) ||
        !checked_mul_u64(bk, bn, b_elems) ||
        !checked_mul_u64(b_elems, b_x2, b_num)) {
        return false;
    }
    const uint64_t a_bytes = (a_num + 1u) / 2u;
    const uint64_t b_bytes = (b_num + 1u) / 2u;

    uint64_t t_elems      = 0u;
    uint64_t stage_elems  = 0u;
    uint64_t stage_bytes  = 0u;
    const uint64_t acc_sz = requires_f32_acc ? 4u : 2u;
    if (!checked_mul_u64(tm, tn, t_elems) ||
        !checked_mul_u64(num_warps, t_elems, stage_elems) ||
        !checked_mul_u64(stage_elems, acc_sz, stage_bytes)) {
        return false;
    }

    // On AGX 0x6f f16acc paths, coopmat_stage aliases onto buf_a so 128x128 BK=64
    // stays at exactly 32.0 KiB (16 KiB buf_a + 16 KiB buf_b_rm).
    const bool agx_alias_stage = (path == tc_shader_path::AGX_0X6F_F16 && !requires_f32_acc);
    uint64_t total = 0u;
    if (agx_alias_stage) {
        const uint64_t a_aliased = (stage_bytes > a_bytes) ? stage_bytes : a_bytes;
        if (!checked_add_u64(a_aliased, b_bytes, total)) {
            return false;
        }
    } else {
        uint64_t ab = 0u;
        if (!checked_add_u64(a_bytes, b_bytes, ab) ||
            !checked_add_u64(ab, stage_bytes, total)) {
            return false;
        }
    }

    if (total > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out_bytes = static_cast<uint32_t>(total);
    return true;
}

inline tc_tile_plan make_reject(tc_status status, const char * reason, uint32_t est_shmem = 0u) {
    tc_tile_plan plan{};
    plan.status          = status;
    plan.path            = tc_shader_path::SCALAR_FALLBACK;
    plan.est_shmem_bytes = est_shmem;
    plan.reason          = reason;
    return plan;
}

inline tc_tile_plan make_scalar_ok(const char * reason) {
    tc_tile_plan plan{};
    plan.status = tc_status::OK;
    plan.path   = tc_shader_path::SCALAR_FALLBACK;
    plan.reason = reason;
    return plan;
}

inline tc_tile_plan finalize_plan(
    const tc_device_caps &  caps,
    const tc_matmul_shape & shape,
    tc_shader_path          path,
    uint32_t                tm,
    uint32_t                tn,
    uint32_t                tk,
    uint32_t                bm,
    uint32_t                bn,
    uint32_t                bk,
    uint32_t                num_warps,
    bool                    requires_f32_acc,
    const char *            reason) {
    if (tm == 0u || tn == 0u || tk == 0u || bm == 0u || bn == 0u || bk == 0u || num_warps == 0u) {
        return make_reject(tc_status::INVALID_ARGUMENT, "zero_tile_dimension");
    }
    if ((bm % tm) != 0u || (bn % tn) != 0u || (bk % tk) != 0u) {
        return make_reject(tc_status::ALIGNMENT_MISMATCH, "block_tile_not_multiple_of_warp_tile");
    }
    uint64_t wg_threads = 0u;
    if (!checked_mul_u64(num_warps, caps.subgroup_size, wg_threads) || wg_threads > kMaxThreadsPerWg) {
        return make_reject(tc_status::INVALID_ARGUMENT, "workgroup_threads_exceed_limit");
    }

    uint32_t est_shmem = 0u;
    if (!estimate_shmem_bytes(
            path, shape.a_dtype, shape.b_dtype,
            tm, tn, bm, bn, bk, num_warps, requires_f32_acc, est_shmem)) {
        return make_reject(tc_status::INVALID_ARGUMENT, "shmem_calculation_overflow");
    }

    const uint32_t shmem_cap = effective_max_shmem_bytes(caps);
    if (est_shmem > shmem_cap) {
        return make_reject(tc_status::SHMEM_EXCEEDED, "est_shmem_exceeds_effective_limit", est_shmem);
    }

    if ((shape.k % static_cast<int64_t>(tk)) != 0) {
        return make_reject(tc_status::ALIGNMENT_MISMATCH, "k_not_multiple_of_tk");
    }

    tc_tile_plan plan{};
    plan.status           = tc_status::OK;
    plan.path             = path;
    plan.tm               = tm;
    plan.tn               = tn;
    plan.tk               = tk;
    plan.bm               = bm;
    plan.bn               = bn;
    plan.bk               = bk;
    plan.num_warps        = num_warps;
    plan.est_shmem_bytes  = est_shmem;
    plan.requires_f32_acc = requires_f32_acc;
    plan.reason           = reason;
    return plan;
}

inline bool validate_inputs(const tc_device_caps & caps, const tc_matmul_shape & shape, const char * & err) {
    if (!is_valid_vendor(caps.vendor)) {
        err = "invalid_vendor";
        return false;
    }
    if (!is_valid_arch(caps.arch)) {
        err = "invalid_arch";
        return false;
    }
    if (!arch_matches_vendor(caps.vendor, caps.arch)) {
        err = "arch_vendor_mismatch";
        return false;
    }
    if (!is_valid_dtype(shape.a_dtype) || !is_valid_dtype(shape.b_dtype)) {
        err = "invalid_dtype";
        return false;
    }
    if (!is_valid_subgroup_size(caps.subgroup_size)) {
        err = "invalid_subgroup_size";
        return false;
    }
    if (caps.max_shmem_bytes < kMinShmemBytes) {
        err = "max_shmem_below_minimum";
        return false;
    }
    if (shape.m <= 0 || shape.n <= 0 || shape.k <= 0) {
        err = "non_positive_shape_dim";
        return false;
    }
    int64_t tmp = 0;
    if (!checked_mul_i64(shape.m, shape.k, tmp) ||
        !checked_mul_i64(shape.k, shape.n, tmp) ||
        !checked_mul_i64(shape.m, shape.n, tmp)) {
        err = "shape_dim_overflow";
        return false;
    }
    return true;
}

inline tc_tile_plan select_agx(const tc_device_caps & caps, const tc_matmul_shape & shape) {
    // AGX 0x6f BF16 mul_mat_l spills registers (255 GPRs / 241 spills); strictly rejected.
    if (shape.a_dtype == tc_op_dtype::BF16 || shape.b_dtype == tc_op_dtype::BF16) {
        return make_reject(tc_status::FALSIFIED_GUARD_REJECTED, "agx_bf16_mul_mat_l_falsified");
    }
    if (!(caps.has_khr_coopmat && caps.hk_enable_coopmat_optin)) {
        return make_reject(tc_status::UNSUPPORTED_EXTENSION, "agx_requires_khr_coopmat_and_hk_optin");
    }
    if (caps.subgroup_size != 32u) {
        return make_reject(tc_status::ALIGNMENT_MISMATCH, "agx_requires_subgroup_32");
    }
    if (!is_f16_or_quant_pair(shape.a_dtype, shape.b_dtype)) {
        return make_reject(tc_status::UNSUPPORTED_EXTENSION, "agx_0x6f_dtype_unsupported");
    }

    if (shape.is_moe_id) {
        return finalize_plan(
            caps, shape, tc_shader_path::AGX_0X6F_F16,
            8u, 8u, 8u, 128u, 64u, 32u, 8u, shape.acc_f32,
            "agx_0x6f_moe_id_128x64_bk32");
    }
    if (shape.acc_f32) {
        return finalize_plan(
            caps, shape, tc_shader_path::AGX_0X6F_F16,
            8u, 8u, 8u, 128u, 128u, 32u, 16u, true,
            "agx_0x6f_dense_f32acc_128x128_bk32");
    }
    return finalize_plan(
        caps, shape, tc_shader_path::AGX_0X6F_F16,
        8u, 8u, 8u, 128u, 128u, 64u, 16u, false,
        "agx_0x6f_dense_f16acc_128x128_bk64");
}

inline tc_tile_plan select_nvidia(const tc_device_caps & caps, const tc_matmul_shape & shape) {
    if (caps.subgroup_size != 32u) {
        return make_reject(tc_status::ALIGNMENT_MISMATCH, "nv_requires_subgroup_32");
    }

    const bool has_fp4_op  = (shape.a_dtype == tc_op_dtype::FP4_E2M1 || shape.b_dtype == tc_op_dtype::FP4_E2M1);
    const bool has_fp8_op  = (shape.a_dtype == tc_op_dtype::FP8_E4M3 || shape.b_dtype == tc_op_dtype::FP8_E4M3);
    const bool has_int8_op = (shape.a_dtype == tc_op_dtype::INT8 || shape.b_dtype == tc_op_dtype::INT8);
    const bool has_bf16_op = (shape.a_dtype == tc_op_dtype::BF16 || shape.b_dtype == tc_op_dtype::BF16);

    if (has_fp4_op) {
        if (caps.arch != tc_arch_gen::NV_BLACKWELL) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_fp4_requires_blackwell");
        }
        if (!(caps.has_nv_coopmat2 && caps.has_fp4)) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_blackwell_fp4_requires_coopmat2_and_fp4");
        }
        if (!is_fp4_pair(shape.a_dtype, shape.b_dtype)) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_fp4_dtype_pair_unsupported");
        }
        return finalize_plan(
            caps, shape, tc_shader_path::NV_COOPMAT2_FP4,
            16u, 16u, 64u, 128u, 128u, 64u, 8u, true,
            "nv_blackwell_coopmat2_fp4");
    }

    if (has_fp8_op) {
        if (caps.arch != tc_arch_gen::NV_ADA && caps.arch != tc_arch_gen::NV_BLACKWELL) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_fp8_requires_ada_or_blackwell");
        }
        if (!is_fp8_pair(shape.a_dtype, shape.b_dtype)) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_fp8_dtype_pair_unsupported");
        }
        if (caps.has_nv_coopmat2 && caps.has_khr_float8) {
            return finalize_plan(
                caps, shape, tc_shader_path::NV_COOPMAT2_FP8,
                16u, 16u, 32u, 128u, 128u, 64u, 8u, true,
                "nv_coopmat2_fp8");
        }
        if (caps.has_khr_coopmat && caps.has_khr_float8) {
            return finalize_plan(
                caps, shape, tc_shader_path::KHR_COOPMAT_FP8,
                16u, 16u, 32u, 128u, 128u, 64u, 8u, true,
                "nv_khr_coopmat_fp8");
        }
        return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_fp8_requires_float8_ext");
    }

    if (has_int8_op) {
        if (!is_int8_pair(shape.a_dtype, shape.b_dtype)) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_int8_dtype_pair_unsupported");
        }
        if (!(caps.has_khr_coopmat && caps.has_int8_coopmat)) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_int8_requires_coopmat_i8");
        }
        return finalize_plan(
            caps, shape, tc_shader_path::KHR_COOPMAT_I8,
            16u, 16u, 32u, 128u, 128u, 64u, 8u, true,
            "nv_khr_coopmat_i8");
    }

    if (has_bf16_op) {
        if (caps.arch == tc_arch_gen::NV_TURING) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_turing_bf16_unsupported");
        }
        if (!is_bf16_pair(shape.a_dtype, shape.b_dtype)) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_bf16_dtype_pair_unsupported");
        }
        if (!caps.has_bf16_coopmat) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_bf16_requires_bf16_coopmat");
        }
        if ((caps.arch == tc_arch_gen::NV_ADA || caps.arch == tc_arch_gen::NV_BLACKWELL) &&
            caps.has_nv_coopmat2) {
            return finalize_plan(
                caps, shape, tc_shader_path::NV_COOPMAT2_F16,
                16u, 16u, 16u, 128u, 128u, 32u, 8u, true,
                "nv_coopmat2_bf16");
        }
        if (caps.has_khr_coopmat) {
            return finalize_plan(
                caps, shape, tc_shader_path::KHR_COOPMAT_F16,
                16u, 16u, 16u, 128u, 128u, 32u, 8u, true,
                "nv_khr_coopmat_bf16");
        }
        return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_bf16_requires_coopmat_ext");
    }

    if (!is_f16_or_quant_pair(shape.a_dtype, shape.b_dtype)) {
        return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_dtype_pair_unsupported");
    }

    if ((caps.arch == tc_arch_gen::NV_ADA || caps.arch == tc_arch_gen::NV_BLACKWELL) &&
        caps.has_nv_coopmat2) {
        return finalize_plan(
            caps, shape, tc_shader_path::NV_COOPMAT2_F16,
            16u, 16u, 16u, 128u, 128u, 32u, 8u, shape.acc_f32,
            "nv_coopmat2_f16");
    }
    if (caps.has_khr_coopmat) {
        return finalize_plan(
            caps, shape, tc_shader_path::KHR_COOPMAT_F16,
            16u, 16u, 16u, 128u, 128u, 32u, 8u, shape.acc_f32,
            "nv_khr_coopmat_f16");
    }
    return make_reject(tc_status::UNSUPPORTED_EXTENSION, "nv_requires_coopmat_ext");
}

inline tc_tile_plan select_amd(const tc_device_caps & caps, const tc_matmul_shape & shape) {
    if (caps.arch == tc_arch_gen::AMD_RDNA2) {
        return make_scalar_ok("amd_rdna2_no_wmma_hardware");
    }
    if (!caps.has_khr_coopmat) {
        return make_reject(tc_status::UNSUPPORTED_EXTENSION, "amd_wmma_requires_khr_coopmat");
    }
    if (caps.subgroup_size != 32u) {
        return make_reject(tc_status::ALIGNMENT_MISMATCH, "amd_wmma_requires_wave32");
    }

    const bool has_fp4_op  = (shape.a_dtype == tc_op_dtype::FP4_E2M1 || shape.b_dtype == tc_op_dtype::FP4_E2M1);
    const bool has_fp8_op  = (shape.a_dtype == tc_op_dtype::FP8_E4M3 || shape.b_dtype == tc_op_dtype::FP8_E4M3);
    const bool has_int8_op = (shape.a_dtype == tc_op_dtype::INT8 || shape.b_dtype == tc_op_dtype::INT8);
    const bool has_bf16_op = (shape.a_dtype == tc_op_dtype::BF16 || shape.b_dtype == tc_op_dtype::BF16);

    if (has_fp4_op) {
        return make_reject(tc_status::UNSUPPORTED_EXTENSION, "amd_wmma_fp4_unsupported");
    }
    if (has_fp8_op) {
        if (caps.arch != tc_arch_gen::AMD_RDNA4) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "amd_fp8_requires_rdna4");
        }
        if (!caps.has_khr_float8) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "amd_rdna4_fp8_requires_float8_ext");
        }
        if (!is_fp8_pair(shape.a_dtype, shape.b_dtype)) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "amd_fp8_dtype_pair_unsupported");
        }
        return finalize_plan(
            caps, shape, tc_shader_path::AMD_WMMA_FP8,
            16u, 16u, 16u, 128u, 128u, 32u, 8u, true,
            "amd_rdna4_wmma_fp8");
    }
    if (has_bf16_op) {
        if (!caps.has_bf16_coopmat) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "amd_wmma_requires_bf16_coopmat");
        }
        if (!is_bf16_pair(shape.a_dtype, shape.b_dtype)) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "amd_bf16_dtype_pair_unsupported");
        }
        return finalize_plan(
            caps, shape, tc_shader_path::AMD_WMMA_BF16,
            16u, 16u, 16u, 128u, 128u, 32u, 8u, true,
            "amd_wmma_bf16");
    }
    if (has_int8_op) {
        if (!is_int8_pair(shape.a_dtype, shape.b_dtype)) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "amd_int8_dtype_pair_unsupported");
        }
        if (!caps.has_int8_coopmat) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "amd_wmma_requires_int8_coopmat");
        }
        return finalize_plan(
            caps, shape, tc_shader_path::KHR_COOPMAT_I8,
            16u, 16u, 16u, 128u, 128u, 32u, 8u, true,
            "amd_wmma_i8");
    }
    if (!is_f16_or_quant_pair(shape.a_dtype, shape.b_dtype)) {
        return make_reject(tc_status::UNSUPPORTED_EXTENSION, "amd_dtype_pair_unsupported");
    }
    return finalize_plan(
        caps, shape, tc_shader_path::AMD_WMMA_F16,
        16u, 16u, 16u, 128u, 128u, 32u, 8u, shape.acc_f32,
        "amd_wmma_f16");
}

inline tc_tile_plan select_intel(const tc_device_caps & caps, const tc_matmul_shape & shape) {
    if (!caps.has_khr_coopmat) {
        return make_reject(tc_status::UNSUPPORTED_EXTENSION, "intel_dpas_requires_khr_coopmat");
    }
    if (caps.subgroup_size != 16u && caps.subgroup_size != 32u) {
        return make_reject(tc_status::ALIGNMENT_MISMATCH, "intel_dpas_requires_sg16_or_sg32");
    }

    const uint32_t tm = (caps.subgroup_size == 16u) ? 8u : 16u;
    const uint32_t bm = (caps.subgroup_size == 16u) ? 64u : 128u;
    const uint32_t bn = 64u;
    const uint32_t bk = 32u;

    const bool has_fp4_op  = (shape.a_dtype == tc_op_dtype::FP4_E2M1 || shape.b_dtype == tc_op_dtype::FP4_E2M1);
    const bool has_fp8_op  = (shape.a_dtype == tc_op_dtype::FP8_E4M3 || shape.b_dtype == tc_op_dtype::FP8_E4M3);
    const bool has_int8_op = (shape.a_dtype == tc_op_dtype::INT8 || shape.b_dtype == tc_op_dtype::INT8);
    const bool has_bf16_op = (shape.a_dtype == tc_op_dtype::BF16 || shape.b_dtype == tc_op_dtype::BF16);

    if (has_fp4_op || has_fp8_op) {
        return make_reject(tc_status::UNSUPPORTED_EXTENSION, "intel_dpas_fp8_fp4_unsupported");
    }
    if (has_int8_op) {
        if (caps.arch != tc_arch_gen::INTEL_XE2) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "intel_xe_hpg_int8_unsupported");
        }
        if (!is_int8_pair(shape.a_dtype, shape.b_dtype)) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "intel_int8_dtype_pair_unsupported");
        }
        if (!caps.has_int8_coopmat) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "intel_xe2_int8_requires_int8_coopmat");
        }
        return finalize_plan(
            caps, shape, tc_shader_path::INTEL_DPAS_INT8,
            tm, 16u, 32u, bm, bn, bk, 8u, true,
            (caps.subgroup_size == 16u) ? "intel_xe2_dpas_int8_sg16" : "intel_xe2_dpas_int8_sg32");
    }
    if (has_bf16_op) {
        if (caps.arch != tc_arch_gen::INTEL_XE2) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "intel_xe_hpg_bf16_unsupported");
        }
        if (!is_bf16_pair(shape.a_dtype, shape.b_dtype)) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "intel_bf16_dtype_pair_unsupported");
        }
        if (!caps.has_bf16_coopmat) {
            return make_reject(tc_status::UNSUPPORTED_EXTENSION, "intel_xe2_bf16_requires_bf16_coopmat");
        }
        return finalize_plan(
            caps, shape, tc_shader_path::INTEL_DPAS_F16,
            tm, 16u, 16u, bm, bn, bk, 8u, true,
            (caps.subgroup_size == 16u) ? "intel_xe2_dpas_bf16_sg16" : "intel_xe2_dpas_bf16_sg32");
    }
    if (!is_f16_or_quant_pair(shape.a_dtype, shape.b_dtype)) {
        return make_reject(tc_status::UNSUPPORTED_EXTENSION, "intel_dtype_pair_unsupported");
    }
    return finalize_plan(
        caps, shape, tc_shader_path::INTEL_DPAS_F16,
        tm, 16u, 16u, bm, bn, bk, 8u, shape.acc_f32,
        (caps.subgroup_size == 16u) ? "intel_dpas_f16_sg16" : "intel_dpas_f16_sg32");
}

inline tc_tile_plan select_tensor_core_path(const tc_device_caps & caps, const tc_matmul_shape & shape) {
    const char * err = nullptr;
    if (!validate_inputs(caps, shape, err)) {
        return make_reject(tc_status::INVALID_ARGUMENT, err);
    }

    if (shape.n == 1) {
        return make_scalar_ok("decode_matvec_uses_mmv");
    }

    // Enforce the AGX 0x6f BF16 ban even when arch is UNKNOWN.
    if (caps.vendor == tc_vendor::APPLE_AGX &&
        (shape.a_dtype == tc_op_dtype::BF16 || shape.b_dtype == tc_op_dtype::BF16)) {
        return make_reject(tc_status::FALSIFIED_GUARD_REJECTED, "agx_bf16_mul_mat_l_falsified");
    }

    if (caps.vendor == tc_vendor::UNKNOWN || caps.arch == tc_arch_gen::UNKNOWN) {
        return make_scalar_ok("unknown_vendor_or_arch_scalar_fallback");
    }

    switch (caps.vendor) {
        case tc_vendor::APPLE_AGX:
            return select_agx(caps, shape);
        case tc_vendor::NVIDIA:
            return select_nvidia(caps, shape);
        case tc_vendor::AMD:
            return select_amd(caps, shape);
        case tc_vendor::INTEL:
            return select_intel(caps, shape);
        case tc_vendor::UNKNOWN:
            return make_scalar_ok("unknown_vendor_or_arch_scalar_fallback");
    }
    return make_reject(tc_status::INVALID_ARGUMENT, "invalid_vendor");
}

inline bool verify_tile_plan_invariants(
    const tc_device_caps &  caps,
    const tc_matmul_shape & shape,
    const tc_tile_plan &    plan) {
    if (!is_valid_shader_path(plan.path)) {
        return false;
    }
    if (plan.reason == nullptr || plan.reason[0] == '\0') {
        return false;
    }

    if (plan.status != tc_status::OK) {
        if (plan.path != tc_shader_path::SCALAR_FALLBACK) {
            return false;
        }
        if (plan.tm != 0u || plan.tn != 0u || plan.tk != 0u ||
            plan.bm != 0u || plan.bn != 0u || plan.bk != 0u ||
            plan.num_warps != 0u) {
            return false;
        }
        const char * err = nullptr;
        const bool inputs_ok = validate_inputs(caps, shape, err);
        if (plan.status == tc_status::SHMEM_EXCEEDED && inputs_ok) {
            if (plan.est_shmem_bytes <= effective_max_shmem_bytes(caps)) {
                return false;
            }
        }
        if (plan.status == tc_status::FALSIFIED_GUARD_REJECTED) {
            const bool agx_bf16 = (caps.vendor == tc_vendor::APPLE_AGX) &&
                                  (shape.a_dtype == tc_op_dtype::BF16 || shape.b_dtype == tc_op_dtype::BF16);
            if (!agx_bf16) {
                return false;
            }
        }
        return true;
    }

    const char * err = nullptr;
    if (!validate_inputs(caps, shape, err)) {
        return false;
    }

    // AGX 0x6f BF16 ban must hold for all non-decode shapes.
    if (caps.vendor == tc_vendor::APPLE_AGX && shape.n > 1 &&
        (shape.a_dtype == tc_op_dtype::BF16 || shape.b_dtype == tc_op_dtype::BF16)) {
        return false;
    }

    if (plan.path == tc_shader_path::SCALAR_FALLBACK) {
        if (plan.tm != 0u || plan.tn != 0u || plan.tk != 0u ||
            plan.bm != 0u || plan.bn != 0u || plan.bk != 0u ||
            plan.num_warps != 0u || plan.est_shmem_bytes != 0u) {
            return false;
        }
        return shape.n == 1 ||
               caps.vendor == tc_vendor::UNKNOWN ||
               caps.arch == tc_arch_gen::UNKNOWN ||
               (caps.vendor == tc_vendor::AMD && caps.arch == tc_arch_gen::AMD_RDNA2);
    }

    // Non-scalar tensor-core path invariants.
    if (shape.n <= 1) {
        return false;
    }
    if (plan.tm == 0u || plan.tn == 0u || plan.tk == 0u ||
        plan.bm == 0u || plan.bn == 0u || plan.bk == 0u ||
        plan.num_warps == 0u) {
        return false;
    }
    if ((plan.bm % plan.tm) != 0u || (plan.bn % plan.tn) != 0u || (plan.bk % plan.tk) != 0u) {
        return false;
    }
    uint64_t wg_threads = 0u;
    if (!checked_mul_u64(plan.num_warps, caps.subgroup_size, wg_threads) || wg_threads > kMaxThreadsPerWg) {
        return false;
    }
    if ((shape.k % static_cast<int64_t>(plan.tk)) != 0) {
        return false;
    }

    uint32_t expected_shmem = 0u;
    if (!estimate_shmem_bytes(
            plan.path, shape.a_dtype, shape.b_dtype,
            plan.tm, plan.tn, plan.bm, plan.bn, plan.bk,
            plan.num_warps, plan.requires_f32_acc, expected_shmem)) {
        return false;
    }
    if (plan.est_shmem_bytes != expected_shmem) {
        return false;
    }
    if (plan.est_shmem_bytes > effective_max_shmem_bytes(caps)) {
        return false;
    }

    switch (plan.path) {
        case tc_shader_path::AGX_0X6F_F16:
            if (caps.vendor != tc_vendor::APPLE_AGX) {
                return false;
            }
            if (caps.arch != tc_arch_gen::AGX_G13_G14 && caps.arch != tc_arch_gen::AGX_G15_G16) {
                return false;
            }
            if (!(caps.has_khr_coopmat && caps.hk_enable_coopmat_optin)) {
                return false;
            }
            if (caps.subgroup_size != 32u || plan.est_shmem_bytes > kAgxMaxShmem) {
                return false;
            }
            if (!is_f16_or_quant_pair(shape.a_dtype, shape.b_dtype)) {
                return false;
            }
            if (plan.tm != 8u || plan.tn != 8u || plan.tk != 8u || plan.bm != 128u) {
                return false;
            }
            if (shape.is_moe_id) {
                return plan.bn == 64u && plan.bk == 32u && plan.num_warps == 8u;
            }
            return plan.bn == 128u && plan.num_warps == 16u &&
                   plan.bk == (shape.acc_f32 ? 32u : 64u);

        case tc_shader_path::NV_COOPMAT2_FP4:
            return caps.vendor == tc_vendor::NVIDIA &&
                   caps.arch == tc_arch_gen::NV_BLACKWELL &&
                   caps.has_nv_coopmat2 && caps.has_fp4 &&
                   caps.subgroup_size == 32u &&
                   is_fp4_pair(shape.a_dtype, shape.b_dtype) &&
                   plan.requires_f32_acc;

        case tc_shader_path::NV_COOPMAT2_FP8:
            return caps.vendor == tc_vendor::NVIDIA &&
                   (caps.arch == tc_arch_gen::NV_ADA || caps.arch == tc_arch_gen::NV_BLACKWELL) &&
                   caps.has_nv_coopmat2 && caps.has_khr_float8 &&
                   caps.subgroup_size == 32u &&
                   is_fp8_pair(shape.a_dtype, shape.b_dtype) &&
                   plan.requires_f32_acc;

        case tc_shader_path::KHR_COOPMAT_FP8:
            return caps.vendor == tc_vendor::NVIDIA &&
                   (caps.arch == tc_arch_gen::NV_ADA || caps.arch == tc_arch_gen::NV_BLACKWELL) &&
                   caps.has_khr_coopmat && caps.has_khr_float8 &&
                   caps.subgroup_size == 32u &&
                   is_fp8_pair(shape.a_dtype, shape.b_dtype) &&
                   plan.requires_f32_acc;

        case tc_shader_path::NV_COOPMAT2_F16:
            if (caps.vendor != tc_vendor::NVIDIA ||
                (caps.arch != tc_arch_gen::NV_ADA && caps.arch != tc_arch_gen::NV_BLACKWELL) ||
                !caps.has_nv_coopmat2 || caps.subgroup_size != 32u) {
                return false;
            }
            if (is_bf16_pair(shape.a_dtype, shape.b_dtype)) {
                return caps.has_bf16_coopmat && plan.requires_f32_acc;
            }
            return is_f16_or_quant_pair(shape.a_dtype, shape.b_dtype);

        case tc_shader_path::KHR_COOPMAT_F16:
            if (caps.vendor != tc_vendor::NVIDIA || !caps.has_khr_coopmat || caps.subgroup_size != 32u) {
                return false;
            }
            if (is_bf16_pair(shape.a_dtype, shape.b_dtype)) {
                return caps.arch != tc_arch_gen::NV_TURING && caps.has_bf16_coopmat && plan.requires_f32_acc;
            }
            return is_f16_or_quant_pair(shape.a_dtype, shape.b_dtype);

        case tc_shader_path::KHR_COOPMAT_I8:
            if (!caps.has_khr_coopmat || !caps.has_int8_coopmat || caps.subgroup_size != 32u ||
                !is_int8_pair(shape.a_dtype, shape.b_dtype) || !plan.requires_f32_acc) {
                return false;
            }
            return caps.vendor == tc_vendor::NVIDIA ||
                   (caps.vendor == tc_vendor::AMD &&
                    (caps.arch == tc_arch_gen::AMD_RDNA3 || caps.arch == tc_arch_gen::AMD_RDNA4));

        case tc_shader_path::AMD_WMMA_F16:
            return caps.vendor == tc_vendor::AMD &&
                   (caps.arch == tc_arch_gen::AMD_RDNA3 || caps.arch == tc_arch_gen::AMD_RDNA4) &&
                   caps.has_khr_coopmat && caps.subgroup_size == 32u &&
                   plan.tm == 16u && plan.tn == 16u && plan.tk == 16u &&
                   is_f16_or_quant_pair(shape.a_dtype, shape.b_dtype);

        case tc_shader_path::AMD_WMMA_BF16:
            return caps.vendor == tc_vendor::AMD &&
                   (caps.arch == tc_arch_gen::AMD_RDNA3 || caps.arch == tc_arch_gen::AMD_RDNA4) &&
                   caps.has_khr_coopmat && caps.has_bf16_coopmat && caps.subgroup_size == 32u &&
                   plan.tm == 16u && plan.tn == 16u && plan.tk == 16u &&
                   is_bf16_pair(shape.a_dtype, shape.b_dtype) && plan.requires_f32_acc;

        case tc_shader_path::AMD_WMMA_FP8:
            return caps.vendor == tc_vendor::AMD &&
                   caps.arch == tc_arch_gen::AMD_RDNA4 &&
                   caps.has_khr_coopmat && caps.has_khr_float8 && caps.subgroup_size == 32u &&
                   plan.tm == 16u && plan.tn == 16u && plan.tk == 16u &&
                   is_fp8_pair(shape.a_dtype, shape.b_dtype) && plan.requires_f32_acc;

        case tc_shader_path::INTEL_DPAS_F16:
            if (caps.vendor != tc_vendor::INTEL ||
                (caps.arch != tc_arch_gen::INTEL_XE_HPG && caps.arch != tc_arch_gen::INTEL_XE2) ||
                !caps.has_khr_coopmat) {
                return false;
            }
            if (!((caps.subgroup_size == 16u && plan.tm == 8u) ||
                  (caps.subgroup_size == 32u && plan.tm == 16u))) {
                return false;
            }
            if (plan.tn != 16u || plan.tk != 16u) {
                return false;
            }
            if (is_bf16_pair(shape.a_dtype, shape.b_dtype)) {
                return caps.arch == tc_arch_gen::INTEL_XE2 && caps.has_bf16_coopmat && plan.requires_f32_acc;
            }
            return is_f16_or_quant_pair(shape.a_dtype, shape.b_dtype);

        case tc_shader_path::INTEL_DPAS_INT8:
            return caps.vendor == tc_vendor::INTEL &&
                   caps.arch == tc_arch_gen::INTEL_XE2 &&
                   caps.has_khr_coopmat && caps.has_int8_coopmat &&
                   ((caps.subgroup_size == 16u && plan.tm == 8u) ||
                    (caps.subgroup_size == 32u && plan.tm == 16u)) &&
                   plan.tn == 16u && plan.tk == 32u &&
                   is_int8_pair(shape.a_dtype, shape.b_dtype) && plan.requires_f32_acc;

        case tc_shader_path::SCALAR_FALLBACK:
            return false;
    }
    return false;
}

struct tc_tile_candidate {
    uint32_t wg_m         = 0u;
    uint32_t wg_n         = 0u;
    uint32_t align        = 0u;
    uint32_t narrow_n_max = 0u;
    bool     has_pipeline = false;
};

struct tc_tile_override_result {
    uint32_t       idx              = 0u;
    bool           overridden       = false;
    bool           enforce_fallback = false;
    tc_status      status           = tc_status::OK;
    tc_shader_path path             = tc_shader_path::SCALAR_FALLBACK;
    uint32_t       plan_bm          = 0u;
    uint32_t       plan_bn          = 0u;
    uint32_t       plan_bk          = 0u;
    const char *   reason           = "";
};

inline tc_tile_override_result select_pipeline_tier_from_plan(
    const tc_device_caps &    caps,
    const tc_matmul_shape &   shape,
    const tc_tile_candidate * candidates,
    uint32_t                  candidate_count,
    uint32_t                  default_idx) noexcept {
    tc_tile_override_result res {};
    if (candidates == nullptr || candidate_count == 0u) {
        res.idx    = default_idx;
        res.status = tc_status::INVALID_ARGUMENT;
        res.reason = "no_candidates";
        return res;
    }
    if (default_idx >= candidate_count) {
        default_idx = candidate_count - 1u;
    }
    res.idx = default_idx;

    const tc_tile_plan plan = select_tensor_core_path(caps, shape);
    const bool inv_ok = verify_tile_plan_invariants(caps, shape, plan);
    res.status  = plan.status;
    res.path    = plan.path;
    res.plan_bm = plan.bm;
    res.plan_bn = plan.bn;
    res.plan_bk = plan.bk;
    res.reason  = plan.reason;

    if (!inv_ok) {
        res.path             = tc_shader_path::SCALAR_FALLBACK;
        res.enforce_fallback = true;
        res.reason           = "invariant_check_failed";
        return res;
    }

    const bool is_agx_bf16 = (caps.vendor == tc_vendor::APPLE_AGX) &&
                             (shape.a_dtype == tc_op_dtype::BF16 || shape.b_dtype == tc_op_dtype::BF16);

    if (plan.status == tc_status::FALSIFIED_GUARD_REJECTED) {
        res.enforce_fallback = true;
        if (is_agx_bf16 && candidates[default_idx].wg_m >= 128u && candidates[default_idx].wg_n >= 128u) {
            uint32_t best_idx  = candidate_count;
            uint64_t best_area = 0u;
            for (uint32_t i = 0u; i < candidate_count; ++i) {
                const tc_tile_candidate & c = candidates[i];
                if (!c.has_pipeline || c.wg_m == 0u || c.wg_n == 0u) {
                    continue;
                }
                if (c.narrow_n_max != 0u && shape.n > static_cast<int64_t>(c.narrow_n_max)) {
                    continue;
                }
                if (c.wg_m >= 128u && c.wg_n >= 128u) {
                    continue;
                }
                const uint64_t area = static_cast<uint64_t>(c.wg_m) * static_cast<uint64_t>(c.wg_n);
                if (best_idx == candidate_count || area > best_area) {
                    best_idx  = i;
                    best_area = area;
                }
            }
            if (best_idx < candidate_count) {
                res.idx        = best_idx;
                res.overridden = (best_idx != default_idx);
            }
        }
        return res;
    }

    if (plan.status != tc_status::OK) {
        if (plan.status == tc_status::SHMEM_EXCEEDED || plan.status == tc_status::ALIGNMENT_MISMATCH) {
            res.enforce_fallback = true;
        }
        return res;
    }

    if (plan.path == tc_shader_path::SCALAR_FALLBACK) {
        res.enforce_fallback = true;
        return res;
    }

    // Preserve compiled narrow-N tiles for small batch widths.
    if (candidates[default_idx].narrow_n_max != 0u &&
        shape.n <= static_cast<int64_t>(candidates[default_idx].narrow_n_max)) {
        return res;
    }

    for (uint32_t i = 0u; i < candidate_count; ++i) {
        const tc_tile_candidate & c = candidates[i];
        if (!c.has_pipeline || c.wg_m == 0u || c.wg_n == 0u) {
            continue;
        }
        if (c.narrow_n_max != 0u && shape.n > static_cast<int64_t>(c.narrow_n_max)) {
            continue;
        }
        if (is_agx_bf16 && c.wg_m >= 128u && c.wg_n >= 128u) {
            continue;
        }
        if (c.wg_m == plan.bm && c.wg_n == plan.bn) {
            res.idx        = i;
            res.overridden = (i != default_idx);
            return res;
        }
    }

    res.reason = "no_matching_compiled_tile";
    return res;
}

} // namespace ggml_vk_tc
