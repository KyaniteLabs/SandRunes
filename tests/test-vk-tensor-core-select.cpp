#include "../ggml/src/ggml-vulkan/ggml-vulkan-tensor-core-select.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

namespace {

using namespace ggml_vk_tc;

struct test_state {
    int checks   = 0;
    int failures = 0;
};

void check_impl(test_state & st, bool cond, const char * expr, int line) {
    st.checks++;
    if (!cond) {
        st.failures++;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(cond) check_impl(st, (cond), #cond, __LINE__)

tc_device_caps make_agx(tc_arch_gen arch = tc_arch_gen::AGX_G13_G14) {
    tc_device_caps c{};
    c.vendor                  = tc_vendor::APPLE_AGX;
    c.arch                    = arch;
    c.has_khr_coopmat         = true;
    c.has_bf16_coopmat        = true;
    c.has_int8_coopmat        = false;
    c.subgroup_size           = 32u;
    c.max_shmem_bytes         = 32768u;
    c.driver_major            = 27u;
    c.driver_minor            = 0u;
    c.hk_enable_coopmat_optin = true;
    return c;
}

tc_device_caps make_nvidia(tc_arch_gen arch) {
    tc_device_caps c{};
    c.vendor           = tc_vendor::NVIDIA;
    c.arch             = arch;
    c.has_khr_coopmat  = true;
    c.has_nv_coopmat2  = (arch == tc_arch_gen::NV_ADA || arch == tc_arch_gen::NV_BLACKWELL);
    c.has_khr_float8   = (arch == tc_arch_gen::NV_ADA || arch == tc_arch_gen::NV_BLACKWELL);
    c.has_fp4          = (arch == tc_arch_gen::NV_BLACKWELL);
    c.has_bf16_coopmat = (arch != tc_arch_gen::NV_TURING);
    c.has_int8_coopmat = true;
    c.subgroup_size    = 32u;
    c.max_shmem_bytes  = 49152u;
    c.driver_major     = 570u;
    c.driver_minor     = 0u;
    return c;
}

tc_device_caps make_amd(tc_arch_gen arch) {
    tc_device_caps c{};
    c.vendor           = tc_vendor::AMD;
    c.arch             = arch;
    c.has_khr_coopmat  = (arch != tc_arch_gen::AMD_RDNA2);
    c.has_khr_float8   = (arch == tc_arch_gen::AMD_RDNA4);
    c.has_bf16_coopmat = (arch != tc_arch_gen::AMD_RDNA2);
    c.has_int8_coopmat = (arch != tc_arch_gen::AMD_RDNA2);
    c.subgroup_size    = 32u;
    c.max_shmem_bytes  = 65536u;
    c.driver_major     = 25u;
    c.driver_minor     = 2u;
    return c;
}

tc_device_caps make_intel(tc_arch_gen arch, uint32_t sg = 16u) {
    tc_device_caps c{};
    c.vendor           = tc_vendor::INTEL;
    c.arch             = arch;
    c.has_khr_coopmat  = true;
    c.has_bf16_coopmat = (arch == tc_arch_gen::INTEL_XE2);
    c.has_int8_coopmat = (arch == tc_arch_gen::INTEL_XE2);
    c.subgroup_size    = sg;
    c.max_shmem_bytes  = 65536u;
    c.driver_major     = 25u;
    c.driver_minor     = 1u;
    return c;
}

tc_matmul_shape make_shape(
    int64_t     m,
    int64_t     n,
    int64_t     k,
    tc_op_dtype a = tc_op_dtype::F16,
    tc_op_dtype b = tc_op_dtype::F16,
    bool        acc_f32   = false,
    bool        is_moe_id = false) {
    tc_matmul_shape s{};
    s.m         = m;
    s.n         = n;
    s.k         = k;
    s.a_dtype   = a;
    s.b_dtype   = b;
    s.acc_f32   = acc_f32;
    s.is_moe_id = is_moe_id;
    return s;
}

void test_apple_agx(test_state & st) {
    // G13/G14 dense f16acc: 128x128 BK=64, 16-warp, exact 32.0 KiB
    const tc_device_caps g13 = make_agx(tc_arch_gen::AGX_G13_G14);
    const tc_tile_plan p_dense_f16 = select_tensor_core_path(g13, make_shape(4096, 512, 4096, tc_op_dtype::Q4_K, tc_op_dtype::F16, false, false));
    CHECK(p_dense_f16.status == tc_status::OK);
    CHECK(p_dense_f16.path == tc_shader_path::AGX_0X6F_F16);
    CHECK(p_dense_f16.tm == 8u && p_dense_f16.tn == 8u && p_dense_f16.tk == 8u);
    CHECK(p_dense_f16.bm == 128u && p_dense_f16.bn == 128u && p_dense_f16.bk == 64u);
    CHECK(p_dense_f16.num_warps == 16u);
    CHECK(p_dense_f16.est_shmem_bytes == 32768u);
    CHECK(!p_dense_f16.requires_f32_acc);
    CHECK(verify_tile_plan_invariants(g13, make_shape(4096, 512, 4096, tc_op_dtype::Q4_K, tc_op_dtype::F16, false, false), p_dense_f16));

    // G15/G16 dense f32acc clamps BK=32 and fits under 32 KiB
    const tc_device_caps g15 = make_agx(tc_arch_gen::AGX_G15_G16);
    const tc_matmul_shape s_f32 = make_shape(4096, 256, 4096, tc_op_dtype::Q8_0, tc_op_dtype::F16, true, false);
    const tc_tile_plan p_dense_f32 = select_tensor_core_path(g15, s_f32);
    CHECK(p_dense_f32.status == tc_status::OK);
    CHECK(p_dense_f32.path == tc_shader_path::AGX_0X6F_F16);
    CHECK(p_dense_f32.bk == 32u);
    CHECK(p_dense_f32.num_warps == 16u);
    CHECK(p_dense_f32.est_shmem_bytes == 20480u);
    CHECK(p_dense_f32.requires_f32_acc);
    CHECK(verify_tile_plan_invariants(g15, s_f32, p_dense_f32));

    // MoE id: 128x64 BK=32, 8-warp
    const tc_matmul_shape s_moe = make_shape(1792, 128, 2048, tc_op_dtype::F16, tc_op_dtype::F16, false, true);
    const tc_tile_plan p_moe = select_tensor_core_path(g13, s_moe);
    CHECK(p_moe.status == tc_status::OK);
    CHECK(p_moe.path == tc_shader_path::AGX_0X6F_F16);
    CHECK(p_moe.bm == 128u && p_moe.bn == 64u && p_moe.bk == 32u && p_moe.num_warps == 8u);
    CHECK(p_moe.est_shmem_bytes == 12288u);
    CHECK(verify_tile_plan_invariants(g13, s_moe, p_moe));

    // Falsified BF16 ban (A, B, and even when arch is UNKNOWN)
    const tc_matmul_shape s_bf16_a = make_shape(2048, 64, 2048, tc_op_dtype::BF16, tc_op_dtype::F16);
    const tc_tile_plan p_bf16_a = select_tensor_core_path(g13, s_bf16_a);
    CHECK(p_bf16_a.status == tc_status::FALSIFIED_GUARD_REJECTED);
    CHECK(p_bf16_a.path == tc_shader_path::SCALAR_FALLBACK);
    CHECK(verify_tile_plan_invariants(g13, s_bf16_a, p_bf16_a));

    const tc_matmul_shape s_bf16_b = make_shape(2048, 64, 2048, tc_op_dtype::F16, tc_op_dtype::BF16);
    const tc_tile_plan p_bf16_b = select_tensor_core_path(g15, s_bf16_b);
    CHECK(p_bf16_b.status == tc_status::FALSIFIED_GUARD_REJECTED);
    CHECK(p_bf16_b.path == tc_shader_path::SCALAR_FALLBACK);
    CHECK(verify_tile_plan_invariants(g15, s_bf16_b, p_bf16_b));

    tc_device_caps agx_unk = g13;
    agx_unk.arch = tc_arch_gen::UNKNOWN;
    const tc_tile_plan p_bf16_unk = select_tensor_core_path(agx_unk, s_bf16_a);
    CHECK(p_bf16_unk.status == tc_status::FALSIFIED_GUARD_REJECTED);
    CHECK(p_bf16_unk.path == tc_shader_path::SCALAR_FALLBACK);
    CHECK(verify_tile_plan_invariants(agx_unk, s_bf16_a, p_bf16_unk));

    // MoE id with f32acc: 128x64 BK=32, 8-warp, unaliased 2048 B stage -> 14336 B
    const tc_matmul_shape s_moe_f32 = make_shape(1792, 128, 2048, tc_op_dtype::F16, tc_op_dtype::F16, true, true);
    const tc_tile_plan p_moe_f32 = select_tensor_core_path(g13, s_moe_f32);
    CHECK(p_moe_f32.status == tc_status::OK);
    CHECK(p_moe_f32.path == tc_shader_path::AGX_0X6F_F16);
    CHECK(p_moe_f32.est_shmem_bytes == 14336u);
    CHECK(p_moe_f32.requires_f32_acc);
    CHECK(verify_tile_plan_invariants(g13, s_moe_f32, p_moe_f32));

    // Opt-in gate required
    tc_device_caps no_optin = g13;
    no_optin.hk_enable_coopmat_optin = false;
    const tc_tile_plan p_no_optin = select_tensor_core_path(no_optin, s_moe);
    CHECK(p_no_optin.status == tc_status::UNSUPPORTED_EXTENSION);
    CHECK(p_no_optin.path == tc_shader_path::SCALAR_FALLBACK);
    CHECK(verify_tile_plan_invariants(no_optin, s_moe, p_no_optin));

    // Effective shmem cap is clamped at 32768 even when device advertises larger shmem
    tc_device_caps big_shmem = g13;
    big_shmem.max_shmem_bytes = 65536u;
    CHECK(effective_max_shmem_bytes(big_shmem) == 32768u);

    // Unsupported FP8/FP4 on AGX
    const tc_matmul_shape s_fp8 = make_shape(1024, 64, 1024, tc_op_dtype::FP8_E4M3, tc_op_dtype::FP8_E4M3);
    const tc_tile_plan p_fp8 = select_tensor_core_path(g13, s_fp8);
    CHECK(p_fp8.status == tc_status::UNSUPPORTED_EXTENSION);
    CHECK(verify_tile_plan_invariants(g13, s_fp8, p_fp8));
}

void test_nvidia(test_state & st) {
    // Blackwell: FP4, FP8, F16 via coopmat2
    const tc_device_caps bw = make_nvidia(tc_arch_gen::NV_BLACKWELL);
    const tc_matmul_shape s_fp4 = make_shape(4096, 512, 4096, tc_op_dtype::FP4_E2M1, tc_op_dtype::FP4_E2M1);
    const tc_tile_plan p_bw_fp4 = select_tensor_core_path(bw, s_fp4);
    CHECK(p_bw_fp4.status == tc_status::OK);
    CHECK(p_bw_fp4.path == tc_shader_path::NV_COOPMAT2_FP4);
    CHECK(p_bw_fp4.requires_f32_acc);
    CHECK(verify_tile_plan_invariants(bw, s_fp4, p_bw_fp4));

    const tc_matmul_shape s_fp8 = make_shape(4096, 512, 4096, tc_op_dtype::FP8_E4M3, tc_op_dtype::FP8_E4M3);
    const tc_tile_plan p_bw_fp8 = select_tensor_core_path(bw, s_fp8);
    CHECK(p_bw_fp8.status == tc_status::OK);
    CHECK(p_bw_fp8.path == tc_shader_path::NV_COOPMAT2_FP8);
    CHECK(verify_tile_plan_invariants(bw, s_fp8, p_bw_fp8));

    const tc_matmul_shape s_f16 = make_shape(4096, 512, 4096, tc_op_dtype::F16, tc_op_dtype::F16);
    const tc_tile_plan p_bw_f16 = select_tensor_core_path(bw, s_f16);
    CHECK(p_bw_f16.status == tc_status::OK);
    CHECK(p_bw_f16.path == tc_shader_path::NV_COOPMAT2_F16);
    CHECK(verify_tile_plan_invariants(bw, s_f16, p_bw_f16));

    // Ada: FP8 (coopmat2 and KHR fallback) & F16 ok; FP4 rejected
    const tc_device_caps ada = make_nvidia(tc_arch_gen::NV_ADA);
    const tc_tile_plan p_ada_fp8 = select_tensor_core_path(ada, s_fp8);
    CHECK(p_ada_fp8.status == tc_status::OK);
    CHECK(p_ada_fp8.path == tc_shader_path::NV_COOPMAT2_FP8);
    CHECK(verify_tile_plan_invariants(ada, s_fp8, p_ada_fp8));

    tc_device_caps ada_khr_only = ada;
    ada_khr_only.has_nv_coopmat2 = false;
    const tc_tile_plan p_ada_khr_fp8 = select_tensor_core_path(ada_khr_only, s_fp8);
    CHECK(p_ada_khr_fp8.status == tc_status::OK);
    CHECK(p_ada_khr_fp8.path == tc_shader_path::KHR_COOPMAT_FP8);
    CHECK(verify_tile_plan_invariants(ada_khr_only, s_fp8, p_ada_khr_fp8));

    const tc_tile_plan p_ada_f16 = select_tensor_core_path(ada, s_f16);
    CHECK(p_ada_f16.status == tc_status::OK);
    CHECK(p_ada_f16.path == tc_shader_path::NV_COOPMAT2_F16);
    CHECK(verify_tile_plan_invariants(ada, s_f16, p_ada_f16));

    const tc_tile_plan p_ada_fp4 = select_tensor_core_path(ada, s_fp4);
    CHECK(p_ada_fp4.status == tc_status::UNSUPPORTED_EXTENSION);
    CHECK(p_ada_fp4.path == tc_shader_path::SCALAR_FALLBACK);
    CHECK(verify_tile_plan_invariants(ada, s_fp4, p_ada_fp4));

    // Ampere & Turing: KHR F16 / I8 ok; FP8 / FP4 rejected
    const tc_matmul_shape s_i8 = make_shape(4096, 256, 4096, tc_op_dtype::INT8, tc_op_dtype::INT8);
    for (tc_arch_gen arch : { tc_arch_gen::NV_AMPERE, tc_arch_gen::NV_TURING }) {
        const tc_device_caps dev = make_nvidia(arch);
        const tc_tile_plan p_f16 = select_tensor_core_path(dev, s_f16);
        CHECK(p_f16.status == tc_status::OK);
        CHECK(p_f16.path == tc_shader_path::KHR_COOPMAT_F16);
        CHECK(verify_tile_plan_invariants(dev, s_f16, p_f16));

        const tc_tile_plan p_i8 = select_tensor_core_path(dev, s_i8);
        CHECK(p_i8.status == tc_status::OK);
        CHECK(p_i8.path == tc_shader_path::KHR_COOPMAT_I8);
        CHECK(verify_tile_plan_invariants(dev, s_i8, p_i8));

        const tc_tile_plan p_fp8 = select_tensor_core_path(dev, s_fp8);
        CHECK(p_fp8.status == tc_status::UNSUPPORTED_EXTENSION);
        CHECK(verify_tile_plan_invariants(dev, s_fp8, p_fp8));

        const tc_tile_plan p_fp4 = select_tensor_core_path(dev, s_fp4);
        CHECK(p_fp4.status == tc_status::UNSUPPORTED_EXTENSION);
        CHECK(verify_tile_plan_invariants(dev, s_fp4, p_fp4));
    }

    // Turing rejects BF16; Ampere supports BF16 with has_bf16_coopmat
    const tc_matmul_shape s_bf16 = make_shape(2048, 128, 2048, tc_op_dtype::BF16, tc_op_dtype::BF16);
    CHECK(select_tensor_core_path(make_nvidia(tc_arch_gen::NV_TURING), s_bf16).status == tc_status::UNSUPPORTED_EXTENSION);
    const tc_tile_plan p_amp_bf16 = select_tensor_core_path(make_nvidia(tc_arch_gen::NV_AMPERE), s_bf16);
    CHECK(p_amp_bf16.status == tc_status::OK);
    CHECK(p_amp_bf16.path == tc_shader_path::KHR_COOPMAT_F16);
    CHECK(verify_tile_plan_invariants(make_nvidia(tc_arch_gen::NV_AMPERE), s_bf16, p_amp_bf16));
}

void test_amd(test_state & st) {
    const tc_matmul_shape s_f16  = make_shape(2048, 256, 2048, tc_op_dtype::F16, tc_op_dtype::F16);
    const tc_matmul_shape s_bf16 = make_shape(2048, 256, 2048, tc_op_dtype::BF16, tc_op_dtype::BF16);
    const tc_matmul_shape s_fp8  = make_shape(2048, 256, 2048, tc_op_dtype::FP8_E4M3, tc_op_dtype::FP8_E4M3);
    const tc_matmul_shape s_fp4  = make_shape(2048, 256, 2048, tc_op_dtype::FP4_E2M1, tc_op_dtype::FP4_E2M1);

    // RDNA4: FP8, BF16, F16 (16x16x16, wave32)
    const tc_device_caps r4 = make_amd(tc_arch_gen::AMD_RDNA4);
    const tc_tile_plan p_r4_fp8 = select_tensor_core_path(r4, s_fp8);
    CHECK(p_r4_fp8.status == tc_status::OK);
    CHECK(p_r4_fp8.path == tc_shader_path::AMD_WMMA_FP8);
    CHECK(p_r4_fp8.tm == 16u && p_r4_fp8.tn == 16u && p_r4_fp8.tk == 16u);
    CHECK(verify_tile_plan_invariants(r4, s_fp8, p_r4_fp8));

    const tc_tile_plan p_r4_bf16 = select_tensor_core_path(r4, s_bf16);
    CHECK(p_r4_bf16.status == tc_status::OK);
    CHECK(p_r4_bf16.path == tc_shader_path::AMD_WMMA_BF16);
    CHECK(verify_tile_plan_invariants(r4, s_bf16, p_r4_bf16));

    const tc_tile_plan p_r4_f16 = select_tensor_core_path(r4, s_f16);
    CHECK(p_r4_f16.status == tc_status::OK);
    CHECK(p_r4_f16.path == tc_shader_path::AMD_WMMA_F16);
    CHECK(verify_tile_plan_invariants(r4, s_f16, p_r4_f16));

    CHECK(select_tensor_core_path(r4, s_fp4).status == tc_status::UNSUPPORTED_EXTENSION);

    // RDNA4 wave64 rejected
    tc_device_caps r4_w64 = r4;
    r4_w64.subgroup_size = 64u;
    const tc_tile_plan p_r4_w64 = select_tensor_core_path(r4_w64, s_f16);
    CHECK(p_r4_w64.status == tc_status::ALIGNMENT_MISMATCH);
    CHECK(verify_tile_plan_invariants(r4_w64, s_f16, p_r4_w64));

    // RDNA3: F16 and BF16 ok; FP8 rejected
    const tc_device_caps r3 = make_amd(tc_arch_gen::AMD_RDNA3);
    CHECK(select_tensor_core_path(r3, s_f16).path == tc_shader_path::AMD_WMMA_F16);
    CHECK(select_tensor_core_path(r3, s_bf16).path == tc_shader_path::AMD_WMMA_BF16);
    CHECK(select_tensor_core_path(r3, s_fp8).status == tc_status::UNSUPPORTED_EXTENSION);

    // RDNA2: no WMMA hardware -> SCALAR_FALLBACK with OK
    const tc_device_caps r2 = make_amd(tc_arch_gen::AMD_RDNA2);
    const tc_tile_plan p_r2 = select_tensor_core_path(r2, s_f16);
    CHECK(p_r2.status == tc_status::OK);
    CHECK(p_r2.path == tc_shader_path::SCALAR_FALLBACK);
    CHECK(verify_tile_plan_invariants(r2, s_f16, p_r2));
}

void test_intel(test_state & st) {
    const tc_matmul_shape s_f16 = make_shape(2048, 256, 2048, tc_op_dtype::F16, tc_op_dtype::F16);
    const tc_matmul_shape s_i8  = make_shape(2048, 256, 2048, tc_op_dtype::INT8, tc_op_dtype::INT8);

    // Xe2 sg=16 and sg=32
    const tc_device_caps xe2_16 = make_intel(tc_arch_gen::INTEL_XE2, 16u);
    const tc_tile_plan p_xe2_f16_16 = select_tensor_core_path(xe2_16, s_f16);
    CHECK(p_xe2_f16_16.status == tc_status::OK);
    CHECK(p_xe2_f16_16.path == tc_shader_path::INTEL_DPAS_F16);
    CHECK(p_xe2_f16_16.tm == 8u && p_xe2_f16_16.tn == 16u && p_xe2_f16_16.tk == 16u);
    CHECK(verify_tile_plan_invariants(xe2_16, s_f16, p_xe2_f16_16));

    const tc_tile_plan p_xe2_i8_16 = select_tensor_core_path(xe2_16, s_i8);
    CHECK(p_xe2_i8_16.status == tc_status::OK);
    CHECK(p_xe2_i8_16.path == tc_shader_path::INTEL_DPAS_INT8);
    CHECK(p_xe2_i8_16.tm == 8u && p_xe2_i8_16.tn == 16u && p_xe2_i8_16.tk == 32u);
    CHECK(verify_tile_plan_invariants(xe2_16, s_i8, p_xe2_i8_16));

    const tc_device_caps xe2_32 = make_intel(tc_arch_gen::INTEL_XE2, 32u);
    const tc_tile_plan p_xe2_f16_32 = select_tensor_core_path(xe2_32, s_f16);
    CHECK(p_xe2_f16_32.status == tc_status::OK);
    CHECK(p_xe2_f16_32.path == tc_shader_path::INTEL_DPAS_F16);
    CHECK(p_xe2_f16_32.tm == 16u && p_xe2_f16_32.tn == 16u && p_xe2_f16_32.tk == 16u);
    CHECK(verify_tile_plan_invariants(xe2_32, s_f16, p_xe2_f16_32));

    // Xe2 sg=8 rejected
    const tc_device_caps xe2_8 = make_intel(tc_arch_gen::INTEL_XE2, 8u);
    CHECK(select_tensor_core_path(xe2_8, s_f16).status == tc_status::ALIGNMENT_MISMATCH);

    // Xe-HPG: DPAS F16 only when has_khr_coopmat and within shmem
    const tc_device_caps xehpg = make_intel(tc_arch_gen::INTEL_XE_HPG, 16u);
    const tc_tile_plan p_xehpg = select_tensor_core_path(xehpg, s_f16);
    CHECK(p_xehpg.status == tc_status::OK);
    CHECK(p_xehpg.path == tc_shader_path::INTEL_DPAS_F16);
    CHECK(verify_tile_plan_invariants(xehpg, s_f16, p_xehpg));

    tc_device_caps xehpg_no_cm = xehpg;
    xehpg_no_cm.has_khr_coopmat = false;
    CHECK(select_tensor_core_path(xehpg_no_cm, s_f16).status == tc_status::UNSUPPORTED_EXTENSION);
    CHECK(select_tensor_core_path(xehpg, s_i8).status == tc_status::UNSUPPORTED_EXTENSION);
}

void test_guards_and_edge_cases(test_state & st) {
    // Decode matvec n == 1 fallback on all vendors
    for (const tc_device_caps & dev : {
             make_agx(tc_arch_gen::AGX_G13_G14),
             make_nvidia(tc_arch_gen::NV_BLACKWELL),
             make_amd(tc_arch_gen::AMD_RDNA4),
             make_intel(tc_arch_gen::INTEL_XE2, 16u) }) {
        const tc_matmul_shape dec = make_shape(4096, 1, 4096, tc_op_dtype::F16, tc_op_dtype::F16);
        const tc_tile_plan p = select_tensor_core_path(dev, dec);
        CHECK(p.status == tc_status::OK);
        CHECK(p.path == tc_shader_path::SCALAR_FALLBACK);
        CHECK(std::strcmp(p.reason, "decode_matvec_uses_mmv") == 0);
        CHECK(verify_tile_plan_invariants(dev, dec, p));
    }

    // Unknown vendor falls back cleanly
    tc_device_caps unk{};
    unk.vendor          = tc_vendor::UNKNOWN;
    unk.arch            = tc_arch_gen::UNKNOWN;
    unk.subgroup_size   = 32u;
    unk.max_shmem_bytes = 32768u;
    const tc_matmul_shape s = make_shape(128, 128, 128);
    const tc_tile_plan p_unk = select_tensor_core_path(unk, s);
    CHECK(p_unk.status == tc_status::OK);
    CHECK(p_unk.path == tc_shader_path::SCALAR_FALLBACK);
    CHECK(verify_tile_plan_invariants(unk, s, p_unk));

    // Shmem ceiling enforcement: AGX dense f16acc needs 32768; 16384 must fail SHMEM_EXCEEDED
    tc_device_caps agx_low_shmem = make_agx(tc_arch_gen::AGX_G13_G14);
    agx_low_shmem.max_shmem_bytes = 16384u;
    const tc_tile_plan p_agx_shmem = select_tensor_core_path(agx_low_shmem, s);
    CHECK(p_agx_shmem.status == tc_status::SHMEM_EXCEEDED);
    CHECK(p_agx_shmem.est_shmem_bytes == 32768u);
    CHECK(verify_tile_plan_invariants(agx_low_shmem, s, p_agx_shmem));

    // NVIDIA F16 needs 20480; 16384 must fail SHMEM_EXCEEDED
    tc_device_caps nv_low_shmem = make_nvidia(tc_arch_gen::NV_ADA);
    nv_low_shmem.max_shmem_bytes = 16384u;
    const tc_tile_plan p_nv_shmem = select_tensor_core_path(nv_low_shmem, s);
    CHECK(p_nv_shmem.status == tc_status::SHMEM_EXCEEDED);
    CHECK(p_nv_shmem.est_shmem_bytes > 16384u);
    CHECK(verify_tile_plan_invariants(nv_low_shmem, s, p_nv_shmem));

    // K-alignment rejection
    const tc_device_caps agx = make_agx();
    const tc_matmul_shape s_bad_k_agx = make_shape(128, 128, 100);
    CHECK(select_tensor_core_path(agx, s_bad_k_agx).status == tc_status::ALIGNMENT_MISMATCH);
    const tc_device_caps bw = make_nvidia(tc_arch_gen::NV_BLACKWELL);
    const tc_matmul_shape s_bad_k_fp4 = make_shape(128, 128, 32, tc_op_dtype::FP4_E2M1, tc_op_dtype::FP4_E2M1);
    CHECK(select_tensor_core_path(bw, s_bad_k_fp4).status == tc_status::ALIGNMENT_MISMATCH);

    // Invalid dims, invalid subgroup size, shmem below minimum, vendor/arch mismatch, overflow
    CHECK(select_tensor_core_path(agx, make_shape(0, 64, 64)).status == tc_status::INVALID_ARGUMENT);
    CHECK(select_tensor_core_path(agx, make_shape(64, -1, 64)).status == tc_status::INVALID_ARGUMENT);
    CHECK(select_tensor_core_path(agx, make_shape(64, 64, 0)).status == tc_status::INVALID_ARGUMENT);

    tc_device_caps bad_sg = agx;
    bad_sg.subgroup_size = 24u;
    CHECK(select_tensor_core_path(bad_sg, s).status == tc_status::INVALID_ARGUMENT);

    tc_device_caps bad_shmem = agx;
    bad_shmem.max_shmem_bytes = 8192u;
    CHECK(select_tensor_core_path(bad_shmem, s).status == tc_status::INVALID_ARGUMENT);

    tc_device_caps bad_pair = agx;
    bad_pair.arch = tc_arch_gen::NV_BLACKWELL;
    CHECK(select_tensor_core_path(bad_pair, s).status == tc_status::INVALID_ARGUMENT);

    const int64_t huge = std::numeric_limits<int64_t>::max() / 2;
    CHECK(select_tensor_core_path(bw, make_shape(huge, 4, 64)).status == tc_status::INVALID_ARGUMENT);
    CHECK(select_tensor_core_path(bw, make_shape(64, huge, 4)).status == tc_status::INVALID_ARGUMENT);

    // Tampered plan fails verify_tile_plan_invariants
    tc_tile_plan tampered = select_tensor_core_path(agx, s);
    CHECK(tampered.status == tc_status::OK);
    CHECK(verify_tile_plan_invariants(agx, s, tampered));
    tampered.est_shmem_bytes = 99999u;
    CHECK(!verify_tile_plan_invariants(agx, s, tampered));
}

void test_fuzz_2000(test_state & st) {
    std::mt19937_64 rng(0x54503038ULL);

    const tc_vendor vendors[] = {
        tc_vendor::UNKNOWN,
        tc_vendor::APPLE_AGX,
        tc_vendor::NVIDIA,
        tc_vendor::AMD,
        tc_vendor::INTEL,
    };
    const tc_arch_gen archs[] = {
        tc_arch_gen::UNKNOWN,
        tc_arch_gen::AGX_G13_G14,
        tc_arch_gen::AGX_G15_G16,
        tc_arch_gen::NV_TURING,
        tc_arch_gen::NV_AMPERE,
        tc_arch_gen::NV_ADA,
        tc_arch_gen::NV_BLACKWELL,
        tc_arch_gen::AMD_RDNA2,
        tc_arch_gen::AMD_RDNA3,
        tc_arch_gen::AMD_RDNA4,
        tc_arch_gen::INTEL_XE_HPG,
        tc_arch_gen::INTEL_XE2,
    };
    const tc_op_dtype dtypes[] = {
        tc_op_dtype::F16,
        tc_op_dtype::BF16,
        tc_op_dtype::INT8,
        tc_op_dtype::FP8_E4M3,
        tc_op_dtype::FP4_E2M1,
        tc_op_dtype::Q4_K,
        tc_op_dtype::Q8_0,
    };
    const tc_arch_gen known_archs[] = {
        tc_arch_gen::AGX_G13_G14,
        tc_arch_gen::AGX_G15_G16,
        tc_arch_gen::NV_TURING,
        tc_arch_gen::NV_AMPERE,
        tc_arch_gen::NV_ADA,
        tc_arch_gen::NV_BLACKWELL,
        tc_arch_gen::AMD_RDNA2,
        tc_arch_gen::AMD_RDNA3,
        tc_arch_gen::AMD_RDNA4,
        tc_arch_gen::INTEL_XE_HPG,
        tc_arch_gen::INTEL_XE2,
    };
    const tc_vendor arch_vendors[] = {
        tc_vendor::APPLE_AGX,
        tc_vendor::APPLE_AGX,
        tc_vendor::NVIDIA,
        tc_vendor::NVIDIA,
        tc_vendor::NVIDIA,
        tc_vendor::NVIDIA,
        tc_vendor::AMD,
        tc_vendor::AMD,
        tc_vendor::AMD,
        tc_vendor::INTEL,
        tc_vendor::INTEL,
    };
    const uint32_t sgs[]    = { 0u, 8u, 16u, 24u, 32u, 64u, 128u };
    const uint32_t shmems[] = { 0u, 8192u, 16384u, 24576u, 32768u, 49152u, 65536u, 131072u };
    const int64_t  dims[]   = { -8, 0, 1, 2, 7, 8, 16, 32, 64, 100, 128, 512, 4096,
                                std::numeric_limits<int64_t>::max() / 2 };
    const int64_t  ok_dims[] = { 64, 128, 256, 512, 1024, 2048, 4096 };

    int ok_count = 0;
    int tc_count = 0;

    for (int i = 0; i < 2000; ++i) {
        tc_device_caps c{};
        tc_matmul_shape s{};
        if (i < 1000) {
            // Unconstrained adversarial fuzz (mismatched vendor/arch, invalid dims, overflow).
            c.vendor                  = vendors[rng() % 5];
            c.arch                    = archs[rng() % 12];
            c.has_khr_coopmat         = (rng() & 1u) != 0u;
            c.has_nv_coopmat2         = (rng() & 1u) != 0u;
            c.has_khr_float8          = (rng() & 1u) != 0u;
            c.has_fp4                 = (rng() & 1u) != 0u;
            c.has_bf16_coopmat        = (rng() & 1u) != 0u;
            c.has_int8_coopmat        = (rng() & 1u) != 0u;
            c.subgroup_size           = sgs[rng() % 7];
            c.max_shmem_bytes         = shmems[rng() % 8];
            c.hk_enable_coopmat_optin = (rng() & 1u) != 0u;
            s.m                       = dims[rng() % 14];
            s.n                       = dims[rng() % 14];
            s.k                       = dims[rng() % 14];
        } else {
            // Matched vendor/arch fuzz stressing live tensor-core selection paths.
            const size_t idx          = static_cast<size_t>(rng() % 11);
            c.vendor                  = arch_vendors[idx];
            c.arch                    = known_archs[idx];
            c.has_khr_coopmat         = (rng() % 4) != 0;
            c.has_nv_coopmat2         = (rng() % 2) != 0;
            c.has_khr_float8          = (rng() % 2) != 0;
            c.has_fp4                 = (rng() % 2) != 0;
            c.has_bf16_coopmat        = (rng() % 2) != 0;
            c.has_int8_coopmat        = (rng() % 2) != 0;
            c.subgroup_size           = (c.vendor == tc_vendor::INTEL)
                                            ? (((rng() & 1u) != 0u) ? 16u : 32u)
                                            : 32u;
            c.max_shmem_bytes         = shmems[2 + (rng() % 6)];
            c.hk_enable_coopmat_optin = (rng() % 4) != 0;
            s.m                       = ok_dims[rng() % 7];
            s.n                       = ok_dims[rng() % 7];
            s.k                       = ok_dims[rng() % 7];
        }
        c.driver_major = static_cast<uint32_t>(rng() % 600);
        c.driver_minor = static_cast<uint32_t>(rng() % 10);
        s.a_dtype      = dtypes[rng() % 7];
        s.b_dtype      = dtypes[rng() % 7];
        s.acc_f32      = (rng() & 1u) != 0u;
        s.is_moe_id    = (rng() & 1u) != 0u;

        const tc_tile_plan p = select_tensor_core_path(c, s);
        const bool ok_inv = verify_tile_plan_invariants(c, s, p);
        if (!ok_inv) {
            std::fprintf(stderr,
                "FUZZ INVARIANT FAIL i=%d v=%u a=%u sg=%u shmem=%u m=%lld n=%lld k=%lld ad=%u bd=%u st=%u path=%u\n",
                i,
                static_cast<unsigned>(c.vendor), static_cast<unsigned>(c.arch),
                c.subgroup_size, c.max_shmem_bytes,
                static_cast<long long>(s.m), static_cast<long long>(s.n), static_cast<long long>(s.k),
                static_cast<unsigned>(s.a_dtype), static_cast<unsigned>(s.b_dtype),
                static_cast<unsigned>(p.status), static_cast<unsigned>(p.path));
        }
        CHECK(ok_inv);
        if (p.status == tc_status::OK) {
            ++ok_count;
            if (p.path != tc_shader_path::SCALAR_FALLBACK) {
                ++tc_count;
            }
        }
    }

    CHECK(ok_count > 0);
    CHECK(tc_count > 0);
    std::printf("Fuzz 2000: ok=%d tensor_core=%d\n", ok_count, tc_count);
}

} // namespace

int main() {
    test_state st{};
    test_apple_agx(st);
    test_nvidia(st);
    test_amd(st);
    test_intel(st);
    test_guards_and_edge_cases(st);
    test_fuzz_2000(st);

    if (st.failures != 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", st.failures, st.checks);
        return 1;
    }
    std::printf("PASSED: %d / %d checks\n", st.checks, st.checks);
    return 0;
}
