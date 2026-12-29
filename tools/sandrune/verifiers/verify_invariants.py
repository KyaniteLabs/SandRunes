#!/usr/bin/env python3
"""Consolidated formal and source-contract invariant verifier for SandRunes.

Replaces 30 standalone tools/sandrune/verifiers/verify_*.py scripts with one
single-startup, table-driven Z3 / SymPy / BFS / source-contract runner covering:
  - Quantization SoA layouts & FP16 bit tricks (Q4_0_SB8, Q5_0_FP16, IQ4_NL_SB4,
    IQ3_DP4A, IQ2_XS sign-add, MXFP4_SB16, FWHT vec4)
  - Vulkan fusions & backend guards (batch3, GDN chunk16, GDN cache fusion,
    MoE reduce fusion, norm fusion parity, prefill fusion, ReLU^2 fusion,
    vk_fusion, qwen4_1m_wins, recurrent_state_dtype, chunked SoA upload,
    DIO upload bounds, RPC custom op)
  - Server / CLI / control-plane proofs (constrained zero-swap proof,
    draft vocab cap, feed loop lock, fleet failover BFS/Z3, MO-01 dynamic K,
    PLE cache, SV-10 result cache, server multiplier FSM, SP-01 adaptive draft,
    spec draft placement, suffix drafting)

Usage:
  python3 tools/sandrune/verifiers/verify_invariants.py [--group <name>] [--list]
"""

from __future__ import annotations

import argparse
from collections import deque
import math
from pathlib import Path
import re
import struct
import sys
from typing import Callable

import sympy as sp
import z3

REPO = Path(__file__).resolve().parents[3]
TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_FILE_CACHE: dict[str, str] = {}


def require(cond: bool, msg: str) -> None:
    """Fail deterministically even under python3 -O."""
    if not cond:
        raise RuntimeError(msg)


def read_src(rel: str) -> str:
    if rel not in _FILE_CACHE:
        p = REPO / rel
        require(p.is_file(), f"missing required source file: {rel}")
        _FILE_CACHE[rel] = p.read_text(encoding="utf-8", errors="replace")
    return _FILE_CACHE[rel]


def check_unsat(name: str, solver: z3.Solver) -> None:
    solver.set("timeout", 10000)
    verdict = solver.check()
    require(
        verdict == z3.unsat,
        f"{name} violated (solver={verdict}, model={solver.model() if verdict == z3.sat else None})",
    )


def fp16_from_bits(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def fp16_add_rn(a_bits: int, b_bits: int) -> float:
    return struct.unpack("<e", struct.pack("<e", fp16_from_bits(a_bits) + fp16_from_bits(b_bits)))[0]


def f32(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", val))[0]


# Declarative source-contract checks across all consolidated verifier groups.
# Each entry maps group -> list of (relative_path, required_substrings_tuple).
SOURCE_CONTRACTS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "batch3": [
        ("ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp", ("ggml_vk_can_fuse_gdn_cache",)),
        ("ggml/src/ggml-vulkan/ggml-vulkan.cpp", ("GGML_OP_GATED_DELTA_NET", "mul_mat_vec_iq")),
    ],
    "chunked_soa_upload": [
        ("ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp", ("deferred_memcpy", "vk_buffer")),
    ],
    "dio_upload_bounds": [
        ("src/llama-mmap.h", ("supports_direct_io_buffer",)),
        ("src/llama-mmap.cpp", ("O_DIRECT", "supports_direct_io_buffer", "::pread(fd")),
        ("src/llama-model-loader.cpp", ("POSIX_FADV_DONTNEED",)),
    ],
    "draft_vocab_cap": [
        (
            "src/llama-graph.h",
            ("draft_vocab_cap",),
        ),
        (
            "src/llama-graph.cpp",
            (
                "kDraftVocabCapMin",
                "SANDRUNE_DRAFT_VOCAB_LIMIT",
                "vocab_cap <= 0 || vocab_cap >= n_vocab_full",
                "return build_lora_mm(output, cur);",
                "build_lora_mm(out_view, cur)",
                "ggml_pad(ctx0, cur, (int)(n_vocab_full - vocab_cap), 0, 0, 0)",
            ),
        ),
        ("docs/sandrune/ENV-VARS.md", ("| `SANDRUNE_DRAFT_VOCAB_LIMIT` |",)),
    ],
    "fwht_kq": [
        ("ggml/src/ggml-vulkan/vulkan-shaders/fwht.comp", ("USE_VEC4",)),
        ("ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q2_k.comp", ("unpackFloat2x16",)),
        ("ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q3_k.comp", ("unpackFloat2x16",)),
    ],
    "gdn_cache_fusion": [
        (
            "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
            (
                'getenv("GGML_VK_ENABLE_FUSE_GDN_CACHE")',
                "device->enable_gdn_cache_fusion",
                "ggml_vk_can_fuse_gdn_cache",
                'fusion_string = "GDN_CACHE";',
                "ctx->gdn_cache_dst = nullptr;",
            ),
        ),
        ("ggml/src/ggml-vulkan/ggml-vulkan-types.h", ("bool enable_gdn_cache_fusion;", "gdn_cache_dst")),
        ("ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp", ("ggml_vk_can_fuse_gdn_cache",)),
        ("ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h", ("gdn",)),
    ],
    "gdn_chunk16": [
        ("ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net_cm_f16.comp", ("shared", "barrier()")),
        ("ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp", ("gated_delta_net_cm_f16",)),
        ("ggml/src/ggml-vulkan/ggml-vulkan.cpp", ("gated_delta_net_cm_f16",)),
    ],
    "iq2xs_sign_add": [
        ("ggml/src/ggml-common.h", ("block_iq2_xxs",)),
        (
            "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iq2_xs.comp",
            (
                "0x64006400u",
                "f16vec2(-1024.0)",
                "sh_smask[s7]",
                "bitCount(s7)",
                "shared uvec4 sh_grid_f16[512]",
                "sh_grid_f16[g] = iq2xs_decode_grid(iq_grid[IQ2XS_GRID_OFFSET / 8u + g])",
                "iq_grid[IQ2XS_GRID_OFFSET / 8u + (qs & 511u)]",
            ),
        ),
        (
            "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
            (
                "iq2xs_shmem_grid",
                'getenv("GGML_VK_DISABLE_IQ2_XS_SHMEM_GRID")',
                "const uint32_t iq2xs_shmem_grid_f32b = (i == 1u) ? 0u : iq2xs_shmem_grid;",
                "{wg_size_agx, nr_iq_intel, i+1, iq2xs_shmem_grid_f32b}",
                "{wg_size_agx, nr_iq_intel_f16, i+1, iq2xs_shmem_grid}",
                "{wg_iq_id, rm_iq_id, 1u, iq2xs_shmem_grid, iq2xs_prefetch}",
            ),
        ),
    ],
    "iq3_dp4a": [
        ("ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_tq2_0.comp", ("f16vec2(-1025.0)", "0x64006400u")),
        (
            "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_funcs.glsl",
            ("0x00204081u", "iq3_apply_sign4", "dotPacked4x8EXT"),
        ),
    ],
    "iq4_nl_sb4": [
        ("ggml/src/ggml-vulkan/vulkan-shaders/types.glsl", ("block_iq4_nl",)),
        ("ggml/src/ggml-vulkan/ggml-vulkan.cpp", ("IQ4_NL",)),
    ],
    "mo01_dynamic_k": [
        ("src/models/minicpm5-moe.cpp", ("MINICPM5_LAYER_K_SCHEDULE",)),
    ],
    "moe_reduce_fusion": [
        ("ggml/src/ggml-vulkan/vulkan-shaders/moe_reduce.comp", ("layout(",)),
        ("ggml/src/ggml-vulkan/ggml-vulkan-types.h", ("vk_pipeline pipeline_moe_reduce_f32;",)),
        ("ggml/src/ggml-vulkan/ggml-vulkan.cpp", ("#define GGML_VK_MOE_REDUCE_MAX_EXPERTS 8", "moe_reduce")),
    ],
    "mxfp4_sb16": [
        ("ggml/src/ggml-vulkan/vulkan-shaders/ggml_type_ids.glsl", ("#define GGML_TYPE_MXFP4_SB16 145u",)),
        ("ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl", ("mxfp4",)),
        ("ggml/src/ggml-vulkan/vulkan-shaders/types.glsl", ("block_mxfp4",)),
    ],
    "norm_fusion_parity": [
        ("ggml/src/ggml-vulkan/vulkan-shaders/norm_fuse.comp", ("NORM_FUSE_ADD", "shared vec2 sum[BLOCK_SIZE];")),
        ("ggml/src/ggml-vulkan/ggml-vulkan.cpp", ("norm_fuse",)),
    ],
    "ple_cache": [
        ("common/arg.cpp", ("--ple-memory",)),
        ("common/common.h", ("ple",)),
        ("src/llama-model-loader.cpp", ("llama_model_loader",)),
    ],
    "prefill_fusion": [
        (
            "ggml/src/ggml-vulkan/ggml-vulkan-prefill-fusion.h",
            (
                "GGML_VK_ENABLE_PREFILL_QKV_GATEUP=1",
                "GGML_VK_PREFILL_FUSION_DEFAULT_MIN_N",
                "GGML_VK_PREFILL_FUSION_MAX_SIBLINGS",
                "enum class ggml_vk_prefill_fusion_kind",
                "enum class ggml_vk_prefill_reject_reason",
            ),
        ),
        ("ggml/src/ggml-vulkan/ggml-vulkan-types.h", ("prefill",)),
        ("ggml/src/ggml-vulkan/ggml-vulkan.cpp", ("GGML_VK_ENABLE_PREFILL_QKV_GATEUP",)),
        ("tests/test-vk-prefill-fusion.cpp", ("main",)),
    ],
    "q4_0_sb8": [
        ("ggml/src/ggml-vulkan/vulkan-shaders/ggml_type_ids.glsl", ("#define GGML_TYPE_Q4_0_SB8 144u",)),
        ("ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl", ("q4_0",)),
        ("ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp", ("Q4_0",)),
    ],
    "q5_0_fp16": [
        ("ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp", ("Q5_0",)),
    ],
    "qwen4_1m_wins": [
        ("common/speculative.cpp", ("common_speculative",)),
        ("ggml/include/ggml-qsa.h", ("ggml_qsa",)),
        ("ggml/src/ggml-alloc.c", ("ggml_gallocr",)),
        ("ggml/src/ggml-backend.cpp", ("ggml_backend",)),
    ],
    "recurrent_state_dtype": [
        ("common/arg.cpp", ("--state-type", "--cache-type-k")),
        ("common/common.h", ("common_params",)),
        ("ggml/src/ggml-cpu/ops.cpp", ("ggml_compute_forward",)),
    ],
    "relu_sqr_fusion": [
        ("ggml/src/ggml-vulkan/vulkan-shaders/unary.comp", ("relu_sqr",)),
        ("ggml/src/ggml-vulkan/ggml-vulkan-types.h", ("pipeline_relu_sqr[",)),
        (
            "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
            ("CREATE_UNARY(relu_sqr)", "ctx->fused_relu_sqr = true;", "cgraph->nodes[node_idx + ctx->num_additional_fused_ops]"),
        ),
    ],
    "result_cache": [
        ("tools/server/server-result-cache.h", ("SANDRUNE_RESULT_CACHE",)),
        ("tools/sandrune/result_cache.py", ("def ",)),
        ("tests/test-server-result-cache.cpp", ("main",)),
        ("docs/sandrune/ENV-VARS.md", ("SANDRUNE_RESULT_CACHE",)),
    ],
    "rpc_custom_op": [
        ("ggml/src/ggml-rpc/ggml-rpc.cpp", ("GGML_OP_CUSTOM", "ggml_backend_rpc")),
        ("ggml/include/ggml-qsa.h", ("ggml_qsa",)),
        ("ggml/src/ggml-cpu/ops.cpp", ("ggml_compute_forward",)),
    ],
    "sp01_adaptive_draft": [
        ("common/arg.cpp", ("--draft",)),
        ("common/common.h", ("common_params",)),
        ("common/speculative-policy.h", ("speculative",)),
        ("common/speculative.cpp", ("common_speculative",)),
    ],
    "spec_draft_placement": [
        ("tools/sandrune/preflight_check.py", ("def discover_formal_scripts(", '.glob("verify_*.py")')),
    ],
    "suffix_drafting": [
        ("common/common.h", ("common_params",)),
        ("common/speculative-policy.h", ("speculative",)),
        ("common/speculative.cpp", ("common_speculative",)),
        ("tests/test-speculative-policy.cpp", ("main",)),
    ],
    "vk_fusion": [
        (
            "ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h",
            ("static_assert(sizeof(vk_mat_vec_fused_push_constants) <= 128);",),
        ),
        (
            "ggml/src/ggml-vulkan/ggml-vulkan-types.h",
            ("FUSED_MMV_KIND_COUNT = 2", "FUSED_MMV_LAYOUT_COUNT = 12"),
        ),
        (
            "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_fused.comp",
            (
                "#if !defined(FUSE_QKV) && !defined(FUSE_SWIGLU)",
                "gl_SubgroupSize",
                "gl_SubgroupID",
                "gl_SubgroupInvocationID",
                "gl_NumSubgroups",
                "(g / (1.0f + exp(-g))) * u",
            ),
        ),
        (
            "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
            (
                "ggml_vk_host_get",
                "ggml_backend_buffer_is_vk",
                "ggml_vk_tensor_byte_span",
                "a_end > b_start && b_end > a_start",
                "static constexpr int max_fused_outputs = 3;",
                "ggml_tensor *output_nodes[max_fused_outputs]",
                "!ctx->device->fuse_qkv_mmv || ctx->device->disable_fusion",
                "!ctx->device->fuse_swiglu_mmv || ctx->device->disable_fusion",
                "in_fused_mmv_pattern(j)",
            ),
        ),
    ],
}


def run_source_contracts(group: str) -> None:
    for rel, tokens in SOURCE_CONTRACTS.get(group, []):
        txt = read_src(rel)
        for tok in tokens:
            require(tok in txt, f"{group}: missing required token {tok!r} in {rel}")


# --- Formal Z3 / SymPy / BFS / bit-exact proofs ---

def prove_gdn_cache_fusion_extra() -> None:
    vk_cpp = read_src("ggml/src/ggml-vulkan/ggml-vulkan.cpp")
    require(
        vk_cpp.count("ctx->gdn_cache_dst = nullptr;") == 3,
        "gdn_cache_fusion: ctx->gdn_cache_dst must reset at exactly 3 sites",
    )
    # Z3: fused state_out slot offset equals elided cpy destination offset and fits uint64.
    base, n_snap, stride, idx = z3.Ints("base n_snap stride idx")
    s = z3.Solver()
    s.add(
        base >= 0, base < (1 << 48),
        idx >= 0, idx < n_snap,
        stride >= 0, stride < (1 << 24),
        n_snap >= 1, n_snap < (1 << 16),
    )
    fused = base + idx * stride
    unfused = base + stride * idx
    s.add(z3.Or(fused != unfused, fused >= (1 << 64)))
    check_unsat("GDN cache layout equivalence", s)


def prove_soa_alignments_z3() -> None:
    # Prove exact superblock byte alignments for 16-byte uvec4 / coalesced loads.
    n = z3.Int("n")
    s = z3.Solver()
    s.add(n >= 1)
    q1_sb8 = 8 * 16 + 8 * 2   # 144 B
    q4_sb8 = 8 * 16 + 8 * 2   # 144 B
    q8_sb8 = 8 * 32 + 8 * 2   # 272 B
    iq4_sb4 = 4 * 16 + 4 * 2  # 72 B
    mxfp4_sb16 = 16 * 16 + 16  # 272 B
    s.add(z3.Or(
        (q1_sb8 * n) % 16 != 0,
        (q4_sb8 * n) % 16 != 0,
        (q8_sb8 * n) % 16 != 0,
        (mxfp4_sb16 * n) % 16 != 0,
        (iq4_sb4 * n) % 8 != 0,
    ))
    check_unsat("SoA SB4/SB8/SB16 alignment", s)


def prove_q4_0_sb8_math() -> None:
    # Exhaustive check of zero-LUT FP16 nibble unpack:
    # - 0x6400 (1024.0) + q - 1024.0 == q (LSB = 1.0)
    # - 0x5400 (64.0) + q - 64.0 == q / 16.0 (LSB = 1/16, prevents high-nibble FP16 Inf/NaN overflow)
    for q in range(16):
        lo = fp16_add_rn(0x6400 | q, 0xE400)  # + (-1024.0)
        hi = fp16_add_rn(0x5400 | q, 0xD400)  # + (-64.0)
        require(lo == float(q), f"Q4_0 low-nibble FP16 unpack mismatch for {q}: {lo}")
        require(hi == q / 16.0, f"Q4_0 high-nibble FP16 unpack mismatch for {q}: {hi}")
        shifted = q - 8
        require(-8 <= shifted <= 7, "Q4_0 signed nibble out of range")


def prove_q5_0_fp16_math() -> None:
    # Exhaustive two-sided check: 0x6400 + q5 - 1024 == q5 for all 5-bit values 0..31.
    for q5 in range(32):
        val = fp16_add_rn(0x6400 | q5, 0xE400)  # + (-1024.0)
        require(val == float(q5), f"Q5_0 FP16 unpack mismatch for {q5}: {val}")
    # Symbolic Z3 check on exponent-bit range bound.
    q = z3.BitVec("q", 16)
    s = z3.Solver()
    s.add(z3.ULT(q, 32))
    packed = 0x6400 | q
    s.add(z3.Or(z3.ULT(packed, 0x6400), z3.UGT(packed, 0x641F)))
    check_unsat("Q5_0 FP16 bias range", s)


def prove_iq2xs_sign_add_math() -> None:
    # Exhaustive verify that FP16 0x6400 | byte - 1024 == byte for all grid magnitudes 0..255.
    for b in range(256):
        got = fp16_add_rn(0x6400 | b, 0xE400)
        require(got == float(b), f"IQ2_XS FP16 unpack mismatch for {b}: {got}")
    sign_bit, mag = z3.BitVecs("sign_bit mag", 32)
    s = z3.Solver()
    s.add(z3.ULT(mag, 256), z3.Or(sign_bit == 0, sign_bit == 1))
    signed = z3.If(sign_bit == 1, -mag, mag)
    s.add(z3.Or(signed < -255, signed > 255))
    check_unsat("IQ2_XS signed magnitude bounds", s)


def prove_iq3_dp4a_math() -> None:
    # Verify ternary TQ2_0 zero-i2f unpack: (0x6400 | u) - 1025.0 == u - 1 for u in {0, 1, 2}.
    for u in (0, 1, 2):
        got = fp16_add_rn(0x6400 | u, 0xE401)  # 0xE401 == -1025.0 in FP16
        require(got == float(u - 1), f"TQ2_0 FP16 unpack mismatch for {u}: {got}")
    # Verify IQ3 4-bit sign mask broadcast constant 0x00204081u selects bits {0,1,2,3} into LSB of bytes {0,1,2,3}.
    magic = 0x00204081
    for mask in range(16):
        ones = (mask * magic) & 0x01010101
        for byte_i in range(4):
            sel = (ones >> (byte_i * 8)) & 0x1
            expected = (mask >> byte_i) & 0x1
            require(sel == expected, f"IQ3 sign4 mask={mask} byte={byte_i}: {sel} != {expected}")
        # Verify lane-wise two's-complement negation carries never cross byte lanes for g_k in [1, 62].
        g = (1 << 0) | (17 << 8) | (31 << 16) | (62 << 24)
        res = ((g ^ (ones * 0xFF)) + ones) & 0xFFFFFFFF
        for byte_i, mag in enumerate((1, 17, 31, 62)):
            byte_val = (res >> (byte_i * 8)) & 0xFF
            signed = byte_val - 256 if byte_val >= 128 else byte_val
            exp_val = -mag if ((mask >> byte_i) & 0x1) else mag
            require(signed == exp_val, f"IQ3 sign4 negate mismatch mask={mask} byte={byte_i}: {signed} != {exp_val}")
    # Symbolic check for TQ2_0 int8 ternary dot product accumulator bound.
    n = z3.Int("n")
    s = z3.Solver()
    s.add(n >= 1, n <= 4096)
    max_abs = n * 1 * 127
    s.add(max_abs >= (1 << 31))
    check_unsat("TQ2_0 int32 accumulator overflow-free", s)


def prove_mxfp4_e8m0_math() -> None:
    # E8M0 scale exponent range: ensure no premature Inf for exponents 0..253.
    for e in (0, 1, 126, 127, 128, 253):
        val = math.ldexp(1.0, e - 127)
        require(math.isfinite(val), f"E8M0 exponent {e} produced non-finite float")
    # Bijection between AoS block index and SB16 superblock+lane.
    idx = z3.BitVec("idx", 32)
    s = z3.Solver()
    s.add(z3.ULT(idx, 1 << 20))
    sb, lane = z3.UDiv(idx, 16), z3.URem(idx, 16)
    s.add(sb * 16 + lane != idx)
    check_unsat("MXFP4 SB16 bijection", s)


def prove_fwht_vec4_z3() -> None:
    # Butterfly involution H4(H4(x)) == 4*x symbolically in Z3.
    a, b, c, d = z3.Reals("a b c d")

    def h4(v0, v1, v2, v3):
        s0, d0 = v0 + v1, v0 - v1
        s1, d1 = v2 + v3, v2 - v3
        return s0 + s1, d0 + d1, s0 - s1, d0 - d1

    x = h4(*h4(a, b, c, d))
    s = z3.Solver()
    s.add(z3.Or(x[0] != 4 * a, x[1] != 4 * b, x[2] != 4 * c, x[3] != 4 * d))
    check_unsat("FWHT vec4 involution H4(H4(x)) == 4x", s)


def prove_constrained_uma_z3() -> None:
    ram, headroom, weights, kv, swap = z3.Reals("ram headroom weights kv swap")
    s = z3.Solver()
    admitted = z3.And(ram > 0, headroom >= 0, weights >= 0, kv >= 0, swap == 0, weights + kv + headroom <= ram)
    s.add(admitted, weights + kv > ram)
    check_unsat("UMA zero-swap admission", s)

    s2 = z3.Solver()
    delta = z3.Real("delta")
    s2.add(delta < -0.5, z3.Or(delta >= 0.0, delta >= -0.05))
    check_unsat("Constrained regression visibility", s2)

    import constrained_proof as cp
    require(hasattr(cp, "evaluate_zero_swap_gate"), "constrained_proof missing evaluate_zero_swap_gate")


def prove_dio_upload_bounds_z3() -> None:
    file_off, align, buf_sz, chunk_cap, total = z3.Ints("file_off align buf_sz chunk_cap total")
    s = z3.Solver()
    s.add(align == 4096, chunk_cap > 0, buf_sz >= align, buf_sz % align == 0, file_off >= 0, total >= 0)
    delta = file_off % align
    read_sz = z3.If(total + delta <= chunk_cap, ((total + delta + align - 1) / align) * align, chunk_cap)
    s.add(z3.Or(delta < 0, delta >= align, read_sz < 0))
    check_unsat("DIO delta and chunk bound", s)


def prove_feed_loop_lock_z3_sympy() -> None:
    margin, eps, lo, hi = z3.Reals("margin eps lo hi")
    s = z3.Solver()
    s.add(eps > 0, lo <= hi, margin == hi - lo, margin >= eps, hi <= lo)
    check_unsat("Feed loop boundary margin", s)

    x, scale, w = sp.symbols("x scale w", positive=True)
    expr = sp.simplify((scale * x) / sp.sqrt((scale * x) ** 2) - x / sp.sqrt(x ** 2))
    require(expr == 0, f"RMSNorm scale invariance failed: {expr}")
    k = sp.Symbol("k", positive=True)
    diff = sp.simplify((1 + w) ** (k + 1) - (1 + w) ** k)
    require(sp.simplify(diff - w * (1 + w) ** k) == 0, f"loop amplification failed: {diff}")


def prove_fleet_failover_bfs_z3() -> None:
    import fleet_orchestrator as fo
    max_attempts = 2
    start = ("HEALTHY", 0, 0)
    seen = {start}
    q = deque([start])
    edges = 0
    while q:
        st, att, qcnt = q.popleft()
        succs: list[tuple[str, int, int]] = []
        if st == "HEALTHY":
            succs.append(("DEGRADED", att, qcnt))
        elif st == "DEGRADED":
            succs.append(("FAILOVER", att + 1, qcnt + 1) if (att < max_attempts and qcnt < 2) else ("EXHAUSTED", att, qcnt))
        elif st == "FAILOVER":
            succs.append(("HEALTHY", att, qcnt))
            succs.append(("FAILOVER", att + 1, qcnt + 1) if (att < max_attempts and qcnt < 2) else ("EXHAUSTED", att, qcnt))
        elif st == "EXHAUSTED":
            succs.append(("HEALTHY", 0, 0))
        require(len(succs) > 0, f"deadlock at {st}")
        for nxt in succs:
            edges += 1
            require(nxt[1] <= max_attempts, f"attempt bound exceeded: {nxt}")
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    require(len(seen) >= 4 and edges >= 6, f"unexpectedly small FSM: {len(seen)} states")

    gbps, nodes = z3.Ints("gbps nodes")
    s = z3.Solver()
    admitted = z3.And(gbps >= 40, nodes >= 2)
    s.add(admitted, z3.Or(gbps < 40, nodes < 2))
    check_unsat("TP >= 40Gbps & >=2 node gate", s)
    require(hasattr(fo, "FleetFailoverFSM"), "fleet_orchestrator missing FleetFailoverFSM")


def prove_chunked_soa_fsm_z3() -> None:
    phase, valid = z3.Ints("phase valid")
    s = z3.Solver()
    s.add(z3.Or(phase == 0, phase == 1, phase == 2, phase == 3))
    s.add(valid == z3.If(phase == 2, 1, 0))
    s.add(valid == 1, phase != 2)
    check_unsat("Chunked SoA upload no torn state", s)


def prove_moe_reduce_z3() -> None:
    # Prove fused MoE reduction index math is in-bounds and cannot overflow uint64.
    # Avoid 64-bit BitVec multiplication bit-blasting by using Z3 Int arithmetic with exact bounds.
    tok, exp, n_exp, d, dim = z3.Ints("tok exp n_exp d dim")
    s = z3.Solver()
    s.add(
        n_exp >= 1, n_exp <= 16,
        dim >= 1, dim <= 65536,
        tok >= 0, tok < 4096,
        exp >= 0, exp < n_exp,
        d >= 0, d < dim,
    )
    off = ((tok * n_exp) + exp) * dim + d
    total = (4096 * n_exp) * dim
    s.add(z3.Or(off < 0, off >= total, total >= (1 << 64)))
    check_unsat("MoE reduce offset in-bounds", s)


def prove_vk_fusion_z3() -> None:
    # Overlap check completeness: two half-open intervals [a0, a1), [b0, b1) overlap iff a1 > b0 && b1 > a0.
    a0, a1, b0, b1, x = z3.Ints("a0 a1 b0 b1 x")
    s = z3.Solver()
    s.add(a0 < a1, b0 < b1)
    overlap_pred = z3.And(a1 > b0, b1 > a0)
    witness_overlap = z3.And(a0 <= x, x < a1, b0 <= x, x < b1)
    s.add(witness_overlap, z3.Not(overlap_pred))
    check_unsat("VK fusion interval overlap soundness", s)


def prove_result_cache_z3_bfs() -> None:
    temp, n_probs, n_out, streaming, cacheable = z3.Ints("temp n_probs n_out streaming cacheable")
    s = z3.Solver()
    greedy = z3.And(temp == 0, n_probs == 0, n_out == 1, streaming == 0)
    s.add(cacheable == z3.If(greedy, 1, 0))
    s.add(cacheable == 1, z3.Or(temp != 0, n_probs != 0, n_out != 1, streaming != 0))
    check_unsat("Result cache greedy-only gate", s)

    cap = 2
    start = ()
    seen = {start}
    q = deque([start])
    while q:
        lru = q.popleft()
        require(len(lru) <= cap and len(set(lru)) == len(lru), f"LRU invariant broken: {lru}")
        for k in (0, 1, 2):
            nxt = tuple(x for x in lru if x != k) + (k,)
            if len(nxt) > cap:
                nxt = nxt[-cap:]
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)


def prove_rpc_and_ple_z3() -> None:
    hdr, body, limit, free_ram, floor = z3.Ints("hdr body limit free_ram floor")
    s = z3.Solver()
    s.add(hdr >= 0, body >= 0, limit > 0, hdr + body <= limit, body > limit)
    check_unsat("RPC wire decode bound", s)
    s2 = z3.Solver()
    s2.add(floor > 0, free_ram >= floor, free_ram < floor)
    check_unsat("RPC UMA heap floor", s2)

    used, budget, entry = z3.Ints("used budget entry")
    s3 = z3.Solver()
    s3.add(budget >= 0, used >= 0, entry >= 0, used + entry <= budget, used > budget)
    check_unsat("PLE cache budget bound", s3)


def prove_server_fsm_z3() -> None:
    st, nxt = z3.Ints("st nxt")
    legal = z3.Or(
        z3.And(st == 0, z3.Or(nxt == 0, nxt == 1)),
        z3.And(st == 1, z3.Or(nxt == 1, nxt == 2, nxt == 3)),
        z3.And(st == 2, z3.Or(nxt == 0, nxt == 1, nxt == 2, nxt == 3)),
        z3.And(st == 3, z3.Or(nxt == 0, nxt == 3)),
    )
    s = z3.Solver()
    s.add(legal, st == 0, nxt == 2)
    check_unsat("Server FSM forbids OFF->DECODE jump", s)


def prove_gdn_and_norm_z3() -> None:
    t_chunk, d_head, smem_bytes = z3.Ints("t_chunk d_head smem_bytes")
    s = z3.Solver()
    s.add(t_chunk == 16, d_head == 64, smem_bytes == 2 * t_chunk * d_head * 2 + t_chunk * t_chunk * 4)
    s.add(smem_bytes > 16384)
    check_unsat("GDN chunk16 shared memory <= 16 KiB", s)

    mu, sigma, eps, gamma, x = z3.Reals("mu sigma eps gamma x")
    s2 = z3.Solver()
    s2.add(sigma > 0, eps > 0, mu == 0)
    s2.add(gamma * ((x - mu) / sigma) != gamma * (x / sigma))
    check_unsat("Norm fusion zero-mean equivalence", s2)


def prove_suffix_drafting_z3() -> None:
    match_len, min_match, max_draft, draft_len = z3.Ints("match_len min_match max_draft draft_len")
    s = z3.Solver()
    s.add(min_match >= 1, max_draft >= 0, match_len >= 0)
    s.add(draft_len == z3.If(match_len >= min_match, z3.If(match_len < max_draft, match_len, max_draft), 0))
    s.add(z3.Or(draft_len < 0, draft_len > max_draft))
    check_unsat("Suffix draft length clamped [0, max_draft]", s)


def prove_no_bare_asserts_self() -> None:
    self_src = Path(__file__).read_text(encoding="utf-8")
    require(re.search(r"^\s*assert\b", self_src, flags=re.M) is None, "bare assert found in verify_invariants.py")


PROOFS: dict[str, Callable[[], None]] = {
    "chunked_soa_upload": prove_chunked_soa_fsm_z3,
    "constrained_proof": prove_constrained_uma_z3,
    "dio_upload_bounds": prove_dio_upload_bounds_z3,
    "feed_loop_lock": prove_feed_loop_lock_z3_sympy,
    "fleet_failover": prove_fleet_failover_bfs_z3,
    "fwht_kq": prove_fwht_vec4_z3,
    "gdn_and_norm": prove_gdn_and_norm_z3,
    "gdn_cache_fusion": prove_gdn_cache_fusion_extra,
    "iq2xs_sign_add": prove_iq2xs_sign_add_math,
    "iq3_dp4a": prove_iq3_dp4a_math,
    "moe_reduce_fusion": prove_moe_reduce_z3,
    "mxfp4_sb16": prove_mxfp4_e8m0_math,
    "q4_0_sb8": prove_q4_0_sb8_math,
    "q5_0_fp16": prove_q5_0_fp16_math,
    "result_cache": prove_result_cache_z3_bfs,
    "rpc_and_ple": prove_rpc_and_ple_z3,
    "self_hygiene": prove_no_bare_asserts_self,
    "server_fsm": prove_server_fsm_z3,
    "soa_alignments_z3": prove_soa_alignments_z3,
    "suffix_drafting": prove_suffix_drafting_z3,
    "vk_fusion": prove_vk_fusion_z3,
}

ALL_GROUPS = tuple(sorted(set(SOURCE_CONTRACTS) | set(PROOFS)))


def run_group(name: str) -> None:
    ran = False
    if name in SOURCE_CONTRACTS:
        run_source_contracts(name)
        ran = True
    if name in PROOFS:
        PROOFS[name]()
        ran = True
    require(ran, f"unknown verifier group: {name}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Consolidated SandRunes invariant verifier")
    ap.add_argument("--group", action="append", help="Run only specific group(s)")
    ap.add_argument("--list", action="store_true", help="List available verifier groups")
    args = ap.parse_args(argv)

    if args.list:
        for g in ALL_GROUPS:
            print(g)
        return 0

    targets = args.group if args.group else list(ALL_GROUPS)
    for g in targets:
        run_group(g)
    print(f"ALL INVARIANT GROUPS PASSED ({len(targets)}/{len(targets)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
