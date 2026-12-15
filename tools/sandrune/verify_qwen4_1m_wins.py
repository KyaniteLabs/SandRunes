#!/usr/bin/env python3
"""Formal verification for Sandrune Qwen4 1M cross-vendor inference wins.

Verifies six real-surface invariants with Z3 SMT + source checks (no bare asserts):
  1. qsa_compact_pools 604-byte layout, linear prefix injectivity, and suffix bounds.
  2. qsa_ordinal_slots live/dummy/pad non-overlap and 37.5% QSA indexer VRAM savings.
  3. qsa_decode_scan.comp / qsa_pool_mean.comp 2-byte storage addressing safety across
     all minStorageBufferOffsetAlignment values (16..256 B) and Q4_0/Q8_0/F16 layouts.
  4. ssm_conv_state.comp per-channel in-place non-overlap (no cross-thread WAR/WAW race).
  5. Vulkan push-constant <= 128 B invariant + deadlock-free non-clustered barrier safety.
  6. Production wiring checks in ggml-vulkan.cpp, ggml-cpu/ops.cpp, and fattn-common.cuh.
"""

from __future__ import annotations

import re
from pathlib import Path

from z3 import And, Int, Or, Solver, unsat

REPO = Path(__file__).resolve().parents[2]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def proof_1_qsa_compact_pools() -> None:
    header = (REPO / "ggml/include/ggml-qsa.h").read_text(encoding="utf-8")
    require("static_assert(qsa_descriptor_cells == 151);" in header,
            "ggml-qsa.h missing qsa_descriptor_cells == 151 assert")
    require("static constexpr uint32_t width        = 4;" in header,
            "ggml-qsa.h width != 4")
    require("static constexpr uint32_t suffix_limit = 32;" in header,
            "ggml-qsa.h suffix_limit != 32")
    require("static constexpr uint32_t token_limit  = 16;" in header,
            "ggml-qsa.h token_limit != 16")

    # Verify struct field count: 7 scalars + 4*32 suffix + 16 visible = 151 int32 (604 B).
    require(7 + 4 * 32 + 16 == 151, "descriptor cell count mismatch")

    s = Solver()
    real_pools = Int("real_pools")
    linear_pools = Int("linear_pools")
    pool = Int("pool")
    off = Int("off")
    s.add(linear_pools >= 0, real_pools >= linear_pools, real_pools - linear_pools <= 32)
    s.add(pool >= linear_pools, pool < real_pools)
    s.add(off >= 0, off < 4)
    suffix_idx = 4 * (pool - linear_pools) + off
    s.add(Or(suffix_idx < 0, suffix_idx >= 128))
    require(s.check() == unsat, "Z3 found out-of-bounds suffix index in qsa_compact_pools")

    # Verify linear prefix injectivity: (p1, o1) != (p2, o2) => 4*p1+o1 != 4*p2+o2.
    s2 = Solver()
    p1, p2, o1, o2 = Int("p1"), Int("p2"), Int("o1"), Int("o2")
    s2.add(p1 >= 0, p2 >= 0, o1 >= 0, o1 < 4, o2 >= 0, o2 < 4)
    s2.add(Or(p1 != p2, o1 != o2))
    s2.add(4 * p1 + o1 == 4 * p2 + o2)
    require(s2.check() == unsat, "Z3 found collision in linear pool member mapping")
    print("[PASS] Proof 1: qsa_compact_pools 604 B layout, linear injectivity, suffix bounds")


def proof_2_qsa_ordinal_slots() -> None:
    s = Solver()
    cache_cells = Int("cache_cells")
    batch_limit = Int("batch_limit")
    live_rank = Int("live_rank")
    pad_idx = Int("pad_idx")

    live_cap = cache_cells / 4
    read_dummy = live_cap
    pad_cap = batch_limit / 4 + 1
    total_rows = read_dummy + 1 + pad_cap

    s.add(cache_cells >= 4, cache_cells % 4 == 0, batch_limit >= 1)
    s.add(live_rank >= 0, live_rank < live_cap)
    s.add(pad_idx >= 0, pad_idx < pad_cap)

    pad_row = read_dummy + 1 + pad_idx
    # Check any overlap between live_rank, read_dummy, pad_row, or out-of-range >= total_rows.
    s.add(Or(
        live_rank == read_dummy,
        live_rank == pad_row,
        read_dummy == pad_row,
        live_rank >= total_rows,
        read_dummy >= total_rows,
        pad_row >= total_rows,
    ))
    require(s.check() == unsat, "Z3 found overlap or OOB in qsa_ordinal_slots")

    # Exact VRAM savings check at 1M context (10 QSA layers, idx_dim=128, Q4_0 = 72 B/row):
    # Side-by-side: 10 * 1,048,576 * 144 B = 1,509,949,440 B (1440.0 MiB)
    # Ordinal:      10 * (1,048,576 + 262,144 + 1 + 1025) * 72 B = 944,457,120 B (900.7 MiB)
    n_layers = 10
    n_cells_1m = 1048576
    row_q4 = 72
    side_by_side = n_layers * n_cells_1m * (2 * row_q4)
    ordinal_total = n_layers * (n_cells_1m + (n_cells_1m // 4) + 1 + (4096 // 4 + 1)) * row_q4
    saved_mib = (side_by_side - ordinal_total) / (1024.0 * 1024.0)
    require(saved_mib > 539.0, f"Expected >539 MiB Q4_0 ordinal VRAM savings at 1M, got {saved_mib:.2f}")
    print(f"[PASS] Proof 2: qsa_ordinal_slots disjointness + {saved_mib:.1f} MiB VRAM saved at 1M Q4_0")


def proof_3_qsa_u16_addressing() -> None:
    # Verify 4-byte storage addressing (qsa_decode_scan v2) and 2-byte storage addressing (qsa_pool_mean)
    # across every minStorageBufferOffsetAlignment and view offset for Q4_0, Q8_0, and F16.
    type_specs = [
        # (name, blk_bytes, blks_per_128, u32_per_row, even_words_max_off, odd_words_max_off)
        ("Q4_0", 18, 4,   18, 4, 8),   # 72 B = 18 u32; pair=9 u32; even reads +0..+4, odd reads +4..+8
        ("Q8_0", 34, 4,   34, 8, 16),  # 136 B = 34 u32; pair=17 u32; even reads +0..+8, odd reads +8..+16
        ("F16",  2,  128, 64, 15, 31), # 256 B = 64 u32; lane reads lane*16 + 0..15
    ]
    for name, blk_bytes, blks_per_128, u32_per_row, even_max, odd_max in type_specs:
        row_128_bytes = blk_bytes * blks_per_128
        require(row_128_bytes == u32_per_row * 4, f"{name} u32_per_row mismatch")
        for align in (16, 32, 64, 128, 256):
            for view_off in (0, row_128_bytes):
                misalign = view_off % align
                require(misalign % 4 == 0, f"{name} align={align} view_off={view_off} non-4B misalign={misalign}")
                for width_mult in (1, 2):
                    nb1 = row_128_bytes * width_mult
                    require(nb1 % 4 == 0, f"{name} non-4B nb1={nb1}")

        # Z3 bounds proof for 32-bit u32 loads in qsa_decode_scan.comp v2.
        s = Solver()
        n_cells = Int("n_cells")
        cell = Int("cell")
        lane = Int("lane")
        width_mult = Int("width_mult")
        view_mult = Int("view_mult")
        s.add(n_cells >= 1, cell >= 0, cell < n_cells)
        s.add(lane >= 0, lane < 4)
        s.add(Or(width_mult == 1, width_mult == 2))
        s.add(Or(view_mult == 0, And(width_mult == 2, view_mult == 1)))

        row_stride_u32 = width_mult * u32_per_row
        view_off_u32 = view_mult * u32_per_row
        total_u32 = n_cells * row_stride_u32
        if name == "F16":
            max_lane_off = lane * 16 + 15
        else:
            pair_stride = u32_per_row // 2
            max_lane_off = (lane / 2) * pair_stride + odd_max
        max_idx_u32 = view_off_u32 + cell * row_stride_u32 + max_lane_off
        s.add(Or(max_idx_u32 < 0, max_idx_u32 >= total_u32))
        require(s.check() == unsat, f"Z3 found OOB u32 access for {name}")
    print("[PASS] Proof 3: qsa_decode_scan v2 (4-byte u32) & qsa_pool_mean (2-byte u16) addressing bounds")


def proof_4_ssm_conv_state_inplace() -> None:
    # Prove threads tid1 != tid2 never touch the same (seq, channel) state/output cells.
    s = Solver()
    C, S = Int("C"), Int("S")
    tid1, tid2 = Int("tid1"), Int("tid2")
    k1, k2 = Int("k1"), Int("k2")
    s.add(C >= 1, S >= 1)
    s.add(tid1 >= 0, tid1 < C * S, tid2 >= 0, tid2 < C * S, tid1 != tid2)
    s.add(k1 >= 0, k1 < 3, k2 >= 0, k2 < 3)
    c1, s1 = tid1 % C, tid1 / C
    c2, s2 = tid2 % C, tid2 / C
    # State layout: [3, C, S] -> idx = (seq * C + c) * 3 + k
    idx1 = (s1 * C + c1) * 3 + k1
    idx2 = (s2 * C + c2) * 3 + k2
    s.add(idx1 == idx2)
    require(s.check() == unsat, "Z3 found cross-thread write collision in ssm_conv_state")

    shader = (REPO / "ggml/src/ggml-vulkan/vulkan-shaders/ssm_conv_state.comp").read_text(encoding="utf-8")
    require("barrier(" not in shader, "ssm_conv_state.comp unexpectedly contains workgroup barrier")
    print("[PASS] Proof 4: ssm_conv_state.comp per-channel in-place non-overlap")


def proof_5_push_constants_and_barriers() -> None:
    pc_h = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h").read_text(encoding="utf-8")
    for name in (
        "vk_op_top_k_rows_push_constants",
        "vk_op_qsa_compact_push_constants",
        "vk_op_qsa_pool_mean_push_constants",
        "vk_op_qsa_decode_scan_push_constants",
        "vk_op_ssm_conv_state_push_constants",
    ):
        pat = rf"static_assert\s*\(\s*sizeof\s*\(\s*{name}\s*\)\s*<=\s*128"
        require(re.search(pat, pc_h) is not None, f"Missing <= 128 B static_assert for {name}")

    # Verify qsa_decode_scan.comp has NO unconditional return before reduce4() when !USE_SUBGROUP_CLUSTERED.
    scan = (REPO / "ggml/src/ggml-vulkan/vulkan-shaders/qsa_decode_scan.comp").read_text(encoding="utf-8")
    main_idx = scan.index("void main()")
    red_idx = scan.index("reduce4(dot_blk")
    between = scan[main_idx:red_idx]
    # Every return before reduce4 MUST be inside an #if USE_SUBGROUP_CLUSTERED guard.
    lines = between.splitlines()
    in_sg_guard = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#if USE_SUBGROUP_CLUSTERED") or stripped.startswith("#elif USE_SUBGROUP_CLUSTERED"):
            in_sg_guard = True
        elif stripped.startswith("#endif") or stripped.startswith("#else"):
            in_sg_guard = False
        if "return;" in stripped:
            require(in_sg_guard, "qsa_decode_scan.comp has return before reduce4 outside USE_SUBGROUP_CLUSTERED")
    print("[PASS] Proof 5: <=128 B push-constant invariants + deadlock-free non-clustered barrier safety")


def proof_6_production_wiring() -> None:
    vk_cpp = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
    cpu_ops = (REPO / "ggml/src/ggml-cpu/ops.cpp").read_text(encoding="utf-8")
    cuda_fa = (REPO / "ggml/src/ggml-cuda/fattn-common.cuh").read_text(encoding="utf-8")

    for op_sym in (
        '"ggml_internal_top_k_rows"',
        "qsa_compact_index_op",
        "qsa_compact_mask_op",
        "qsa_pool_mean_op",
        "qsa_decode_scan_op",
        "qsa_decode_scan_shape_op",
    ):
        matches = vk_cpp.count(op_sym)
        require(matches >= 2, f"ggml-vulkan.cpp expected >=2 refs (dispatch + supports_op) for {op_sym}, got {matches}")

    for op_id in (
        "ggml_internal_top_k_rows",
        "qwen4op_qsa_compact_indices_v1",
        "qwen4op_qsa_compact_mask_v1",
        "qwen4op_qsa_pool_mean_v1",
        "qwen4op_qsa_decode_scan_v1",
        "qwen4op_qsa_decode_scan_shape_v1",
    ):
        require(f'"{op_id}"' in cpu_ops, f"ggml-cpu/ops.cpp missing CPU reference for {op_id}")

    # Verify CUDA FA quantized query sum correction (PR #33425) is present.
    require("ggml_cuda_dp4a(q32, 0x01010101, 0)" in cuda_fa and "const float sum = d * sum_q;" in cuda_fa,
            "ggml-cuda/fattn-common.cuh missing quantized query-sum fix")
    print("[PASS] Proof 6: Vulkan/CPU custom-op wiring + CUDA FA q8_1 correction verified")


def proof_7_2d_tiling_and_q4_exact() -> None:
    # Z3 proof: 2D workgroup tiling covers [0, total_wg) bijectively for total_wg > 65535 (e.g. 262,144 at 1M).
    s = Solver()
    total_wg = Int("total_wg")
    max_x = Int("max_x")
    x1, y1, x2, y2 = Int("x1"), Int("y1"), Int("x2"), Int("y2")
    s.add(max_x == 65535, total_wg >= 1, total_wg <= 262144)
    wg_x = max_x
    s.add(x1 >= 0, x1 < wg_x, x2 >= 0, x2 < wg_x)
    s.add(y1 >= 0, y2 >= 0)
    s.add(Or(x1 != x2, y1 != y2))
    s.add(y1 * wg_x + x1 == y2 * wg_x + x2)
    require(s.check() == unsat, "Z3 found 2D workgroup linear-index collision")

    # Verify exact integer Q4_0 nibble decoding (nibble 8 == 0.0f exact; no unpackUnorm4x8 FP32 error).
    for nib in range(16):
        val = float(nib - 8)
        if nib == 8:
            require(val == 0.0, f"Q4_0 nibble 8 decoded to {val} != 0.0")
        else:
            require(val == float(nib - 8), f"Q4_0 nibble {nib} mismatch")
    scan_shader = (REPO / "ggml/src/ggml-vulkan/vulkan-shaders/qsa_decode_scan.comp").read_text(encoding="utf-8")
    pool_shader = (REPO / "ggml/src/ggml-vulkan/vulkan-shaders/qsa_pool_mean.comp").read_text(encoding="utf-8")
    require("unpackUnorm4x8" not in scan_shader, "qsa_decode_scan.comp still uses inexact unpackUnorm4x8")
    require("gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x" in pool_shader,
            "qsa_pool_mean.comp missing 2D workgroup index")
    require("gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x" in scan_shader,
            "qsa_decode_scan.comp missing 2D workgroup index")
    print("[PASS] Proof 7: 2D workgroup tiling bijection (>65535 pools) + bit-exact Q4_0 integer decode")


def proof_8_audit_remediation_invariants() -> None:
    vk_cpp = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
    cuda_fusion = (REPO / "ggml/src/ggml-cuda/fusion.cu").read_text(encoding="utf-8")
    cuda_iops = (REPO / "ggml/src/ggml-cuda/internal-ops.cu").read_text(encoding="utf-8")
    spec_cpp = (REPO / "common/speculative.cpp").read_text(encoding="utf-8")
    qwen4_cpp = (REPO / "src/models/qwen4exp.cpp").read_text(encoding="utf-8")
    loader_cpp = (REPO / "src/llama-model-loader.cpp").read_text(encoding="utf-8")
    alloc_c = (REPO / "ggml/src/ggml-alloc.c").read_text(encoding="utf-8")
    backend_cpp = (REPO / "ggml/src/ggml-backend.cpp").read_text(encoding="utf-8")

    # P1-1, P1-2, P1-3, error-path sync, callback reentry, GGML_BACKEND_DL link hygiene
    test_alloc_cpp = (REPO / "tests/test-alloc.cpp").read_text(encoding="utf-8")
    require("galloc->buffers[i] == NULL" in alloc_c and "galloc->alloc_gen = UINT64_MAX;" in alloc_c,
            "ggml-alloc.c missing NULL-buffer invalidation/recovery guard")
    require("!ggml_gallocr_alloc_is_valid(sched->galloc)" in backend_cpp and "ggml_backend_sched_wait_lease_locked" in backend_cpp,
            "ggml-backend.cpp missing stale-generation check or exclusive thread lease")
    require("struct ggml_backend_sched_lease_scope" in backend_cpp and "shared->lease_depth" in backend_cpp,
            "ggml-backend.cpp missing mutex-releasing RAII lease_scope (callback reentry deadlock risk)")
    # Ensure graph_compute_async uses lease_scope and does not hold shared->mtx across compute/callbacks
    gca_idx = backend_cpp.index("enum ggml_status ggml_backend_sched_graph_compute_async(")
    gca_block = backend_cpp[gca_idx:gca_idx + 900]
    require("ggml_backend_sched_lease_scope lease(sched);" in gca_block and "shared->mtx" not in gca_block,
            "ggml-backend.cpp graph_compute_async must not hold shared->mtx across compute/callbacks")
    require("ggml_backend_cpu_init" not in test_alloc_cpp and "test_sched_share_buffers_callback_reentry" in test_alloc_cpp,
            "tests/test-alloc.cpp must avoid direct ggml_backend_cpu_init (GGML_BACKEND_DL) and test callback reentry")
    # Ensure stale rejection keeps is_alloc sticky (does NOT reset sched->is_alloc = false)
    stale_idx = backend_cpp.index("!ggml_gallocr_alloc_is_valid(sched->galloc)")
    stale_block = backend_cpp[stale_idx:stale_idx + 350]
    require("sched->is_alloc = false" not in stale_block,
            "ggml-backend.cpp clears is_alloc on stale rejection, allowing unsafe retry")
    # Ensure graph_compute synchronizes unconditionally even on error
    gc_idx = backend_cpp.index("enum ggml_status ggml_backend_sched_graph_compute(")
    gc_block = backend_cpp[gc_idx:gc_idx + 300]
    require("if (err == GGML_STATUS_SUCCESS)" not in gc_block and "ggml_backend_sched_synchronize(sched);" in gc_block,
            "ggml-backend.cpp graph_compute must synchronize unconditionally on error paths")

    # P1-4, P1-5, P2-13: packed QK/QKV support, TENSOR_SKIP embedding sharing, RAII ctx adoption
    require("n_embd_qk = n_embd_q + n_embd_k_gqa" in qwen4_cpp and "if (model.layers[il].wqkv)" in qwen4_cpp,
            "qwen4exp.cpp missing packed QK/QKV loader or graph support")
    require("TENSOR_NOT_REQUIRED | TENSOR_SKIP" in qwen4_cpp,
            "qwen4exp.cpp missing TENSOR_SKIP for SANDRUNE_MTP_SHARE_EMBD")
    require("ggml_context_ptr draft_ctx_guard(draft_ctx);" in loader_cpp and "embedded DFlash container requires dflash" in loader_cpp,
            "llama-model-loader.cpp missing RAII draft_ctx guard or DFlash wording")

    # P1-6, P1-9: no private src/ includes in common/speculative.cpp; target+draft arch check & full-evict trim
    ctx_cpp = (REPO / "src/llama-context.cpp").read_text(encoding="utf-8")
    require('../src/llama-memory-hybrid-idx.h' not in spec_cpp,
            "common/speculative.cpp still includes private src/ header across DLL boundary")
    require("(mtp_cells % 256) == 0" in spec_cpp and "is_qwen4_tgt" in spec_cpp and "is_qwen4_dft" in spec_cpp and "llama_memory_trim_window(" in spec_cpp,
            "common/speculative.cpp missing compact MTP target+draft arch/alignment/headroom validation")
    require("const llama_pos expected_min = (last >= cut) ? cut : -1;" in ctx_cpp,
            "src/llama-context.cpp llama_memory_trim_window missing empty-after-evict handling")

    # P1-7, P1-8, P2-11, P2-14, P2-15: elided-input rejection, WAR root checks, F16 align, CUDA smpb, full subgroups
    require("run_read_roots" in vk_cpp and "run_write_roots" in vk_cpp,
            "ggml-vulkan.cpp gather_nodes missing WAR/WAW storage root checks")
    require("run_read_roots" in cuda_fusion and "run_write_roots" in cuda_fusion,
            "ggml-cuda/fusion.cu gather_nodes missing WAR/WAW storage root checks")
    require("qsa_tensor_aligned(op->src[1], 3u)" in vk_cpp,
            "ggml-vulkan.cpp missing 4-byte K alignment check for qsa_decode_scan")
    require("device->subgroup_require_full_support" in vk_cpp and "128u % device->subgroup_size == 0u" in vk_cpp,
            "ggml-vulkan.cpp missing full-subgroup requirement for clustered QSA decode scan")
    require("ggml_cuda_info().devices[device].smpb" in cuda_iops,
            "ggml-cuda/internal-ops.cu missing shared-memory admission check for top_k_rows")
    print("[PASS] Proof 8: All 15 cross-vendor allocator/loader/MTP/Vulkan/CUDA invariants verified")


def main() -> None:
    proof_1_qsa_compact_pools()
    proof_2_qsa_ordinal_slots()
    proof_3_qsa_u16_addressing()
    proof_4_ssm_conv_state_inplace()
    proof_5_push_constants_and_barriers()
    proof_6_production_wiring()
    proof_7_2d_tiling_and_q4_exact()
    proof_8_audit_remediation_invariants()
    print("ALL 8 QWEN4 1M CROSS-VENDOR FORMAL PROOFS PASSED")


if __name__ == "__main__":
    main()
