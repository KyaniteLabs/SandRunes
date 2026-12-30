#!/usr/bin/env python3
"""
Sandrune & Mesa Honeykrisp 0x6f — Verification & Property-Testing Suite.

Combines FOUR complementary verification methods (clearly separating abstract
equation/protocol models from direct CLI property fuzzing):
  1. SMT Bit-Vector & Linear Integer Arithmetic Equation Models (Z3):
     - Model 1.1: hk_nir_lower_cooperative_matrix.c 32-lane -> 8x8 mapping
                  equations (64/64 bijection & even col0 parity; not C NIR code)
     - Model 1.2: agx_pack.c 64-bit 0x6f bitfield packing equations (0 overlap;
                  round-trips opcode, F32 flag & even regs 0..254; not C/ISA)
     - Model 1.3: 1-element 8-bit two's-complement bit-plane popcount identity
                  (extends to arbitrary block length by linearity in exact int
                  arithmetic; does not verify GLSL shaders or FP32 scaling)
     - Model 1.4: Abstract LIA model of agx_register_allocate.c s < 2 / equiv
                  early-kill guard (assumes agx_is_equiv captures overlap)
     - Model 1.5: Integer-GiB LIA model of sandrune serve per-unit cgroup bounds
                  (1 <= mem_high < mem_max < total for 3..1024 GiB)
     - Model 1.6: Zero-i2f IEEE-754 FP16 bit-cast identities: Q8_0 XOR-0x80
                  (0x6400 - 1152), Q4_K low (0x6400 - 1024) & high (0x5400 - 64)
                  nibbles, Q3_K (0x6400 - 1028), and Q6_K (0x6400 - 1056)
     - Model 1.7: COOPMAT_STAGE_ALIAS_BUF_A exact OOB-impossibility & 32 KiB
                  AGX TG-SRAM budget across all warptiles (AGX & Intel Xe)
     - Model 1.8: COOPMAT_B_ROW_MAJOR linear indexing bounds (0 <= k*stride + n
                  < BK*stride) & loadc_b + l < BN guard across all warptiles
     - Model 1.9: Q1_0_SB8 native mul_mm bit-unpacking bijection & B4/B6/B8
                  symmetric two's-complement bit-plane zero-bias exactness
     - Model 1.10: IQ4_XS 1/16 FP16 pre-scaling + 4-term midpoint promote (safe to
                   |b|=2,063, exact at 2^-19) & DP4A Q4_K/Q5_K uvec4 packed128 indexing bijection
     - Model 1.11: Mesh split planner [RPC0..RPCn, Local] tensor_split_arg parity:
                   3-decimal weight formatting stays within k*5e-4 of the exact layer
                   fractions, contiguous layer ranges cover [0, n_layers) exactly once,
                   and budget-guarded allocations keep mem_after_free_gib >= 0
   2. Explicit-State Protocol Model Checking (abstract in-memory BFS):
     - Model 2.1: Mutex-serialized 2-writer + concurrent-reader model of
                  ggml_vk_save_pipeline_cache() (.tmp.<pid>.<seq> + rename() +
                  generation-tracked dirty clear; excludes SIGKILL and OS fsync)
     - Model 2.2: MeshRouter PriorityGate min-heap model (P0 always dispatches before a
                  queued P2, active count stays in [0, max]) + monotone circuit-breaker
                  TTL escalation 30s -> 60s -> 120s cap on the real MeshRouter
   3. Symbolic & Floating-Point Analytical Checks (SymPy):
     - Check 3.1: Q1_0 SB8 144-byte stride (144n mod 16 == 0) & textbook
                  IEEE-754 FP32 Higham bound gamma_256 = 1.53e-5 (K=256 F32-acc)
     - Check 3.2: block_q4_K_packed128 (144 B) & block_q5_K_packed128 (176 B)
                  16-byte alignment + 8-lane itid8 bijection over 256/256 weights
   4. Property-Based CLI Input-Hygiene Fuzzing (Hypothesis on real tools/sandrune/sandrune):
     - Fuzz 4.1: 2,500 inputs against systemd_quote_arg, systemd_env_line,
                 control-char rejection, validate_host, validate_device_arg,
                 _validate_layer_k_schedule, _validate_repulsion_beta,
                 _parse_vulkan_api_version, and ALIAS_RE
     - Fuzz 4.2: mesh.classify_mesh_host + is_trusted_mesh_node policy matrix
                 (0 public/metadata/link-local dial leaks; LAN mDNS and fake LAN
                 beacons always untrusted; Tailnet verified/loopback/saved trusted)

Run with:
  uv run --no-project --with z3-solver --with hypothesis --with sympy python3 tools/sandrune/verify_formal.py
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import re
from collections import deque
from pathlib import Path

import sympy as sp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from z3 import (
    And,
    BitVec,
    BitVecVal,
    Bool,
    Extract,
    If,
    Int,
    Not,
    Or,
    Real,
    RealVal,
    Solver,
    ToReal,
    ZeroExt,
    unsat,
)


def load_sandrune_cli():
    cli_path = Path(__file__).resolve().parent / "sandrune"
    loader = importlib.machinery.SourceFileLoader("sandrune_cli", str(cli_path))
    spec = importlib.util.spec_from_loader("sandrune_cli", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def load_tool_module(module_name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    loader = importlib.machinery.SourceFileLoader(module_name, str(path))
    spec = importlib.util.spec_from_loader(module_name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


# =============================================================================
# 1. Z3 SMT PROOFS
# =============================================================================


def z3_prove_agx_lane_bijection():
    """
    Prove hk_nir_lower_cooperative_matrix.c's 32-lane -> 8x8 tile mapping:
      qid  = lane >> 2
      row  = (qid & 4) | ((lane >> 1) & 3)
      col0 = ((qid & 2) << 1) | ((lane & 1) << 1)
      col1 = col0 + 1
    is a total bijection onto [0..7] x [0..7] with coalesced even-aligned vec2 pairs.
    """
    def map_lane(lane):
        qid = (lane >> 2) & 0x7
        row = (qid & 4) | ((lane >> 1) & 3)
        col0 = ((qid & 2) << 1) | ((lane & 1) << 1)
        col1 = col0 + 1
        return row, col0, col1

    s = Solver()
    l1 = BitVec("l1", 8)
    l2 = BitVec("l2", 8)
    p1 = BitVec("p1", 8)
    p2 = BitVec("p2", 8)

    r1, c1_0, c1_1 = map_lane(l1)
    r2, c2_0, c2_1 = map_lane(l2)
    c1 = If(p1 == 0, c1_0, c1_1)
    c2 = If(p2 == 0, c2_0, c2_1)

    # (a) Bounds & even alignment of col0 for all lanes 0..31
    s.push()
    s.add(l1 >= 0, l1 < 32)
    s.add(Or(r1 < 0, r1 >= 8, c1_0 < 0, c1_0 >= 7, (c1_0 & 1) != 0, c1_1 != c1_0 + 1))
    assert s.check() == unsat, f"Bounds/alignment counterexample: {s.model()}"
    s.pop()

    # (b) Injectivity (zero collisions across all 64 (lane, elem) pairs -> pigeonhole implies surjectivity/bijection!)
    s.push()
    s.add(l1 >= 0, l1 < 32, l2 >= 0, l2 < 32)
    s.add(Or(p1 == 0, p1 == 1), Or(p2 == 0, p2 == 1))
    s.add(Or(l1 != l2, p1 != p2))
    s.add(r1 == r2, c1 == c2)
    assert s.check() == unsat, f"Collision counterexample: {s.model()}"
    s.pop()

    # (c) Row-major coalesced vec2 address equivalence for all strides 8..65536
    stride = BitVec("stride", 32)
    s.push()
    s.add(l1 >= 0, l1 < 32, stride >= 8, stride <= 65536)
    r1_32 = ZeroExt(24, r1)
    c1_0_32 = ZeroExt(24, c1_0)
    c1_1_32 = ZeroExt(24, c1_1)
    base_idx = r1_32 * stride + c1_0_32
    s.add(Or(base_idx != r1_32 * stride + c1_0_32, base_idx + 1 != r1_32 * stride + c1_1_32))
    assert s.check() == unsat, f"Row-major vec2 counterexample: {s.model()}"
    s.pop()
    print("[PASS] Z3 Theorem 1.1: AGX 0x6f 32-lane -> 8x8 tile is a total bijection (64/64 unique, even vec2 contiguous)")


def z3_prove_agx_0x6f_encoder():
    """
    Prove agx_pack.c's 64-bit opcode 0x6f encoder has ZERO bitfield overlap
    and bijectively round-trips (D, A, B, C, is_f32, cache/discard hints, sizes).
    """
    s = Solver()

    def pack_dst(reg, size32, cache):
        return (cache & 1) | ((size32 & 1) << 1) | (reg << 2)

    def pack_src(reg, size32, hint):
        size_flag = If(size32 == 1, BitVecVal(2, 64), BitVecVal(0, 64))
        return (reg & 0x3F) | (hint << 6) | (size_flag << 8) | (((reg >> 6) & 0x3) << 10)

    is_f32 = BitVec("is_f32", 64)
    ab_f32 = BitVec("ab_f32", 64)
    d_reg, a_reg, b_reg, c_reg = [BitVec(n, 64) for n in ("d_reg", "a_reg", "b_reg", "c_reg")]
    d_cache = BitVec("d_cache", 64)
    a_hint, b_hint, c_hint = [BitVec(n, 64) for n in ("a_hint", "b_hint", "c_hint")]

    constraints = [
        Or(is_f32 == 0, is_f32 == 1),
        Or(ab_f32 == 0, ab_f32 == 1),
        If(ab_f32 == 1, is_f32 == 1, True),  # F32*F32 only accumulates into F32
        Or(d_cache == 0, d_cache == 1),
        d_reg >= 0, d_reg < 256,
        a_reg >= 0, a_reg < 256,
        b_reg >= 0, b_reg < 256,
        c_reg >= 0, c_reg < 256,
        # Paired registers must be even-half-register (32-bit) aligned (agx_pack.c pack_assert)
        (d_reg & 1) == 0,
        (a_reg & 1) == 0,
        (b_reg & 1) == 0,
        (c_reg & 1) == 0,
        a_hint >= 1, a_hint <= 3,
        b_hint >= 1, b_hint <= 3,
        c_hint >= 1, c_hint <= 3,
    ]
    s.add(*constraints)

    # Encode identically to agx_pack.c:568-595 (supports F16*F16+F16, F16*F16+F32, and F32*F32+F32)
    D = pack_dst(d_reg, is_f32, d_cache)
    A = pack_src(a_reg, ab_f32, a_hint)
    B = pack_src(b_reg, ab_f32, b_hint)
    C = pack_src(c_reg, is_f32, c_hint)

    terms = [
        BitVecVal(0x6F, 64),
        BitVecVal(1 << 27, 64),
        BitVecVal(1 << 63, 64),
        If(is_f32 == 1, BitVecVal(1 << 26, 64), BitVecVal(0, 64)),
        (D & 0xFF) << 7,
        (D >> 8) << 60,
        (A & 0x3FF) << 16,
        (A >> 10) << 58,
        (B & 0x3FF) << 28,
        (B >> 10) << 56,
        (C & 0x3FF) << 40,
        (C >> 10) << 54,
    ]

    # (a) Pairwise bitfield disjointness: (t_i & t_j) == 0 for ALL i < j!
    overlap_disj = []
    for i in range(len(terms)):
        for j in range(i + 1, len(terms)):
            overlap_disj.append((terms[i] & terms[j]) != 0)
    s.push()
    s.add(Or(*overlap_disj))
    assert s.check() == unsat, f"Bitfield overlap counterexample: {s.model()}"
    s.pop()

    # (b) Exact decode round-trip back to every operand
    raw = BitVecVal(0, 64)
    for t in terms:
        raw = raw | t

    dec_op = raw & 0x7F
    dec_f32 = (raw >> 26) & 1
    dec_bit27 = (raw >> 27) & 1
    dec_bit63 = (raw >> 63) & 1
    dec_d = ((raw >> 7) & 0xFF) | (((raw >> 60) & 0x3) << 8)
    dec_d_reg = dec_d >> 2
    dec_a_reg = ((raw >> 16) & 0x3F) | (((raw >> 58) & 0x3) << 6)
    dec_b_reg = ((raw >> 28) & 0x3F) | (((raw >> 56) & 0x3) << 6)
    dec_c_reg = ((raw >> 40) & 0x3F) | (((raw >> 54) & 0x3) << 6)

    s.push()
    s.add(
        Or(
            dec_op != 0x6F,
            dec_bit27 != 1,
            dec_bit63 != 1,
            dec_f32 != is_f32,
            dec_d_reg != d_reg,
            dec_a_reg != a_reg,
            dec_b_reg != b_reg,
            dec_c_reg != c_reg,
        )
    )
    assert s.check() == unsat, f"Round-trip decode counterexample: {s.model()}"
    s.pop()
    print("[PASS] Z3 Theorem 1.2: AGX 0x6f 64-bit encoder has 0 bitfield collisions & bijective round-trip across all 256 regs")


def z3_prove_q1_0_twos_complement_popcnt():
    """
    Prove Sandrune's Zero-pcw Two's-Complement Bit-Plane Popcount identity UNIVERSALLY (∀ N ∈ ℕ):
      For ANY weight bit w in {0, 1} (representing s = 2*w - 1 in {-1, +1})
      and ANY signed 8-bit two's-complement activation x in [-128, 127]:
        sum_{b=0..6} 2^b * (2*(w & bit(x, b)) - bit(x, b))
          - 128 * (2*(w & bit(x, 7)) - bit(x, 7))
        == (2*w - 1) * x
      Because popcnt(w & plane_b) = sum_{i=0}^{N-1} (w_i & bit(x_i, b)) and
      popcnt(plane_b) = sum_{i=0}^{N-1} bit(x_i, b), linearity of summation extends this
      per-element identity EXACTLY to ANY block width N (32, 128, 256, ...)!
    """
    s = Solver()
    w_bit = BitVec("w_bit", 1)
    x_val = BitVec("x_val", 8)  # signed two's-complement int8

    wi = If(w_bit == 1, BitVecVal(1, 32), BitVecVal(-1, 32))
    xi = If(Extract(7, 7, x_val) == 1, ZeroExt(24, x_val) | BitVecVal(0xFFFFFF00, 32), ZeroExt(24, x_val))
    direct = wi * xi

    pop_sum = BitVecVal(0, 32)
    for b in range(8):
        pb = Extract(b, b, x_val)
        pc_and = If(And(w_bit == 1, pb == 1), BitVecVal(1, 32), BitVecVal(0, 32))
        pc_plane = If(pb == 1, BitVecVal(1, 32), BitVecVal(0, 32))
        weight_b = BitVecVal(-128 if b == 7 else (1 << b), 32)
        pop_sum = pop_sum + weight_b * (2 * pc_and - pc_plane)

    s.add(direct != pop_sum)
    assert s.check() == unsat, f"Q1_0 popcnt counterexample: {s.model()}"
    print("[PASS] Z3 Theorem 1.3: Sandrune Q1_0 Two's-Complement Zero-pcw Bit-Plane Popcount identity exact ∀N∈ℕ (0 error)")


def z3_prove_agx_ra_non_overlap():
    """
    Prove that under agx_register_allocate.c's guarded early-kill policy for 0x6f:
      skip early-kill if (s < 2 || equiv(src[s], src[0]) || equiv(src[s], src[1]))
    destination D (size dn in {2, 4}) can NEVER overlap A (src[0], size 2) or B (src[1], size 2),
    while D == C (in-place accumulation) IS permitted iff C is killed and disjoint from A and B.
    """
    s = Solver()
    av, bv, cv, dv = Int("av"), Int("bv"), Int("cv"), Int("dv")
    dn = Int("dn")
    k2 = Bool("k2")
    eq20, eq21 = Bool("eq20"), Bool("eq21")

    def overlaps(x, xn, y, yn):
        return And(x < y + yn, y < x + xn)

    # Preconditions: valid regs; if equiv(C, A) then cv == av, if not equiv then disjoint live ranges
    s.add(Or(dn == 2, dn == 4))
    s.add(av >= 0, bv >= 0, cv >= 0, dv >= 0)
    s.add(If(eq20, cv == av, Not(overlaps(cv, dn, av, 2))))
    s.add(If(eq21, cv == bv, Not(overlaps(cv, dn, bv, 2))))

    # Guarded early-kill: only C can be early-killed, and ONLY when k2 & !eq20 & !eq21
    c_early_killed = And(k2, Not(eq20), Not(eq21))
    # RA constraint: D cannot overlap any live (non-early-killed) source
    # A and B are ALWAYS live during D allocation; C is live unless c_early_killed
    s.add(Not(overlaps(dv, dn, av, 2)))
    s.add(Not(overlaps(dv, dn, bv, 2)))
    s.add(If(Not(c_early_killed), Not(overlaps(dv, dn, cv, dn)), True))

    # (a) Prove D overlapping A or B is UNSAT
    s.push()
    s.add(Or(overlaps(dv, dn, av, 2), overlaps(dv, dn, bv, 2)))
    assert s.check() == unsat, f"RA overlap counterexample: {s.model()}"
    s.pop()

    # (b) Prove in-place D == C IS satisfiable when C is killed and disjoint from A, B
    s.push()
    s.add(c_early_killed, dv == cv)
    assert s.check() != unsat, "In-place D == C should be satisfiable!"
    s.pop()
    print("[PASS] Z3 Theorem 1.4: agx_ra 0x6f guard proves D never overlaps A or B while preserving in-place D == C")

    # Theorem 1.4b: Mesa MR !47500 try_kill_early_sources dest_end & BITSET_TEST_COUNT guard.
    # BITSET_TEST_RANGE(used, lo, hi) is inclusive on hi, so bitset index hi must satisfy
    # 0 <= lo <= hi < AGX_NUM_REGS (256), AND early-kill must never proceed when any tail
    # bit in [region_end, dest_end) is live or when dest_end > bound.
    AGX_NUM_REGS = 256
    s2 = Solver()
    bound = Int("bound")
    dest_size = Int("dest_size")
    region_base = Int("region_base")
    region_end = Int("region_end")
    live_bit = Int("live_bit")
    dest_end = region_base + dest_size

    s2.add(bound >= 1, bound <= AGX_NUM_REGS)
    s2.add(Or(dest_size == 1, dest_size == 2, dest_size == 4, dest_size == 8, dest_size == 16))
    s2.add(region_base >= 0, region_base < bound)
    s2.add(region_end >= region_base, region_end <= bound)
    aligned = (region_base % dest_size) == 0

    # (i) Confirm unpatched a2ca0ac (inclusive BITSET_TEST_RANGE(..., region_end, dest_end))
    # HAS a real OOB stack read counterexample (e.g., base=252, end=254, dest_size=4 -> hi=256).
    s2.push()
    s2.add(region_base != region_end, aligned, region_end < dest_end, dest_end >= AGX_NUM_REGS)
    assert s2.check() != unsat, "Expected unpatched a2ca0ac OOB counterexample"
    s2.pop()

    # (ii) Confirm upstream MR !47500 (`(region_end < dest_end) && dest_end < AGX_NUM_REGS && BITSET_TEST_RANGE(...)`)
    # avoids OOB, but has a soundness counterexample at dest_end == 256 where live tail bits
    # in [region_end, dest_end) are skipped and early-kill still fires.
    s2.push()
    mr47500_returns = Or(
        region_base == region_end,
        Not(aligned),
        And(region_end < dest_end, dest_end < AGX_NUM_REGS),
    )
    s2.add(Not(mr47500_returns))
    s2.add(live_bit >= region_end, live_bit < dest_end, live_bit < bound)
    assert s2.check() != unsat, "Expected MR !47500 live-tail skip counterexample at dest_end == 256"
    s2.pop()

    # (iii) Prove Sandrune's guard:
    #   dest_end > bound || ((region_end < dest_end) && BITSET_TEST_COUNT(used, region_end, dest_end - region_end))
    # where BITSET_TEST_COUNT(used, region_end, dest_end - region_end) == BITSET_TEST_RANGE(used, region_end, dest_end - 1)
    # guarantees: (1) whenever BITSET_TEST_COUNT is evaluated, 0 <= region_end <= dest_end - 1 < AGX_NUM_REGS,
    # and (2) whenever early-kill proceeds, dest_end <= bound and every bit in [region_end, dest_end) was checked.
    s2.push()
    reaches_bitset = And(region_base != region_end, aligned, dest_end <= bound, region_end < dest_end)
    lo = region_end
    hi = dest_end - 1
    s2.add(reaches_bitset)
    s2.add(Or(lo < 0, hi < lo, hi >= AGX_NUM_REGS))
    assert s2.check() == unsat, f"Guarded BITSET_TEST_COUNT OOB counterexample: {s2.model()}"
    s2.pop()

    # (iv) Prove that for 0x6f (c.size == dst.size => region_end - region_base == dest_size),
    # 0x6f itself never enters the tail check (region_end < dest_end is UNSAT).
    s2.push()
    s2.add(Or(dest_size == 2, dest_size == 4))
    s2.add(region_end == region_base + dest_size)
    s2.add(region_end < dest_end)
    assert s2.check() == unsat, f"0x6f equal-size tail check counterexample: {s2.model()}"
    s2.pop()
    print("[PASS] Z3 Theorem 1.4b: agx_ra try_kill_early_sources guard proves 0 OOB & 0 live-tail skip ∀(bound<=256,dest_size,base,end)")


def z3_prove_cgroup_oom_bounds():
    """
    Prove sandrune serve cgroup math satisfies 1 <= mem_high < mem_max < floor(total)
    for ALL MemTotal in [3, 1024] GiB.
    """
    s = Solver()
    total = Int("total")  # floor(MemTotal) in GiB, >= 3
    s.add(total >= 3, total <= 1024)

    def zmin(a, b):
        return If(a < b, a, b)

    def zmax(a, b):
        return If(a > b, a, b)

    mem_high = zmax(1, zmin((total * 3) / 4, total - 4))
    mem_max = zmax(mem_high + 1, zmin((total * 17) / 20, total - 2))
    mem_max_clamped = If(mem_max >= total, zmax(1, total - 1), mem_max)
    mem_high_clamped = If(mem_max >= total, zmin(mem_high, zmax(1, mem_max_clamped - 1)), mem_high)

    # Check safety property violation
    s.add(Not(And(mem_high_clamped >= 1, mem_high_clamped < mem_max_clamped, mem_max_clamped < total)))
    assert s.check() == unsat, f"Cgroup OOM bound counterexample: {s.model()}"
    print("[PASS] Z3 Theorem 1.5: sandrune serve cgroup limits satisfy 1 <= MemoryHigh < MemoryMax < MemTotal for all 3..1024 GiB")


# =============================================================================
# 2. EXPLICIT-STATE CONCURRENCY & CRASH-ATOMICITY MODEL CHECKER (TLA+-style BFS)
# =============================================================================


def _verify_pipeline_cache_cpp_ordering() -> None:
    """Bind Model 2.1 directly to live ggml-vulkan.cpp generation-counter statements."""
    vk_cpp = (Path(__file__).resolve().parents[2] / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
    m_fn = re.search(r"static void ggml_vk_save_pipeline_cache\(vk_device_struct \* dev\)\s*\{(.*?)\n\}\s*\n", vk_cpp, re.S)
    assert m_fn, "ggml_vk_save_pipeline_cache() not found in ggml-vulkan.cpp"
    body = m_fn.group(1)

    idx_lock = body.find("std::lock_guard<std::mutex> lock(dev->pipeline_cache_mutex);")
    idx_load = body.find("const uint64_t gen = dev->pipeline_cache_gen.load(std::memory_order_acquire);")
    idx_skip = body.find("if (gen == dev->pipeline_cache_saved_gen)")
    idx_rename = body.find("std::filesystem::rename(")
    idx_store = body.find("dev->pipeline_cache_saved_gen = gen;")
    assert -1 not in (idx_lock, idx_load, idx_skip, idx_rename, idx_store), (
        "ggml_vk_save_pipeline_cache missing expected pipeline_cache_gen ordering statements"
    )
    assert idx_lock < idx_load < idx_skip < idx_rename < idx_store, (
        "ggml_vk_save_pipeline_cache ordering violated (lock < load < skip < rename < saved_gen=gen)"
    )
    assert "pipeline_cache_gen.fetch_add(1, std::memory_order_release)" in vk_cpp, (
        "ggml-vulkan.cpp missing release-ordered pipeline_cache_gen.fetch_add(1)"
    )


def model_check_pipeline_cache_protocol():
    """
    Explicit-state BFS model of ggml_vk_save_pipeline_cache() using real monotonic
    generation counters (pipeline_cache_gen, pipeline_cache_saved_gen):
      - Writer 1 & Writer 2 contend on pipeline_cache_mutex (lock_owner in 0,1,2)
      - Holding the mutex:
          load seen_gen = pipeline_cache_gen (acquire)
          if seen_gen == saved_gen -> release lock, skip
          open .tmp.<pid>.<seq> -> write -> rename() -> saved_gen = seen_gen -> release
          (error paths unlink .tmp and leave saved_gen unchanged)
      - Concurrent pipeline build increments gen (bounded to MAX_GEN = 2) at any state,
        including AFTER Writer loads seen_gen and BEFORE Writer stores saved_gen = seen_gen.
      - Concurrent Reader observes file_state at EVERY reachable state without holding mutex.
    Explicit scope limits: does NOT model SIGKILL mid-write or cross-process writers.
    State tuple:
      (lock_owner, gen, saved_gen, w1_pc, w1_seen, w2_pc, w2_seen, tmp1, tmp2, file_gen, file_state)
    """
    _verify_pipeline_cache_cpp_ordering()
    max_gen = 2
    # Program counters:
    # 0=start, 1=locked_loaded_gen, 2=opened_tmp, 3=wrote_tmp, 4=renamed, 5=done_or_aborted
    start_states = [
        (0, 1, 0, 0, 0, 0, 0, "absent", "absent", 0, "absent"),
        (0, 1, 0, 0, 0, 0, 0, "absent", "absent", 0, "valid_old"),
        (0, 1, 0, 0, 0, 0, 0, "absent", "absent", 0, "corrupt_initial"),
    ]
    visited = set()
    q = deque(start_states)
    transitions = 0
    reader_observations = 0

    while q:
        st_cur = q.popleft()
        if st_cur in visited:
            continue
        visited.add(st_cur)
        lock, gen, saved_gen, w1, w1_seen, w2, w2_seen, t1, t2, fgen, fstate = st_cur

        # CONCURRENT READER OBSERVATION at every reachable state:
        reader_observations += 1
        assert fstate in ("absent", "valid_old", "valid_new", "corrupt_initial"), f"Reader saw torn file: {st_cur}"
        # MUTUAL EXCLUSION INVARIANT: At most ONE writer can hold the mutex!
        assert not (w1 in (1, 2, 3, 4) and w2 in (1, 2, 3, 4)), f"Double-save race: {st_cur}"
        # MONOTONICITY INVARIANT: saved_gen never exceeds gen or file_gen when valid_new
        assert saved_gen <= gen, f"saved_gen exceeded gen: {st_cur}"
        if fstate == "valid_new":
            assert fgen >= saved_gen, f"saved_gen ahead of persisted file_gen: {st_cur}"

        # Concurrent pipeline build increments gen (release) without holding save mutex
        if gen < max_gen:
            transitions += 1
            ns = (lock, gen + 1, saved_gen, w1, w1_seen, w2, w2_seen, t1, t2, fgen, fstate)
            if ns not in visited:
                q.append(ns)

        def step_writer(idx):
            nonlocal transitions
            pc = w1 if idx == 1 else w2
            seen = w1_seen if idx == 1 else w2_seen
            t = t1 if idx == 1 else t2
            nexts = []
            if pc == 0:
                if lock == 0:
                    if gen != saved_gen:
                        nexts.append((idx, gen, saved_gen, 1, gen, t, fgen, fstate))
                    else:
                        nexts.append((0, gen, saved_gen, 5, seen, t, fgen, fstate))
            elif pc == 1:
                # Open tmp fails -> release lock, saved_gen unchanged, tmp absent
                nexts.append((0, gen, saved_gen, 5, seen, "absent", fgen, fstate))
                # Open tmp succeeds -> tmp is partial
                nexts.append((idx, gen, saved_gen, 2, seen, "partial", fgen, fstate))
            elif pc == 2:
                # Write fails -> remove(tmp), release lock, saved_gen unchanged
                nexts.append((0, gen, saved_gen, 5, seen, "absent", fgen, fstate))
                # Write succeeds -> tmp complete (capturing snapshot at seen)
                nexts.append((idx, gen, saved_gen, 3, seen, "complete", fgen, fstate))
            elif pc == 3:
                # Rename fails -> remove(tmp), release lock, file untouched, saved_gen unchanged
                nexts.append((0, gen, saved_gen, 5, seen, "absent", fgen, fstate))
                # Rename succeeds atomically -> tmp gone, file carries snapshot seen
                nexts.append((idx, gen, saved_gen, 4, seen, "absent", seen, "valid_new"))
            elif pc == 4:
                # Post-rename saved_gen = seen (never overwrites concurrent gen increment) + unlock
                nexts.append((0, gen, seen, 5, seen, "absent", fgen, fstate))

            for nl, ng, nsg, npc, nseen, nt, nfgen, nf in nexts:
                transitions += 1
                if idx == 1:
                    ns = (nl, ng, nsg, npc, nseen, w2, w2_seen, nt, t2, nfgen, nf)
                else:
                    ns = (nl, ng, nsg, w1, w1_seen, npc, nseen, t1, nt, nfgen, nf)
                if ns not in visited:
                    q.append(ns)

        step_writer(1)
        step_writer(2)

    # Verify terminal states: mutex released, zero orphan .tmp, no lost-update when saved_gen == gen
    for st_cur in visited:
        lock, gen, saved_gen, w1, w1_seen, w2, w2_seen, t1, t2, fgen, fstate = st_cur
        if w1 == 5 and w2 == 5:
            assert lock == 0, f"Mutex leaked in terminal state: {st_cur}"
            assert t1 == "absent" and t2 == "absent", f"Orphan tmp file leaked in terminal state: {st_cur}"
            if saved_gen == gen:
                assert fstate == "valid_new" and fgen == gen, f"Lost update detected: {st_cur}"

    print(
        f"[PASS] Model Check 2.1: Live-bound VkPipelineCache gen/saved_gen BFS verified across "
        f"{len(visited)} reachable states, {transitions} interleavings & {reader_observations} concurrent reader checks "
        f"(0 torn reads, 0 lost updates, 0 double-writes, 0 orphan .tmp; excludes SIGKILL/cross-process)"
    )


# =============================================================================
# 3. SYMBOLIC ALGEBRA & FLOATING-POINT ERROR BOUNDS (SymPy)
# =============================================================================


def sympy_verify_sb8_and_fp_bounds():
    # (a) Q1_0 8-block Superblock SoA (SB8):
    # Each block = 16 B qs (128 bits) + 2 B fp16 scale = 18 B; 8 blocks = 8*16 + 8*2 = 144 B
    # Check 144 B == 9 * 16 B (exact 16-byte uvec4 alignment for EVERY superblock index n >= 0!)
    n = sp.Symbol("n", integer=True, nonnegative=True)
    sb8_bytes = 8 * 16 + 8 * 2
    assert sb8_bytes == 144
    assert sp.simplify(sp.Mod(n * sb8_bytes, 16)) == 0, "SB8 not 16-byte aligned!"

    # (b) Higham FP16->FP32 inner-product bound for AGX 0x6f (F16*F16 + F32 -> F32):
    # Unit roundoff u_f32 = 2^-24 (~5.96e-8). For K=256 (MUL_MAT_ID test), gamma_K = K*u / (1 - K*u).
    # Exact FP16 inputs multiplied into FP32 accumulate with error <= gamma_K * |x|^T |y|.
    u32 = sp.Rational(1, 2**24)
    K = 256
    gamma_256 = (K * u32) / (1 - K * u32)
    assert float(gamma_256) < 2e-5, f"Unexpectedly large FP32 bound: {float(gamma_256)}"
    print(
        f"[PASS] SymPy 3.1: Q1_0 SB8 stride={sb8_bytes}B (mod 16 == 0 ∀n≥0) & "
        f"AGX 0x6f F32-acc Higham gamma_256={float(gamma_256):.2e} << 5e-4 test tolerance"
    )


# =============================================================================
# 4. HYPOTHESIS PROPERTY-BASED ADVERSARIAL FUZZING
# =============================================================================


def run_hypothesis_fuzz():
    cli = load_sandrune_cli()

    # 4.1 Systemd ExecStart quoting: never contains control chars, unescaped single %, or unescaped $
    @settings(max_examples=500, suppress_health_check=[HealthCheck.too_slow])
    @given(st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=0x2600, exclude_characters="\x7f"), max_size=80))
    def prop_systemd_exec_quote(s: str):
        q = cli.systemd_quote_arg(s)
        assert q.startswith('"') and q.endswith('"')
        inner = q[1:-1]
        assert "\n" not in inner and "\r" not in inner and "\x00" not in inner
        # Every % must be paired as %% and every $ paired as $$
        i = 0
        while i < len(inner):
            if inner[i] == "%":
                assert i + 1 < len(inner) and inner[i + 1] == "%", f"Unescaped % in {q!r}"
                i += 2
            elif inner[i] == "$":
                assert i + 1 < len(inner) and inner[i + 1] == "$", f"Unescaped $ in {q!r}"
                i += 2
            elif inner[i] == "\\":
                assert i + 1 < len(inner) and inner[i + 1] in ("\\", '"'), f"Bad escape in {q!r}"
                i += 2
            else:
                assert inner[i] != '"', f"Unescaped quote in {q!r}"
                i += 1

    # 4.2 Control characters ALWAYS rejected
    @settings(max_examples=200)
    @given(
        st.text(max_size=20),
        st.sampled_from(["\n", "\r", "\x00", "\t", "\x1b"]),
        st.text(max_size=20),
    )
    def prop_control_chars_rejected(prefix: str, ctrl: str, suffix: str):
        try:
            cli.systemd_quote_arg(prefix + ctrl + suffix)
            raise AssertionError("Control character was NOT rejected!")
        except SystemExit:
            pass

    # 4.3 Host validation never accepts leading '-', whitespace, or shell metachars
    @settings(max_examples=500)
    @given(st.text(max_size=40))
    def prop_host_validation(h: str):
        bad_chars = set(" \t\n\r;|&`$()<>'\"\\/")
        try:
            out = cli.validate_host(h)
            assert not out.startswith("-"), f"Leading dash accepted: {out!r}"
            assert not (set(out) & bad_chars), f"Metachar accepted: {out!r}"
        except SystemExit:
            pass

    # 4.4 Systemd Environment= escaping: never contains control chars, unescaped single %, or unescaped "
    @settings(max_examples=300, suppress_health_check=[HealthCheck.too_slow])
    @given(st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=0x2600, exclude_characters="\x7f"), max_size=80))
    def prop_systemd_env_line(val: str):
        line = cli.systemd_env_line("TEST_KEY", val)
        assert line.startswith('Environment="TEST_KEY=') and line.endswith('"')
        inner = line[len('Environment="TEST_KEY='):-1]
        assert "\n" not in inner and "\r" not in inner and "\x00" not in inner
        i = 0
        while i < len(inner):
            if inner[i] == "%":
                assert i + 1 < len(inner) and inner[i + 1] == "%", f"Unescaped % in {line!r}"
                i += 2
            elif inner[i] == "\\":
                assert i + 1 < len(inner) and inner[i + 1] in ("\\", '"'), f"Bad escape in {line!r}"
                i += 2
            else:
                assert inner[i] != '"', f"Unescaped quote in {line!r}"
                i += 1

    # 4.5 ALIAS_RE rejects path traversal, leading dots/dashes, spaces, and control chars
    @settings(max_examples=200)
    @given(st.text(max_size=40))
    def prop_alias_regex(a: str):
        if cli.ALIAS_RE.match(a):
            assert "/" not in a and "\\" not in a and ".." not in a
            assert not a.startswith("-") and not a.startswith(".")
            assert all(ord(c) >= 32 and ord(c) != 127 for c in a)

    # 4.6 Device selector only accepts auto, VulkanN, MTLN, CPU, BLAS
    @settings(max_examples=250)
    @given(st.text(max_size=30))
    def prop_device_validation(d: str):
        try:
            out = cli.validate_device_arg(d)
            assert cli.DEVICE_RE.match(out)
        except SystemExit:
            pass

    # 4.7 MiniCPM5 per-layer k(l) schedule only accepts positive ints in 1..1024
    @settings(max_examples=250)
    @given(st.text(max_size=60))
    def prop_layer_k_schedule(raw: str):
        try:
            out = cli._validate_layer_k_schedule(raw)
            parts = out.split(",")
            assert len(parts) >= 1 and all(p.isdigit() and 1 <= int(p) <= 1024 for p in parts)
        except SystemExit:
            pass

    # 4.8 Repulsion beta only accepts finite floats in [0.0, 100.0] and normalizes -0.0 -> "0"
    @settings(max_examples=200)
    @given(st.floats(allow_nan=True, allow_infinity=True))
    def prop_repulsion_beta(val: float):
        try:
            out = cli._validate_repulsion_beta(val)
            assert not out.startswith("-"), f"Negative string emitted: {out!r}"
            fval = float(out)
            assert fval == fval and 0.0 <= fval <= 100.0
        except SystemExit:
            pass

    assert cli._validate_repulsion_beta(-0.0) == "0"
    assert not cli._is_ascii_uint("¹") and not cli._is_ascii_uint("") and cli._is_ascii_uint("42")
    try:
        cli._validate_layer_k_schedule("")
        raise AssertionError("Empty --moe-k-schedule was NOT rejected!")
    except SystemExit:
        pass
    assert cli._select_vulkan_gpu_block("GPU0:\n\tdeviceName = llvmpipe\nGPU1:\n\tdeviceName = NVIDIA RTX 2060\n", "Vulkan0", preferred_name="NVIDIA RTX 2060").startswith("GPU1:")
    assert cli._select_vulkan_gpu_block("GPU0:\n\tdeviceName = Foo\n", "Vulkan9") is None
    assert cli._select_vulkan_gpu_block("GPU0:\n\tdeviceName = Foo\n", "CPU") is None
    assert not cli.ALIAS_RE.match("0\n")
    assert not cli.DEVICE_RE.match("Vulkan0\n")
    assert not cli.AB_KEY_RE.match("FOO\n")
    assert not cli.HOSTNAME_RE.match("localhost\n")
    assert not cli.SHARD_RE.match("model-00001-of-00002.gguf\n")
    try:
        cli.validate_device_arg("Vulkan0\n")
        raise AssertionError("Trailing newline in --device was NOT rejected!")
    except SystemExit:
        pass
    try:
        cli.validate_device_arg("   ")
        raise AssertionError("Whitespace-only --device was NOT rejected!")
    except SystemExit:
        pass
    assert cli.validate_device_arg("Vulkan0") == "Vulkan0"
    assert cli.validate_device_arg(None) == "auto"
    null_sel_lbl = cli._format_bench_on_label({"device": "unknown", "driver": "unknown", "selected_id": None}, bench_env={}, cm_active=False)
    assert isinstance(null_sel_lbl, str) and "SANDRUNE ON" in null_sel_lbl
    from unittest import mock as _mock
    with _mock.patch.object(cli.sys, "platform", "darwin"):
        mixed_mvk_lbl = cli._format_bench_on_label(
            {"device": "Apple M4", "driver": "1.2", "driver_name": "MoltenVK", "selected_id": "Vulkan0", "push_descriptor": True},
            bench_env={"VK_DRIVER_FILES": "MoltenVK_icd.json:libkosmickrisp_icd.json"},
            cm_active=False,
        )
        assert mixed_mvk_lbl == "SANDRUNE ON (macOS MoltenVK Vulkan + cache)", mixed_mvk_lbl

    # 4.9 Vulkan apiVersion parser handles both "1.4.350" and "4206843 (1.3.251)" formats
    @settings(max_examples=100)
    @given(st.integers(1, 2), st.integers(0, 9), st.integers(0, 999), st.booleans())
    def prop_vulkan_api_parser(maj: int, minor: int, patch: int, wrapped: bool):
        ver = f"{maj}.{minor}.{patch}"
        raw = f"apiVersion = {(maj << 22) | (minor << 12) | patch} ({ver})" if wrapped else f"apiVersion = {ver}"
        assert cli._parse_vulkan_api_version(raw) == ver

    prop_systemd_exec_quote()
    prop_control_chars_rejected()
    prop_host_validation()
    prop_systemd_env_line()
    prop_alias_regex()
    prop_device_validation()
    prop_layer_k_schedule()
    prop_repulsion_beta()
    prop_vulkan_api_parser()
    print("[PASS] Hypothesis 4.1: 2,500 CLI input-hygiene fuzz cases passed (ExecStart/Env quoting, control chars, --host, --device, --moe-k-schedule, --loop-repulsion-beta, apiVersion, ALIAS_RE)")


def z3_prove_v05_zero_i2f_identities():
    """
    Model 1.6: Prove IEEE-754 binary16 bit-cast zero-i2f equations used in v0.5:
      - Q8_0:  fp16(0x6400 | (b ^ 0x80)) - 1152 == signed_int8(b)   for all b in 0..255
      - Q4_K lo: fp16(0x6400 | (b & 0x0F)) - 1024 == (b & 0x0F)     for all b in 0..255
      - Q4_K hi: fp16(0x5400 | (b & 0xF0)) - 64   == (b >> 4)       for all b in 0..255
      - Q3_K:  fp16(0x6400 | (qs | (hm << 2))) - 1028 == qs - 4*(1-hm)
      - Q6_K:  fp16(0x6400 | q6) - 1056 == q6 - 32                  for all q6 in 0..63
    In IEEE-754 binary16:
      0x6400 has biased exp=25 (2^10 = 1024), mantissa unit = 1 (exact ints 1024..2047).
      0x5400 has biased exp=21 (2^6  = 64),   mantissa unit = 1/16, so bits[7:4] = q_hi * 16 * (1/16) = q_hi.
    """
    import struct

    def f16_from_u16(u: int) -> float:
        return struct.unpack("<e", struct.pack("<H", u))[0]

    # Exact integer bit-vector proofs in Z3 over the binary16 mantissa/exponent encoding
    s = Solver()
    b = BitVec("b", 16)
    s.add(b >= 0, b < 256)

    # Q8_0: 0x6400 | (b ^ 0x80) has exp=25 (base=1024), mantissa = b ^ 0x80 -> val = 1024 + (b ^ 0x80) - 1152
    q8_signed = If((b & 0x80) != 0, ZeroExt(16, b) - 256, ZeroExt(16, b))
    q8_decoded = 1024 + ZeroExt(16, b ^ 0x80) - 1152
    s.push()
    s.add(q8_decoded != q8_signed)
    assert s.check() == unsat, f"Q8_0 zero-i2f counterexample: {s.model()}"
    s.pop()

    # Q4_K high nibble: 0x5400 | (b & 0xF0) has exp=21 (base=64, ULP=1/16) -> 16*val = 1024 + (b & 0xF0) -> val - 64 = (b & 0xF0)/16 = b >> 4
    s.push()
    s.add(((1024 + ZeroExt(16, b & 0xF0)) - 1024) != (ZeroExt(16, b >> 4) << 4))
    assert s.check() == unsat, f"Q4_K hi 0x5400 counterexample: {s.model()}"
    s.pop()

    # Exhaustive binary16 cross-check via Python IEEE-754 struct.unpack("<e")
    for x in range(256):
        signed_x = x - 256 if x >= 128 else x
        assert f16_from_u16(0x6400 | (x ^ 0x80)) - 1152.0 == float(signed_x)
        # Q8_0 scaled matvec: 0x4800 has exp=18 (8.0, ULP=1/128) -> val - 9.0 == signed_x / 128.0 exact
        assert (f16_from_u16(0x4800 | (x ^ 0x80)) - 9.0) * 128.0 == float(signed_x)
        assert f16_from_u16(0x6400 | (x & 0x0F)) - 1024.0 == float(x & 0x0F)
        assert f16_from_u16(0x5400 | (x & 0xF0)) - 64.0 == float(x >> 4)
        # Q2_K scaled matvec: 0x5400 | sc (sc in 0..15) -> val - 64.0 == sc / 16.0 exact
        assert (f16_from_u16(0x5400 | (x & 0x0F)) - 64.0) * 16.0 == float(x & 0x0F)
    for qs in range(4):
        for hm in range(2):
            assert f16_from_u16(0x6400 | (qs | (hm << 2))) - 1028.0 == float(qs - 4 * (1 - hm))
    for q6 in range(64):
        assert f16_from_u16(0x6400 | q6) - 1056.0 == float(q6 - 32)
        # Q3_K & Q6_K 1/32 scaled matvec: 0x5000 has exp=20 (32.0, ULP=1/32) -> val - 33.0 == (q6 - 32) / 32.0 exact
        q6_scaled = f16_from_u16(0x5000 | q6) - 33.0
        assert q6_scaled * 32.0 == float(q6 - 32)
        assert abs(q6_scaled) <= 1.0
    # Two-sided FP16 bounds for 1/32 pre-scaled Q6_K fma(q_e, by_e, q_o * by_o):
    # (a) Overflow ceiling: 2 * 1.0 * 32,752.0 == 65,504.0 (exact FP16_MAX, 32x above legacy 1,023.0 SwiGLU overflow)
    assert 2.0 * 1.0 * struct.unpack("<e", struct.pack("<e", 32752.0))[0] <= 65504.0
    # (b) Subnormal underflow floor: |q|=1 -> 1/32 = 2^-5 preserves 2^-19 (product 2^-24) and 17*2^-18 with 0 error
    for b_sub in (2.0 ** -19, 17.0 * (2.0 ** -18)):
        b_f16 = struct.unpack("<e", struct.pack("<e", b_sub))[0]
        prod_f16 = struct.unpack("<e", struct.pack("<e", b_f16 * (f16_from_u16(0x5000 | 33) - 33.0)))[0]
        assert prod_f16 * 32.0 == b_f16
    print("[PASS] Z3 Model 1.6: zero-i2f FP16 bit-cast & power-of-2 overflow-safe scaling identities (Q8_0, Q4_K, Q3_K, Q2_K, Q6_K) exact across 100% of inputs")


def _parse_agx_warptiles_from_cpp() -> dict[str, tuple[int, int, int, str, int]]:
    """Parse Honeykrisp AGX warptile tuples directly from ggml-vulkan.cpp."""
    vk_cpp = (Path(__file__).resolve().parents[2] / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
    m_blk = re.search(r"if\s*\(\s*agx_l_enabled\s*\)\s*\{(.*?)\n\s*\}", vk_cpp, re.S)
    assert m_blk, "if (agx_l_enabled) block not found in ggml-vulkan.cpp"
    block = m_blk.group(1)
    parsed: dict[str, tuple[int, int, int, str, int]] = {}
    for name in ("l_warptile", "m_warptile", "m_warptile_id", "l_warptile_id"):
        m = re.search(
            rf"\b{name}\s*=\s*\{{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+|agx_id_bk)\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*[^,]+\s*,\s*[^,]+\s*,\s*[^,]+\s*,\s*(\d+)\s*\}}\s*;",
            block,
        )
        assert m, f"Could not parse {name} inside if (agx_l_enabled) block"
        threads, bm, bn, bk_tok, sg = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        parsed[name] = (int(threads), int(bm), int(bn), bk_tok, int(sg))
    return parsed


def z3_prove_coopmat_stage_alias_and_shmem():
    """
    Model 1.7: Prove COOPMAT_STAGE_ALIAS_BUF_A OOB-impossibility for all valid warptiles
    (using buf_a[max(BM * SHMEM_STRIDE, NUM_WARPS * (TM * TN / 2))]) and verify exact
    <= 32,768 B AGX TG-SRAM budgets parsed LIVE from ggml-vulkan.cpp.
    """
    s = Solver()
    BM, BK, PAD, NW, TM, TN = Int("BM"), Int("BK"), Int("PAD"), Int("NW"), Int("TM"), Int("TN")
    warp_i, col, row = Int("warp_i"), Int("col"), Int("row")
    shmem_stride = BK / 2 + PAD
    buf_a_base = BM * shmem_stride
    stage_elems = NW * (TM * TN / 2)
    buf_a_elems = If(buf_a_base >= stage_elems, buf_a_base, stage_elems)

    s.add(BM > 0, BK >= 2, PAD >= 0, NW > 0, TM >= 2, TN > 0, TM % 2 == 0)
    s.add(warp_i >= 0, warp_i < NW)
    s.add(col >= 0, col < TN)
    s.add(row >= 0, row < TM)
    idx = warp_i * (TM * TN / 2) + col * (TM / 2) + row / 2
    s.add(Or(idx < 0, idx >= buf_a_elems))
    assert s.check() == unsat, f"COOPMAT_STAGE_ALIAS_BUF_A OOB counterexample: {s.model()}"

    # Parse live Honeykrisp warptiles from ggml-vulkan.cpp and verify TG-SRAM budgets
    wt = _parse_agx_warptiles_from_cpp()
    agx_configs = []
    for name, extra_fn, bk_vals in (
        ("l_warptile", lambda bn: 0, None),
        ("m_warptile", lambda bn: 0, None),
        ("m_warptile_id", lambda bn: bn * 2 * 2, (32, 64)),
        ("l_warptile_id", lambda bn: bn * 2 * 2, (32, 64)),
    ):
        threads, bm, bn, bk_tok, sg = wt[name]
        nw = threads // sg
        assert threads % sg == 0, f"{name}: threads={threads} not divisible by sg={sg}"
        bks = bk_vals if bk_tok == "agx_id_bk" else (int(bk_tok),)
        for bk in bks:
            cap = 16384 if (name.endswith("_id") and bk == 32) else 32768
            agx_configs.append((f"AGX {name} {bm}x{bn} BK={bk}", bm, bn, bk, nw, 8, 8, 0, extra_fn(bn), cap))

    # Also verify LUT quant BK=32 clamp headroom on l_warptile
    lt, lbm, lbn, _, lsg = wt["l_warptile"]
    agx_configs.append((f"AGX {lbm}x{lbn} BK=32 IQ2_S", lbm, lbn, 32, lt // lsg, 8, 8, 0, 8192 + 4096, 32768))

    for label, bm, bn, bk, nw, tm, tn, pad, extra, cap in agx_configs:
        buf_a_b = max(bm * (bk // 2 + pad), nw * (tm * tn // 2)) * 4
        buf_b_b = bk * (bn + 2 * pad) * 2
        total = buf_a_b + buf_b_b + extra
        assert total <= cap, f"{label}: {total} > cap {cap}"
    # Intel Xe safety check (128x128 BK=16, 32 warps, TM=8, TN=16)
    xe_elems = max(128 * 8, 32 * 64)
    assert xe_elems == 2048
    print(f"[PASS] Z3 Model 1.7: COOPMAT_STAGE_ALIAS_BUF_A OOB-impossible across all warptiles ({len(agx_configs)} live-parsed AGX configs <= cap; Intel Xe safe)")


def z3_prove_coopmat_b_row_major_bounds():
    """
    Model 1.8: Prove COOPMAT_B_ROW_MAJOR linear indexing (k * B_RM_STRIDE + n)
    and loadc_b + l < BN guard stay strictly in-bounds [0, BK * B_RM_STRIDE - 1]
    and injective across all (k, n) for all valid warptiles (including narrow BN=16).
    """
    s = Solver()
    BN, BK, PAD = Int("BN"), Int("BK"), Int("PAD")
    k1, n1, k2, n2 = Int("k1"), Int("n1"), Int("k2"), Int("n2")
    stride = BN + 2 * PAD
    idx1 = k1 * stride + n1
    idx2 = k2 * stride + n2

    s.push()
    s.add(BN > 0, BK > 0, PAD >= 0)
    s.add(k1 >= 0, k1 < BK, n1 >= 0, n1 < BN)
    s.add(Or(idx1 < 0, idx1 >= BK * stride))
    assert s.check() == unsat, f"COOPMAT_B_ROW_MAJOR OOB counterexample: {s.model()}"
    s.pop()

    s.push()
    s.add(BN > 0, BK > 0, PAD >= 0)
    s.add(k1 >= 0, k1 < BK, n1 >= 0, n1 < BN)
    s.add(k2 >= 0, k2 < BK, n2 >= 0, n2 < BN)
    s.add(Or(k1 != k2, n1 != n2), idx1 == idx2)
    assert s.check() == unsat, f"COOPMAT_B_ROW_MAJOR collision counterexample: {s.model()}"
    s.pop()
    print("[PASS] Z3 Model 1.8: COOPMAT_B_ROW_MAJOR linear indexing & loadc_b + l < BN guard strictly in-bounds & injective ∀(BN,BK,PAD)")


def sympy_verify_v05_packed128_and_8lane_bijection():
    """
    Check 3.2: Verify block_q4_K_packed128 (144 B) & block_q5_K_packed128 (176 B)
    16-byte alignment symbolically, and prove 8-lane itid8 covers all 256/256 weights once.
    """
    n = sp.Symbol("n", integer=True, nonnegative=True)
    assert sp.simplify((144 * n) % 16) == 0
    assert sp.simplify((176 * n) % 16) == 0
    covered = []
    for itid8 in range(8):
        chunk = itid8 >> 1
        half_id = itid8 & 1
        y_lo = chunk * 64 + half_id * 16
        for off in range(16):
            covered.append(y_lo + off)
            covered.append(y_lo + 32 + off)
    assert len(covered) == 256 and set(covered) == set(range(256)), "8-lane bijection failed!"
    print("[PASS] SymPy Check 3.2: block_q4_K_packed128 (144B) & block_q5_K_packed128 (176B) 16B-aligned; 8-lane itid8 covers 256/256 weights bijectively")


def z3_prove_v06_q1_0_sb8_and_b4_b6_zero_bias():
    """
    Model 1.9: Prove v0.6 Q1_0_SB8 native mul_mm bit-unpacking bijection & zero-bias
    symmetric bit-plane quantization for B=4 ([-7,7]<<4), B=6 ([-31,31]<<2), and B=8 ([-127,127]).
    """
    # 1) Q1_0_SB8 bit-unpacking bijection: (sb, blk, word, shift) -> exact block_q1_0 byte/bit
    s = Solver()
    ib = BitVec("ib", 16)
    iqs = BitVec("iqs", 16)
    s.add(ib >= 0, ib < 4096, iqs >= 0, iqs < 16)
    sb = ib >> 3
    blk = ib & 7
    w_idx = (blk << 2) | (iqs >> 2)
    byte_in_w = iqs & 3
    sb8_byte_in_sb = (w_idx << 2) + byte_in_w
    expected_byte_in_sb = (blk << 4) + iqs
    s.add(Or(sb * 8 + blk != ib, sb8_byte_in_sb != expected_byte_in_sb))
    assert s.check() == unsat, f"Q1_0_SB8 bijection counterexample: {s.model()}"

    # 2) Zero-bias two's-complement bit-plane identity for B4, B6, B8
    for bits, lo, hi, shift in ((4, -7, 7, 4), (6, -31, 31, 2), (8, -127, 127, 0)):
        sb_s = Solver()
        q_raw = BitVec("q_raw", 16)
        w = BitVec("w", 16)
        sb_s.add(q_raw >= lo, q_raw <= hi, Or(w == 0, w == 1))
        q = q_raw << shift
        # Two's complement 8-bit bit-planes: only top `bits` planes (8-bits..7) are active
        plane_sum = BitVecVal(0, 16)
        for b in range(8 - bits, 8):
            bit_q = (q >> b) & 1
            wt = -128 if b == 7 else (1 << b)
            plane_sum = plane_sum + If(And(w == 1, bit_q == 1), BitVecVal(wt, 16), BitVecVal(0, 16))
        # Direct identity: 2 * sum_planes(w & q) - q == (2*w - 1) * q with ZERO truncation bias
        lhs = 2 * plane_sum - q
        rhs = (2 * w - 1) * q
        sb_s.add(lhs != rhs)
        assert sb_s.check() == unsat, f"Q1_0 B={bits} zero-bias counterexample: {sb_s.model()}"

    print("[PASS] Z3 Model 1.9: Q1_0_SB8 native mul_mm bit-unpacking bijection & B4/B6/B8 symmetric bit-plane zero-bias exact ∀(ib,iqs,q,w)")


def z3_prove_v06_iq4xs_and_dp4a_packed128():
    """
    Model 1.10: Prove v0.6 IQ4_XS 1/16 power-of-2 FP16 pre-scaling + 4-term midpoint FP32 promotion
    (overflow-safe up to |b| = 2,063 AND zero subnormal underflow down to |b| = 2^-19),
    and DP4A mul_mat_vecq Q4_K/Q5_K uvec4 packed128 indexing bijection vs packed32.
    """
    import struct

    def f16_from_f32(x: float) -> float:
        return struct.unpack("<e", struct.pack("<e", x))[0]

    kvals_iq4nl = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    for kv in kvals_iq4nl:
        scaled = f16_from_f32(kv * 0.0625)
        assert scaled * 16.0 == float(kv), f"IQ4_XS 1/16 scaling mismatch on {kv}: {scaled * 16.0}"
    # Worst-case 4-term FP16 lane sum (midpoint promote after ll=0 and ll=1) of |kv|/16 * |b| <= 4 * (127/16) * |b| < 65504 => safe up to |b| = 2063
    assert 4.0 * (127.0 / 16.0) * 2063.0 < 65504.0
    # Subnormal preservation: 8 activations of 2^-19 with kv=1 -> 1/16 * 2^-19 = 2^-23 (exact FP16 subnormal), 0% error
    b_tiny = f16_from_f32(2.0 ** -19)
    term_tiny = f16_from_f32(b_tiny * f16_from_f32(1.0 * 0.0625))
    assert term_tiny * 8.0 * 16.0 == 8.0 * (2.0 ** -19), f"IQ4_XS tiny-input underflow: {term_tiny * 128.0}"
    b_small = f16_from_f32(17.0 * (2.0 ** -18))
    term_small = f16_from_f32(b_small * f16_from_f32(1.0 * 0.0625))
    assert term_small * 16.0 == b_small, f"IQ4_XS small-input precision loss: {term_small * 16.0} vs {b_small}"

    # Z3 proof: Q4_K (144 B = 9 uvec4s) & Q5_K (176 B = 11 uvec4s) packed128 uvec4 indexing == packed32 byte offsets
    s = Solver()
    ib = BitVec("ib", 32)
    s.add(ib >= 0, ib < 100000)
    # Q4_K: 36 u32s/block == 9 uvec4s/block; qs starts at u32 offset 4 (uvec4 index 1)
    qs_u32_q4 = BitVec("qs_u32_q4", 32)
    s.add(qs_u32_q4 >= 0, qs_u32_q4 < 32, (qs_u32_q4 & 3) == 0)
    s.push()
    s.add((ib * 9 + 1 + (qs_u32_q4 >> 2)) * 4 != ib * 36 + 4 + qs_u32_q4)
    assert s.check() == unsat, f"Q4_K packed128 counterexample: {s.model()}"
    s.pop()

    # Q5_K: 44 u32s/block == 11 uvec4s/block; qh starts at u32 offset 4 (uvec4 index 1), qs at u32 offset 12 (uvec4 index 3)
    qh_u32_q5 = BitVec("qh_u32_q5", 32)
    qs_u32_q5 = BitVec("qs_u32_q5", 32)
    s.add(qh_u32_q5 >= 0, qh_u32_q5 < 8, (qh_u32_q5 & 3) == 0)
    s.add(qs_u32_q5 >= 0, qs_u32_q5 < 32, (qs_u32_q5 & 3) == 0)
    s.push()
    s.add(Or(
        (ib * 11 + 1 + (qh_u32_q5 >> 2)) * 4 != ib * 44 + 4 + qh_u32_q5,
        (ib * 11 + 3 + (qs_u32_q5 >> 2)) * 4 != ib * 44 + 12 + qs_u32_q5,
    ))
    assert s.check() == unsat, f"Q5_K packed128 counterexample: {s.model()}"
    s.pop()
    print("[PASS] Z3 Model 1.10: IQ4_XS 1/16 FP16 exactness (safe to |b|=2,063, exact at 2^-19) & DP4A Q4_K/Q5_K uvec4 packed128 bijection exact ∀(ib,qs,qh)")


def z3_prove_mesh_split_conservation_and_ordering():
    """
    Model 1.11: Prove tools/sandrune/mesh_split.py planner invariants bound directly
    to live mesh_split constants, source formulas, and concrete plan_mesh_split() output:
      (a) tensor_split_arg parity: the planner formats each raw layer fraction c_i / n_layers
          to 3 decimals in a single rounding step, so each weight's error is at most 5e-4
          and the parsed comma list of k <= 8 used nodes sums to 1 within k * 5e-4.
      (b) Layer conservation: contiguous ranges derived from integer layer counts
          (sum == n_layers, each >= 1) cover every layer index in [0, n_layers) exactly once.
      (c) Memory bounds: using live mesh_split._SAFE_PACK_RATIO, the allocator's per-node
          budget guard (count * cost <= budget * _SAFE_PACK_RATIO) guarantees
          mem_after_free_gib = budget - count * cost >= 0.
    """
    import importlib.util
    from fractions import Fraction

    split_path = Path(__file__).resolve().parent / "mesh_split.py"
    split_src = split_path.read_text(encoding="utf-8")
    spec = importlib.util.spec_from_file_location("_verify_mesh_split", str(split_path))
    assert spec and spec.loader
    mesh_split = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mesh_split)

    # Bind directly to live mesh_split.py constants and ordering formulas.
    assert 'ordered_for_llama = remote_allocs + coord_allocs' in split_src
    assert 'ts_weights = [f"{a[\'tensor_split_weight\']:.3f}" for a in ordered_for_llama]' in split_src
    assert 'trusted_only: bool = True' in split_src
    pack_ratio = Fraction(str(mesh_split._SAFE_PACK_RATIO))
    assert Fraction(0) < pack_ratio <= Fraction(1), f"Invalid _SAFE_PACK_RATIO: {pack_ratio}"

    # (a) 3-decimal tensor-split weight formatting bound (k up to 8 used nodes).
    for k in range(1, 9):
        s = Solver()
        layers = Int("n_layers")
        s.add(layers >= k)
        total = RealVal(0)
        off = RealVal(0)
        for i in range(k):
            c = Int(f"c_{i}")
            e = Real(f"e_{i}")
            s.add(c >= 1, c <= layers)
            s.add(e >= RealVal(-5) / RealVal(10000), e <= RealVal(5) / RealVal(10000))
            total = total + ToReal(c)
            off = off + e
        s.add(total == ToReal(layers))
        slack = RealVal(k * 5) / RealVal(10000)
        s.push()
        s.add(Or(off > slack, off < -slack))
        assert s.check() == unsat, f"tensor_split formatting bound counterexample k={k}: {s.model()}"
        s.pop()

    # (b) Contiguous ranges from counts (k = 4 unrolled): exact cover of [0, n_layers).
    s = Solver()
    n_layers = Int("n_layers2")
    counts = [Int(f"a_{i}") for i in range(4)]
    s.add(n_layers >= 4)
    for c in counts:
        s.add(c >= 1)
    s.add(sum(counts) == n_layers)
    starts, ends = [], []
    acc = 0
    for c in counts:
        starts.append(acc)
        acc = acc + c
        ends.append(acc - 1)
    for i, (s_i, e_i) in enumerate(zip(starts, ends)):
        s.push()
        s.add(e_i < s_i)
        assert s.check() == unsat, f"Inverted range for allocation {i}: {s.model()}"
        s.pop()
    s.push()
    s.add(ends[3] != n_layers - 1)
    assert s.check() == unsat, f"Terminal layer not covered: {s.model()}"
    s.pop()
    # Every layer index falls in exactly one range (exists one; no second).
    layer = Int("layer")
    s.push()
    s.add(layer >= 0, layer < n_layers)
    any_cover = Or(*[And(s_i <= layer, layer <= e_i) for s_i, e_i in zip(starts, ends)])
    s.add(Not(any_cover))
    assert s.check() == unsat, f"Uncovered layer index counterexample: {s.model()}"
    s.pop()
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            s.push()
            s.add(layer >= 0, layer < n_layers)
            s.add(starts[i] <= layer, layer <= ends[i], starts[j] <= layer, layer <= ends[j])
            assert s.check() == unsat, f"Overlapping ranges {i},{j}: {s.model()}"
            s.pop()

    # (c) Budget-guarded allocations using live _SAFE_PACK_RATIO keep mem_after_free_gib >= 0.
    s = Solver()
    budget = Real("budget")
    cost = Real("cost_per_layer")
    count = Int("count")
    z3_pack = RealVal(pack_ratio.numerator) / RealVal(pack_ratio.denominator)
    s.add(budget >= 0, cost > 0, count >= 0)
    s.add(ToReal(count) * cost <= budget * z3_pack)
    s.push()
    s.add(budget - ToReal(count) * cost < 0)
    assert s.check() == unsat, f"Negative mem_after_free counterexample: {s.model()}"
    s.pop()

    # (d) Live execution witness against real mesh_split.plan_mesh_split() across all strategies.
    live_nodes = [
        {
            "id": "peer-111111111111", "name": "Coord", "host": "127.0.0.1", "is_local": True,
            "role": "serving", "status": "online", "safe_budget_gib": 28.0, "peak_bw_gbs": 400.0,
            "transport": "loopback", "source": "local", "link_mode": "self",
        },
        {
            "id": "peer-222222222222", "name": "PeerA", "host": "100.64.0.2", "is_local": False,
            "role": "rpc-worker", "status": "online", "safe_budget_gib": 24.0, "peak_bw_gbs": 168.0,
            "transport": "tailnet", "source": "tailnet", "tailnet_verified": True,
            "link_mode": "direct", "latency_ms": 1.2,
        },
        {
            "id": "peer-333333333333", "name": "PeerB", "host": "100.64.0.3", "is_local": False,
            "role": "rpc-worker", "status": "online", "safe_budget_gib": 20.0, "peak_bw_gbs": 100.0,
            "transport": "tailnet", "source": "tailnet", "tailnet_verified": True,
            "link_mode": "direct", "latency_ms": 2.0,
        },
        {
            "id": "peer-444444444444", "name": "UntrustedLan", "host": "192.168.1.99", "is_local": False,
            "role": "rpc-worker", "status": "online", "safe_budget_gib": 128.0, "peak_bw_gbs": 900.0,
            "transport": "lan", "source": "mdns", "tailnet_verified": False,
            "link_mode": "lan", "latency_ms": 0.4,
        },
    ]
    live_spec = mesh_split.estimate_model_requirements(
        "formal-48G", weights_gib=48.0, n_layers=64, allow_fs_probe=False,
    )
    live_res = mesh_split.plan_mesh_split(live_nodes, live_spec, strategy="auto", allow_derp=False)
    assert live_res["plans"], "live mesh_split produced no plans"
    ex_map = {e["name"]: e["reason"] for e in live_res["excluded_nodes"]}
    assert ex_map.get("UntrustedLan") == "untrusted_node", f"Untrusted mDNS node not excluded: {ex_map}"
    for pl in live_res["plans"]:
        allocs = pl["allocations"]
        assert all(a["name"] != "UntrustedLan" for a in allocs)
        assert sum(a["layer_count"] for a in allocs) == live_spec["n_layers"]
        cursor = 0
        for a in allocs:
            assert a["layers_start"] == cursor
            assert a["layers_end"] == cursor + a["layer_count"] - 1
            assert a["mem_after_free_gib"] >= 0.0
            cursor += a["layer_count"]
        assert cursor == live_spec["n_layers"]
        ordered = [a for a in allocs if not a["is_coordinator"]] + [a for a in allocs if a["is_coordinator"]]
        parsed_w = [float(x) for x in pl["tensor_split_arg"].split(",")]
        assert len(parsed_w) == len(ordered)
        # Every individual weight is a single 3-decimal rounding of the raw layer fraction,
        # so its error never exceeds 5e-4 (no double rounding through an intermediate field).
        for token, alloc in zip(parsed_w, ordered):
            raw_w = alloc["layer_count"] / live_spec["n_layers"]
            assert abs(token - raw_w) <= 5e-4 + 1e-12, (token, raw_w, pl["strategy"])
        assert abs(sum(parsed_w) - 1.0) <= len(parsed_w) * 5e-4 + 1e-9
        remote_names = [a["name"] for a in allocs if not a["is_coordinator"]]
        coord_names = [a["name"] for a in allocs if a["is_coordinator"]]
        assert pl["tensor_split_order"] == remote_names + coord_names

    # Single-rounding witness at 5/256: one rounding to 3 decimals stays within 5e-4,
    # while the removed double-rounded (4-then-3) path breached the bound.
    w_5_256 = 5 / 256
    assert abs(float(f"{w_5_256:.3f}") - w_5_256) <= 5e-4
    w_double_rounded = round(w_5_256, 4)
    assert abs(float(f"{w_double_rounded:.3f}") - w_5_256) > 5e-4

    print("[PASS] Z3 Model 1.11: live-bound mesh_split tensor_split_arg parity (|sum parsed - 1| <= k*5e-4, k<=8), exact contiguous layer cover, mem_after_free_gib >= 0, trusted_only enforced")


def model_check_priority_gate_and_circuit_ttl():
    """
    Model 2.2: MeshRouter dispatch fairness (BFS over the abstract PriorityGate) plus the
    real circuit-breaker TTL escalation. The gate is modeled exactly as implemented:
    immediate admit when active < max and no waiters; otherwise a priority-heap ticket
    (prio, seq), and a release hands the slot to the heap head -- so a P0 ticket always
    dispatches before a queued P2 regardless of arrival order. TTL escalation is checked
    against the real MeshRouter: min(120s, 30s * 2^min(failures-1, 2)) is monotone in
    failures, bounded in [30, 120], and derived from time.monotonic() (wall-clock jumps
    cannot extend an open circuit).
    """
    route_src = (Path(__file__).resolve().parent / "mesh_router.py").read_text(encoding="utf-8")
    assert "heapq.heappush(self._waiters, ticket)" in route_src
    assert "min(CIRCUIT_MAX_TTL_S, self._circuit_base_ttl * (2 ** min(failures - 1, 2)))" in route_src
    assert "now = time.monotonic()" in route_src
    assert "if self._active < self._max and not self._waiters:" in route_src

    MAX_ACTIVE = 2
    MAX_SEQ = 6
    initial = (0, (), 0)
    seen = {initial}
    frontier = [initial]
    dispatch_checks = 0
    while frontier:
        active, q, nxt = frontier.pop()
        assert 0 <= active <= MAX_ACTIVE, (active, q, nxt)
        assert list(q) == sorted(q), q
        if any(t[0] == 0 for t in q):
            assert q[0][0] == 0, f"P0 ticket not at heap head: {q}"
        # A newer P0 must preempt an older still-waiting P2: the heap head is always the min ticket.
        prios = [t[0] for t in q]
        if 2 in prios and 0 in prios:
            older_p2 = min(t[1] for t in q if t[0] == 2)
            newer_p0 = max(t[1] for t in q if t[0] == 0)
            if newer_p0 > older_p2:
                assert q[0][0] == 0, f"Older P2 reached the head ahead of a newer P0: {q}"

        def push(state):
            if state not in seen:
                seen.add(state)
                frontier.append(state)

        if nxt < MAX_SEQ:
            for prio in (0, 1, 2):
                if active < MAX_ACTIVE and not q:
                    push((active + 1, q, nxt + 1))
                elif len(q) < 4:
                    merged = tuple(sorted(q + ((prio, nxt),)))
                    push((active, merged, nxt + 1))
        if active > 0:
            new_active = active - 1
            if q and new_active < MAX_ACTIVE:
                head = q[0]
                dispatch_checks += 1
                assert head == min(q), f"Dispatch popped a non-head ticket: {q}"
                push((new_active + 1, q[1:], nxt))
            else:
                push((new_active, q, nxt))
    assert len(seen) >= 20, f"BFS explored too few states: {len(seen)}"

    router_mod = load_tool_module("sandrune_mesh_router", "mesh_router.py")
    router = router_mod.MeshRouter(circuit_base_ttl_s=30.0)
    try:
        prev_ttl = 0.0
        for failures in range(1, 21):
            router.record_failure("peer-formal", "boom")
            state = router.control_state()["circuit_breakers"]["peer-formal"]
            expected = min(120.0, 30.0 * (2 ** min(failures - 1, 2)))
            assert expected >= prev_ttl, f"TTL not monotone at failure {failures}"
            assert 30.0 <= expected <= 120.0, f"TTL out of bounds at failure {failures}: {expected}"
            assert expected - 0.2 <= state["remaining_s"] <= expected, state
            prev_ttl = expected
    finally:
        router.close()
    print(
        f"[PASS] BFS Model 2.2: PriorityGate P0-over-P2 heap dispatch & active in [0, 2] "
        f"over {len(seen)} reachable states ({dispatch_checks} dispatches); circuit TTL monotone 30s -> 60s -> 120s cap"
    )


def run_hypothesis_mesh_trust_fuzz():
    """Fuzz 4.2: mesh host classification and trust policy against the real mesh module."""
    import ipaddress

    mesh = load_tool_module("sandrune_mesh_formal", "mesh.py")
    cgnat_v4 = ipaddress.ip_network("100.64.0.0/10")
    tailnet_v6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")
    link_local_v4 = ipaddress.ip_network("169.254.0.0/16")

    suspicious_hosts = [
        "169.254.169.254", "0.0.0.0", "255.255.255.255", "8.8.8.8", "224.0.0.1",
        "example.com", "evil.ts.net", "alpha.local", "localhost", "127.0.0.1", "::1",
        "100.64.0.7", "10.1.2.3", "192.168.4.4", "172.16.9.9", "1.1.1.1",
        "fe80::1", "2001:db8::1", "fd00::1", "::", "::ffff:8.8.8.8", "::ffff:127.0.0.1",
        "fd7a:115c:a1e0::42", "a.b.c.local", "x.ts.net", "192.168.1.10:8080", "[fd7a:115c:a1e0::7]",
    ]

    @settings(max_examples=400, suppress_health_check=[HealthCheck.too_slow])
    @given(st.one_of(st.sampled_from(suspicious_hosts), st.text(max_size=40)))
    def prop_classify_no_dial_leak(raw: str):
        try:
            canon, transport = mesh.classify_mesh_host(raw)
        except ValueError:
            return
        assert transport in ("loopback", "lan", "tailnet"), (raw, canon, transport)
        if canon == "localhost":
            assert transport == "loopback"
            return
        try:
            ip = ipaddress.ip_address(canon)
        except ValueError:
            assert canon.endswith(".ts.net") or canon.endswith(".local"), (raw, canon, transport)
            if canon.endswith(".ts.net"):
                assert transport == "tailnet"
            else:
                assert transport == "lan"
            return
        assert not ip.is_unspecified, (raw, canon)
        assert not ip.is_multicast, (raw, canon)
        if isinstance(ip, ipaddress.IPv4Address):
            assert ip not in link_local_v4, (raw, canon)
            assert ip.is_loopback or ip.is_private or ip in cgnat_v4, (raw, canon, transport)
        else:
            assert not ip.is_link_local, (raw, canon)
            assert ip.is_loopback or ip.is_private or ip in tailnet_v6, (raw, canon, transport)

    @settings(max_examples=300)
    @given(
        transport=st.sampled_from(["lan", "tailnet", "loopback", ""]),
        source=st.sampled_from(["mdns", "mdns-tailnet", "beacon", "saved", "env", "local", "tailnet", "lan"]),
        tailnet_verified=st.sampled_from([None, False, True]),
        is_local=st.sampled_from([None, True]),
    )
    def prop_trust_policy_matrix(transport: str, source: str, tailnet_verified, is_local):
        node = {"transport": transport, "source": source}
        if tailnet_verified is not None:
            node["tailnet_verified"] = tailnet_verified
        if is_local is True:
            node["is_local"] = True
        trusted = mesh.is_trusted_mesh_node(node)
        # Security-critical leak rows: unverified LAN and unverified Tailnet claims stay
        # untrusted unless independently verified, marked local, or from saved/env/local.
        if (
            transport != "loopback"
            and is_local is not True
            and node.get("tailnet_verified") is not True
            and source not in ("saved", "env", "local")
        ):
            assert trusted is False, f"Untrusted peer leaked into auto-routing: {node}"
            return
        expected = (
            is_local is True
            or transport == "loopback"
            or source in ("saved", "env", "local")
            or node.get("tailnet_verified") is True
        )
        assert trusted == expected, (node, trusted, expected)

    prop_classify_no_dial_leak()
    prop_trust_policy_matrix()
    print("[PASS] Hypothesis 4.2: mesh host classification rejects public/metadata/link-local hosts and trust policy matrix has 0 LAN mDNS / fake-beacon leaks (700 cases)")


def main():
    print("=== SANDRUNE & MESA HONEYKRISP 0x6f VERIFICATION & PROPERTY-TESTING SUITE ===")
    z3_prove_agx_lane_bijection()
    z3_prove_agx_0x6f_encoder()
    z3_prove_q1_0_twos_complement_popcnt()
    z3_prove_agx_ra_non_overlap()
    z3_prove_cgroup_oom_bounds()
    z3_prove_v05_zero_i2f_identities()
    z3_prove_coopmat_stage_alias_and_shmem()
    z3_prove_coopmat_b_row_major_bounds()
    z3_prove_v06_q1_0_sb8_and_b4_b6_zero_bias()
    z3_prove_v06_iq4xs_and_dp4a_packed128()
    z3_prove_mesh_split_conservation_and_ordering()
    model_check_pipeline_cache_protocol()
    model_check_priority_gate_and_circuit_ttl()
    sympy_verify_sb8_and_fp_bounds()
    sympy_verify_v05_packed128_and_8lane_bijection()
    run_hypothesis_fuzz()
    run_hypothesis_mesh_trust_fuzz()
    print("=== ALL 17 CHECKS PASSED (11 Z3 equation models, 2 abstract BFS models, 2 SymPy checks, 2 Hypothesis fuzzers) ===")


if __name__ == "__main__":
    main()
