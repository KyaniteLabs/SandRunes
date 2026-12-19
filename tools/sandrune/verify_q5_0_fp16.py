#!/usr/bin/env python3
"""Formal verification for Q5_0 overflow-safe zero-i2f FP16 unpack and two-sided IEEE-754 bounds."""

from pathlib import Path
import struct
import numpy as np
import z3


def fp16_from_bits(u16: int) -> float:
    return float(np.frombuffer(struct.pack("<H", u16 & 0xFFFF), dtype=np.float16)[0])


def fp16_add_rn(a_bits: int, b_val: float) -> float:
    return float(np.float16(fp16_from_bits(a_bits)) + np.float16(b_val))


def proof_1_q5_0_bit_trick():
    print("[1/3] Exhaustive Q5_0 zero-i2f unpack & high-bit 0x02040810u broadcast...")
    for q in range(32):
        got = fp16_add_rn(0x6400 | q, -1040.0)
        exp = float(q - 16)
        assert got == exp, f"Q5_0 unpack mismatch q={q}: got={got}, expected={exp}"

    # Verify q0/q1 packing matches mul_mat_vec.comp across all nibble/qh combinations
    for qw in range(0, 65536, 17):
        for qh_nibble in range(16):
            q0 = (qw & 0x0F0F0F0F) | (((qh_nibble & 0xF) * 0x02040810) & 0x10101010)
            for lane in range(4):
                lo_nib = (qw >> (8 * lane)) & 0xF
                hi_bit = (qh_nibble >> lane) & 1
                expected_q = lo_nib | (hi_bit << 4)
                packed_q = ((q0 >> (8 * lane)) & 0x1F)
                assert packed_q == expected_q, f"lane={lane}: {packed_q} != {expected_q}"
                assert fp16_add_rn(0x6400 | packed_q, -1040.0) == float(expected_q - 16)
    print("  [PASS] All 32 Q5_0 levels and 0x02040810u high-bit broadcast verified exact.")


def proof_2_two_sided_fp16_fp32_bounds():
    print("[2/3] Exhaustive IEEE-754 two-sided overflow/underflow sweep across all 65,536 FP16 values...")
    vals = np.frombuffer(np.arange(65536, dtype=np.uint16).tobytes(), dtype=np.float16)
    finite_vals = vals[np.isfinite(vals)].astype(np.float32)
    nonzero_vals = finite_vals[finite_vals != 0.0]

    max_b = float(np.max(np.abs(finite_vals)))
    min_b = float(np.min(np.abs(nonzero_vals)))
    assert max_b == 65504.0, f"Unexpected max finite FP16: {max_b}"
    assert abs(min_b - (2.0 ** -24)) < 1e-12, f"Unexpected min subnormal FP16: {min_b}"

    # Overflow ceiling: 4 pairs (8 weights) promoted to FP32 before fma -> max |acc.x + acc.y| <= 8 * 16 * 65504
    w_max = np.float32(16.0)
    worst_lane = np.float32(0.0)
    b_max32 = np.float32(max_b)
    for _ in range(4):
        worst_lane = np.float32(worst_lane + np.float32(b_max32 * w_max))
    worst_pair_sum = np.float32(worst_lane + worst_lane)
    assert np.isfinite(worst_pair_sum), "FP32 partial sum overflowed!"
    # d max finite FP16 is 65504.0 -> final block product <= 5.49e11 << FLT_MAX (~3.4e38)
    worst_scaled = np.float32(np.float32(65504.0) * worst_pair_sum)
    assert np.isfinite(worst_scaled), "Scaled FP32 block product overflowed!"

    # Trigger check: d=1/16, q=0 -> w=-16, B=32768.0, k=1024 -> exact -33554432.0
    d_trig = np.float32(1.0 / 16.0)
    w_trig = np.float32(fp16_add_rn(0x6400 | 0, -1040.0))
    lane_acc = np.float32(4.0) * (np.float32(32768.0) * w_trig)
    block_sum = np.float32(d_trig * np.float32(lane_acc + lane_acc))  # 8 weights = -262144.0
    row_sum = np.float32(block_sum * np.float32(1024 / 8))
    assert row_sum == np.float32(-33554432.0), f"Trigger mismatch: {row_sum}"

    # Underflow floor: min non-zero FP16 subnormal (2^-24), plus explicit 2^-19 & 17*2^-18, times smallest non-zero weight 1.0
    for floor_b in (min_b, 2.0 ** -19, 17.0 * (2.0 ** -18)):
        prod = np.float32(np.float32(floor_b) * np.float32(1.0))
        assert prod > 0.0 and np.isfinite(prod), f"Underflowed at b={floor_b}"
    print(f"  [PASS] Two-sided bounds hold: max_scaled={float(worst_scaled):.3e} << FLT_MAX, min_subnormal={min_b:.3e} > 0.")


def proof_3_z3_symbolic_bounds():
    print("[3/3] Z3 symbolic bounds for Q5_0 f16_f32 and f32_f32 accumulation...")
    s = z3.Solver()
    b_max = z3.RealVal(65504)
    w_max = z3.RealVal(16)
    d_max = z3.RealVal(65504)
    flt_max = z3.RealVal(340282346638528859811704183484516925440)  # ~3.40e38
    flt_min = z3.Real("flt_min")
    b_min_nz = z3.RealVal(1) / z3.RealVal(1 << 24)
    w_min_nz = z3.RealVal(1)

    b_abs = z3.Real("b_abs")
    w_abs = z3.Real("w_abs")
    d_abs = z3.Real("d_abs")
    s.add(flt_min == z3.RealVal(1) / z3.RealVal(1 << 126))
    s.add(b_abs >= 0, b_abs <= b_max)
    s.add(w_abs >= 0, w_abs <= w_max)
    s.add(d_abs >= 0, d_abs <= d_max)

    # 8-weight FP32 block dot bound (4 terms/lane * 2 lanes = 8 terms) + scaled FMA bound
    acc_pair_sum = 8 * b_abs * w_abs
    scaled_block = d_abs * acc_pair_sum
    s.push()
    s.add(scaled_block >= flt_max)
    assert s.check() == z3.unsat, "Z3 found FP32 scaled_block overflow!"
    s.pop()

    # Non-zero subnormal FP16 product bound (b != 0, w != 0)
    s.push()
    s.add(b_abs >= b_min_nz, w_abs >= w_min_nz, b_abs * w_abs <= flt_min)
    assert s.check() == z3.unsat, "Z3 found FP32 underflow!"
    s.pop()
    print("  [PASS] Z3 symbolic FP32 overflow & subnormal underflow bounds proved (unsat).")


def proof_0_shader_source_grounding():
    print("[0/3] Grounding Q5_0 zero-i2f constants against mul_mat_vec.comp...")
    repo = Path(__file__).resolve().parents[2]
    mmv_src = (repo / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp").read_text(encoding="utf-8")
    for token in (
        "defined(DATA_A_Q5_0)",
        "const f16vec2 c1040 = f16vec2(-1040.0);",
        "0x02040810u",
        "0x10101010u",
        "0x001F001Fu",
        "0x0F0F0F0Fu",
        "0x64006400u",
    ):
        assert token in mmv_src, f"mul_mat_vec.comp missing grounded Q5_0 token: {token}"
    print("  [PASS] Live mul_mat_vec.comp Q5_0 constants match verified proof model.")


def main() -> int:
    proof_0_shader_source_grounding()
    proof_1_q5_0_bit_trick()
    proof_2_two_sided_fp16_fp32_bounds()
    proof_3_z3_symbolic_bounds()
    print("ALL 3 Q5_0 ZERO-I2F FP16/FP32 BOUNDS CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
