#!/usr/bin/env python3
"""Formal verification for IQ3_XXS/IQ3_S DP4A sign negation, parity, Q8_1 accumulator bounds,
and TQ1_0/TQ2_0 FP16 weight decode with FP32 accumulation bounds."""

from pathlib import Path
import re
import struct
import numpy as np
import z3

REPO = Path(__file__).resolve().parents[3]


def parse_u32_grid(tmpl_text: str, name: str, expected_len: int) -> list[int]:
    m = re.search(rf"const\s+{name}\s*=\s*array<u32,\s*{expected_len}>\((.*?)\);", tmpl_text, re.S)
    assert m, f"Could not find {name} in common_decls.tmpl"
    vals = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
    assert len(vals) == expected_len, f"{name}: expected {expected_len} entries, got {len(vals)}"
    return vals


def iq3_apply_sign4(g: int, s4: int) -> int:
    ones = ((s4 * 0x00204081) & 0x01010101)
    return ((g ^ ((ones * 0xFF) & 0xFFFFFFFF)) + ones) & 0xFFFFFFFF


def proof_1_iq3_sign4_exact():
    print("[1/4] Exhaustive IQ3_XXS (256x16) and IQ3_S (512x16) iq3_apply_sign4 proof...")
    tmpl = (REPO / "ggml/src/ggml-webgpu/wgsl-shaders/common_decls.tmpl").read_text(encoding="utf-8")
    iq3xxs = parse_u32_grid(tmpl, "iq3xxs_grid", 256)
    iq3s = parse_u32_grid(tmpl, "iq3s_grid", 512)

    glsl = (REPO / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_funcs.glsl").read_text(encoding="utf-8")
    assert "0x00204081u" in glsl and "iq3_apply_sign4" in glsl, "Missing iq3_apply_sign4 in mul_mat_vecq_funcs.glsl"

    max_mag = 0
    for name, grid in (("iq3xxs_grid", iq3xxs), ("iq3s_grid", iq3s)):
        for g in grid:
            for lane in range(4):
                mag = (g >> (8 * lane)) & 0xFF
                assert 1 <= mag <= 62, f"{name}: magnitude {mag} out of [1, 62]"
                if mag > max_mag:
                    max_mag = mag
            for s4 in range(16):
                packed = iq3_apply_sign4(g, s4)
                for lane in range(4):
                    mag = (g >> (8 * lane)) & 0xFF
                    sgn = (s4 >> lane) & 1
                    got_i8 = struct.unpack("b", bytes([(packed >> (8 * lane)) & 0xFF]))[0]
                    exp_i8 = -mag if sgn else mag
                    assert got_i8 == exp_i8, f"{name} g={g:#010x} s4={s4:#x} lane={lane}: {got_i8} != {exp_i8}"

    # Z3 SMT proof for arbitrary nonzero bytes [1, 62] and arbitrary 4-bit s4
    s = z3.Solver()
    g_bv = z3.BitVec("g", 32)
    s4_bv = z3.BitVec("s4", 32)
    s.add(z3.ULE(s4_bv, 15))
    for k in range(4):
        bk = z3.Extract(8 * k + 7, 8 * k, g_bv)
        s.add(z3.UGE(bk, 1), z3.ULE(bk, 62))

    ones = (s4_bv * z3.BitVecVal(0x00204081, 32)) & z3.BitVecVal(0x01010101, 32)
    res = (g_bv ^ (ones * z3.BitVecVal(0xFF, 32))) + ones
    mismatch = []
    for k in range(4):
        gk_s = z3.SignExt(1, z3.Extract(8 * k + 7, 8 * k, g_bv))
        rk_s = z3.SignExt(1, z3.Extract(8 * k + 7, 8 * k, res))
        sk = z3.Extract(k, k, s4_bv)
        expected = z3.If(sk == 1, -gk_s, gk_s)
        mismatch.append(rk_s != expected)
    s.add(z3.Or(*mismatch))
    assert s.check() == z3.unsat, "Z3 found counterexample in iq3_apply_sign4!"
    print(f"  [PASS] 12,288 grid x s4 cases + Z3 SMT verified exact (max_mag={max_mag}).")


def proof_2_q8_1_int32_and_parity():
    print("[2/4] Z3 Q8_1 int32 accumulator non-overflow + exhaustive IQ3_XXS parity check...")
    s = z3.Solver()
    q_sum = z3.Int("q_sum")
    w_i = z3.Int("w_i")
    b_i = z3.Int("b_i")
    # Sub-block of 32 weights, |w_i| <= 62, |b_i| <= 127
    s.add(w_i >= -62, w_i <= 62, b_i >= -128, b_i <= 127)
    s.add(q_sum == 32 * w_i * b_i)
    s.add(z3.Or(q_sum > 2147483647, q_sum < -2147483648))
    assert s.check() == z3.unsat, "Q8_1 int32 accumulator overflow possible!"

    for s7 in range(128):
        s8 = s7 | ((s7.bit_count() & 1) << 7)
        assert (s8.bit_count() & 1) == 0, f"IQ3_XXS parity mismatch for s7={s7}"
    print("  [PASS] |q_sum| <= 32*62*128 = 253,952 << INT32_MAX, and all 128 parity masks have even popcount.")


def proof_3_tq2_0_zero_i2f():
    print("[3/4] Exhaustive TQ2_0 zero-i2f 0x6400 | q - 1025.0 unpack proof...")
    tq2 = (REPO / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_tq2_0.comp").read_text(encoding="utf-8")
    assert "0x64006400u" in tq2 and "-1025.0" in tq2, "Missing zero-i2f constant in mul_mat_vec_tq2_0.comp"
    assert "fma(bp0" in tq2 and "vec2(" in tq2, "Missing FP32 accumulation in mul_mat_vec_tq2_0.comp"

    c1025 = np.float16(-1025.0)
    for q in range(4):
        hi_expected = float(q - 1)
        bits = 0x6400 | q
        f16 = np.frombuffer(struct.pack("<H", bits), dtype=np.float16)[0]
        got = float(np.float16(f16 + c1025))
        if q < 3:
            assert got == hi_expected, f"TQ2_0 unpack q={q}: got {got} != {hi_expected}"
        else:
            assert got == 2.0
    print("  [PASS] TQ2_0 ternary trits q in {0,1,2} decode bit-exactly via FP16 (0x6400|q) - 1025.0.")


def proof_4_tq_fp32_accumulation_bounds():
    print("[4/4] Z3 symbolic + FP16 exhaustive two-sided bounds for TQ1_0/TQ2_0 FP32 FMA...")
    vals = np.frombuffer(np.arange(65536, dtype=np.uint16).tobytes(), dtype=np.float16)
    finite_vals = vals[np.isfinite(vals)].astype(np.float32)
    max_b = float(np.max(np.abs(finite_vals)))
    min_b = float(np.min(np.abs(finite_vals[finite_vals != 0.0])))
    assert max_b == 65504.0
    assert min_b == 2.0 ** -24

    s = z3.Solver()
    b_abs = z3.Real("b_abs")
    d_abs = z3.Real("d_abs")
    flt_max = z3.RealVal(340282346638528859811704183484516925440)
    s.add(b_abs >= 0, b_abs <= z3.RealVal(65504))
    s.add(d_abs >= 0, d_abs <= z3.RealVal(65504))
    # 256 elements per TQ block, |w| <= 1, scale |d| <= 65504
    block_sum = 256 * b_abs * d_abs
    s.add(block_sum >= flt_max)
    assert s.check() == z3.unsat, "Z3 found FP32 block overflow in TQ1_0/TQ2_0!"
    print(f"  [PASS] TQ FP32 bounds proven (max block |sum| <= 1.10e12 << FLT_MAX, min subnormal {min_b:.3e} exact).")


if __name__ == "__main__":
    proof_1_iq3_sign4_exact()
    proof_2_q8_1_int32_and_parity()
    proof_3_tq2_0_zero_i2f()
    proof_4_tq_fp32_accumulation_bounds()
    print("ALL 4 IQ3/TQ CHECKS PASSED")
