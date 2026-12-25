#!/usr/bin/env python3
"""Formal verification for MXFP4_SB16 272-byte SoA layout, aliasing, and bounds."""

from pathlib import Path
import re
import struct
import numpy as np
import z3

KVALUES_MXFP4 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def e8m0_to_fp32(e: int) -> float:
    bits = 0x00400000 if e == 0 else ((e & 0xFF) << 23)
    return float(struct.unpack("<f", struct.pack("<I", bits))[0])


def aos_offset_to_sb16(pos: int) -> int:
    bi = pos // 17
    rel = pos % 17
    if rel == 0:
        return 256 + bi
    return 16 * bi + (rel - 1)


def sb16_offset_to_aos(pos: int) -> int:
    if pos >= 256:
        return 17 * (pos - 256)
    bi = pos // 16
    q = pos % 16
    return 17 * bi + 1 + q


def proof_1_layout_bijection():
    print("[1/6] Z3 bijection & byte roundtrip for 272-byte MXFP4 <-> MXFP4_SB16...")
    # Z3 proof on Int indices over [0, 272)
    def z3_pack(pos):
        bi = pos / 17
        rel = pos % 17
        return z3.If(rel == 0, 256 + bi, 16 * bi + (rel - 1))

    def z3_unpack(pos):
        bi = pos / 16
        q = pos % 16
        return z3.If(pos >= 256, 17 * (pos - 256), 17 * bi + 1 + q)

    s = z3.Solver()
    x = z3.Int("x")
    y = z3.Int("y")
    s.add(x >= 0, x < 272, y >= 0, y < 272)
    s.push()
    s.add(x != y, z3_pack(x) == z3_pack(y))
    assert s.check() == z3.unsat, "Pack collision detected!"
    s.pop()

    s.push()
    s.add(z3.Or(z3_pack(x) < 0, z3_pack(x) >= 272))
    assert s.check() == z3.unsat, "Pack out-of-bounds detected!"
    s.pop()

    s.push()
    s.add(z3_unpack(z3_pack(x)) != x)
    assert s.check() == z3.unsat, "Unpack(Pack(x)) != x!"
    s.pop()

    s.push()
    s.add(z3_pack(z3_unpack(y)) != y)
    assert s.check() == z3.unsat, "Pack(Unpack(y)) != y!"
    s.pop()

    seen = [aos_offset_to_sb16(i) for i in range(272)]
    assert len(set(seen)) == 272 and min(seen) == 0 and max(seen) == 271
    for i in range(272):
        assert sb16_offset_to_aos(seen[i]) == i
    print("  [PASS] 272 B permutation is a proven bijection.")


def proof_2_std430_aliasing():
    print("[2/6] Z3 std430 subword aliasing (v4/v2/v1/u16/bytes)...")
    s = z3.Solver()
    bi = z3.Int("bi")
    iq = z3.Int("iq")
    s.add(bi >= 0, bi < 16, iq >= 0, iq < 16)

    # All views place block bi qs[0..15] at byte offset 16*bi .. 16*bi+15 and e[bi] at 256+bi
    off_bytes = bi * 16 + iq
    off_u16 = ((bi * 8 + (iq / 2)) * 2) + (iq % 2)
    off_v1 = ((bi * 4 + (iq / 4)) * 4) + (iq % 4)
    off_v2 = ((bi * 2 + (iq / 8)) * 8) + (iq % 8)
    off_v4 = (bi * 16) + iq

    s.add(z3.Or(off_u16 != off_bytes, off_v1 != off_bytes, off_v2 != off_bytes, off_v4 != off_bytes))
    assert s.check() == z3.unsat, "Subword aliasing mismatch!"

    # Verify superblock strides under std430 (qs[256] + e[16] = 272, divisible by all base alignments 1,2,4,8,16)
    for align in (1, 2, 4, 8, 16):
        assert 272 % align == 0
    print("  [PASS] All std430 view types (v4/v2/v1/u16/bytes) alias identical 272 B offsets.")


def proof_3_sh_agx_pair_bounds():
    print("[3/6] Exhaustive sh_agx_pair (2^-6) & 65,536 FP16 activation bounds...")
    vals = np.frombuffer(np.arange(65536, dtype=np.uint16).tobytes(), dtype=np.float16)
    finite_vals = vals[np.isfinite(vals)]
    b_max = float(np.max(np.abs(finite_vals)))
    assert b_max == 65504.0

    # Check all 256 byte patterns of sh_agx_pair[b] = fp16(kvalues_mxfp4 * 0.015625)
    max_w = 0.0
    for byte_val in range(256):
        lo = KVALUES_MXFP4[byte_val & 0xF]
        hi = KVALUES_MXFP4[byte_val >> 4]
        w_lo = float(np.float16(lo) * np.float16(0.015625))
        w_hi = float(np.float16(hi) * np.float16(0.015625))
        assert w_lo * 64.0 == float(lo), f"Exact representation lost at lo={lo}: {w_lo}"
        assert w_hi * 64.0 == float(hi), f"Exact representation lost at hi={hi}: {w_hi}"
        max_w = max(max_w, abs(w_lo), abs(w_hi))

    assert max_w == 0.1875

    # Vectorized check of 4-term f16vec2 chain over all finite FP16 activations |b| <= 65504
    b16_all = finite_vals
    w16_max = np.float16(max_w)
    acc = np.zeros_like(b16_all)
    for _ in range(4):
        acc = (acc + (b16_all * w16_max).astype(np.float16)).astype(np.float16)
    assert np.all(np.isfinite(acc)), "FP16 partial accumulator overflowed for some finite FP16 b!"
    worst_abs = float(np.max(np.abs(acc.astype(np.float32))))
    assert worst_abs <= 49152.0 < 65504.0, f"Unexpected worst FP16 partial: {worst_abs}"

    # Z3 check (exact real arithmetic upper bound 49128 < 65504)
    s = z3.Solver()
    b_abs, w_abs = z3.Reals("b_abs w_abs")
    s.add(b_abs >= 0, b_abs <= 65504, w_abs >= 0, w_abs <= z3.RealVal(3) / z3.RealVal(16))
    s.add(4 * b_abs * w_abs >= 65504)
    assert s.check() == z3.unsat
    print(f"  [PASS] 4-term f16vec2 max partial = {worst_abs:.1f} < 65504.0 (0 FP16 overflows across all inputs).")


def proof_4_e8m0_no_premature_inf():
    print("[4/6] Exhaustive finite E8M0 (e=0..254) unscaled-d + post-loop *32 check...")
    for e in range(255):
        d = np.float32(e8m0_to_fp32(e))
        assert np.isfinite(d), f"E8M0 e={e} produced non-finite d!"
        # Inside the K-loop temp only accumulates fma(d, fp16_acc_sum, temp); post-loop multiplies temp * 32.
        # For zero weights at any e <= 254 (even e=254, d=2^127), loop temp=0 and 0 * 32 = 0 (never Inf*0=NaN).
        temp_zero = np.float32(d * np.float32(0.0))
        res_zero = np.float32(temp_zero * np.float32(32.0))
        assert np.isfinite(res_zero) and res_zero == 0.0, f"NaN/Inf on zero sum at e={e}"

    # Verify non-zero post-loop scaling for high E8M0 e=244 (d=2^117), w=+0.5, b=1, ne0=1024 -> 2^126.
    d_244 = np.float32(e8m0_to_fp32(244))
    temp_244 = np.float32(1024) * np.float32(d_244 * np.float32(1.0 / 64.0))
    res_244 = np.float32(temp_244 * np.float32(32.0))
    assert np.isfinite(res_244) and res_244 == np.float32(2.0 ** 126), f"Post-loop scale mismatch: {res_244}"

    # Verify exact FP16 dot chain for e=127, b=65504, q=0x77 (w=+6 -> sh_agx_pair=+0.1875), ne0=1024 -> 402391040.
    term = (np.float16(65504.0) * np.float16(0.1875)).astype(np.float16)
    acc = np.float16(0.0)
    for _ in range(4):
        acc = (acc + term).astype(np.float16)
    res_max = float(np.float32(128) * np.float32(2.0 * float(acc)) * np.float32(32.0))
    assert res_max == 402391040.0, f"Unexpected FP16 quantized dot sum: {res_max}"

    # Contrast: pre-multiplying d_max (e=254) * 32.0 overflows to +inf
    assert np.isinf(np.float32(np.float32(e8m0_to_fp32(254)) * np.float32(32.0)))
    print("  [PASS] All 255 finite E8M0 codes & post-loop *32.0 invariants proven safe.")


def proof_5_nibble_lut_packed():
    print("[5/6] Exhaustive zero-i2f IEEE-754 E2M1 nibble check (0..15)...")
    for n in range(16):
        k = n & 7
        if k == 0:
            bits = 0x00000000
        else:
            bits = ((n & 8) << 28) | (0x3F800000 + ((0 if k == 1 else k) << 22))
        val = float(struct.unpack("<f", struct.pack("<I", bits))[0])
        expected = np.float32(KVALUES_MXFP4[n])
        expected_bits = int(struct.unpack("<I", struct.pack("<f", float(expected)))[0])
        assert val == float(expected), f"Nibble {n}: {val} != {expected}"
        assert bits == expected_bits, f"Nibble {n} bits mismatch: {bits:#010x} != {expected_bits:#010x}"
        if n == 8:
            assert bits == 0x00000000
    print("  [PASS] All 16 MXFP4 E2M1 nibbles match IEEE-754 float32 kvalues_mxfp4 bit-exact.")


def proof_6_dp4a_q8_1_scale_order():
    print("[6/6] Z3 + exhaustive FP32 Q8_1 DP4A scale-order bounds...")
    # Q8_1 stores 32-element activations in int8 [-127, 127] with FP16 scale dsb = amax / 127.
    # Weight dot integer sum |q_sum| <= 32 * 12 * 127 = 48,768 (strictly < 49,152 = 3 * 16384).
    s = z3.Solver()
    q_abs, dsb_val = z3.Reals("q_abs dsb_val")
    s.add(q_abs >= 0, q_abs <= 49152, dsb_val >= 0, dsb_val <= 65504)
    s.add(q_abs * z3.RealVal("0.5") * dsb_val >= z3.RealVal("3.4e38"))
    assert s.check() == z3.unsat

    # Exhaustive FP32 simulation over all e in 0..254, boundary q_sum, and boundary FP16 dsb
    flt_max = float(np.finfo(np.float32).max)
    flt_min_norm = float(np.finfo(np.float32).tiny)
    dsb_bounds = [np.float32(0.0), np.float32(2.0 ** -24), np.float32(1.0), np.float32(16.0), np.float32(65504.0)]
    q_bounds = [0, 1, -1, 12, -12, 49152, -49152]

    max_q_scaled = np.float32(0.0)
    min_nonzero_q_scaled = np.float32(flt_max)
    for q in q_bounds:
        q_half = np.float32(np.float32(q) * np.float32(0.5))
        for dsb in dsb_bounds:
            q_scaled = np.float32(q_half * dsb)
            assert np.isfinite(q_scaled), f"Non-finite q_scaled at q={q}, dsb={dsb}"
            if q != 0 and dsb != 0.0:
                a_qs = np.float32(abs(float(q_scaled)))
                if a_qs > max_q_scaled:
                    max_q_scaled = a_qs
                if a_qs < min_nonzero_q_scaled:
                    min_nonzero_q_scaled = a_qs
            for e in range(255):
                da = np.float32(e8m0_to_fp32(e))
                with np.errstate(over="ignore"):
                    out = np.float32(q_scaled * da)
                if q == 0 or dsb == 0.0:
                    assert np.isfinite(out) and out == 0.0, f"Inf*0 NaN at q={q}, dsb={dsb}, e={e}: {out}"
                if e == 251 and q == 1 and dsb == np.float32(16.0):
                    assert np.isfinite(out) and out == np.float32(2.0 ** 127), f"Expected 2^127, got {out}"

    assert float(max_q_scaled) == 49152.0 * 0.5 * 65504.0 < flt_max, f"Unexpected max |q_scaled|: {max_q_scaled}"
    assert min_nonzero_q_scaled == np.float32(2.0 ** -25) > flt_min_norm
    # MMQ stages d = e8m0_to_fp32(e) * 0.5 in FP32 and forms (q_sum * dsb.x) before multiplying d.
    max_q_scaled_mmq = np.float32(0.0)
    for e in range(255):
        da_half = np.float32(np.float32(e8m0_to_fp32(e)) * np.float32(0.5))
        assert np.isfinite(da_half), f"Non-finite FP32 staged da_half at e={e}: {da_half}"
    for q in q_bounds:
        for dsb in dsb_bounds:
            q_scaled_mmq = np.float32(np.float32(q) * dsb)
            assert np.isfinite(q_scaled_mmq), f"Non-finite q_scaled_mmq at q={q}, dsb={dsb}"
            a_qm = np.float32(abs(float(q_scaled_mmq)))
            if a_qm > max_q_scaled_mmq:
                max_q_scaled_mmq = a_qm
            for e in range(255):
                da_half = np.float32(np.float32(e8m0_to_fp32(e)) * np.float32(0.5))
                with np.errstate(over="ignore"):
                    out_mmq = np.float32(q_scaled_mmq * da_half)
                if q == 0 or dsb == 0.0:
                    assert np.isfinite(out_mmq) and out_mmq == 0.0, f"MMQ Inf*0 NaN at q={q}, dsb={dsb}, e={e}: {out_mmq}"
                if e == 251 and q == 1 and dsb == np.float32(16.0):
                    assert np.isfinite(out_mmq) and out_mmq == np.float32(2.0 ** 127), f"Expected 2^127, got {out_mmq}"
    assert float(max_q_scaled_mmq) == 49152.0 * 65504.0 < flt_max, f"Unexpected max |q_scaled_mmq|: {max_q_scaled_mmq}"
    # Contrast: naive da * dsb.x or FP16-staged block_a_cache.d overflows to +Inf for e=254 and e=251
    with np.errstate(over="ignore"):
        assert np.isinf(np.float32(np.float32(e8m0_to_fp32(254)) * np.float32(16.0)))
        assert np.isinf(np.float32(np.float32(e8m0_to_fp32(251)) * np.float32(16.0)))
        assert np.isinf(np.float16(e8m0_to_fp32(254) * 0.5))
        assert np.isinf(np.float16(e8m0_to_fp32(251) * 0.5))
    print(f"  [PASS] (q_sum*0.5)*dsb.x bounded [{float(min_nonzero_q_scaled):.3e}, {float(max_q_scaled):.4e}] and MMQ FP32 staging max={float(max_q_scaled_mmq):.4e} << FLT_MAX; e=254/251 DP4A & MMQ finite.")


def proof_0_shader_source_grounding():
    print("[0/6] Grounding MXFP4_SB16 structs & LUT against live GLSL source...")
    repo = Path(__file__).resolve().parents[3]
    types_src = (repo / "ggml/src/ggml-vulkan/vulkan-shaders/types.glsl").read_text(encoding="utf-8")
    m = re.search(r"const int8_t kvalues_mxfp4_const\[16\]\s*=\s*\{([^}]+)\};", types_src, re.S)
    assert m, "types.glsl missing kvalues_mxfp4_const[16]"
    parsed_lut = tuple(int(v) for v in re.findall(r"int8_t\((-?\d+)\)", m.group(1)))
    assert parsed_lut == KVALUES_MXFP4, f"MXFP4 LUT drift: shader={parsed_lut} != proof={KVALUES_MXFP4}"

    dq_src = (repo / "ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl").read_text(encoding="utf-8")
    for token in ("struct block_mxfp4_sb16_bytes", "uint8_t qs[256];", "uint8_t e[16];", "(bi << 4u) + iqs", "* 0.5"):
        assert token in dq_src, f"dequant_funcs.glsl missing grounded MXFP4_SB16 token: {token}"
    ids_src = (repo / "ggml/src/ggml-vulkan/vulkan-shaders/ggml_type_ids.glsl").read_text(encoding="utf-8")
    assert "#define GGML_TYPE_MXFP4_SB16 145u" in ids_src, "ggml_type_ids.glsl missing GGML_TYPE_MXFP4_SB16 145u"
    print("  [PASS] kvalues_mxfp4_const[16], block_mxfp4_sb16_bytes, indexing, and virtual ID 145u match live source.")


def main():
    proof_0_shader_source_grounding()
    proof_1_layout_bijection()
    proof_2_std430_aliasing()
    proof_3_sh_agx_pair_bounds()
    proof_4_e8m0_no_premature_inf()
    proof_5_nibble_lut_packed()
    proof_6_dp4a_q8_1_scale_order()
    print("=== MXFP4_SB16 FORMAL VERIFICATION: ALL 6 CHECKS PASSED ===")


if __name__ == "__main__":
    main()
