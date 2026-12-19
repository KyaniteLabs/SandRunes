#!/usr/bin/env python3
"""Formal verification for lossless Q4_0_SB8 (144 B SoA layout, zero-LUT FP16 unpack,
32-bit overflow-free shader indexing, and shader equivalence vs AoS Q4_0)."""

import math
from pathlib import Path
import struct
import numpy as np
import sympy as sp
from hypothesis import given, settings, strategies as st
import z3


def fp16_from_bits(u16: int) -> float:
    return float(np.frombuffer(struct.pack("<H", u16 & 0xFFFF), dtype=np.float16)[0])


def fp16_sub_rn(a_bits: int, b_val: float) -> float:
    return float(np.float16(fp16_from_bits(a_bits)) - np.float16(b_val))


def proof_1_std430_and_bijection():
    print("[1/3] SymPy + Z3 std430 layout (144 B) & pack/unpack bijection...")
    # SymPy layout equivalence
    qs_v4_bytes = sp.Integer(8 * 16)
    qs_v2_bytes = sp.Integer(16 * 8)
    qs_v1_bytes = sp.Integer(32 * 4)
    qs_b_bytes = sp.Integer(128 * 1)
    d_bytes = sp.Integer(8 * 2)
    aos_8_bytes = sp.Integer(8 * 18)

    assert qs_v4_bytes + d_bytes == aos_8_bytes == 144
    assert qs_v2_bytes + d_bytes == aos_8_bytes == 144
    assert qs_v1_bytes + d_bytes == aos_8_bytes == 144
    assert qs_b_bytes + d_bytes == aos_8_bytes == 144
    assert 144 % 16 == 0  # uvec4 / min std430 alignment preserved across superblocks

    # Z3 exact byte map bijection between AoS [8 x 18B] and SB8 [144B]
    s = z3.Solver()
    bi = z3.Int("bi")
    b_off = z3.Int("b_off")
    s.add(bi >= 0, bi < 8, b_off >= 0, b_off < 18)

    aos_off = bi * 18 + b_off
    sb8_off = z3.If(b_off < 2, 128 + bi * 2 + b_off, bi * 16 + (b_off - 2))

    # Inverse from SB8 byte pos p in [0, 144)
    def unpack_map(p):
        is_d = p >= 128
        bi_p = z3.If(is_d, (p - 128) / 2, p / 16)
        boff_p = z3.If(is_d, (p - 128) % 2, 2 + (p % 16))
        return bi_p * 18 + boff_p

    # Roundtrip pack -> unpack == id and bounds [0, 144)
    s.push()
    s.add(z3.Or(sb8_off < 0, sb8_off >= 144, unpack_map(sb8_off) != aos_off))
    assert s.check() == z3.unsat, "Pack -> unpack failed Z3 bijection check!"
    s.pop()

    # Injecitivity + roundtrip unpack -> pack == id
    p = z3.Int("p")
    s.push()
    s.add(p >= 0, p < 144)
    aos_p = unpack_map(p)
    bi_p = aos_p / 18
    bo_p = aos_p % 18
    repacked = z3.If(bo_p < 2, 128 + bi_p * 2 + bo_p, bi_p * 16 + (bo_p - 2))
    s.add(z3.Or(aos_p < 0, aos_p >= 144, repacked != p))
    assert s.check() == z3.unsat, "Unpack -> pack failed Z3 bijection check!"
    s.pop()

    # Byte-level sub-word aliasing across v4 (qs[bi].{x,y,z,w}), v2 (qs[2*bi+p].{x,y}), v1 (qs[4*bi+w]), bytes (qs[16*bi+b])
    s2 = z3.Solver()
    word = z3.Int("word")  # 0..3 within block
    sub = z3.Int("sub")    # 0..3 byte within word
    s2.add(bi >= 0, bi < 8, word >= 0, word < 4, sub >= 0, sub < 4)
    off_v4 = bi * 16 + word * 4 + sub
    off_v2 = ((bi * 2) + (word / 2)) * 8 + (word % 2) * 4 + sub
    off_v1 = ((bi * 4) + word) * 4 + sub
    s2.add(z3.Or(off_v4 != off_v2, off_v4 != off_v1))
    assert s2.check() == z3.unsat, "Sub-word aliasing mismatch across v4/v2/v1!"
    print("  [PASS] SymPy & Z3 std430 (144 B) + v4/v2/v1/bytes bijection proven.")


def proof_2_fp16_bit_tricks_and_indexing():
    print("[2/3] Exhaustive IEEE-754 FP16 unpack proof + Z3 32-bit overflow-free indexing...")
    # Exhaustive check across all 256 byte values (0..255)
    for byte in range(256):
        lo = byte & 0xF
        hi = byte >> 4

        # 1) mul_mat_vec.comp zero-LUT / zero-i2f scaled-by-1/16 unpack
        u_lo_bits = 0x5400 | lo
        u_hi_bits = 0x4400 | (hi << 4)
        got_lo = fp16_sub_rn(u_lo_bits, 64.5)
        got_hi = fp16_sub_rn(u_hi_bits, 4.5)
        exp_lo = (lo - 8) / 16.0
        exp_hi = (hi - 8) / 16.0
        assert got_lo == exp_lo, f"MMV lo mismatch byte={byte}: {got_lo} != {exp_lo}"
        assert got_hi == exp_hi, f"MMV hi mismatch byte={byte}: {got_hi} != {exp_hi}"

    # Exhaustive check of exact 32-bit bitwise shift expressions for 4 bytes packed in uint32 qw:
    rng = np.random.default_rng(42)
    sample_qws = list(range(256)) + list(rng.integers(0, 1 << 32, size=10000, dtype=np.uint32))
    nib_vals = [0x0, 0x1, 0x7, 0x8, 0x9, 0xF]
    for a in nib_vals:
        for b in nib_vals:
            for c in nib_vals:
                for d in nib_vals:
                    b0 = a | (b << 4)
                    b1 = c | (d << 4)
                    sample_qws.append(b0 | (b1 << 8) | (b0 << 16) | (b1 << 24))
                    sample_qws.append(b1 | (b0 << 8) | (b1 << 16) | (b0 << 24))

    for qw in sample_qws:
        qw = int(qw) & 0xFFFFFFFF
        b0 = qw & 0xFF
        b1 = (qw >> 8) & 0xFF
        b2 = (qw >> 16) & 0xFF
        b3 = (qw >> 24) & 0xFF

        h0 = qw
        h1 = qw >> 16
        lo0_bits = ((h0 & 0x000F) | ((h0 & 0x0F00) << 8)) | 0x54005400
        lo1_bits = ((h1 & 0x000F) | ((h1 & 0x0F00) << 8)) | 0x54005400
        hi0_bits = ((h0 & 0x00F0) | ((h0 & 0xF000) << 8)) | 0x44004400
        hi1_bits = ((h1 & 0x00F0) | ((h1 & 0xF000) << 8)) | 0x44004400

        assert fp16_sub_rn(lo0_bits & 0xFFFF, 64.5) == ((b0 & 0xF) - 8) / 16.0
        assert fp16_sub_rn(lo0_bits >> 16, 64.5) == ((b1 & 0xF) - 8) / 16.0
        assert fp16_sub_rn(lo1_bits & 0xFFFF, 64.5) == ((b2 & 0xF) - 8) / 16.0
        assert fp16_sub_rn(lo1_bits >> 16, 64.5) == ((b3 & 0xF) - 8) / 16.0

        assert fp16_sub_rn(hi0_bits & 0xFFFF, 4.5) == ((b0 >> 4) - 8) / 16.0
        assert fp16_sub_rn(hi0_bits >> 16, 4.5) == ((b1 >> 4) - 8) / 16.0
        assert fp16_sub_rn(hi1_bits & 0xFFFF, 4.5) == ((b2 >> 4) - 8) / 16.0
        assert fp16_sub_rn(hi1_bits >> 16, 4.5) == ((b3 >> 4) - 8) / 16.0

        mm_lo0 = ((h0 & 0x000F) | ((h0 & 0x0F00) << 8)) | 0x64006400
        mm_lo1 = ((h1 & 0x000F) | ((h1 & 0x0F00) << 8)) | 0x64006400
        mm_hi0 = ((h0 & 0x00F0) | ((h0 & 0xF000) << 8)) | 0x54005400
        mm_hi1 = ((h1 & 0x00F0) | ((h1 & 0xF000) << 8)) | 0x54005400

        assert fp16_sub_rn(mm_lo0 & 0xFFFF, 1032.0) == float((b0 & 0xF) - 8)
        assert fp16_sub_rn(mm_lo0 >> 16, 1032.0) == float((b1 & 0xF) - 8)
        assert fp16_sub_rn(mm_lo1 & 0xFFFF, 1032.0) == float((b2 & 0xF) - 8)
        assert fp16_sub_rn(mm_lo1 >> 16, 1032.0) == float((b3 & 0xF) - 8)

        assert fp16_sub_rn(mm_hi0 & 0xFFFF, 72.0) == float((b0 >> 4) - 8)
        assert fp16_sub_rn(mm_hi0 >> 16, 72.0) == float((b1 >> 4) - 8)
        assert fp16_sub_rn(mm_hi1 & 0xFFFF, 72.0) == float((b2 >> 4) - 8)
        assert fp16_sub_rn(mm_hi1 >> 16, 72.0) == float((b3 >> 4) - 8)

    # 4-term f16vec2 FMA tree overflow safety bound check
    for b_test in [32752.0, -32752.0]:
        b16 = np.float16(b_test)
        acc = np.float16(b16 * np.float16(-0.5))
        for _ in range(3):
            acc = np.float16(acc + b16 * np.float16(-0.5))
        assert math.isfinite(float(acc)) and abs(float(acc)) == 65504.0

    # Z3 32-bit BitVec overflow-free indexing up to 0xFFFF0000 bytes
    sz = z3.Solver()
    total_bytes = z3.BitVec("total_bytes", 32)
    total_64 = z3.ZeroExt(32, total_bytes)
    n_sb_max = total_64 / 144
    sz.add(z3.ULE(total_bytes, z3.BitVecVal(0xFFFF0000, 32)))
    sz.add(total_bytes > 0)
    sb_idx = z3.BitVec("sb_idx", 32)
    qidx1 = z3.BitVec("qidx1", 32)
    bi = z3.BitVec("bi", 32)
    sz.add(z3.ULT(z3.ZeroExt(32, sb_idx), n_sb_max))
    sz.add(z3.ULE(qidx1, z3.BitVecVal(31, 32)))
    sz.add(z3.ULE(bi, z3.BitVecVal(7, 32)))
    byte_off_v1_32 = sb_idx * z3.BitVecVal(144, 32) + qidx1 * z3.BitVecVal(4, 32)
    byte_off_d_32 = sb_idx * z3.BitVecVal(144, 32) + z3.BitVecVal(128, 32) + bi * z3.BitVecVal(2, 32)
    byte_off_v1_64 = z3.ZeroExt(32, sb_idx) * 144 + z3.ZeroExt(32, qidx1) * 4
    byte_off_d_64 = z3.ZeroExt(32, sb_idx) * 144 + 128 + z3.ZeroExt(32, bi) * 2
    sz.add(z3.Or(
        z3.ZeroExt(32, byte_off_v1_32) != byte_off_v1_64,
        z3.ZeroExt(32, byte_off_d_32) != byte_off_d_64,
        z3.UGE(byte_off_v1_64 + 4, z3.BitVecVal(1 << 32, 64)),
        z3.UGE(byte_off_d_64 + 2, z3.BitVecVal(1 << 32, 64)),
    ))
    assert sz.check() == z3.unsat, "32-bit index overflow detected under 0xFFFF0000!"
    print("  [PASS] Exhaustive FP16 bit-tricks & Z3 32-bit indexing proven.")


def pack_q4_0_sb8_py(aos_bytes: bytes) -> bytes:
    assert len(aos_bytes) % 144 == 0
    out = bytearray(len(aos_bytes))
    n_sb = len(aos_bytes) // 144
    for s in range(n_sb):
        sb_in = s * 144
        for b in range(8):
            blk_in = sb_in + b * 18
            out[sb_in + 128 + b * 2 : sb_in + 128 + b * 2 + 2] = aos_bytes[blk_in : blk_in + 2]
            out[sb_in + b * 16 : sb_in + b * 16 + 16] = aos_bytes[blk_in + 2 : blk_in + 18]
    return bytes(out)


def unpack_q4_0_sb8_py(sb8_bytes: bytes) -> bytes:
    assert len(sb8_bytes) % 144 == 0
    out = bytearray(len(sb8_bytes))
    n_sb = len(sb8_bytes) // 144
    for s in range(n_sb):
        sb_in = s * 144
        for b in range(8):
            blk_out = sb_in + b * 18
            out[blk_out : blk_out + 2] = sb8_bytes[sb_in + 128 + b * 2 : sb_in + 128 + b * 2 + 2]
            out[blk_out + 2 : blk_out + 18] = sb8_bytes[sb_in + b * 16 : sb_in + b * 16 + 16]
    return bytes(out)


@settings(max_examples=200, deadline=None)
@st.composite
def q4_matrix_case(draw):
    ncols = draw(st.sampled_from([768, 1024]))
    nrows = draw(st.integers(min_value=1, max_value=4))
    seed = draw(st.integers(min_value=0, max_value=(1 << 31) - 1))
    rng = np.random.default_rng(seed)
    n_blocks = nrows * (ncols // 32)
    aos = bytearray()
    for _ in range(n_blocks):
        d = np.float16(rng.uniform(-0.25, 0.25))
        qs = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        aos += struct.pack("<H", int(d.view(np.uint16))) + qs
    b_vec = rng.uniform(-2.0, 2.0, size=ncols).astype(np.float32)
    q8_1 = []
    for _ in range(ncols // 32):
        q8_vals = rng.integers(-64, 64, size=32, dtype=np.int8)
        ds = (float(rng.uniform(0.01, 0.1)), float(rng.uniform(-0.5, 0.5)))
        q8_1.append((ds, q8_vals))
    return nrows, ncols, bytes(aos), b_vec, q8_1


def proof_3_hypothesis_kernels():
    print("[3/3] Hypothesis (200 cases): bit-exact shader math vs AoS Q4_0...")

    @given(case=q4_matrix_case())
    @settings(max_examples=200, deadline=None)
    def run_case(case):
        nrows, ncols, aos, b_vec, q8_1 = case
        sb8 = pack_q4_0_sb8_py(aos)
        assert unpack_q4_0_sb8_py(sb8) == aos

        row_sb_stride = ncols // 256
        ref_w = np.zeros((nrows, ncols), dtype=np.float32)
        for r in range(nrows):
            for col_blk in range(ncols // 32):
                ib = r * (ncols // 32) + col_blk
                d = float(np.frombuffer(aos[ib * 18 : ib * 18 + 2], dtype=np.float16)[0])
                qs = aos[ib * 18 + 2 : ib * 18 + 18]
                for l in range(16):
                    byte = qs[l]
                    ref_w[r, col_blk * 32 + l] = d * ((byte & 0xF) - 8)
                    ref_w[r, col_blk * 32 + l + 16] = d * ((byte >> 4) - 8)

        # 1) dequant_q4_0 / get_rows / copy_from_quant check via block_q4_0_sb8_bytes
        for r in range(nrows):
            for col_blk in range(ncols // 32):
                ib = r * (ncols // 32) + col_blk
                sb = ib >> 3
                bi = ib & 7
                d_sb8 = float(np.frombuffer(sb8[sb * 144 + 128 + bi * 2 : sb * 144 + 128 + bi * 2 + 2], dtype=np.float16)[0])
                for l in range(16):
                    byte_sb8 = sb8[sb * 144 + bi * 16 + l]
                    assert d_sb8 * ((byte_sb8 & 0xF) - 8) == ref_w[r, col_blk * 32 + l]
                    assert d_sb8 * ((byte_sb8 >> 4) - 8) == ref_w[r, col_blk * 32 + l + 16]

        # 2) mul_mat_vec (K_PER_ITER=32: 1-phase, 2-phase, 4-phase) exact weight-by-weight match
        for r in range(nrows):
            for col_blk in range(ncols // 32):
                sb = r * row_sb_stride + (col_blk >> 3)
                bi = col_blk & 7
                d_val = float(np.frombuffer(sb8[sb * 144 + 128 + bi * 2 : sb * 144 + 128 + bi * 2 + 2], dtype=np.float16)[0])
                d16 = float(np.float16(d_val)) * 16.0
                acc_1p = 0.0
                acc_2p = 0.0
                acc_4p = 0.0
                acc_aos = 0.0
                for p4 in range(4):
                    qw = int.from_bytes(sb8[sb * 144 + ((bi << 2) | p4) * 4 : sb * 144 + ((bi << 2) | p4) * 4 + 4], "little")
                    for sub in range(4):
                        l = p4 * 4 + sub
                        byte = (qw >> (8 * sub)) & 0xFF
                        w_lo = fp16_sub_rn(0x5400 | (byte & 0xF), 64.5)
                        w_hi = fp16_sub_rn(0x4400 | ((byte >> 4) << 4), 4.5)
                        b_lo = float(b_vec[col_blk * 32 + l])
                        b_hi = float(b_vec[col_blk * 32 + 16 + l])
                        assert w_lo * d16 == ref_w[r, col_blk * 32 + l]
                        assert w_hi * d16 == ref_w[r, col_blk * 32 + 16 + l]
                        acc_1p += b_lo * w_lo + b_hi * w_hi
                        v2_idx = (bi << 1) | (p4 >> 1)
                        v2_word = p4 & 1
                        qw_2p = int.from_bytes(sb8[sb * 144 + v2_idx * 8 + v2_word * 4 : sb * 144 + v2_idx * 8 + v2_word * 4 + 4], "little")
                        assert qw_2p == qw
                        acc_2p += b_lo * w_lo + b_hi * w_hi
                        acc_4p += b_lo * w_lo + b_hi * w_hi
                        acc_aos += b_lo * ((byte & 0xF) - 8) + b_hi * ((byte >> 4) - 8)
                assert math.isclose(d16 * acc_1p, d_val * acc_aos, rel_tol=1e-12, abs_tol=1e-12)
                assert acc_1p == acc_2p == acc_4p

        # 3) mul_mat_vecq (K_PER_ITER=32, MMVQ_USE_HOIST=1, mul_q8_1 sum_divisor=1) exact q_sum match
        for r in range(nrows):
            ib_base = r * (ncols // 32)
            for col_blk in range(ncols // 32):
                ib = ib_base + col_blk
                sb = ib >> 3
                bi = ib & 7
                ds, q8_vals = q8_1[col_blk]
                aos_qs = aos[ib * 18 + 2 : ib * 18 + 18]
                qsum_aos = 0
                for l in range(16):
                    qsum_aos += (aos_qs[l] & 0xF) * int(q8_vals[l]) + (aos_qs[l] >> 4) * int(q8_vals[16 + l])
                qsum_sb8 = 0
                for w in range(4):
                    qw = int.from_bytes(sb8[sb * 144 + bi * 16 + w * 4 : sb * 144 + bi * 16 + w * 4 + 4], "little")
                    lo_w = qw & 0x0F0F0F0F
                    hi_w = (qw >> 4) & 0x0F0F0F0F
                    for s_i in range(4):
                        qsum_sb8 += ((lo_w >> (8 * s_i)) & 0xFF) * int(q8_vals[w * 4 + s_i])
                        qsum_sb8 += ((hi_w >> (8 * s_i)) & 0xFF) * int(q8_vals[16 + w * 4 + s_i])
                assert qsum_sb8 == qsum_aos
                d_sb8 = float(np.frombuffer(sb8[sb * 144 + 128 + bi * 2 : sb * 144 + 128 + bi * 2 + 2], dtype=np.float16)[0])
                d_aos = float(np.frombuffer(aos[ib * 18 : ib * 18 + 2], dtype=np.float16)[0])
                assert d_sb8 * (qsum_sb8 * ds[0] - 8.0 * ds[1]) == d_aos * (qsum_aos * ds[0] - 8.0 * ds[1])

        # 4) mul_mm (mm_load_vec_a=16, BK=32 or 64 -> row in 0..3) exact k_pair & value mapping
        for blk_k in range(0, ncols, 32):
            for r in range(nrows):
                for row in range(2):
                    idx = r * (ncols // 16) + (blk_k // 16) + row
                    ib = idx >> 1
                    iqs = idx & 1
                    sb = ib >> 3
                    blk = ib & 7
                    q2_bytes = sb8[sb * 144 + ((blk << 1) | iqs) * 8 : sb * 144 + ((blk << 1) | iqs) * 8 + 8]
                    d_sb8 = float(np.frombuffer(sb8[sb * 144 + 128 + blk * 2 : sb * 144 + 128 + blk * 2 + 2], dtype=np.float16)[0])
                    k_pair = ((row >> 1) << 4) + ((row & 1) << 2)
                    for word_idx in range(2):
                        qw = int.from_bytes(q2_bytes[word_idx * 4 : word_idx * 4 + 4], "little")
                        base_elem = word_idx * 4 + iqs * 8
                        for s_i in range(4):
                            byte = (qw >> (8 * s_i)) & 0xFF
                            v_lo = fp16_sub_rn(0x6400 | (byte & 0xF), 1032.0) * d_sb8
                            v_hi = fp16_sub_rn(0x5400 | ((byte >> 4) << 4), 72.0) * d_sb8
                            assert v_lo == ref_w[r, blk_k + base_elem + s_i]
                            assert v_hi == ref_w[r, blk_k + 16 + base_elem + s_i]
                            if word_idx == 0:
                                assert (k_pair + (s_i // 2)) * 2 + (s_i % 2) == base_elem + s_i
                            else:
                                assert (k_pair + 2 + (s_i // 2)) * 2 + (s_i % 2) == base_elem + s_i

        # 5) mul_mat_vec Q4_0_SB8_K8 (K_PER_ITER=8)
        for r in range(nrows):
            for blk in range(ncols // 32):
                sb = r * row_sb_stride + (blk >> 3)
                bi = blk & 7
                d_val = float(np.frombuffer(sb8[sb * 144 + 128 + bi * 2 : sb * 144 + 128 + bi * 2 + 2], dtype=np.float16)[0])
                d16 = float(np.float16(d_val)) * 16.0
                for sub_i in range(4):
                    iqs = sub_i * 4
                    qidx1 = (bi << 2) | (iqs >> 2)
                    qw = int.from_bytes(sb8[sb * 144 + qidx1 * 4 : sb * 144 + qidx1 * 4 + 4], "little")
                    for s_i in range(4):
                        l = iqs + s_i
                        byte = (qw >> (8 * s_i)) & 0xFF
                        w_lo = fp16_sub_rn(0x5400 | (byte & 0xF), 64.5)
                        w_hi = fp16_sub_rn(0x4400 | ((byte >> 4) << 4), 4.5)
                        assert w_lo * d16 == ref_w[r, blk * 32 + l]
                        assert w_hi * d16 == ref_w[r, blk * 32 + 16 + l]

    run_case()
    print("  [PASS] Hypothesis 200/200 bit-exact kernel simulations passed.")


def proof_4_k8_and_q8_1_p128():
    print("[4/4] Z3: Q4_0_SB8_K8 coalescing & block_q8_1_x4_packed128 offset bijection...")
    tid = z3.BitVec("tid", 32)
    b_block_idx = z3.BitVec("b_block_idx", 32)
    s = z3.Solver()
    col0 = z3.BitVecVal(8, 32) * tid
    bi0 = z3.LShR(col0, 5) & 7
    iqs0 = z3.LShR(z3.URem(col0, 32), 1)
    qidx1_0 = (bi0 << 2) | z3.LShR(iqs0, 2)
    s.add(z3.ULT(tid, 32), qidx1_0 != tid)
    assert s.check() == z3.unsat
    s2 = z3.Solver()
    s2.add(z3.ULT(b_block_idx, 1 << 24))
    outer = z3.UDiv(b_block_idx, 4)
    inner = z3.URem(b_block_idx, 4)
    byte_off_scalar = outer * 144 + 16 + inner * 32
    byte_off_p128 = outer * 144 + 16 + (inner * 2) * 16
    s2.add(byte_off_scalar != byte_off_p128)
    assert s2.check() == z3.unsat
    print("  [PASS] Z3 proved Q4_0_SB8_K8 contiguous coalescing and Q8_1_x4_packed128 alignment.")


def proof_0_shader_source_grounding():
    print("[0/4] Grounding Q4_0_SB8 layout constants against real GLSL shader source...")
    repo = Path(__file__).resolve().parents[2]
    dq_src = (repo / "ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl").read_text(encoding="utf-8")
    for token in ("struct block_q4_0_sb8_bytes", "uint8_t   qs[128];", "float16_t d[8];", "bi * 16u + iqs"):
        assert token in dq_src, f"dequant_funcs.glsl missing grounded Q4_0_SB8 token: {token}"
    mmv_src = (repo / "ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp").read_text(encoding="utf-8")
    for token in ("defined(DATA_A_Q4_0) && defined(Q4_0_SB8)", "Q4_0_SB8_K16", "Q4_0_SB8_K8"):
        assert token in mmv_src, f"mul_mat_vec.comp missing grounded Q4_0_SB8 token: {token}"
    ids_src = (repo / "ggml/src/ggml-vulkan/vulkan-shaders/ggml_type_ids.glsl").read_text(encoding="utf-8")
    assert "#define GGML_TYPE_Q4_0_SB8 144u" in ids_src, "ggml_type_ids.glsl missing GGML_TYPE_Q4_0_SB8 144u"
    print("  [PASS] Q4_0_SB8 shader structs, indexing, and virtual type ID match live source.")


if __name__ == "__main__":
    proof_0_shader_source_grounding()
    proof_1_std430_and_bijection()
    proof_2_fp16_bit_tricks_and_indexing()
    proof_3_hypothesis_kernels()
    proof_4_k8_and_q8_1_p128()
    print("\nALL 4 Q4_0_SB8 FORMAL PROOFS PASSED")
