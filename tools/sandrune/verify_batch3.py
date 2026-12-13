#!/usr/bin/env python3
"""Formal verification for Sandrune v0.7 Beat 3 Batch 3:
1. Z3 BitVec proofs of pure packed16/packed32 IQ extraction bijections (8 IQ types).
2. Static single-binding=0 invariant check across IQ shaders and expanded includes.
3. Z3 bijections for gated_delta_net USE_SLM_CHUNK workgroup/subgroup mapping & row_index.
4. Z3 proofs for gated_delta_net SLM footprint, T_CHUNK=8 tail safety & exact coverage.
5. Source-parsed production predicates + Z3 bounds for FlashAttention scalar shmem_staging
   (F16/F32 allowlist, BF16 exclusion) and NVIDIA FA_SCALAR guarded split_k.
"""

from pathlib import Path
import re
import z3

REPO = Path(__file__).resolve().parents[2]


def require(cond: bool, msg: str) -> None:
    """Fail deterministically even when invoked under `python3 -O`."""
    if not cond:
        raise RuntimeError(msg)


def proof_1_iq_packed_bitfields():
    print("[1/5] Z3 BitVec proofs for pure packed16/packed32 IQ extractions vs uint8_t[] (8 types)...")
    s = z3.Solver()

    # Model a 136-byte block (covers max AoS IQ block sizes up to IQ4_XS=136 B)
    raw = [z3.BitVec(f"b{k}", 8) for k in range(136)]

    def u16_at(byte_off, word_idx):
        lo = z3.ZeroExt(24, raw[byte_off + 2 * word_idx])
        hi = z3.ZeroExt(24, raw[byte_off + 2 * word_idx + 1])
        return lo | (hi << 8)

    def u32_at(byte_off, word_idx):
        b0 = z3.ZeroExt(24, raw[byte_off + 4 * word_idx])
        b1 = z3.ZeroExt(24, raw[byte_off + 4 * word_idx + 1])
        b2 = z3.ZeroExt(24, raw[byte_off + 4 * word_idx + 2])
        b3 = z3.ZeroExt(24, raw[byte_off + 4 * word_idx + 3])
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

    # 1a) IQ1_M (56 B): qs[32] @ 0, qh[16] @ 32, scales[4] uint16 @ 48
    sc0 = u32_at(48, 0)
    sc1 = u32_at(48, 1)
    d_bits_new = (
        (z3.LShR(sc0, 12) & 0xF)
        | ((z3.LShR(sc0, 28) & 0xF) << 4)
        | ((z3.LShR(sc1, 12) & 0xF) << 8)
        | ((z3.LShR(sc1, 28) & 0xF) << 12)
    )
    d_bits_old = (
        (z3.LShR(u16_at(48, 0), 12) & 0xF)
        | ((z3.LShR(u16_at(48, 1), 12) & 0xF) << 4)
        | ((z3.LShR(u16_at(48, 2), 12) & 0xF) << 8)
        | ((z3.LShR(u16_at(48, 3), 12) & 0xF) << 12)
    )
    s.add(d_bits_new != d_bits_old)
    require(s.check() == z3.unsat, "IQ1_M d_bits mismatch")
    s.reset()

    for sc_idx in range(4):
        sc_w = u32_at(48, sc_idx >> 1)
        sc_new = z3.LShR(sc_w, 16) if (sc_idx & 1) else (sc_w & 0xFFFF)
        sc_old = u16_at(48, sc_idx)
        s.add(sc_new != sc_old)
        require(s.check() == z3.unsat, f"IQ1_M scale mismatch at sc_idx={sc_idx}")
        s.reset()

    for ib8 in range(32):
        qs_new = z3.LShR(u32_at(0, ib8 >> 2), 8 * (ib8 & 3)) & 0xFF
        qs_old = z3.ZeroExt(24, raw[ib8])
        ib16 = ib8 >> 1
        qh_new = z3.LShR(u32_at(32, ib8 >> 3), 4 * (ib8 & 7)) & 0xF
        qh_old = z3.LShR(z3.ZeroExt(24, raw[32 + ib16]), 4 * (ib8 & 1)) & 0xF
        qh_deq = z3.LShR(u32_at(32, ib16 >> 2), 8 * (ib16 & 3) + 4 * (ib8 & 1)) & 0xF
        s.add(z3.Or(qs_new != qs_old, qh_new != qh_old, qh_deq != qh_old))
        require(s.check() == z3.unsat, f"IQ1_M qs/qh mismatch at ib8={ib8}")
        s.reset()

    # 1b) IQ1_S (50 B): qs[32] @ 2
    for idx in range(32):
        qs_new = z3.LShR(u16_at(2, idx >> 1), 8 * (idx & 1)) & 0xFF
        qs_old = z3.ZeroExt(24, raw[2 + idx])
        s.add(qs_new != qs_old)
        require(s.check() == z3.unsat, f"IQ1_S qs mismatch at idx={idx}")
        s.reset()

    # 1c) IQ2_XXS (66 B): qs[64] @ 2 -> uint16 qs[32] (bytes + 32-bit signs word)
    for ib32 in range(8):
        for ib8 in range(4):
            q_idx = 8 * ib32 + ib8
            qs_new = z3.LShR(u16_at(2, q_idx >> 1), 8 * (q_idx & 1)) & 0xFF
            qs_old = z3.ZeroExt(24, raw[2 + q_idx])
            s.add(qs_new != qs_old)
            require(s.check() == z3.unsat, f"IQ2_XXS qs mismatch at ib32={ib32}, ib8={ib8}")
            s.reset()
        signs_new = u16_at(2, 4 * ib32 + 2) | (u16_at(2, 4 * ib32 + 3) << 16)
        signs_old = u32_at(2, 2 * ib32 + 1)
        s.add(signs_new != signs_old)
        require(s.check() == z3.unsat, f"IQ2_XXS signs word mismatch at ib32={ib32}")
        s.reset()

    # 1d) IQ2_XS (74 B): scales[8] bytes @ 66 as uint16 scales[4]
    for ib32 in range(8):
        sc_byte_new = z3.LShR(u16_at(66, ib32 >> 1), 8 * (ib32 & 1)) & 0xFF
        sc_byte_old = z3.ZeroExt(24, raw[66 + ib32])
        s.add(sc_byte_new != sc_byte_old)
        require(s.check() == z3.unsat, f"IQ2_XS sc_byte mismatch at ib32={ib32}")
        s.reset()
        for itid_low in (0, 1):
            nibble_shift = 4 * itid_low
            sc_nib_new = z3.LShR(u16_at(66, ib32 >> 1), 8 * (ib32 & 1) + nibble_shift) & 0xF
            sc_nib_old = z3.LShR(z3.ZeroExt(24, raw[66 + ib32]), nibble_shift) & 0xF
            s.add(sc_nib_new != sc_nib_old)
            require(s.check() == z3.unsat, f"IQ2_XS scale nibble mismatch at ib32={ib32}")
            s.reset()

    # 1e) IQ2_S (82 B): qs[64] @ 2, qh[8] @ 66, scales[8] @ 74
    for idx in range(32):
        qs_new = z3.LShR(u16_at(2, idx >> 1), 8 * (idx & 1)) & 0xFF
        qs_old = z3.ZeroExt(24, raw[2 + idx])
        sgn_new = z3.LShR(u16_at(2, 16 + (idx >> 1)), 8 * (idx & 1)) & 0xFF
        sgn_old = z3.ZeroExt(24, raw[2 + 32 + idx])
        s.add(z3.Or(qs_new != qs_old, sgn_new != sgn_old))
        require(s.check() == z3.unsat, f"IQ2_S qs/sign mismatch at idx={idx}")
        s.reset()
    for ib32 in range(8):
        qh_new = z3.LShR(u16_at(66, ib32 >> 1), 8 * (ib32 & 1)) & 0xFF
        qh_old = z3.ZeroExt(24, raw[66 + ib32])
        sc_new = z3.LShR(u16_at(74, ib32 >> 1), 8 * (ib32 & 1)) & 0xFF
        sc_old = z3.ZeroExt(24, raw[74 + ib32])
        s.add(z3.Or(qh_new != qh_old, sc_new != sc_old))
        require(s.check() == z3.unsat, f"IQ2_S qh/scale mismatch at ib32={ib32}")
        s.reset()

    # 1f) IQ3_XXS (98 B): qs[96] @ 2 via packed16 signs
    for iqs in range(64):
        qs_new = z3.LShR(u16_at(2, iqs >> 1), 8 * (iqs & 1)) & 0xFF
        qs_old = z3.ZeroExt(24, raw[2 + iqs])
        s.add(qs_new != qs_old)
        require(s.check() == z3.unsat, f"IQ3_XXS qs mismatch at iqs={iqs}")
        s.reset()
    for is_off in range(64, 96, 4):
        w_new = u16_at(2, is_off // 2) | (u16_at(2, is_off // 2 + 1) << 16)
        w_old = u32_at(2, is_off // 4)
        s.add(w_new != w_old)
        require(s.check() == z3.unsat, f"IQ3_XXS sign word mismatch at is={is_off}")
        s.reset()

    # 1g) IQ3_S (110 B): qs[64] @ 2, qh[8] @ 66, signs[32] @ 74, scales[4] @ 106
    for iqs in range(64):
        qs_new = z3.LShR(u16_at(2, iqs >> 1), 8 * (iqs & 1)) & 0xFF
        qs_old = z3.ZeroExt(24, raw[2 + iqs])
        sgn_nib_new = z3.LShR(u16_at(74, iqs >> 2), 4 * (iqs & 3)) & 0xF
        sgn_nib_old = z3.LShR(z3.ZeroExt(24, raw[74 + (iqs >> 1)]), 4 * (iqs & 1)) & 0xF
        s.add(z3.Or(qs_new != qs_old, sgn_nib_new != sgn_nib_old))
        require(s.check() == z3.unsat, f"IQ3_S qs/sign mismatch at iqs={iqs}")
        s.reset()
    for ib32 in range(8):
        qh_new = z3.LShR(u16_at(66, ib32 >> 1), 8 * (ib32 & 1)) & 0xFF
        qh_old = z3.ZeroExt(24, raw[66 + ib32])
        sc_new = z3.LShR(u16_at(106, ib32 >> 2), 4 * (ib32 & 3)) & 0xF
        sc_old = z3.LShR(z3.ZeroExt(24, raw[106 + (ib32 >> 1)]), 4 * (ib32 & 1)) & 0xF
        s.add(z3.Or(qh_new != qh_old, sc_new != sc_old))
        require(s.check() == z3.unsat, f"IQ3_S qh/scale mismatch at ib32={ib32}")
        s.reset()

    # 1h) AoS IQ4_XS (136 B): scales_l[4] @ 4, qs[128] @ 8 via packed16
    for ib32 in range(8):
        sl_new = z3.LShR(u16_at(4, ib32 >> 2), 4 * (ib32 & 3)) & 0xF
        sl_old = z3.LShR(z3.ZeroExt(24, raw[4 + (ib32 >> 1)]), 4 * (ib32 & 1)) & 0xF
        s.add(sl_new != sl_old)
        require(s.check() == z3.unsat, f"IQ4_XS scales_l mismatch at ib32={ib32}")
        s.reset()
    for iq in range(0, 128, 4):
        # dequantize4 passes iqs aligned to 4, so iq % 4 == 0
        q32_new = u16_at(8, iq >> 1) | (u16_at(8, (iq >> 1) + 1) << 16)
        q32_old = u32_at(8, iq // 4)
        s.add(q32_new != q32_old)
        require(s.check() == z3.unsat, f"IQ4_XS q32 mismatch at iq={iq}")
        s.reset()

    print("  [PASS] All 8 IQ packed16/packed32 bitfield extractions match uint8_t[] bit-for-bit.")


def proof_2_single_binding0_static_check():
    print("[2/5] Static single-binding=0 invariant check across IQ shaders & expanded includes...")
    shdir = REPO / "ggml/src/ggml-vulkan/vulkan-shaders"

    pure_deq_expected = {
        "dequant_iq1_m.comp": "block_iq1_m_packed32 data_a[]",
        "dequant_iq1_s.comp": "block_iq1_s_packed16 data_a[]",
        "dequant_iq2_s.comp": "block_iq2_s_packed16 data_a[]",
        "dequant_iq2_xs.comp": "block_iq2_xs_packed16 data_a[]",
        "dequant_iq3_s.comp": "block_iq3_s_packed16 data_a[]",
    }
    for name, expected_decl in pure_deq_expected.items():
        txt = (shdir / name).read_text(encoding="utf-8")
        require(expected_decl in txt, f"{name}: missing {expected_decl}")

    all_iq_macros = (
        "DATA_A_IQ1_M",
        "DATA_A_IQ1_S",
        "DATA_A_IQ2_XXS",
        "DATA_A_IQ2_XS",
        "DATA_A_IQ2_S",
        "DATA_A_IQ3_XXS",
        "DATA_A_IQ3_S",
    )

    # Check all 7 IQ matvec shaders + mul_mat_vec_iface.glsl expanded interface guards
    mv_iq_files = [
        "mul_mat_vec_iq1_m.comp",
        "mul_mat_vec_iq1_s.comp",
        "mul_mat_vec_iq2_xxs.comp",
        "mul_mat_vec_iq2_xs.comp",
        "mul_mat_vec_iq2_s.comp",
        "mul_mat_vec_iq3_xxs.comp",
        "mul_mat_vec_iq3_s.comp",
    ]
    for name in mv_iq_files:
        txt = (shdir / name).read_text(encoding="utf-8")
        require("data_a[" not in txt, f"{name}: unexpected data_a[] reference")

    mv_iface = (shdir / "mul_mat_vec_iface.glsl").read_text(encoding="utf-8")
    m_buf_a = re.search(r"(#if[^\n]*\nlayout\s*\(binding\s*=\s*0\)\s*readonly\s+buffer\s+A\b.*?\n#endif)", mv_iface, re.S)
    require(m_buf_a is not None, "mul_mat_vec_iface.glsl: missing guarded buffer A declaration")
    buf_a_guard = m_buf_a.group(1)
    require("defined(MMQ)" in buf_a_guard, "mul_mat_vec_iface.glsl: buffer A must keep defined(MMQ)")
    for macro in all_iq_macros:
        require(f"!defined({macro})" in buf_a_guard, f"mul_mat_vec_iface.glsl: buffer A missing !defined({macro})")
    require(
        re.search(r"#if defined\(A_TYPE_PACKED16\).*?!defined\(DATA_A_IQ1_M\)", mv_iface) is not None,
        "mul_mat_vec_iface.glsl: A_PACKED16 missing !defined(DATA_A_IQ1_M)",
    )
    require(
        re.search(r"#if defined\(A_TYPE_PACKED64\).*?!defined\(DATA_A_IQ1_M\)", mv_iface) is not None,
        "mul_mat_vec_iface.glsl: A_PACKED64 missing !defined(DATA_A_IQ1_M)",
    )

    deq_iq4_xs = (shdir / "dequant_iq4_xs.comp").read_text(encoding="utf-8")
    else_part = deq_iq4_xs.split("#else", 1)[1]
    require("block_iq4_xs_packed16 data_a[]" in deq_iq4_xs, "dequant_iq4_xs.comp: missing packed16 buffer")
    require("data_a[" in else_part and "uint8_t" not in else_part, "dequant_iq4_xs.comp: invalid AoS branch")

    for head_name in ("generic_binary_head.glsl", "generic_unary_head.glsl"):
        head = (shdir / head_name).read_text(encoding="utf-8")
        for macro in all_iq_macros:
            require(f"!defined({macro})" in head, f"{head_name}: missing guard for {macro}")
        require("!defined(DATA_A_IQ1_M)" in head, f"{head_name}: missing IQ1_M packed16 guard")

    mm = (shdir / "mul_mm.comp").read_text(encoding="utf-8")
    mm_converted_iq = ("DATA_A_IQ1_M", "DATA_A_IQ2_XS", "DATA_A_IQ2_S", "DATA_A_IQ3_XXS", "DATA_A_IQ3_S")
    for macro in mm_converted_iq:
        require(f"!defined({macro})" in mm, f"mul_mm.comp: missing guard for {macro}")
    require(
        re.search(r"#if defined\(A_TYPE_PACKED16\)\s*&&\s*!defined\(DATA_A_IQ1_M\)", mm) is not None,
        "mul_mm.comp: A_PACKED16 missing !defined(DATA_A_IQ1_M)",
    )

    mm_funcs = (shdir / "mul_mm_funcs.glsl").read_text(encoding="utf-8")
    for macro in mm_converted_iq:
        m = re.search(rf"#elif defined\({macro}\)(.*?)(?=#elif|#endif)", mm_funcs, re.S)
        require(m is not None, f"mul_mm_funcs.glsl: missing {macro} branch")
        require("data_a[" not in m.group(1), f"mul_mm_funcs.glsl {macro}: still reads data_a[]")
    for macro in ("DATA_A_IQ1_S", "DATA_A_IQ2_XXS"):
        m = re.search(rf"#elif defined\({macro}\)(.*?)(?=#elif|#endif)", mm_funcs, re.S)
        require(m is not None, f"mul_mm_funcs.glsl: missing {macro} branch")
        require("data_a_packed" not in m.group(1), f"mul_mm_funcs.glsl {macro}: mixes data_a_packed*")

    deq_funcs = (shdir / "dequant_funcs.glsl").read_text(encoding="utf-8")
    for iq_sec in all_iq_macros:
        m = re.search(rf"#if defined\({iq_sec}\)(.*?)#endif", deq_funcs, re.S)
        require(m is not None, f"dequant_funcs.glsl: missing {iq_sec} section")
        require("data_a[" not in m.group(1), f"dequant_funcs.glsl {iq_sec}: still reads data_a[]")

    print("  [PASS] All IQ shaders + mul_mat_vec_iface + mul_mm_funcs + dequant_funcs satisfy single-binding=0.")


def proof_3_gdn_workgroup_and_row_bijections():
    print("[3/5] Z3 proofs for gated_delta_net USE_SLM_CHUNK mapping & row_index bijections...")
    configs = [
        ("Intel_sg16", 128, 16, 16, 16),
        ("Intel_sg8", 128, 16, 16, 8),
        ("Intel_sg4", 128, 16, 16, 4),
        ("Intel_sg2", 128, 16, 16, 2),
        ("Intel_sg1", 128, 16, 16, 1),
        ("NVIDIA_sg8", 128, 32, 8, 8),
        ("NVIDIA_sg4", 128, 32, 8, 4),
        ("NVIDIA_sg2", 128, 32, 8, 2),
        ("NVIDIA_sg1", 128, 32, 8, 1),
    ]

    for name, S_V, sg_size, lpc, sg_cnt in configs:
        wg_size = sg_cnt * sg_size
        cols_per_wg = wg_size // lpc
        subgroups_per_wg = wg_size // sg_size
        rows_per_lane = S_V // lpc
        require(wg_size == sg_size * subgroups_per_wg, f"{name}: invalid wg_size")
        require(S_V % cols_per_wg == 0 and S_V % lpc == 0, f"{name}: divisibility violation")
        num_wg_z = S_V // cols_per_wg

        s = z3.Solver()
        wg_z = z3.BitVec("wg_z", 16)
        tid = z3.BitVec("tid", 16)
        s.add(z3.ULT(wg_z, num_wg_z), z3.ULT(tid, wg_size))
        sg_id = z3.UDiv(tid, sg_size)
        sg_inv = z3.URem(tid, sg_size)
        lane = z3.URem(sg_inv, lpc)
        sg_col = (sg_id * (sg_size // lpc) if subgroups_per_wg > 1 else z3.BitVecVal(0, 16)) + z3.UDiv(sg_inv, lpc)
        col = wg_z * cols_per_wg + sg_col

        s.push()
        s.add(z3.Or(z3.UGE(col, S_V), z3.UGE(lane, lpc)))
        require(s.check() == z3.unsat, f"{name}: out-of-bounds (col, lane)")
        s.pop()

        wg_z2 = z3.BitVec("wg_z2", 16)
        tid2 = z3.BitVec("tid2", 16)
        s.add(z3.ULT(wg_z2, num_wg_z), z3.ULT(tid2, wg_size))
        sg_id2 = z3.UDiv(tid2, sg_size)
        sg_inv2 = z3.URem(tid2, sg_size)
        lane2 = z3.URem(sg_inv2, lpc)
        sg_col2 = (sg_id2 * (sg_size // lpc) if subgroups_per_wg > 1 else z3.BitVecVal(0, 16)) + z3.UDiv(sg_inv2, lpc)
        col2 = wg_z2 * cols_per_wg + sg_col2
        s.add(col == col2, lane == lane2, z3.Or(wg_z != wg_z2, tid != tid2))
        require(s.check() == z3.unsat, f"{name}: duplicate (col, lane) mapping")

        for packed in (False, True):
            if packed and (rows_per_lane % 4 != 0):
                continue
            sr = z3.Solver()
            r1, l1 = z3.BitVec("r1", 16), z3.BitVec("l1", 16)
            r2, l2 = z3.BitVec("r2", 16), z3.BitVec("l2", 16)
            sr.add(z3.ULT(r1, rows_per_lane), z3.ULT(l1, lpc))
            sr.add(z3.ULT(r2, rows_per_lane), z3.ULT(l2, lpc))

            def row_idx(r, l):
                if packed:
                    return (z3.UDiv(r, 4) * lpc + l) * 4 + z3.URem(r, 4)
                return r * lpc + l

            i1 = row_idx(r1, l1)
            i2 = row_idx(r2, l2)
            sr.push()
            sr.add(z3.UGE(i1, S_V))
            require(sr.check() == z3.unsat, f"{name} packed={packed}: row_index >= S_V")
            sr.pop()
            sr.add(i1 == i2, z3.Or(r1 != r2, l1 != l2))
            require(sr.check() == z3.unsat, f"{name} packed={packed}: duplicate row_index")

    print("  [PASS] All 9 Intel/NVIDIA prefill_sg configs & row_index modes proven exact bijections.")


def proof_4_gdn_slm_and_tail_safety():
    print("[4/5] Z3 proofs for GDN SLM byte footprint and T_CHUNK=8 tail safety...")
    gdn_cpp = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")
    gdn_comp = (REPO / "ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net.comp").read_text(encoding="utf-8")
    require("T_CHUNK = 8u" in gdn_comp, "gated_delta_net.comp missing T_CHUNK = 8u")
    require("prefill_sg = base_prefill_sg" in gdn_cpp, "ggml-vulkan.cpp missing base_prefill_sg")

    S_V = 128
    T_CHUNK = 8
    for kda in (0, 1):
        shader_bytes = (
            T_CHUNK * S_V
            + T_CHUNK * S_V
            + (T_CHUNK * S_V if kda != 0 else T_CHUNK)
            + T_CHUNK
        ) * 4
        host_bytes = (3 * 8 * S_V + 8 if kda != 0 else 2 * 8 * S_V + 16) * 4
        require(shader_bytes == host_bytes, f"kda={kda}: {shader_bytes} != {host_bytes}")
        require(host_bytes <= 32768, f"kda={kda}: {host_bytes} exceeds 32 KiB minimum shmem")
    require((2 * 8 * 128 + 16) * 4 == 8256, "kda=0 SLM byte count mismatch")
    require((3 * 8 * 128 + 8) * 4 == 12320, "kda=1 SLM byte count mismatch")

    s = z3.Solver()
    n_tokens = z3.BitVec("n_tokens", 32)
    t0 = z3.BitVec("t0", 32)
    tid = z3.BitVec("tid", 32)
    wg_size = z3.BitVec("wg_size", 32)
    k_mul = z3.BitVec("k_mul", 32)

    s.add(z3.UGE(n_tokens, 1), z3.ULE(n_tokens, 65536))
    s.add(z3.Or(wg_size == 32, wg_size == 64, wg_size == 128, wg_size == 256))
    s.add(z3.ULT(t0, n_tokens), z3.URem(t0, T_CHUNK) == 0)
    t_len = z3.If(n_tokens - t0 < T_CHUNK, n_tokens - t0, z3.BitVecVal(T_CHUNK, 32))
    total_kq = t_len * S_V

    s.push()
    s.add(z3.ULT(tid, wg_size))
    s.add(z3.ULE(k_mul, (T_CHUNK * S_V) // 32))
    idx = tid + k_mul * wg_size
    s.add(z3.ULT(idx, total_kq))
    dt = z3.UDiv(idx, S_V)
    t = t0 + dt
    s.add(z3.Or(z3.UGE(idx, T_CHUNK * S_V), z3.UGE(dt, t_len), z3.UGE(t, n_tokens)))
    require(s.check() == z3.unsat, "GDN SLM cooperative load OOB")
    s.pop()

    s.push()
    s.add(z3.ULT(tid, t_len))
    s.add(z3.Or(z3.UGE(tid, T_CHUNK), z3.UGE(t0 + tid, n_tokens)))
    require(s.check() == z3.unsat, "GDN SLM beta/g load OOB")
    s.pop()

    t_any = z3.BitVec("t_any", 32)
    s.push()
    s.add(z3.ULT(t_any, n_tokens))
    t0_cov = z3.LShR(t_any, 3) << 3
    dt_cov = t_any & 7
    t_len_cov = z3.If(n_tokens - t0_cov < T_CHUNK, n_tokens - t0_cov, z3.BitVecVal(T_CHUNK, 32))
    s.add(z3.Or(z3.UGE(t0_cov, n_tokens), z3.UGE(dt_cov, t_len_cov), t0_cov + dt_cov != t_any))
    require(s.check() == z3.unsat, "GDN T_CHUNK token coverage hole")
    s.pop()

    print("  [PASS] GDN SLM sizes (8,256 B / 12,320 B) and T_CHUNK=8 tail safety Z3-proven.")


def proof_5_fa_shmem_and_split_k():
    print("[5/5] Source-parsed production predicates + Z3 bounds for FA scalar staging & split_k...")
    vk_cpp = (REPO / "ggml/src/ggml-vulkan/ggml-vulkan.cpp").read_text(encoding="utf-8")

    # Verify actual production source predicates in ggml-vulkan.cpp
    m_fa_scalar = re.search(
        r"get_fa_tuning_params_scalar\([^)]*\)\s*\{(.*?)\n\}\n", vk_cpp, re.S
    )
    require(m_fa_scalar is not None, "Could not locate get_fa_tuning_params_scalar in ggml-vulkan.cpp")
    fa_scalar_body = m_fa_scalar.group(1)
    require(
        "const bool kv_f16_or_f32 = (k_type == GGML_TYPE_F16 || k_type == GGML_TYPE_F32) &&\n"
        "                               (v_type == GGML_TYPE_F16 || v_type == GGML_TYPE_F32);"
        in fa_scalar_body,
        "ggml-vulkan.cpp missing explicit F16/F32 kv_f16_or_f32 allowlist",
    )
    m_shmem_stmt = re.search(r"result\.shmem_staging\s*=\s*.*?;", fa_scalar_body, re.S)
    require(m_shmem_stmt is not None, "Could not locate result.shmem_staging assignment")
    shmem_stmt = m_shmem_stmt.group(0)
    require("!ggml_is_quantized" not in shmem_stmt, "result.shmem_staging must not use !ggml_is_quantized (BF16 risk)")
    for req_tok in ("VK_VENDOR_ID_NVIDIA", "result.block_cols == 32", "device->fp16", "kv_f16_or_f32"):
        require(req_tok in shmem_stmt, f"result.shmem_staging missing required guard token: {req_tok}")

    m_split_k = re.search(
        r"else if \(gqa_ratio > 1\)\s*\{(.*?)\}\s*else if \(gqa_ratio <= 1\)", vk_cpp, re.S
    )
    require(m_split_k is not None, "Could not locate gqa_ratio > 1 split_k block")
    split_k_body = m_split_k.group(1)
    for req_tok in ("VK_VENDOR_ID_NVIDIA", "tuning_params.path == FA_SCALAR", "N <= 16", "KV >= 16384", "std::max(HSK, HSV) <= 128"):
        require(req_tok in split_k_body, f"NVIDIA split_k guard missing token: {req_tok}")

    m_gdn_guard = re.search(
        r"if \(S_V == 128u && use_subgroup_ops && device->subgroup_require_full_support\)(.*?)\n\s*\}", vk_cpp, re.S
    )
    require(m_gdn_guard is not None, "ggml-vulkan.cpp missing GDN device->subgroup_require_full_support guard")
    require("device->subgroup_size_control" in m_gdn_guard.group(1), "GDN Intel guard missing device->subgroup_size_control")

    # Generalized Z3 proof over F16, F32, BF16, Q8_0, asymmetric HSK/HSV, Bc in {32, 64}, fp16 in {0, 1}, kv_rows in {0, 1}
    F16, F32, BF16, Q8_0 = 0, 1, 2, 3
    s = z3.Solver()
    k_t = z3.BitVec("k_t", 32)
    v_t = z3.BitVec("v_t", 32)
    hsk = z3.BitVec("hsk", 32)
    hsv = z3.BitVec("hsv", 32)
    Br = z3.BitVec("Br", 32)
    Bc = z3.BitVec("Bc", 32)
    n_rows = z3.BitVec("n_rows", 32)
    fp16_dev = z3.BitVec("fp16_dev", 32)
    kv_rows = z3.BitVec("kv_rows", 32)

    s.add(z3.ULE(k_t, Q8_0), z3.ULE(v_t, Q8_0))
    s.add(z3.UGE(hsk, 4), z3.ULE(hsk, 256), z3.URem(hsk, 4) == 0)
    s.add(z3.UGE(hsv, 4), z3.ULE(hsv, 256), z3.URem(hsv, 4) == 0)
    s.add(z3.Or(Br == 2, Br == 4, Br == 8, Br == 16))
    s.add(z3.Or(Bc == 32, Bc == 64))
    s.add(z3.Or(n_rows == 1, n_rows == 2, n_rows == 4, n_rows == 8, n_rows == 16))
    s.add(z3.Or(fp16_dev == 0, fp16_dev == 1))
    s.add(z3.Or(kv_rows == 0, kv_rows == 1))

    wg_size = z3.BitVecVal(128, 32)
    float_sz = z3.If(z3.And(fp16_dev == 1, k_t != BF16), z3.BitVecVal(2, 32), z3.BitVecVal(4, 32))
    tmpsh = wg_size * 4
    tmpshv4 = wg_size * 4 * float_sz
    masksh = Bc * (Br + 1) * float_sz
    iq_shmem = 16 * float_sz
    Qf = Br * (z3.UDiv(hsk, 4) + 1) * 4 * float_sz
    D_max = z3.If(z3.UGE(hsk, hsv), hsk, hsv)
    kvsh = Bc * (z3.UDiv(D_max, 4) + 1) * 4 * float_sz
    occ = z3.BitVecVal(16, 32)
    kv_rows_sh = z3.If(kv_rows == 1, z3.If(z3.UGE(Bc, 128), Bc, z3.BitVecVal(128, 32)), z3.BitVecVal(4, 32)) * 4
    total_non_mmq = tmpsh + tmpshv4 + masksh + iq_shmem + Qf + kvsh + occ + kv_rows_sh

    kv_f16_or_f32 = z3.And(z3.Or(k_t == F16, k_t == F32), z3.Or(v_t == F16, v_t == F32))
    ext_staging = z3.And(n_rows > 1, z3.ULE(hsk, 256), z3.ULE(hsv, 256), Bc == 32, fp16_dev == 1, kv_f16_or_f32)

    # Whenever the <=256 staging extension activates, total shared memory <= 28,144 B < 32 KiB <= 48 KiB
    s.push()
    s.add(ext_staging, z3.Or(float_sz != 2, z3.UGT(total_non_mmq, 28144), z3.UGT(total_non_mmq, 32768), z3.UGT(total_non_mmq, 49152)))
    require(s.check() == z3.unsat, "Extended FA scalar staging exceeds <=28,144 B / 32 KiB ceiling")
    s.pop()

    # BF16 and Q8_0 are strictly excluded from the <=256 extension
    s.push()
    s.add(z3.Or(k_t == BF16, v_t == BF16, k_t == Q8_0, v_t == Q8_0), ext_staging)
    require(s.check() == z3.unsat, "BF16 or quantized KV admitted into <=256 FA scalar staging extension")
    s.pop()

    # Concrete BF16 hazard check at hsk=hsv=256, Br=4, Bc=32, fp16=1, kv_rows=0 -> 40,736 B > 32,768 B
    bf16_total = (128 * 4) + (128 * 4 * 4) + (32 * 5 * 4) + (16 * 4) + (4 * 65 * 16) + (32 * 65 * 16) + 16 + 16
    require(bf16_total == 40736 and bf16_total > 32768, f"Expected BF16 staging size 40736, got {bf16_total}")

    # Verify NVIDIA FA_SCALAR split_k invariants in Z3
    s2 = z3.Solver()
    KV = z3.BitVec("KV", 32)
    Bc_sk = z3.BitVec("Bc_sk", 32)
    sc_cnt = z3.BitVec("sc_cnt", 32)
    wgs = z3.BitVec("wgs", 32)
    max_hs = z3.BitVec("max_hs", 32)

    s2.add(z3.UGE(KV, 16384), z3.ULE(KV, 1 << 20))
    s2.add(z3.Or(Bc_sk == 32, Bc_sk == 64))
    s2.add(z3.UGE(sc_cnt, 1), z3.ULE(sc_cnt, 256))
    s2.add(z3.UGE(wgs, 1), z3.ULE(wgs, 65536))
    s2.add(z3.Or(max_hs == 64, max_hs == 128, max_hs == 256))

    kv_blocks = z3.UDiv(KV + Bc_sk - 1, Bc_sk)
    max_split_k_raw = z3.UDiv(kv_blocks, 16)
    max_split_k_non0 = z3.If(z3.UGT(max_split_k_raw, 1), max_split_k_raw, z3.BitVecVal(1, 32))
    max_split_k = z3.If(z3.ULT(max_split_k_non0, 32), max_split_k_non0, z3.BitVecVal(32, 32))

    base_split_k = z3.UDiv(sc_cnt * 2, wgs)
    opt_cand = z3.UDiv(sc_cnt * 4, wgs)
    opt_split_k = z3.If(z3.ULT(opt_cand, max_split_k), opt_cand, max_split_k)

    allow_boost = z3.ULE(max_hs, 128)
    raw_split_k = z3.If(allow_boost, z3.If(z3.UGT(base_split_k, opt_split_k), base_split_k, opt_split_k), base_split_k)

    s2.push()
    s2.add(z3.Or(z3.ULT(max_split_k, 1), z3.UGT(max_split_k, 32), z3.UGT(opt_split_k, max_split_k)))
    require(s2.check() == z3.unsat, "NVIDIA split_k cap invariant violated")
    s2.pop()

    s2.push()
    s2.add(max_hs == 256, raw_split_k != base_split_k)
    require(s2.check() == z3.unsat, "Head-size guard failed for HSK/HSV=256")
    s2.pop()

    for kv_val in (16384, 16385, 24576, 32768):
        for bc_val in (32, 64):
            for sk in (2, 4, 8, 16, 32):
                ceil_div = (kv_val + sk - 1) // sk
                split_kv = ((ceil_div + bc_val - 1) // bc_val) * bc_val
                final_sk = (kv_val + split_kv - 1) // split_kv
                require(final_sk >= 1 and split_kv * (final_sk - 1) < kv_val, "Empty FA split produced")

    print("  [PASS] Source predicates, Z3 F16/F32/BF16 staging (<=28,144 B) & split_k bounds verified.")


def main():
    proof_1_iq_packed_bitfields()
    proof_2_single_binding0_static_check()
    proof_3_gdn_workgroup_and_row_bijections()
    proof_4_gdn_slm_and_tail_safety()
    proof_5_fa_shmem_and_split_k()
    print("ALL 5 BATCH3 FORMAL CHECKS PASSED")


if __name__ == "__main__":
    main()
