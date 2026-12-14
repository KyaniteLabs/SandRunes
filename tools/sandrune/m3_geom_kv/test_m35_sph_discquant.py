#!/usr/bin/env python3
"""Pure-Python bit-exact wire-format, DiscQuant bridge, and SPIR-V validation tests for M3.5.

Designed to run under both `python3` and `python3 -O` (zero bare asserts, zero external deps).
"""

from __future__ import annotations

import json
import math
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from m3_geom_kv import discquant_kv_bridge as dqb  # noqa: E402


def _glsl_ref_f32_to_f16_u16(val: float) -> int:
    clipped = max(-65504.0, min(65504.0, float(val)))
    return int(struct.unpack("<H", struct.pack("<e", clipped))[0])


def _glsl_ref_unpack_half2x16(word: int) -> tuple[float, float]:
    lo = word & 0xFFFF
    hi = (word >> 16) & 0xFFFF
    x = float(struct.unpack("<e", struct.pack("<H", lo))[0])
    y = float(struct.unpack("<e", struct.pack("<H", hi))[0])
    return x, y


def _glsl_sim_encode(vec: list[float], mode: int, lut_words: list[int]) -> bytes:
    """Bit-accurate scalar simulation of copy_to_sph_pair.comp encode paths."""
    sh_lut = [_glsl_ref_unpack_half2x16(w) for w in lut_words]
    sh_n2 = [cx * cx + cy * cy for cx, cy in sh_lut]

    norm2 = 0.0
    for j in range(128):
        v = vec[j]
        norm2 += v * v
    norm = math.sqrt(norm2)
    inv_norm = 1.0 / max(norm, 1e-8)
    d_u16 = _glsl_ref_f32_to_f16_u16(norm)

    def _q_pair(u0: float, u1: float, n_lut: int) -> int:
        best_idx = 0
        c0x, c0y = sh_lut[0]
        best_score = 2.0 * (u0 * c0x + u1 * c0y) - sh_n2[0]
        for c in range(1, n_lut):
            cx, cy = sh_lut[c]
            score = 2.0 * (u0 * cx + u1 * cy) - sh_n2[c]
            if score > best_score:
                best_score = score
                best_idx = c
        return best_idx

    if mode == 0:
        out = bytearray(34)
        struct.pack_into("<H", out, 0, d_u16)
        for g in range(32):
            e = 4 * g
            i0 = _q_pair(vec[e + 0] * inv_norm, vec[e + 1] * inv_norm, 16)
            i1 = _q_pair(vec[e + 2] * inv_norm, vec[e + 3] * inv_norm, 16)
            out[2 + g] = (i0 & 0xF) | ((i1 & 0xF) << 4)
        return bytes(out)

    out = bytearray(50)
    struct.pack_into("<H", out, 0, d_u16)
    for h in range(16):
        e = 8 * h
        i0 = _q_pair(vec[e + 0] * inv_norm, vec[e + 1] * inv_norm, 64)
        i1 = _q_pair(vec[e + 2] * inv_norm, vec[e + 3] * inv_norm, 64)
        i2 = _q_pair(vec[e + 4] * inv_norm, vec[e + 5] * inv_norm, 64)
        i3 = _q_pair(vec[e + 6] * inv_norm, vec[e + 7] * inv_norm, 64)
        out[2 + 2 * h + 0] = (i0 & 0xF) | ((i1 & 0xF) << 4)
        out[2 + 2 * h + 1] = (i2 & 0xF) | ((i3 & 0xF) << 4)
        out[34 + h] = (
            ((i0 >> 4) & 3)
            | (((i1 >> 4) & 3) << 2)
            | (((i2 >> 4) & 3) << 4)
            | (((i3 >> 4) & 3) << 6)
        )
    return bytes(out)


def _glsl_sim_decode(buf: bytes, mode: int, lut_words: list[int]) -> list[float]:
    """Bit-accurate scalar simulation of copy_to_sph_pair.comp decode paths."""
    sh_lut = [_glsl_ref_unpack_half2x16(w) for w in lut_words]
    d_val = float(struct.unpack_from("<e", buf, 0)[0])
    out = [0.0] * 128
    if mode == 1:
        for g in range(32):
            b = buf[2 + g]
            c0x, c0y = sh_lut[b & 0xF]
            c1x, c1y = sh_lut[(b >> 4) & 0xF]
            e = 4 * g
            out[e + 0] = c0x * d_val
            out[e + 1] = c0y * d_val
            out[e + 2] = c1x * d_val
            out[e + 3] = c1y * d_val
        return out

    for h in range(16):
        b0 = buf[2 + 2 * h + 0]
        b1 = buf[2 + 2 * h + 1]
        qb = buf[34 + h]
        i0 = (b0 & 0xF) | ((qb & 3) << 4)
        i1 = ((b0 >> 4) & 0xF) | (((qb >> 2) & 3) << 4)
        i2 = (b1 & 0xF) | (((qb >> 4) & 3) << 4)
        i3 = ((b1 >> 4) & 0xF) | (((qb >> 6) & 3) << 4)
        e = 8 * h
        for k, idx in enumerate((i0, i1, i2, i3)):
            cx, cy = sh_lut[idx]
            out[e + 2 * k + 0] = cx * d_val
            out[e + 2 * k + 1] = cy * d_val
    return out


class TestM35SphPairAndDiscQuant(unittest.TestCase):
    """Comprehensive pure-Python tests for M3.5 Pair-VQ wire formats, shader, and DiscQuant."""

    def test_lut_sizes_and_f16_exactness(self) -> None:
        lut2 = dqb.lut_bytes_for_mode("SPH2_PAIR16")
        lut3 = dqb.lut_bytes_for_mode("SPH3_PAIR64")
        self.assertEqual(len(lut2), 64)
        self.assertEqual(len(lut3), 256)
        self.assertEqual(len(dqb.SPH2_PAIR16_CENTROIDS), 16)
        self.assertEqual(len(dqb.SPH3_PAIR64_CENTROIDS), 64)
        for cx, cy in dqb.SPH2_PAIR16_CENTROIDS + dqb.SPH3_PAIR64_CENTROIDS:
            self.assertTrue(math.isfinite(cx) and math.isfinite(cy))
            self.assertEqual(struct.unpack("<e", struct.pack("<e", cx))[0], cx)
            self.assertEqual(struct.unpack("<e", struct.pack("<e", cy))[0], cy)

    def test_glsl_shader_lut_and_wire_bit_exact_parity(self) -> None:
        comp_path = _THIS_DIR / "copy_to_sph_pair.comp"
        self.assertTrue(comp_path.is_file(), f"Missing shader: {comp_path}")
        text = comp_path.read_text(encoding="utf-8")
        # Strictly ASCII check
        self.assertTrue(all(ord(ch) < 128 for ch in text), "Shader must be strictly ASCII")

        def _extract_u32_array(name: str, expected_len: int) -> list[int]:
            m = re.search(rf"{name}\[\d+\]\s*=\s*uint\[\d+\]\((.*?)\);", text, re.S)
            self.assertIsNotNone(m, f"Missing array {name} in shader")
            vals = [int(tok, 16) for tok in re.findall(r"0x[0-9A-Fa-f]+", m.group(1))]
            self.assertEqual(len(vals), expected_len)
            return vals

        p2_words = _extract_u32_array("KVALUES_SPH2_PAIR16_PACKED", 16)
        p3_words = _extract_u32_array("KVALUES_SPH3_PAIR64_PACKED", 64)
        self.assertEqual(tuple(p2_words), dqb.SPH2_PAIR16_PACKED_U32)
        self.assertEqual(tuple(p3_words), dqb.SPH3_PAIR64_PACKED_U32)

        rng = random.Random(20261214)
        vectors = [[0.0] * 128]
        for scale in (0.01, 1.0, 25.0):
            vectors.append([rng.gauss(0.0, scale) for _ in range(128)])
        # Explicit tie-like and extreme-pair pattern
        vectors.append([(-1.0 if i % 2 else 1.0) * (0.1 + 0.01 * (i % 7)) for i in range(128)])

        for vec in vectors:
            py_b2 = dqb.encode_sph_pair_nearest(vec, "SPH2_PAIR16")
            gl_b2 = _glsl_sim_encode(vec, 0, p2_words)
            self.assertEqual(len(py_b2), 34)
            self.assertEqual(py_b2, gl_b2)
            self.assertEqual(dqb.decode_sph_pair(py_b2, "SPH2_PAIR16"), _glsl_sim_decode(gl_b2, 1, p2_words))

            py_b3 = dqb.encode_sph_pair_nearest(vec, "SPH3_PAIR64")
            gl_b3 = _glsl_sim_encode(vec, 2, p3_words)
            self.assertEqual(len(py_b3), 50)
            self.assertEqual(py_b3, gl_b3)
            self.assertEqual(dqb.decode_sph_pair(py_b3, "SPH3_PAIR64"), _glsl_sim_decode(gl_b3, 3, p3_words))

    def test_pack_unpack_all_index_patterns_and_errors(self) -> None:
        # Exhaustively cover all 6-bit index combinations (0..63) across 4-pair qh packing
        indices3 = [(k * 7 + 3) % 64 for k in range(64)]
        d_u16 = dqb._float_to_f16_u16(3.5)
        buf3 = dqb.pack_sph3_pair64_block(d_u16, indices3)
        self.assertEqual(len(buf3), 50)
        d_out, dec_idx3 = dqb.unpack_sph3_pair64_block(buf3)
        self.assertEqual(d_out, 3.5)
        self.assertEqual(dec_idx3, indices3)

        indices2 = [(k * 5 + 1) % 16 for k in range(64)]
        buf2 = dqb.pack_sph2_pair16_block(d_u16, indices2)
        self.assertEqual(len(buf2), 34)
        d_out2, dec_idx2 = dqb.unpack_sph2_pair16_block(buf2)
        self.assertEqual(d_out2, 3.5)
        self.assertEqual(dec_idx2, indices2)

        # Validation error paths (no silent truncation)
        with self.assertRaises(ValueError):
            dqb.pack_sph2_pair16_block(d_u16, [0] * 63)
        with self.assertRaises(ValueError):
            dqb.pack_sph2_pair16_block(d_u16, [16] * 64)
        with self.assertRaises(ValueError):
            dqb.pack_sph3_pair64_block(d_u16, [64] * 64)
        with self.assertRaises(ValueError):
            dqb.unpack_sph2_pair16_block(b"\x00" * 33)
        with self.assertRaises(ValueError):
            dqb.unpack_sph3_pair64_block(b"\x00" * 49)
        with self.assertRaises(ValueError):
            dqb.encode_sph_pair_nearest([float("nan")] * 128, "SPH2_PAIR16")

    def test_fwht_involution_and_equilibrated_inner_product_invariance(self) -> None:
        rng = random.Random(99)
        q = [rng.gauss(0.0, 1.0) for _ in range(128)]
        k = [rng.gauss(0.0, 1.0) for _ in range(128)]
        d_k = [0.25 + 2.5 * (i / 127.0) for i in range(128)]

        k_rt = dqb.fwht_vec(dqb.fwht_vec(k))
        max_rt = max(abs(a - b) for a, b in zip(k, k_rt))
        self.assertLess(max_rt, 1e-12)

        q_tilde = dqb.fwht_vec([q[i] * d_k[i] for i in range(128)])
        y = dqb.fwht_vec([k[i] / d_k[i] for i in range(128)])
        dot_orig = sum(a * b for a, b in zip(q, k))
        dot_rot = sum(a * b for a, b in zip(q_tilde, y))
        self.assertLess(abs(dot_orig - dot_rot), 1e-11)

    def test_discquant_pure_python_equal_byte_and_monotonic_gain(self) -> None:
        rng = random.Random(20261215)
        # Rank-4 correlated query operator in rotated coordinates
        dirs = []
        for _ in range(4):
            v = [rng.gauss(0.0, 1.0) for _ in range(128)]
            norm = math.sqrt(sum(x * x for x in v))
            dirs.append([x / norm for x in v])

        sigma = [[0.0] * 128 for _ in range(128)]
        weights = [8.0, 4.0, 2.0, 1.0]
        for w, dv in zip(weights, dirs):
            for i in range(128):
                for j in range(128):
                    sigma[i][j] += w * dv[i] * dv[j]
        for i in range(128):
            sigma[i][i] += 0.02

        y = [rng.gauss(0.0, 1.0) for _ in range(128)]

        def _quad(err: list[float]) -> float:
            return sum(err[i] * sum(sigma[i][j] * err[j] for j in range(128)) for i in range(128))

        for mode, exp_bytes in (("SPH2_PAIR16", 34), ("SPH3_PAIR64", 50)):
            w_nn = dqb.encode_sph_pair_nearest(y, mode)
            w_dq = dqb.encode_sph_pair_discquant_py(y, mode, sigma, n_sweeps=2)
            self.assertEqual(len(w_nn), exp_bytes)
            self.assertEqual(len(w_dq), exp_bytes)

            y_nn = dqb.decode_sph_pair(w_nn, mode)
            y_dq = dqb.decode_sph_pair(w_dq, mode)
            loss_nn = _quad([a - b for a, b in zip(y, y_nn)])
            loss_dq = _quad([a - b for a, b in zip(y, y_dq)])
            self.assertLessEqual(loss_dq, loss_nn + 1e-12)
            self.assertLess(loss_dq, loss_nn * 0.85)

    def test_codecs_py_imports_locked_tables_consistently(self) -> None:
        codecs_txt = (_THIS_DIR / "codecs.py").read_text(encoding="utf-8")
        self.assertIn("KVALUES_SPH2_PAIR16 = SPH2_PAIR16_CENTROIDS", codecs_txt)
        self.assertIn("KVALUES_SPH3_PAIR64 = SPH3_PAIR64_CENTROIDS", codecs_txt)
        self.assertIn("geom_sph_pair_", codecs_txt)
        self.assertIn("geom_equil_sph_pair_", codecs_txt)

    def test_spirv_compile_and_validate_vulkan13(self) -> None:
        glslc = Path("/tmp/srverify.xEF392Gf/usr/bin/glslc")
        spirv_val = Path("/tmp/srverify.xEF392Gf/usr/bin/spirv-val")
        if not glslc.is_file():
            found_g = shutil.which("glslc")
            glslc = Path(found_g) if found_g else glslc
        if not spirv_val.is_file():
            found_v = shutil.which("spirv-val")
            spirv_val = Path(found_v) if found_v else spirv_val
        if not (glslc.is_file() and spirv_val.is_file()):
            self.skipTest("glslc/spirv-val toolchain unavailable")

        comp_path = _THIS_DIR / "copy_to_sph_pair.comp"
        with tempfile.TemporaryDirectory() as td:
            spv_path = Path(td) / "copy_to_sph_pair.spv"
            c_res = subprocess.run(
                [str(glslc), "--target-env=vulkan1.3", "-O", str(comp_path), "-o", str(spv_path)],
                text=True,
                capture_output=True,
            )
            self.assertEqual(c_res.returncode, 0, f"glslc failed:\n{c_res.stderr}")
            v_res = subprocess.run(
                [str(spirv_val), "--target-env", "vulkan1.3", str(spv_path)],
                text=True,
                capture_output=True,
            )
            self.assertEqual(v_res.returncode, 0, f"spirv-val failed:\n{v_res.stderr}")

    def test_numpy_and_pure_python_discquant_parity(self) -> None:
        if not dqb._HAS_NUMPY:
            self.skipTest("NumPy not installed in this Python interpreter")
        nplib = dqb.np
        rng = random.Random(777)
        q_cal = nplib.asarray([[rng.gauss(0.0, 1.0) for _ in range(128)] for _ in range(64)], dtype=nplib.float64)
        k_cal = nplib.asarray([[rng.gauss(0.0, 1.0) for _ in range(128)] for _ in range(64)], dtype=nplib.float64)
        cal, _d_k, _h, _sig, sig_sh = dqb.build_discquant_calibration_np(q_cal, k_cal, equilibrate=True)
        y = [rng.gauss(0.0, 1.0) for _ in range(128)]
        for mode in ("SPH2_PAIR16", "SPH3_PAIR64"):
            w_np = dqb.encode_sph_pair_discquant_np(y, mode, sig_sh, variant="discquant_full")
            w_py = dqb.encode_sph_pair_discquant_py(y, mode, cal.sigma_qt_shrink, n_sweeps=3)
            self.assertEqual(len(w_np), len(w_py))
            err_np = [a - b for a, b in zip(y, dqb.decode_sph_pair(w_np, mode))]
            err_py = [a - b for a, b in zip(y, dqb.decode_sph_pair(w_py, mode))]
            sig_m = cal.sigma_qt_shrink
            loss_np = sum(err_np[i] * sum(sig_m[i][j] * err_np[j] for j in range(128)) for i in range(128))
            loss_py = sum(err_py[i] * sum(sig_m[i][j] * err_py[j] for j in range(128)) for i in range(128))
            self.assertLessEqual(loss_np, loss_py + 1e-9)

    def test_receipt_json_strict_and_law4_clean(self) -> None:
        receipt = _THIS_DIR / "results" / "m35_discquant_falsification_receipt.json"
        if not receipt.is_file():
            self.skipTest("Falsification receipt not generated yet")
        raw = receipt.read_text(encoding="utf-8")
        self.assertTrue(all(ord(ch) < 128 for ch in raw), "Receipt must be strictly ASCII")
        data = json.loads(raw)
        # Re-serialize with allow_nan=False to guarantee zero NaN/Inf
        json.dumps(data, allow_nan=False)
        self.assertTrue(data["equal_byte_verified"])
        self.assertEqual(data["bytes_per_vec"]["SPH2_PAIR16"], 34)
        self.assertEqual(data["bytes_per_vec"]["SPH3_PAIR64"], 50)
        self.assertIn(data["verdict"], ("PASS", "MIXED", "KILL"))
        self.assertNotIn("/home/", raw)
        self.assertNotIn("/Users/", raw)
        self.assertNotIn(".ts.net", raw)


if __name__ == "__main__":
    unittest.main()
