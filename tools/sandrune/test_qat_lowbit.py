#!/usr/bin/env python3
"""
Unit tests for tools/sandrune/qat_lowbit.py (QT-12).

Pure Python stdlib only, strictly ASCII, zero subprocess execution.
Passes cleanly under both normal Python and `python3 -O`.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import qat_lowbit as ql  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = ql.main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestQT12FormatMetadata(unittest.TestCase):
    def test_schema_and_supported_formats(self) -> None:
        self.assertEqual(ql.SCHEMA, "sandrune.qat_lowbit_qt12.v1")
        self.assertEqual(ql.SUPPORTED_FORMATS, ("q1_0", "tq1_0", "tq2_0", "iq2_xs"))

    def test_q1_0_sb8_144b_alignment_invariant(self) -> None:
        spec = ql.FORMAT_SPECS["q1_0"]
        self.assertEqual(spec.native_block_size, 128)
        self.assertEqual(spec.block_bytes, 18)
        self.assertAlmostEqual(spec.bpw, 1.125, places=6)
        self.assertEqual(spec.sb8_blocks, 8)
        self.assertEqual(spec.sb8_bytes, 144)
        self.assertEqual(spec.sb8_bytes % 16, 0)
        self.assertTrue(spec.sb8_aligned_16)
        self.assertEqual(spec.kernel_family, "zero_pcw_popcount")
        self.assertAlmostEqual(144.0 * 8.0 / (8 * 128), 1.125, places=6)

    def test_ternary_and_iq2_xs_block_math(self) -> None:
        tq1 = ql.FORMAT_SPECS["tq1_0"]
        self.assertEqual(tq1.native_block_size, 256)
        self.assertEqual(tq1.block_bytes, 54)
        self.assertAlmostEqual(tq1.bpw, 1.6875, places=6)
        tq2 = ql.FORMAT_SPECS["tq2_0"]
        self.assertEqual(tq2.native_block_size, 256)
        self.assertEqual(tq2.block_bytes, 66)
        self.assertAlmostEqual(tq2.bpw, 2.0625, places=6)
        iq2 = ql.FORMAT_SPECS["iq2_xs"]
        self.assertEqual(iq2.native_block_size, 256)
        self.assertEqual(iq2.block_bytes, 74)
        self.assertAlmostEqual(iq2.bpw, 2.3125, places=6)
        self.assertEqual(iq2.palette, (-1.0, -0.33, 0.33, 1.0))


class TestQT12Simulation(unittest.TestCase):
    def test_q1_0_exact_binary_block(self) -> None:
        weights = [1.0, -1.0] * 64
        res = ql.simulate_lowbit_quant_block(weights, "q1_0", block_size=128)
        self.assertEqual(res["schema"], ql.SCHEMA)
        self.assertEqual(res["ggml_type"], "Q1_0")
        self.assertEqual(res["sb8_bytes"], 144)
        self.assertEqual(res["scales"], [1.0])
        self.assertEqual(res["reconstructed"], weights)
        self.assertEqual(res["mse"], 0.0)
        self.assertEqual(res["rel_l2"], 0.0)
        self.assertIsNone(res["snr_db"])
        self.assertEqual(res["zero_fraction"], 0.0)
        self.assertEqual(res["ste_pass_fraction"], 1.0)
        self.assertTrue(all(res["ste_mask"]))

    def test_q1_0_ste_mask_clips_outliers(self) -> None:
        weights = [0.1, 0.1, 0.1, 3.7]
        res = ql.simulate_lowbit_quant_block(weights, "q1_0", block_size=4)
        self.assertAlmostEqual(res["scales"][0], 1.0, places=12)
        self.assertEqual(res["ste_mask"], [True, True, True, False])
        self.assertAlmostEqual(res["ste_pass_fraction"], 0.75, places=12)
        self.assertGreater(res["mse"], 0.0)
        self.assertIsNotNone(res["snr_db"])

    def test_tq1_0_ternary_absmean_and_zero_fraction(self) -> None:
        weights = [0.0, 0.1, 2.0, -2.0]
        res = ql.simulate_lowbit_quant_block(weights, "tq1_0", block_size=4)
        self.assertEqual(res["ggml_type"], "TQ1_0")
        self.assertEqual(res["codes"], [0.0, 0.0, 1.0, -1.0])
        self.assertAlmostEqual(res["zero_fraction"], 0.5, places=12)
        self.assertEqual(res["ste_mask"], [True, True, False, False])
        self.assertAlmostEqual(res["scales"][0], 4.1 / 4.0, places=12)

    def test_tq2_0_ternary_absmean_matches_palette(self) -> None:
        weights = [-3.0, -0.05, 0.05, 3.0]
        res = ql.simulate_lowbit_quant_block(weights, "tq2_0", block_size=4)
        self.assertEqual(res["ggml_type"], "TQ2_0")
        self.assertEqual(res["codes"], [-1.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(res["zero_fraction"], 0.5, places=12)
        self.assertTrue(all(c in (-1.0, 0.0, 1.0) for c in res["codes"]))

    def test_iq2_xs_palette_aware_rounding(self) -> None:
        weights = [-1.0, -0.33, 0.33, 1.0]
        res = ql.simulate_lowbit_quant_block(weights, "iq2_xs", block_size=4)
        self.assertEqual(res["ggml_type"], "IQ2_XS")
        self.assertEqual(res["scales"], [1.0])
        self.assertEqual(res["codes"], [-1.0, -0.33, 0.33, 1.0])
        self.assertEqual(res["reconstructed"], weights)
        self.assertEqual(res["mse"], 0.0)
        self.assertEqual(res["rel_l2"], 0.0)
        self.assertIsNone(res["snr_db"])

    def test_iq2_xs_tie_break_deterministic(self) -> None:
        # 0.0 is exactly equidistant from -0.33 and +0.33 in binary64, so
        # tie-break must pick the lower palette level (-0.33) deterministically.
        # For 0.665, binary64 puts abs(0.665 - 1.0) < abs(0.665 - 0.33).
        weights = [0.0, 1.0, -1.0, 0.665]
        res_a = ql.simulate_lowbit_quant_block(weights, "iq2_xs", block_size=4)
        res_b = ql.simulate_lowbit_quant_block(weights, "iq2_xs", block_size=4)
        self.assertEqual(res_a["codes"], res_b["codes"])
        self.assertEqual(res_a["codes"][0], -0.33)
        self.assertEqual(res_a["codes"][3], 1.0)

    def test_multi_block_simulation(self) -> None:
        weights = [1.0, -1.0, 1.0, -1.0, 2.0, -2.0, 2.0, -2.0]
        res = ql.simulate_lowbit_quant_block(weights, "q1_0", block_size=4)
        self.assertEqual(res["num_blocks"], 2)
        self.assertEqual(res["num_weights"], 8)
        self.assertEqual(res["scales"], [1.0, 2.0])
        self.assertEqual(res["mse"], 0.0)
        self.assertEqual(res["rel_l2"], 0.0)
        self.assertEqual(len(res["blocks"]), 2)

    def test_all_zero_block_safe(self) -> None:
        for fmt in ql.SUPPORTED_FORMATS:
            with self.subTest(fmt=fmt):
                res = ql.simulate_lowbit_quant_block([0.0] * 128, fmt, block_size=128)
                self.assertTrue(res["all_zero"])
                self.assertEqual(res["scales"], [0.0])
                self.assertEqual(res["reconstructed"], [0.0] * 128)
                self.assertEqual(res["mse"], 0.0)
                self.assertEqual(res["rel_l2"], 0.0)
                self.assertIsNone(res["snr_db"])
                self.assertEqual(res["zero_fraction"], 1.0)
                self.assertEqual(res["ste_pass_fraction"], 1.0)

    def test_subnormal_5e_324_safe(self) -> None:
        sub = 5e-324
        for fmt in ql.SUPPORTED_FORMATS:
            with self.subTest(fmt=fmt):
                res = ql.simulate_lowbit_quant_block([sub] * 128, fmt, block_size=128)
                self.assertFalse(res["all_zero"])
                self.assertEqual(res["reconstructed"], [sub] * 128)
                self.assertEqual(res["mse"], 0.0)
                self.assertEqual(res["rel_l2"], 0.0)
                self.assertIsNone(res["snr_db"])
                self.assertTrue(math.isfinite(res["scales"][0]))

    def test_subnormal_mixed_block_safe(self) -> None:
        sub = 5e-324
        weights = [sub, -sub, 0.0, 0.0] * 32
        res = ql.simulate_lowbit_quant_block(weights, "tq1_0", block_size=128)
        self.assertTrue(math.isfinite(res["rel_l2"]))
        self.assertTrue(math.isfinite(res["normalized_mse"]))
        self.assertFalse(res["mse_overflow"])
        self.assertTrue(all(math.isfinite(v) for v in res["reconstructed"]))
        json_text = ql.strict_json_dumps(res)
        self.assertIsInstance(json.loads(json_text), dict)

    def test_huge_finite_1e200_constant_and_mixed_no_overflow(self) -> None:
        for fmt in ql.SUPPORTED_FORMATS:
            with self.subTest(fmt=fmt):
                res = ql.simulate_lowbit_quant_block([1e200] * 128, fmt, block_size=128)
                self.assertEqual(res["mse"], 0.0)
                self.assertEqual(res["rel_l2"], 0.0)
                self.assertFalse(res["mse_overflow"])
                self.assertTrue(math.isfinite(res["scales"][0]))
                ql.strict_json_dumps(res)

        mixed = [1e200, 0.2e200, -0.5e200, -1e200] * 32
        res_mixed = ql.simulate_lowbit_quant_block(mixed, "iq2_xs", block_size=128)
        self.assertTrue(res_mixed["mse_overflow"])
        self.assertIsNone(res_mixed["mse"])
        self.assertIsNotNone(res_mixed["mse_log10"])
        self.assertTrue(math.isfinite(res_mixed["mse_log10"]))
        self.assertTrue(math.isfinite(res_mixed["rel_l2"]))
        self.assertTrue(math.isfinite(res_mixed["normalized_mse"]))
        self.assertIsNotNone(res_mixed["snr_db"])
        self.assertTrue(math.isfinite(res_mixed["snr_db"]))
        ql.strict_json_dumps(res_mixed)


class TestQT12RecipePlanner(unittest.TestCase):
    def test_recipe_ready_with_protected_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = str(Path(tmp) / "base.gguf")
            out = str(Path(tmp) / "out.gguf")
            rec = ql.build_qat_recipe(
                "q1_0",
                model_params_b=7.0,
                vram_gib=64.0,
                calibration_tokens_m=100.0,
                protect_embed_output=True,
                base_gguf=base,
                out_gguf=out,
            )
        self.assertEqual(rec["schema"], ql.SCHEMA)
        self.assertEqual(rec["status"], ql.STATUS_READY)
        self.assertTrue(rec["feasible"])
        self.assertEqual(rec["sb8_bytes"], 144)
        self.assertTrue(rec["sb8_aligned_16"])
        self.assertGreater(rec["expected_bpw"], rec["format_bpw"])
        self.assertGreater(rec["compression_ratio"], 5.0)
        patterns = [t["pattern"] for t in rec["protected_tensors"]]
        self.assertEqual(patterns, ["token_embd", "output", "*norm"])
        sched = rec["training_schedule"]
        self.assertEqual(sched["lr_schedule"], "cosine_with_ste_warmup")
        self.assertTrue(sched["progressive_bitwidth_annealing"])
        self.assertEqual(
            sched["warmup_steps"] + sched["anneal_steps"] + sched["refine_steps"],
            sched["total_steps"],
        )
        step_names = [s["name"] for s in rec["conversion_steps"]]
        self.assertEqual(step_names, ["quantize_gguf", "verify_sb8_kernel", "eval_kld"])
        argv0 = rec["conversion_steps"][0]["argv"]
        self.assertEqual(argv0[0], "llama-quantize")
        self.assertIn("token_embd=q6_k", argv0)
        self.assertIn("output=q6_k", argv0)
        self.assertIn("norm=f16", argv0)
        self.assertEqual(argv0[-1], "Q1_0")

    def test_recipe_unprotected_matches_raw_format_bpw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = ql.build_qat_recipe(
                "tq1_0",
                model_params_b=3.0,
                vram_gib=64.0,
                protect_embed_output=False,
                base_gguf=str(Path(tmp) / "base.gguf"),
                out_gguf=str(Path(tmp) / "out.gguf"),
            )
        self.assertEqual(rec["protected_tensors"], [])
        self.assertAlmostEqual(rec["expected_bpw"], 1.6875, places=6)
        self.assertAlmostEqual(rec["compression_ratio"], 16.0 / 1.6875, places=6)
        argv0 = rec["conversion_steps"][0]["argv"]
        self.assertNotIn("--tensor-type", argv0)
        self.assertEqual(argv0[-1], "TQ1_0")

    def test_recipe_infeasible_vram_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = ql.build_qat_recipe(
                "iq2_xs",
                model_params_b=70.0,
                vram_gib=24.0,
                base_gguf=str(Path(tmp) / "base.gguf"),
                out_gguf=str(Path(tmp) / "out.gguf"),
            )
        self.assertEqual(rec["status"], ql.STATUS_INFEASIBLE_QAT_VRAM)
        self.assertEqual(rec["error_code"], ql.STATUS_INFEASIBLE_QAT_VRAM)
        self.assertFalse(rec["feasible"])
        self.assertGreater(rec["vram_shortfall_gib"], 0.0)
        self.assertEqual(rec["conversion_steps"], [])

    def test_recipe_path_safety_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.gguf"
            base.write_bytes(b"GGUF")
            out = Path(tmp) / "out.gguf"
            link = Path(tmp) / "link.gguf"
            os.symlink(base, link)
            dangling = Path(tmp) / "dangling.gguf"
            os.symlink(Path(tmp) / "missing.gguf", dangling)
            sub_dir = Path(tmp) / "realdir"
            sub_dir.mkdir()
            link_dir = Path(tmp) / "linkdir"
            os.symlink(sub_dir, link_dir)

            # Self-overwrite
            with self.assertRaises(ValueError):
                ql.build_qat_recipe(
                    "q1_0", model_params_b=1.0, vram_gib=32.0,
                    base_gguf=str(base), out_gguf=str(base),
                )
            # Traversal
            with self.assertRaises(ValueError):
                ql.build_qat_recipe(
                    "q1_0", model_params_b=1.0, vram_gib=32.0,
                    base_gguf=str(base), out_gguf=str(Path(tmp) / ".." / "escape.gguf"),
                )
            # Leading dash
            with self.assertRaises(ValueError):
                ql.build_qat_recipe(
                    "q1_0", model_params_b=1.0, vram_gib=32.0,
                    base_gguf="-flag.gguf", out_gguf=str(out),
                )
            # Control chars
            with self.assertRaises(ValueError):
                ql.build_qat_recipe(
                    "q1_0", model_params_b=1.0, vram_gib=32.0,
                    base_gguf=str(base), out_gguf=str(tmp) + "/out\n.gguf",
                )
            # Symlink target & dangling symlink & symlink parent
            for bad_path in (str(link), str(dangling), str(link_dir / "out.gguf")):
                with self.subTest(bad_path=bad_path):
                    with self.assertRaises(ValueError):
                        ql.build_qat_recipe(
                            "q1_0", model_params_b=1.0, vram_gib=32.0,
                            base_gguf=str(base), out_gguf=bad_path,
                        )


class TestQT12EvalGate(unittest.TestCase):
    def test_eval_pass_promote(self) -> None:
        res = ql.evaluate_qat_vs_ptq(
            ptq_kld=0.11,
            qat_kld=0.05,
            ptq_ppl_delta_pct=9.5,
            qat_ppl_delta_pct=3.1,
            max_kld=0.08,
            max_ppl_delta_pct=5.0,
        )
        self.assertEqual(res["verdict"], ql.VERDICT_PASS_PROMOTE)
        self.assertTrue(res["promote"])
        self.assertTrue(res["beats_ptq"])
        self.assertTrue(res["meets_quality_floor"])
        self.assertEqual(res["reasons"], [])
        self.assertAlmostEqual(res["metrics"]["kld_improvement"], 0.06, places=12)

    def test_eval_fail_no_improvement_on_tie_and_regression(self) -> None:
        tie = ql.evaluate_qat_vs_ptq(
            ptq_kld=0.05, qat_kld=0.05, ptq_ppl_delta_pct=3.0, qat_ppl_delta_pct=2.0
        )
        self.assertEqual(tie["verdict"], ql.VERDICT_FAIL_NO_IMPROVEMENT)
        self.assertFalse(tie["promote"])
        worse = ql.evaluate_qat_vs_ptq(
            ptq_kld=0.04, qat_kld=0.06, ptq_ppl_delta_pct=2.0, qat_ppl_delta_pct=2.5
        )
        self.assertEqual(worse["verdict"], ql.VERDICT_FAIL_NO_IMPROVEMENT)
        self.assertFalse(worse["promote"])

    def test_eval_fail_quality_floor(self) -> None:
        high_kld = ql.evaluate_qat_vs_ptq(
            ptq_kld=0.20, qat_kld=0.12, ptq_ppl_delta_pct=6.0, qat_ppl_delta_pct=3.0
        )
        self.assertEqual(high_kld["verdict"], ql.VERDICT_FAIL_QUALITY_FLOOR)
        self.assertFalse(high_kld["promote"])
        high_ppl = ql.evaluate_qat_vs_ptq(
            ptq_kld=0.10, qat_kld=0.04, ptq_ppl_delta_pct=9.0, qat_ppl_delta_pct=6.5
        )
        self.assertEqual(high_ppl["verdict"], ql.VERDICT_FAIL_QUALITY_FLOOR)
        self.assertFalse(high_ppl["promote"])


class TestQT12Hardening(unittest.TestCase):
    def test_reject_bool_nan_inf_overflow_and_unbounded(self) -> None:
        with self.assertRaises(ValueError):
            ql.simulate_lowbit_quant_block([True, False, 1.0, 1.0], "q1_0", block_size=4)
        with self.assertRaises(ValueError):
            ql.simulate_lowbit_quant_block([float("nan")] * 4, "q1_0", block_size=4)
        with self.assertRaises(ValueError):
            ql.simulate_lowbit_quant_block([float("inf")] * 4, "q1_0", block_size=4)
        with self.assertRaises(ValueError):
            ql.simulate_lowbit_quant_block([10**400] * 4, "q1_0", block_size=4)
        with self.assertRaises(ValueError):
            ql.simulate_lowbit_quant_block([1.0] * 4, "q1_0", block_size=True)
        with self.assertRaises(ValueError):
            ql.evaluate_qat_vs_ptq(
                ptq_kld=True, qat_kld=0.01, ptq_ppl_delta_pct=2.0, qat_ppl_delta_pct=1.0
            )
        with self.assertRaises(ValueError):
            ql.evaluate_qat_vs_ptq(
                ptq_kld=1e20, qat_kld=0.01, ptq_ppl_delta_pct=2.0, qat_ppl_delta_pct=1.0
            )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                ql.build_qat_recipe(
                    "q1_0",
                    model_params_b=1e20,
                    vram_gib=64.0,
                    base_gguf=str(Path(tmp) / "a.gguf"),
                    out_gguf=str(Path(tmp) / "b.gguf"),
                )
            with self.assertRaises(ValueError):
                ql.build_qat_recipe(
                    "q1_0",
                    model_params_b=5e-324,
                    vram_gib=64.0,
                    base_gguf=str(Path(tmp) / "a.gguf"),
                    out_gguf=str(Path(tmp) / "b.gguf"),
                )
            with self.assertRaises(ValueError):
                ql.build_qat_recipe(
                    "q1_0",
                    model_params_b=9e-7,
                    vram_gib=64.0,
                    base_gguf=str(Path(tmp) / "a.gguf"),
                    out_gguf=str(Path(tmp) / "b.gguf"),
                )
            ok = ql.build_qat_recipe(
                "q1_0",
                model_params_b=1e-6,
                vram_gib=64.0,
                base_gguf=str(Path(tmp) / "a.gguf"),
                out_gguf=str(Path(tmp) / "b.gguf"),
            )
            self.assertGreater(ok["compression_ratio"], 0.0)
            self.assertTrue(math.isfinite(ok["compression_ratio"]))
            with self.assertRaises(ValueError):
                ql.build_qat_recipe(
                    "q1_0",
                    model_params_b=7.0,
                    vram_gib=64.0,
                    protect_embed_output=1,  # type: ignore[arg-type]
                    base_gguf=str(Path(tmp) / "a.gguf"),
                    out_gguf=str(Path(tmp) / "b.gguf"),
                )

    def test_reject_invalid_formats_and_dims(self) -> None:
        with self.assertRaises(ValueError):
            ql.simulate_lowbit_quant_block([1.0] * 4, "q4_k", block_size=4)
        with self.assertRaises(ValueError):
            ql.simulate_lowbit_quant_block([], "q1_0", block_size=4)
        with self.assertRaises(ValueError):
            ql.simulate_lowbit_quant_block([1.0] * 5, "q1_0", block_size=4)
        with self.assertRaises(ValueError):
            ql.simulate_lowbit_quant_block([1.0] * 4, "q1_0", block_size=0)

    def test_strict_json_rejects_dup_keys_1e400_constants_bom_recursion(self) -> None:
        with self.assertRaises(ValueError):
            ql.strict_json_loads('{"a": 1, "a": 2}')
        with self.assertRaises(ValueError):
            ql.strict_json_loads("[1e400]")
        with self.assertRaises(ValueError):
            ql.strict_json_loads("[NaN]")
        with self.assertRaises(ValueError):
            ql.strict_json_loads("[Infinity]")
        with self.assertRaises(ValueError):
            ql.strict_json_loads("[-Infinity]")
        with self.assertRaises(ValueError):
            ql.strict_json_loads("\ufeff[1, 2, 3]")
        with self.assertRaises(ValueError):
            ql.strict_json_loads("[" * 2000 + "0" + "]" * 2000)
        with self.assertRaises(ValueError):
            ql.strict_json_loads('["bad\x07ctrl"]')

    def test_strict_json_dumps_disallows_nan(self) -> None:
        with self.assertRaises(ValueError):
            ql.strict_json_dumps({"x": float("nan")})
        with self.assertRaises(ValueError):
            ql.strict_json_dumps({"x": float("inf")})


class TestQT12CLI(unittest.TestCase):
    def test_cli_sim_json_and_text(self) -> None:
        rc, out, err = _run_cli(
            ["sim", "--format", "q1_0", "--weights-json", "[1, -1, 1, -1]", "--block-size", "4", "--json"]
        )
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(err, "")
        doc = json.loads(out)
        self.assertEqual(doc["schema"], ql.SCHEMA)
        self.assertEqual(doc["mse"], 0.0)

        rc2, out2, err2 = _run_cli(
            ["sim", "--format", "tq1_0", "--weights-json", "[0, 1, -1, 0]", "--block-size", "4"]
        )
        self.assertEqual(rc2, 0, msg=err2)
        self.assertIn("format=tq1_0", out2)

    def test_cli_sim_weights_file_bom_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "w.json"
            p.write_bytes(b"\xef\xbb\xbf[1, -1, 1, -1]")
            rc, out, err = _run_cli(
                ["sim", "--format", "q1_0", "--weights-file", str(p), "--block-size", "4", "--json"]
            )
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertTrue(err.startswith("ERROR: "))
        self.assertEqual(len(err.strip().splitlines()), 1)

    def test_cli_recipe_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc, out, err = _run_cli(
                [
                    "recipe",
                    "--format", "tq2_0",
                    "--model-params-b", "7",
                    "--vram-gib", "64",
                    "--base-gguf", str(Path(tmp) / "base.gguf"),
                    "--out-gguf", str(Path(tmp) / "out.gguf"),
                    "--json",
                ]
            )
        self.assertEqual(rc, 0, msg=err)
        doc = json.loads(out)
        self.assertEqual(doc["status"], ql.STATUS_READY)
        self.assertEqual(doc["ggml_type"], "TQ2_0")

    def test_cli_eval_json_and_error_exit_2(self) -> None:
        rc, out, err = _run_cli(
            [
                "eval",
                "--ptq-kld", "0.12",
                "--qat-kld", "0.04",
                "--ptq-ppl-delta-pct", "8.0",
                "--qat-ppl-delta-pct", "2.5",
                "--json",
            ]
        )
        self.assertEqual(rc, 0, msg=err)
        doc = json.loads(out)
        self.assertEqual(doc["verdict"], ql.VERDICT_PASS_PROMOTE)

        rc_bad, out_bad, err_bad = _run_cli(
            [
                "eval",
                "--ptq-kld", "1e400",
                "--qat-kld", "0.04",
                "--ptq-ppl-delta-pct", "8.0",
                "--qat-ppl-delta-pct", "2.5",
                "--json",
            ]
        )
        self.assertEqual(rc_bad, 2)
        self.assertEqual(out_bad, "")
        self.assertTrue(err_bad.startswith("ERROR: "))
        self.assertEqual(len(err_bad.strip().splitlines()), 1)

    def test_cli_bad_json_and_bad_args_exit_2_one_line(self) -> None:
        rc1, _, err1 = _run_cli(
            ["sim", "--format", "q1_0", "--weights-json", "[1e400]", "--block-size", "1", "--json"]
        )
        self.assertEqual(rc1, 2)
        self.assertTrue(err1.startswith("ERROR: "))
        self.assertEqual(len(err1.strip().splitlines()), 1)

        rc2, _, err2 = _run_cli(["sim", "--format", "badfmt", "--weights-json", "[1,2]"])
        self.assertEqual(rc2, 2)
        self.assertTrue(err2.startswith("ERROR: "))
        self.assertEqual(len(err2.strip().splitlines()), 1)

        rc3, _, err3 = _run_cli(["sim", "--unknown-flag"])
        self.assertEqual(rc3, 2)
        self.assertTrue(err3.startswith("ERROR: "))
        self.assertEqual(len(err3.strip().splitlines()), 1)

    def test_cli_recipe_subnormal_model_params_b_exit_2_no_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc, out, err = _run_cli(
                [
                    "recipe",
                    "--format", "q1_0",
                    "--model-params-b", "5e-324",
                    "--vram-gib", "64",
                    "--base-gguf", str(Path(tmp) / "base.gguf"),
                    "--out-gguf", str(Path(tmp) / "out.gguf"),
                    "--json",
                ]
            )
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertTrue(err.startswith("ERROR: "))
        self.assertNotIn("Traceback", err)
        self.assertEqual(len(err.strip().splitlines()), 1)

    def test_source_files_strictly_ascii_no_bare_assert_no_subprocess(self) -> None:
        tools_dir = Path(__file__).resolve().parent
        for name in ("qat_lowbit.py", "test_qat_lowbit.py"):
            raw = (tools_dir / name).read_bytes()
            self.assertEqual(
                sum(1 for b in raw if b >= 128), 0, f"{name} contains non-ASCII bytes"
            )
            tree = ast.parse(raw.decode("ascii"), filename=name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "subprocess")
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(node.module, "subprocess")
                elif isinstance(node, ast.keyword):
                    self.assertNotEqual(node.arg, "shell")
                elif name == "qat_lowbit.py" and isinstance(node, ast.Assert):
                    self.fail(f"bare assert found in {name}:{node.lineno}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
