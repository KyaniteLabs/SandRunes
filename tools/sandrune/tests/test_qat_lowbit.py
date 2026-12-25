#!/usr/bin/env python3
"""Unit tests for tools/sandrune/qat_lowbit.py (QT-12)."""

from __future__ import annotations

import ast
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import qat_lowbit as ql  # noqa: E402


def _cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    return ql.main(argv, out_stream=out, err_stream=err), out.getvalue(), err.getvalue()


class TestQT12FormatAndSimulation(unittest.TestCase):
    def test_schema_and_block_math(self) -> None:
        self.assertEqual((ql.SCHEMA, ql.SUPPORTED_FORMATS), ("sandrune.qat_lowbit_qt12.v1", ("q1_0", "tq1_0", "tq2_0", "iq2_xs")))
        s = ql.FORMAT_SPECS["q1_0"]
        self.assertEqual((s.native_block_size, s.block_bytes, s.sb8_blocks, s.sb8_bytes, s.sb8_bytes % 16, s.sb8_aligned_16, s.kernel_family), (128, 18, 8, 144, 0, True, "zero_pcw_popcount"))
        self.assertAlmostEqual(s.bpw, 1.125, places=6)
        self.assertAlmostEqual(144.0 * 8.0 / (8 * 128), 1.125, places=6)
        for fmt, nb, bb, bpw in (("tq1_0", 256, 54, 1.6875), ("tq2_0", 256, 66, 2.0625), ("iq2_xs", 256, 74, 2.3125)):
            sp = ql.FORMAT_SPECS[fmt]
            self.assertEqual((sp.native_block_size, sp.block_bytes), (nb, bb))
            self.assertAlmostEqual(sp.bpw, bpw, places=6)
        self.assertEqual(ql.FORMAT_SPECS["iq2_xs"].palette, (-1.0, -0.33, 0.33, 1.0))

    def test_quant_simulation_cases(self) -> None:
        w = [1.0, -1.0] * 64
        r = ql.simulate_lowbit_quant_block(w, "q1_0", block_size=128)
        self.assertEqual((r["schema"], r["ggml_type"], r["sb8_bytes"], r["scales"], r["reconstructed"], r["mse"], r["rel_l2"], r["snr_db"], r["zero_fraction"], r["ste_pass_fraction"]), (ql.SCHEMA, "Q1_0", 144, [1.0], w, 0.0, 0.0, None, 0.0, 1.0))
        self.assertTrue(all(r["ste_mask"]))
        ro = ql.simulate_lowbit_quant_block([0.1, 0.1, 0.1, 3.7], "q1_0", block_size=4)
        self.assertAlmostEqual(ro["scales"][0], 1.0, places=12)
        self.assertEqual(ro["ste_mask"], [True, True, True, False])
        self.assertAlmostEqual(ro["ste_pass_fraction"], 0.75, places=12)
        self.assertTrue(ro["mse"] > 0.0 and ro["snr_db"] is not None)
        rt1 = ql.simulate_lowbit_quant_block([0.0, 0.1, 2.0, -2.0], "tq1_0", block_size=4)
        self.assertEqual((rt1["ggml_type"], rt1["codes"], rt1["ste_mask"]), ("TQ1_0", [0.0, 0.0, 1.0, -1.0], [True, True, False, False]))
        self.assertAlmostEqual(rt1["zero_fraction"], 0.5, places=12)
        self.assertAlmostEqual(rt1["scales"][0], 4.1 / 4.0, places=12)
        rt2 = ql.simulate_lowbit_quant_block([-3.0, -0.05, 0.05, 3.0], "tq2_0", block_size=4)
        self.assertTrue(rt2["ggml_type"] == "TQ2_0" and rt2["codes"] == [-1.0, 0.0, 0.0, 1.0] and rt2["zero_fraction"] == 0.5 and all(c in (-1.0, 0.0, 1.0) for c in rt2["codes"]))
        ri = ql.simulate_lowbit_quant_block([-1.0, -0.33, 0.33, 1.0], "iq2_xs", block_size=4)
        self.assertEqual((ri["ggml_type"], ri["scales"], ri["codes"], ri["reconstructed"], ri["mse"], ri["rel_l2"], ri["snr_db"]), ("IQ2_XS", [1.0], [-1.0, -0.33, 0.33, 1.0], [-1.0, -0.33, 0.33, 1.0], 0.0, 0.0, None))
        ta, tb = ql.simulate_lowbit_quant_block([0.0, 1.0, -1.0, 0.665], "iq2_xs", block_size=4), ql.simulate_lowbit_quant_block([0.0, 1.0, -1.0, 0.665], "iq2_xs", block_size=4)
        self.assertTrue(ta["codes"] == tb["codes"] and ta["codes"][0] == -0.33 and ta["codes"][3] == 1.0)
        rm = ql.simulate_lowbit_quant_block([1.0, -1.0, 1.0, -1.0, 2.0, -2.0, 2.0, -2.0], "q1_0", block_size=4)
        self.assertEqual((rm["num_blocks"], rm["num_weights"], rm["scales"], rm["mse"], rm["rel_l2"], len(rm["blocks"])), (2, 8, [1.0, 2.0], 0.0, 0.0, 2))

    def test_zero_subnormal_and_huge_values(self) -> None:
        sub = 5e-324
        for fmt in ql.SUPPORTED_FORMATS:
            rz = ql.simulate_lowbit_quant_block([0.0] * 128, fmt, block_size=128)
            self.assertEqual((rz["all_zero"], rz["scales"], rz["mse"], rz["rel_l2"], rz["snr_db"], rz["zero_fraction"], rz["ste_pass_fraction"]), (True, [0.0], 0.0, 0.0, None, 1.0, 1.0))
            self.assertEqual(rz["reconstructed"], [0.0] * 128)
            rs = ql.simulate_lowbit_quant_block([sub] * 128, fmt, block_size=128)
            self.assertTrue((not rs["all_zero"]) and rs["reconstructed"] == [sub] * 128 and rs["mse"] == 0.0 and rs["rel_l2"] == 0.0 and rs["snr_db"] is None and math.isfinite(rs["scales"][0]))
            rh = ql.simulate_lowbit_quant_block([1e200] * 128, fmt, block_size=128)
            self.assertTrue(rh["mse"] == 0.0 and rh["rel_l2"] == 0.0 and not rh["mse_overflow"] and math.isfinite(rh["scales"][0]))
            ql.strict_json_dumps(rh)
        rsm = ql.simulate_lowbit_quant_block([sub, -sub, 0.0, 0.0] * 32, "tq1_0", block_size=128)
        self.assertTrue(math.isfinite(rsm["rel_l2"]) and math.isfinite(rsm["normalized_mse"]) and not rsm["mse_overflow"] and all(math.isfinite(v) for v in rsm["reconstructed"]))
        self.assertIsInstance(json.loads(ql.strict_json_dumps(rsm)), dict)
        rmx = ql.simulate_lowbit_quant_block([1e200, 0.2e200, -0.5e200, -1e200] * 32, "iq2_xs", block_size=128)
        self.assertTrue(rmx["mse_overflow"] and rmx["mse"] is None and math.isfinite(rmx["mse_log10"]) and math.isfinite(rmx["rel_l2"]) and math.isfinite(rmx["normalized_mse"]) and math.isfinite(rmx["snr_db"]))
        ql.strict_json_dumps(rmx)


class TestQT12RecipeEvalAndHardening(unittest.TestCase):
    def test_recipes_and_path_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            b, o = str(t / "base.gguf"), str(t / "out.gguf")
            rec = ql.build_qat_recipe("q1_0", model_params_b=7.0, vram_gib=64.0, calibration_tokens_m=100.0, protect_embed_output=True, base_gguf=b, out_gguf=o)
            self.assertEqual((rec["schema"], rec["status"], rec["feasible"], rec["sb8_bytes"], rec["sb8_aligned_16"]), (ql.SCHEMA, ql.STATUS_READY, True, 144, True))
            self.assertTrue(rec["expected_bpw"] > rec["format_bpw"] and rec["compression_ratio"] > 5.0 and [x["pattern"] for x in rec["protected_tensors"]] == ["token_embd", "output", "*norm"])
            sc = rec["training_schedule"]
            self.assertTrue(sc["lr_schedule"] == "cosine_with_ste_warmup" and sc["progressive_bitwidth_annealing"] and sc["warmup_steps"] + sc["anneal_steps"] + sc["refine_steps"] == sc["total_steps"])
            argv0 = rec["conversion_steps"][0]["argv"]
            self.assertTrue([s["name"] for s in rec["conversion_steps"]] == ["quantize_gguf", "verify_sb8_kernel", "eval_kld"] and argv0[0] == "llama-quantize" and argv0[-1] == "Q1_0" and all(k in argv0 for k in ("token_embd=q6_k", "output=q6_k", "norm=f16")))
            ru = ql.build_qat_recipe("tq1_0", model_params_b=3.0, vram_gib=64.0, protect_embed_output=False, base_gguf=b, out_gguf=o)
            self.assertTrue(ru["protected_tensors"] == [] and "--tensor-type" not in ru["conversion_steps"][0]["argv"] and ru["conversion_steps"][0]["argv"][-1] == "TQ1_0")
            self.assertAlmostEqual(ru["expected_bpw"], 1.6875, places=6)
            self.assertAlmostEqual(ru["compression_ratio"], 16.0 / 1.6875, places=6)
            ri = ql.build_qat_recipe("iq2_xs", model_params_b=70.0, vram_gib=24.0, base_gguf=b, out_gguf=o)
            self.assertTrue((ri["status"], ri["error_code"], ri["feasible"], ri["conversion_steps"]) == (ql.STATUS_INFEASIBLE_QAT_VRAM, ql.STATUS_INFEASIBLE_QAT_VRAM, False, []) and ri["vram_shortfall_gib"] > 0.0)
            (t / "base.gguf").write_bytes(b"GGUF")
            (t / "realdir").mkdir()
            os.symlink(t / "base.gguf", t / "link.gguf")
            os.symlink(t / "missing.gguf", t / "dangling.gguf")
            os.symlink(t / "realdir", t / "linkdir")
            for bp, op in ((b, b), (b, str(t / ".." / "escape.gguf")), ("-flag.gguf", o), (b, f"{tmp}/out\n.gguf"), (b, str(t / "link.gguf")), (b, str(t / "dangling.gguf")), (b, str(t / "linkdir" / "out.gguf"))):
                with self.assertRaises(ValueError):
                    ql.build_qat_recipe("q1_0", model_params_b=1.0, vram_gib=32.0, base_gguf=bp, out_gguf=op)
            for mp in (1e20, 5e-324, 9e-7):
                with self.assertRaises(ValueError):
                    ql.build_qat_recipe("q1_0", model_params_b=mp, vram_gib=64.0, base_gguf=b, out_gguf=o)
            ok = ql.build_qat_recipe("q1_0", model_params_b=1e-6, vram_gib=64.0, base_gguf=b, out_gguf=o)
            self.assertTrue(ok["compression_ratio"] > 0.0 and math.isfinite(ok["compression_ratio"]))
            with self.assertRaises(ValueError):
                ql.build_qat_recipe("q1_0", model_params_b=7.0, vram_gib=64.0, protect_embed_output=1, base_gguf=b, out_gguf=o)  # type: ignore[arg-type]

    def test_eval_gate_and_rejections(self) -> None:
        ep = ql.evaluate_qat_vs_ptq(ptq_kld=0.11, qat_kld=0.05, ptq_ppl_delta_pct=9.5, qat_ppl_delta_pct=3.1, max_kld=0.08, max_ppl_delta_pct=5.0)
        self.assertEqual((ep["verdict"], ep["promote"], ep["beats_ptq"], ep["meets_quality_floor"], ep["reasons"]), (ql.VERDICT_PASS_PROMOTE, True, True, True, []))
        self.assertAlmostEqual(ep["metrics"]["kld_improvement"], 0.06, places=12)
        for kw, verdict in (
            ({"ptq_kld": 0.05, "qat_kld": 0.05, "ptq_ppl_delta_pct": 3.0, "qat_ppl_delta_pct": 2.0}, ql.VERDICT_FAIL_NO_IMPROVEMENT),
            ({"ptq_kld": 0.04, "qat_kld": 0.06, "ptq_ppl_delta_pct": 2.0, "qat_ppl_delta_pct": 2.5}, ql.VERDICT_FAIL_NO_IMPROVEMENT),
            ({"ptq_kld": 0.20, "qat_kld": 0.12, "ptq_ppl_delta_pct": 6.0, "qat_ppl_delta_pct": 3.0}, ql.VERDICT_FAIL_QUALITY_FLOOR),
            ({"ptq_kld": 0.10, "qat_kld": 0.04, "ptq_ppl_delta_pct": 9.0, "qat_ppl_delta_pct": 6.5}, ql.VERDICT_FAIL_QUALITY_FLOOR),
        ):
            r = ql.evaluate_qat_vs_ptq(**kw)
            self.assertEqual((r["verdict"], r["promote"]), (verdict, False))
        for fn in (
            lambda: ql.simulate_lowbit_quant_block([True, False, 1.0, 1.0], "q1_0", block_size=4),
            lambda: ql.simulate_lowbit_quant_block([float("nan")] * 4, "q1_0", block_size=4),
            lambda: ql.simulate_lowbit_quant_block([float("inf")] * 4, "q1_0", block_size=4),
            lambda: ql.simulate_lowbit_quant_block([10**400] * 4, "q1_0", block_size=4),
            lambda: ql.simulate_lowbit_quant_block([1.0] * 4, "q1_0", block_size=True),
            lambda: ql.simulate_lowbit_quant_block([1.0] * 4, "q4_k", block_size=4),
            lambda: ql.simulate_lowbit_quant_block([], "q1_0", block_size=4),
            lambda: ql.simulate_lowbit_quant_block([1.0] * 5, "q1_0", block_size=4),
            lambda: ql.simulate_lowbit_quant_block([1.0] * 4, "q1_0", block_size=0),
            lambda: ql.evaluate_qat_vs_ptq(ptq_kld=True, qat_kld=0.01, ptq_ppl_delta_pct=2.0, qat_ppl_delta_pct=1.0),
            lambda: ql.evaluate_qat_vs_ptq(ptq_kld=1e20, qat_kld=0.01, ptq_ppl_delta_pct=2.0, qat_ppl_delta_pct=1.0),
        ):
            with self.assertRaises(ValueError):
                fn()
        for raw in ('{"a": 1, "a": 2}', "[1e400]", "[NaN]", "[Infinity]", "[-Infinity]", "\ufeff[1, 2, 3]", "[" * 2000 + "0" + "]" * 2000, '["bad\x07ctrl"]'):
            with self.assertRaises(ValueError):
                ql.strict_json_loads(raw)
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ql.strict_json_dumps({"x": bad})


class TestQT12CLIAndHygiene(unittest.TestCase):
    def test_cli_subcommands_and_errors(self) -> None:
        rc, out, err = _cli(["sim", "--format", "q1_0", "--weights-json", "[1, -1, 1, -1]", "--block-size", "4", "--json"])
        self.assertTrue((rc, err, json.loads(out)["schema"], json.loads(out)["mse"]) == (0, "", ql.SCHEMA, 0.0))
        rc2, out2, _ = _cli(["sim", "--format", "tq1_0", "--weights-json", "[0, 1, -1, 0]", "--block-size", "4"])
        self.assertTrue(rc2 == 0 and "format=tq1_0" in out2)
        rc_e, out_e, err_e = _cli(["eval", "--ptq-kld", "0.12", "--qat-kld", "0.04", "--ptq-ppl-delta-pct", "8.0", "--qat-ppl-delta-pct", "2.5", "--json"])
        self.assertTrue((rc_e, json.loads(out_e)["verdict"]) == (0, ql.VERDICT_PASS_PROMOTE), err_e)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "w.json"
            p.write_bytes(b"\xef\xbb\xbf[1, -1, 1, -1]")
            rc_r, out_r, err_r = _cli(["recipe", "--format", "tq2_0", "--model-params-b", "7", "--vram-gib", "64", "--base-gguf", str(Path(tmp) / "base.gguf"), "--out-gguf", str(Path(tmp) / "out.gguf"), "--json"])
            self.assertEqual(rc_r, 0, msg=err_r)
            self.assertEqual((json.loads(out_r)["status"], json.loads(out_r)["ggml_type"]), (ql.STATUS_READY, "TQ2_0"))
            for argv in (
                ["sim", "--format", "q1_0", "--weights-file", str(p), "--block-size", "4", "--json"],
                ["eval", "--ptq-kld", "1e400", "--qat-kld", "0.04", "--ptq-ppl-delta-pct", "8.0", "--qat-ppl-delta-pct", "2.5", "--json"],
                ["sim", "--format", "q1_0", "--weights-json", "[1e400]", "--block-size", "1", "--json"],
                ["sim", "--format", "badfmt", "--weights-json", "[1,2]"],
                ["sim", "--unknown-flag"],
                ["recipe", "--format", "q1_0", "--model-params-b", "5e-324", "--vram-gib", "64", "--base-gguf", str(Path(tmp) / "base.gguf"), "--out-gguf", str(Path(tmp) / "out.gguf"), "--json"],
            ):
                rc_b, out_b, err_b = _cli(argv)
                self.assertTrue(rc_b == 2 and err_b.startswith("ERROR: ") and "Traceback" not in err_b and len(err_b.strip().splitlines()) == 1, (argv, rc_b, err_b))

    def test_source_files_strictly_ascii_no_bare_assert_no_subprocess(self) -> None:
        for name in ("qat_lowbit.py", "tests/test_qat_lowbit.py"):
            raw = (_ts.SANDRUNE_DIR / name).read_bytes()
            self.assertEqual(sum(1 for b in raw if b >= 128), 0, name)
            tree = ast.parse(raw.decode("ascii"), filename=name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotEqual(a.name, "subprocess")
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(node.module, "subprocess")
                elif isinstance(node, ast.keyword):
                    self.assertNotEqual(node.arg, "shell")
                elif name == "qat_lowbit.py" and isinstance(node, ast.Assert):
                    self.fail(f"bare assert in {name}:{node.lineno}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
