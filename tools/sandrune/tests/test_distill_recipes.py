#!/usr/bin/env python3
"""Unit and hardening tests for tools/sandrune/distill_recipes.py (QT-11)."""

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
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
import distill_recipes as dr  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = dr.main(argv)
    return rc, out.getvalue(), err.getvalue()


def _base_kw(**overrides: object) -> dict[str, object]:
    p: dict[str, object] = {
        "teacher_id": "Qwen/Qwen3-8B", "student_id": "Qwen/Qwen3-1.5B", "teacher_params_b": 8.0,
        "student_params_b": 1.5, "vram_gib": 48.0, "seq_len": 4096, "temperature": 2.0,
        "alpha_kl": 0.7, "lora_rank": 16, "dataset_tokens_m": 50.0, "output_dir": "./out",
    }
    p.update(overrides)
    return p


class TestRecipeFamiliesAndVram(unittest.TestCase):
    def test_all_families_valid_strict_json_and_unknown_rejected(self) -> None:
        expected = ("logit_kd", "drafter_mtp", "drafter_eagle3", "drafter_dflash2", "drafter_dspark",
                    "drafter_lilicorr", "kloop_adapter", "depth_ladder_opd", "lora_merge_export")
        self.assertEqual(dr.RECIPE_FAMILIES, expected)
        for family in expected:
            with self.subTest(family=family):
                rec = dr.build_distillation_recipe(family, **_base_kw())
                self.assertEqual((rec["schema"], rec["family"]), ("sandrune.distill_recipes_qt11.v1", family))
                self.assertTrue(rec["vram_budget"]["fits_vram"] and rec["export_commands"])
                self.assertLessEqual(rec["vram_budget"]["total_vram_gib"], 48.0)
                for cmd in rec["export_commands"]:
                    self.assertTrue(cmd["shell"] is False and isinstance(cmd["argv"], list) and all(isinstance(a, str) for a in cmd["argv"]))
                self.assertEqual(dr.loads_strict_json(dr.dumps_strict_json(rec))["family"], family)
        with self.assertRaises(dr.DistillRecipeError) as ctx:
            dr.build_distillation_recipe("drafter_unknown", **_base_kw())
        self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_INPUT)

    def test_vram_tier_selection_and_infeasibility(self) -> None:
        vb_fp16 = dr.build_distillation_recipe("logit_kd", **_base_kw(vram_gib=64.0))["vram_budget"]
        self.assertEqual((vb_fp16["strategy"], vb_fp16["teacher_mode"]), ("online_fp16_teacher_lora", "online_fp16"))
        self.assertTrue(not vb_fp16["gradient_checkpointing"] and not vb_fp16["offline_teacher_logit_cache"] and vb_fp16["teacher_vram_gib"] > 0 and vb_fp16["optimizer_gib"] > 0)

        probe = dr.build_distillation_recipe("logit_kd", **_base_kw(vram_gib=128.0))
        c0, c1, c2 = probe["vram_candidates"][0]["total_vram_gib"], probe["vram_candidates"][1]["total_vram_gib"], probe["vram_candidates"][2]["total_vram_gib"]
        self.assertTrue(c2 < c1 < c0)
        vb_ckpt = dr.build_distillation_recipe("logit_kd", **_base_kw(vram_gib=(c0 + c1) / 2.0))["vram_budget"]
        self.assertEqual((vb_ckpt["strategy"], vb_ckpt["gradient_checkpointing"], vb_ckpt["offline_teacher_logit_cache"]), ("online_fp16_teacher_lora_ckpt", True, False))
        vb_q4 = dr.build_distillation_recipe("logit_kd", **_base_kw(vram_gib=(c1 + c2) / 2.0))["vram_budget"]
        self.assertEqual((vb_q4["strategy"], vb_q4["teacher_mode"], vb_q4["student_precision"], vb_q4["gradient_checkpointing"], vb_q4["offline_teacher_logit_cache"]),
                         ("online_q4_teacher_qlora_ckpt", "online_q4", "q4", True, False))

        p32 = dr.build_distillation_recipe("logit_kd", **_base_kw(teacher_params_b=32.0, student_params_b=3.0, vram_gib=128.0))
        off_t = p32["vram_candidates"][4]["total_vram_gib"]
        self.assertLess(off_t, p32["vram_candidates"][2]["total_vram_gib"])
        r_off = dr.build_distillation_recipe("logit_kd", **_base_kw(teacher_params_b=32.0, student_params_b=3.0, vram_gib=off_t + 0.5))
        vb_off = r_off["vram_budget"]
        self.assertTrue(vb_off["teacher_mode"] == "offline_logit_cache" and vb_off["offline_teacher_logit_cache"] and vb_off["teacher_vram_gib"] == 0.0 and vb_off["offline_cache_disk_gib"] > 0.0)
        self.assertTrue(any("offline teacher-logit caching" in r for r in r_off["recommendations"]))
        self.assertIn("verify_offline_teacher_cache", [c["step"] for c in r_off["export_commands"]])

        with self.assertRaises(dr.DistillRecipeError) as ctx:
            dr.build_distillation_recipe("logit_kd", **_base_kw(teacher_params_b=70.0, student_params_b=32.0, vram_gib=4.0))
        self.assertTrue(ctx.exception.code == "INFEASIBLE_TRAINING_VRAM" and isinstance(ctx.exception, ValueError))

        ok_m = dr.build_distillation_recipe("lora_merge_export", **_base_kw(teacher_params_b=8.0, student_params_b=3.0, vram_gib=12.0))
        self.assertEqual((ok_m["vram_budget"]["teacher_vram_gib"], ok_m["vram_budget"]["optimizer_gib"], ok_m["hyperparameters"]["estimated_optimizer_steps"]), (0.0, 0.0, 0))
        with self.assertRaises(dr.DistillRecipeError) as ctx2:
            dr.build_distillation_recipe("lora_merge_export", **_base_kw(teacher_params_b=8.0, student_params_b=8.0, vram_gib=2.0))
        self.assertEqual(ctx2.exception.code, "INFEASIBLE_TRAINING_VRAM")

    def test_loss_monotonicity_kloop_and_unsafe_paths(self) -> None:
        loss = dr.build_distillation_recipe("drafter_eagle3", **_base_kw(temperature=3.0, alpha_kl=0.6))["loss"]
        self.assertEqual(loss["formula"], "alpha_kl * T^2 * KL(p_T || q_T) + (1 - alpha_kl) * CE")
        for k, v in (("temperature_squared", 9.0), ("kl_scale_factor", 5.4), ("ce_scale_factor", 0.4)):
            self.assertAlmostEqual(loss[k], v, places=6)
        pce = dr.build_distillation_recipe("logit_kd", **_base_kw(alpha_kl=0.0))["loss"]
        self.assertEqual((pce["kl_scale_factor"], pce["ce_scale_factor"]), (0.0, 1.0))
        pkl = dr.build_distillation_recipe("logit_kd", **_base_kw(alpha_kl=1.0, temperature=2.5))["loss"]
        self.assertAlmostEqual(pkl["kl_scale_factor"], 6.25, places=6)
        self.assertEqual(pkl["ce_scale_factor"], 0.0)

        r8 = dr.build_distillation_recipe("logit_kd", **_base_kw(lora_rank=8, vram_gib=96.0))["vram_budget"]
        r64 = dr.build_distillation_recipe("logit_kd", **_base_kw(lora_rank=64, vram_gib=96.0))["vram_budget"]
        self.assertTrue(r64["optimizer_gib"] > r8["optimizer_gib"] and r64["total_vram_gib"] > r8["total_vram_gib"])
        s1k = dr.build_distillation_recipe("logit_kd", **_base_kw(seq_len=1024, vram_gib=96.0))["vram_budget"]
        s8k = dr.build_distillation_recipe("logit_kd", **_base_kw(seq_len=8192, vram_gib=96.0))["vram_budget"]
        self.assertGreater(s8k["activations_gib"], s1k["activations_gib"])

        kl_rec = dr.build_distillation_recipe("kloop_adapter", **_base_kw(output_dir="runs/kloop"))
        self.assertTrue(kl_rec["export_format"] == "kloop" and any(c["artifact_path"].endswith("adapter.kloop") for c in kl_rec["export_commands"]))

        for bad_dir in ("../escape", "out/../bad", "-flag", "out/-bad", "bad\ndir", ""):
            with self.subTest(output_dir=bad_dir), self.assertRaises(dr.DistillRecipeError):
                dr.build_distillation_recipe("logit_kd", **_base_kw(output_dir=bad_dir))
        for bad_id in ("", "   ", "-model", "org/../secret", "bad\x00id", "bad\tid"):
            with self.subTest(teacher_id=bad_id), self.assertRaises(dr.DistillRecipeError):
                dr.build_distillation_recipe("logit_kd", **_base_kw(teacher_id=bad_id))
        with tempfile.TemporaryDirectory() as tmp:
            tgt, lnk = os.path.join(tmp, "real_out"), os.path.join(tmp, "sym_out")
            os.mkdir(tgt)
            os.symlink(tgt, lnk)
            with self.assertRaises(dr.DistillRecipeError) as ctx:
                dr.build_distillation_recipe("logit_kd", **_base_kw(output_dir=lnk))
            self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_PATH)


class TestEvaluateDistillationCheckpoint(unittest.TestCase):
    def test_kl_and_ppl_evaluation_matrix(self) -> None:
        r0 = dr.evaluate_distillation_checkpoint([0.5, 0.3, 0.2], [0.5, 0.3, 0.2], 10.0, 10.1)
        self.assertEqual((r0["verdict"], r0["passed"], r0["kl_divergence"], r0["tail_bucket_included"]), ("PASS", True, 0.0, False))
        self.assertAlmostEqual(r0["ppl_delta_pct"], 1.0, places=6)

        rp = dr.evaluate_distillation_checkpoint([0.4, 0.3], [0.2, 0.15], 10.0, 10.0)
        exp_kl = 0.4 * math.log(0.4 / 0.2) + 0.3 * math.log(0.3 / 0.15) + 0.3 * math.log(0.3 / 0.65)
        self.assertTrue(rp["tail_bucket_included"] and rp["kl_divergence"] > 0.15 and rp["verdict"] == "FAIL_KL" and not rp["passed"])
        self.assertAlmostEqual(rp["teacher_residual_tail"], 0.3, places=9)
        self.assertAlmostEqual(rp["student_residual_tail"], 0.65, places=9)
        self.assertAlmostEqual(rp["kl_divergence"], exp_kl, places=9)

        rm = dr.evaluate_distillation_checkpoint([0.3, 0.2], [0.3, 0.2], 8.0, 8.0)
        self.assertEqual((rm["tail_bucket_included"], rm["kl_divergence"], rm["verdict"]), (True, 0.0, "PASS"))

        rs = dr.evaluate_distillation_checkpoint([0.8], [0.5], 10.0, 10.0, max_kl=0.5)
        self.assertAlmostEqual(rs["kl_divergence"], 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5), places=9)
        self.assertTrue(rs["kl_divergence"] > 0.0 and rs["verdict"] == "PASS")

        rd = dr.evaluate_distillation_checkpoint({"tok_a": 0.5}, {"tok_b": 0.5}, 10.0, 10.0)
        self.assertTrue(rd["smoothed"] and rd["kl_divergence"] > 1.0 and rd["verdict"] == "FAIL_KL")

        rfp = dr.evaluate_distillation_checkpoint([0.6, 0.4], [0.59, 0.41], 10.0, 10.5, max_kl=0.15, max_ppl_delta_pct=3.0)
        self.assertEqual((rfp["kl_pass"], rfp["ppl_pass"], rfp["verdict"], rfp["failed_gates"]), (True, False, "FAIL_PPL", ["ppl"]))

        rb = dr.evaluate_distillation_checkpoint([0.9, 0.1], [0.2, 0.8], 10.0, 12.0)
        self.assertEqual((rb["verdict"], rb["failed_gates"], rb["passed"]), ("FAIL_KL", ["kl", "ppl"], False))

        re_ = dr.evaluate_distillation_checkpoint([0.5, 0.5], [0.5, 0.5], 100.0, 103.0, max_kl=0.0, max_ppl_delta_pct=3.0)
        self.assertEqual((re_["verdict"], re_["kl_divergence"]), ("PASS", 0.0))
        self.assertAlmostEqual(re_["ppl_delta_pct"], 3.0, places=9)

        for t_p, s_p in (([0.1, 0.2, 0.7], [0.7, 0.2, 0.1]), ([0.333333, 0.333333, 0.333334], [0.333334, 0.333333, 0.333333]), ([0.99], [0.01]), ([0.01, 0.02], [0.4, 0.4]), ([1.0, 0.0], [0.0, 1.0])):
            res = dr.evaluate_distillation_checkpoint(t_p, s_p, 5.0, 5.0)
            self.assertTrue(res["kl_divergence"] >= 0.0 and math.isfinite(res["kl_divergence"]))

    def test_invalid_inputs_and_subnormal_ppl_rejected(self) -> None:
        bad = (([], []), ([0.0, 0.0], [0.5, 0.5]), ([0.5, 0.6], [0.5, 0.5]), ([-0.1, 0.5], [0.5, 0.5]),
               ([1.2], [0.5]), ([0.5], [0.5, 0.5]), ("0.5", "0.5"), ([True], [0.5]),
               ([float("nan")], [0.5]), ([float("inf")], [0.5]))
        for t_p, s_p in bad:
            with self.subTest(t_p=t_p, s_p=s_p), self.assertRaises(dr.DistillRecipeError):
                dr.evaluate_distillation_checkpoint(t_p, s_p, 10.0, 10.0)
        with self.assertRaises(dr.DistillRecipeError):
            dr.evaluate_distillation_checkpoint([0.5, 0.5], [0.5, 0.5], 1e-320, 1e6)


class TestPlanLoraMergeExport(unittest.TestCase):
    def test_valid_merge_and_rejections(self) -> None:
        p1 = dr.plan_lora_merge_export("models/base.gguf", "adapters/lora.gguf", "out/merged.gguf", scale=1.0)
        self.assertEqual((p1["schema"], p1["quantized_out_gguf"]), (dr.SCHEMA, "out/merged.Q4_K_M.gguf"))
        self.assertEqual(p1["steps"][0]["argv"], ["llama-export-lora", "-m", "models/base.gguf", "--lora", "adapters/lora.gguf", "-o", "out/merged.gguf"])
        self.assertTrue(p1["steps"][0]["shell"] is False and p1["steps"][1]["shell"] is False)
        p2 = dr.plan_lora_merge_export("models/base.gguf", "adapters/lora.gguf", "out/merged.gguf", scale=0.5)
        self.assertEqual(p2["steps"][0]["argv"], ["llama-export-lora", "-m", "models/base.gguf", "--lora-scaled", "adapters/lora.gguf:0.5", "-o", "out/merged.gguf"])

        for bad in ("../base.gguf", "models/../base.gguf", "-base.gguf", "models/-base.gguf", "/tmp/x/.", "/tmp/x/./", ".", "models/bad\nname.gguf", "models/bad\x00.gguf", "models/bad\x7f.gguf", "", "   "):
            with self.subTest(bad_path=bad), self.assertRaises(dr.DistillRecipeError):
                dr.plan_lora_merge_export(bad, "adapters/lora.gguf", "out/merged.gguf")
        for base, lora, out in (
            ("models/a.gguf", "models/b.gguf", "models/a.gguf"), ("models/a.gguf", "models/b.gguf", "./models/a.gguf"),
            ("models/a.gguf", "models/b.gguf", "models/b.gguf"), ("models/a.gguf", "models/a.gguf", "models/c.gguf"),
            ("m.Q4_K_M.gguf", "l.bin", "m.gguf"), ("models/m.Q4_K_M.gguf", "models/l.bin", "./models/m.gguf"),
            ("models/base.gguf", "models/m.Q4_K_M.gguf", "models/m.gguf"), ("models/base.gguf", "./models/m.Q4_K_M.gguf", "models/m.gguf"),
        ):
            with self.subTest(base=base, lora=lora, out=out), self.assertRaises(dr.DistillRecipeError) as ctx:
                dr.plan_lora_merge_export(base, lora, out)
            self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_PATH)
        with self.assertRaises(dr.DistillRecipeError):
            dr.plan_lora_merge_export("base.gguf", "a:0.1,b.gguf", "out.gguf", scale=0.5)
        for bs in (0.0, -1.0, True, False, float("nan"), float("inf"), 1e7, 10**400):
            with self.subTest(scale=bs), self.assertRaises(dr.DistillRecipeError):
                dr.plan_lora_merge_export("base.gguf", "lora.gguf", "out.gguf", scale=bs)

    def test_rejects_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rd, rf, lora = os.path.join(tmp, "real_dir"), os.path.join(tmp, "real_dir/base.gguf"), os.path.join(tmp, "real_dir/lora.gguf")
            os.mkdir(rd)
            Path(rf).write_bytes(b"GGUF")
            Path(lora).write_bytes(b"LORA")
            ql, fl, dl = os.path.join(tmp, "real_dir/m.Q4_K_M.gguf"), os.path.join(tmp, "link_base.gguf"), os.path.join(tmp, "link_dir")
            os.symlink(rf, ql)
            os.symlink(rf, fl)
            os.symlink(rd, dl)
            for args in ((rf, lora, os.path.join(rd, "m.gguf")), (fl, lora, os.path.join(rd, "out.gguf")), (rf, lora, os.path.join(dl, "out.gguf"))):
                with self.subTest(args=args), self.assertRaises(dr.DistillRecipeError) as ctx:
                    dr.plan_lora_merge_export(*args)
                self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_PATH)


class TestHardeningAndStrictJson(unittest.TestCase):
    def test_rejects_bad_numeric_and_json_inputs(self) -> None:
        bad_params = (
            {"teacher_params_b": True}, {"student_params_b": False}, {"vram_gib": float("nan")},
            {"vram_gib": float("inf")}, {"vram_gib": float("-inf")}, {"teacher_params_b": 10**400},
            {"student_params_b": 1e6 + 1.0}, {"student_params_b": 5e-324}, {"student_params_b": 9e-7},
            {"vram_gib": 1e6 + 1.0}, {"temperature": 1e6 + 1.0}, {"temperature": 0.0}, {"temperature": -2.0},
            {"alpha_kl": -0.01}, {"alpha_kl": 1.01}, {"lora_rank": True}, {"lora_rank": 0},
            {"seq_len": True}, {"seq_len": 0}, {"dataset_tokens_m": 1e6 + 1.0}, {"dataset_tokens_m": 0.0},
        )
        for patch in bad_params:
            with self.subTest(patch=patch), self.assertRaises(dr.DistillRecipeError) as ctx:
                dr.build_distillation_recipe("logit_kd", **_base_kw(**patch))
            self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_INPUT)
        ok = dr.build_distillation_recipe("logit_kd", **_base_kw(student_params_b=1e-6))
        self.assertTrue(ok["compression_ratio"] > 0.0 and math.isfinite(ok["compression_ratio"]))

        for raw in ('{"a": 1, "a": 2}', '{"x": 1e400}', '{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}',
                    ("[" * 2000) + "0" + ("]" * 2000), '\ufeff{"a": 1}', b'\xef\xbb\xbf{"a": 1}'):
            with self.subTest(raw=repr(raw)[:24]), self.assertRaises(dr.DistillRecipeError):
                dr.loads_strict_json(raw)
        with mock.patch.object(dr.json, "loads", side_effect=RecursionError("depth")), self.assertRaises(dr.DistillRecipeError) as ctx:
            dr.loads_strict_json('{"ok": 1}')
        self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_JSON)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(dr.DistillRecipeError):
                dr.dumps_strict_json({"v": bad})


class TestCliAndSourceHygiene(unittest.TestCase):
    def test_cli_roundtrips_and_errors(self) -> None:
        rc, out, err = _run_cli(["recipe", "--family", "drafter_dspark", "--teacher-id", "teacher-8b", "--student-id", "dspark-1b", "--teacher-params-b", "8", "--student-params-b", "1", "--vram-gib", "48", "--json"])
        self.assertEqual((rc, err, json.loads(out)["schema"], json.loads(out)["family"]), (0, "", dr.SCHEMA, "drafter_dspark"))
        with tempfile.TemporaryDirectory() as tmp:
            tr = os.path.realpath(tmp)
            ep = os.path.join(tr, "eval.json")
            Path(ep).write_text(json.dumps({"teacher_top_probs": [0.6, 0.3], "student_top_probs": [0.6, 0.3], "teacher_ppl": 10.0, "student_ppl": 10.1}), encoding="utf-8")
            rc, out, err = _run_cli(["eval", "--input", ep, "--json"])
            self.assertEqual((rc, err, json.loads(out)["verdict"]), (0, "", "PASS"))
            rp = os.path.join(tr, "recipe.json")
            Path(rp).write_text(json.dumps({"family": "drafter_lilicorr", "teacher_id": "t", "student_id": "s", "teacher_params_b": 7.0, "student_params_b": 1.0, "vram_gib": 32.0}), encoding="utf-8")
            rc, out, err = _run_cli(["recipe", "--input", rp, "--json"])
            self.assertEqual((rc, err, json.loads(out)["family"]), (0, "", "drafter_lilicorr"))
            for fname, data in (("dup.json", b'{"a": 1, "a": 2}'), ("bom.json", b'\xef\xbb\xbf{"teacher_top_probs":[0.5],"student_top_probs":[0.5],"teacher_ppl":5,"student_ppl":5}')):
                p = os.path.join(tr, fname)
                Path(p).write_bytes(data)
                rc, _, err = _run_cli(["eval", "--input", p, "--json"])
                self.assertTrue(rc == 2 and err.startswith("ERROR: ") and len(err.strip().splitlines()) == 1)
            sp = os.path.join(tmp, "sym.json")
            os.symlink(os.path.join(tr, "dup.json"), sp)
            rc, _, err = _run_cli(["eval", "--input", sp, "--json"])
            self.assertTrue(rc == 2 and err.startswith("ERROR: ") and len(err.strip().splitlines()) == 1)

        rc, out, err = _run_cli(["merge", "--base-gguf", "base.gguf", "--lora-path", "lora.gguf", "--out-gguf", "merged.gguf", "--scale", "0.75", "--json"])
        self.assertEqual((rc, err, json.loads(out)["scale"]), (0, "", 0.75))
        self.assertIn("family=logit_kd", _run_cli(["recipe", "--family", "logit_kd", "--teacher-id", "t", "--student-id", "s", "--teacher-params-b", "4", "--student-params-b", "1", "--vram-gib", "32"])[1])
        self.assertIn("out_gguf=c.gguf", _run_cli(["merge", "--base-gguf", "a.gguf", "--lora-path", "b.gguf", "--out-gguf", "c.gguf"])[1])

        for argv in (
            ["recipe", "--unknown-flag"],
            ["recipe", "--family", "logit_kd", "--teacher-id", "t", "--student-id", "s", "--teacher-params-b", "70", "--student-params-b", "32", "--vram-gib", "4", "--json"],
            ["merge", "--base-gguf", "a.gguf", "--lora-path", "b.gguf", "--out-gguf", "a.gguf"],
            ["merge", "--base-gguf", "../a.gguf", "--lora-path", "b.gguf", "--out-gguf", "c.gguf"],
            ["merge", "--base-gguf", "m.Q4_K_M.gguf", "--lora-path", "l.bin", "--out-gguf", "m.gguf"],
            ["merge", "--base-gguf", "b.gguf", "--lora-path", "m.Q4_K_M.gguf", "--out-gguf", "m.gguf"],
            ["merge", "--base-gguf", "b.gguf", "--lora-path", "l.bin", "--out-gguf", "/tmp/x/."],
            ["recipe", "--family", "logit_kd", "--teacher-id", "t", "--student-id", "s", "--teacher-params-b", "8", "--student-params-b", "5e-324", "--vram-gib", "32", "--json"],
        ):
            with self.subTest(argv=argv):
                rc, _, err = _run_cli(argv)
                self.assertTrue(rc == 2 and err.startswith("ERROR: ") and len(err.strip().splitlines()) == 1, err)

    def test_files_ascii_library_clean_and_smol_options(self) -> None:
        lib_path = TOOLS_DIR / "distill_recipes.py"
        for p in (lib_path, TOOLS_DIR / "tests/test_distill_recipes.py"):
            self.assertEqual([b for b in p.read_bytes() if b > 127], [], p.name)
        lib_src = lib_path.read_text(encoding="ascii")
        self.assertNotIn("shell=True", lib_src)
        for node in ast.walk(ast.parse(lib_src, filename=str(lib_path))):
            self.assertNotIsInstance(node, ast.Assert)
            if isinstance(node, ast.Import):
                self.assertTrue(all(a.name != "subprocess" for a in node.names))
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "subprocess")

        rec = dr.build_distillation_recipe("logit_kd", **_base_kw(lr_schedule="wsd_1sqrt", on_policy_ratio=0.5, think_mix_ratio=0.85, preference_loss="apo_zero", z_loss_weight=1e-4, exclude_embed_weight_decay=True))
        sched = rec["hyperparameters"]["lr_schedule"]
        self.assertEqual((sched["name"], sched["cooldown_shape"], sched["branchable_checkpoints"]), ("wsd_1sqrt", "1-sqrt", True))
        self.assertAlmostEqual(sched["warmup_ratio"] + sched["stable_ratio"] + sched["decay_ratio"], 1.0, places=6)
        self.assertEqual((rec["hyperparameters"]["exclude_embed_weight_decay"], rec["loss"]["preference_loss"]), (True, "apo_zero"))
        self.assertAlmostEqual(rec["hyperparameters"]["think_mix_ratio"], 0.85, places=6)
        self.assertAlmostEqual(rec["loss"]["on_policy_ratio"], 0.5, places=6)
        self.assertAlmostEqual(rec["loss"]["z_loss_weight"], 1e-4, places=8)
        recs = " ".join(rec["recommendations"])
        for tok in ("On-policy KD", "Dual-mode calibration mix", "apo_zero", "WSD schedule"):
            self.assertIn(tok, recs)
        rc, out, err = _run_cli(["recipe", "--family", "drafter_dflash2", "--teacher-id", "qwen4", "--student-id", "dflash2", "--teacher-params-b", "35", "--student-params-b", "0.4", "--vram-gib", "48", "--lr-schedule", "wsd", "--on-policy-ratio", "0.25", "--think-mix-ratio", "0.15", "--preference-loss", "apo_down", "--z-loss-weight", "0.0001", "--json"])
        parsed = json.loads(out)
        self.assertEqual((rc, parsed["hyperparameters"]["lr_schedule"]["name"], parsed["hyperparameters"]["lr_schedule"]["cooldown_shape"], parsed["loss"]["preference_loss"]), (0, "wsd", "linear", "apo_down"), err)
        for bad_kw in ({"lr_schedule": "step_bogus"}, {"preference_loss": "simpo_bogus"}, {"on_policy_ratio": 1.5}, {"on_policy_ratio": -0.1}, {"on_policy_ratio": True}, {"think_mix_ratio": 1.1}, {"think_mix_ratio": -0.01}, {"z_loss_weight": -1e-4}, {"exclude_embed_weight_decay": "yes"}):
            with self.subTest(bad_kw=bad_kw), self.assertRaises(dr.DistillRecipeError) as ctx:
                dr.build_distillation_recipe("logit_kd", **_base_kw(**bad_kw))
            self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_INPUT)


class TestDepthLadderOpd(unittest.TestCase):
    def test_defaults_anchor_vram_and_cli(self) -> None:
        rec = dr.build_distillation_recipe("depth_ladder_opd", **_base_kw())
        dl = rec["depth_ladder"]
        self.assertEqual((rec["family"], rec["mode"], rec["export_format"], dl["k_max"], dl["student_loop_counts"], dl["teacher_loop_counts"]),
                         ("depth_ladder_opd", "self_teaching_opd", "kloop", 4, [1, 2, 3], [2, 3, 4]))
        self.assertTrue(any(c["artifact_path"].endswith("adapter.kloop") for c in rec["export_commands"]))
        self.assertTrue(not dl["external_teacher_required"] and not dl["reward_model_required"] and not dl["tokenizer_alignment_required"] and dl["freeze_top_k_anchor"])
        self.assertEqual((dl["prompt_mix"]["math_code_ratio"], dl["prompt_mix"]["if_tool_schema_ratio"], dl["prompt_mix"]["min_if_tool_schema_ratio"], dl["k1_rank_override_ratio"], dl["recommended_k1_rank_override_range"]),
                         (0.80, 0.20, 0.15, 0.10, [0.10, 0.15]))
        self.assertIn("delta_t^(k)", dl["advantage_formula"])
        self.assertEqual([(p["student_k"], p["teacher_k"], p["teacher_weights"], p["stop_gradient"]) for p in dl["pairs"]],
                         [(1, 2, "live_student", True), (2, 3, "live_student", True), (3, 4, "frozen_top_k_anchor", True)])
        self.assertEqual((rec["loss"]["on_policy_ratio"], rec["loss"]["teacher_signal"], dr.loads_strict_json(dr.dumps_strict_json(rec))["depth_ladder"]["k_max"]),
                         (1.0, "self_depth_token_logprob_delta", 4))
        self.assertTrue(any("k1_rank_override_ratio" in r for r in dr.build_distillation_recipe("depth_ladder_opd", **_base_kw(k1_rank_override_ratio=0.25))["recommendations"]))

        with self.assertRaises(dr.DistillRecipeError) as ctx:
            dr.build_distillation_recipe("depth_ladder_opd", **_base_kw(freeze_top_k_anchor=False))
        self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_INPUT)
        uf = dr.build_distillation_recipe("depth_ladder_opd", **_base_kw(freeze_top_k_anchor=False, allow_unfrozen_top_k_anchor=True))
        self.assertTrue(not uf["depth_ladder"]["freeze_top_k_anchor"] and uf["depth_ladder"]["allow_unfrozen_top_k_anchor"] and uf["depth_ladder"]["pairs"][-1]["teacher_weights"] == "live_student" and any("unfrozen" in r.lower() for r in uf["recommendations"]))

        bad_cases = (
            {"k_max": 1}, {"k_max": 0}, {"k_max": -2}, {"k_max": 17}, {"k_max": True},
            {"if_tool_schema_ratio": 0.14, "math_code_ratio": 0.86}, {"if_tool_schema_ratio": 0.0, "math_code_ratio": 1.0},
            {"math_code_ratio": 0.70, "if_tool_schema_ratio": 0.20}, {"math_code_ratio": 0.85, "if_tool_schema_ratio": 0.20},
            {"math_code_ratio": float("nan"), "if_tool_schema_ratio": 0.20}, {"math_code_ratio": float("inf"), "if_tool_schema_ratio": 0.20},
            {"if_tool_schema_ratio": float("nan"), "math_code_ratio": 0.80}, {"if_tool_schema_ratio": float("-inf"), "math_code_ratio": 0.80},
            {"k1_rank_override_ratio": -0.01}, {"k1_rank_override_ratio": 1.01}, {"k1_rank_override_ratio": float("nan")},
            {"k1_rank_override_ratio": float("inf")}, {"k1_rank_override_ratio": True},
            {"freeze_top_k_anchor": "yes"}, {"allow_unfrozen_top_k_anchor": 1}, {"depth_ladder_full_param": "yes"},
        )
        for patch in bad_cases:
            with self.subTest(patch=patch), self.assertRaises(dr.DistillRecipeError) as ctx:
                dr.build_distillation_recipe("depth_ladder_opd", **_base_kw(**patch))
            self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_INPUT)

        vb_l = dr.build_distillation_recipe("depth_ladder_opd", **_base_kw(student_params_b=1.5, vram_gib=64.0, depth_ladder_full_param=False))["vram_budget"]
        vb_f = dr.build_distillation_recipe("depth_ladder_opd", **_base_kw(student_params_b=1.5, vram_gib=64.0, depth_ladder_full_param=True))["vram_budget"]
        self.assertTrue(vb_l["anchor_shares_base_weights"] and vb_l["anchor_vram_gib"] == 0.0 and vb_l["teacher_vram_gib"] == 0.0 and vb_l["rollout_activations_gib"] > 0.0)
        self.assertTrue(not vb_f["anchor_shares_base_weights"] and vb_f["anchor_vram_gib"] > 0.0 and vb_f["teacher_vram_gib"] == vb_f["anchor_vram_gib"] and vb_f["rollout_activations_gib"] > 0.0 and vb_f["total_vram_gib"] > vb_l["total_vram_gib"])
        self.assertAlmostEqual(vb_f["anchor_vram_gib"], vb_f["student_vram_gib"], places=4)
        with self.assertRaises(dr.DistillRecipeError) as ctx:
            dr.build_distillation_recipe("depth_ladder_opd", **_base_kw(student_params_b=32.0, vram_gib=4.0))
        self.assertEqual(ctx.exception.code, dr.ERROR_INFEASIBLE_TRAINING_VRAM)

        rc, out, err = _run_cli(["recipe", "--family", "depth_ladder_opd", "--teacher-id", "looped-4b", "--student-id", "looped-4b", "--teacher-params-b", "4", "--student-params-b", "4", "--vram-gib", "64", "--k-max", "5", "--math-code-ratio", "0.85", "--if-tool-schema-ratio", "0.15", "--k1-rank-override-ratio", "0.12", "--json"])
        p = dr.loads_strict_json(out)
        self.assertEqual((rc, p["family"], p["depth_ladder"]["k_max"], p["depth_ladder"]["student_loop_counts"], p["depth_ladder"]["prompt_mix"]["if_tool_schema_ratio"], p["depth_ladder"]["k1_rank_override_ratio"]),
                         (0, "depth_ladder_opd", 5, [1, 2, 3, 4], 0.15, 0.12), err)
        for bad_cli in (
            ["recipe", "--family", "depth_ladder_opd", "--teacher-id", "m", "--student-id", "m", "--teacher-params-b", "4", "--student-params-b", "4", "--vram-gib", "64", "--k-max", "1", "--json"],
            ["recipe", "--family", "depth_ladder_opd", "--teacher-id", "m", "--student-id", "m", "--teacher-params-b", "4", "--student-params-b", "4", "--vram-gib", "64", "--math-code-ratio", "0.90", "--if-tool-schema-ratio", "0.10", "--json"],
            ["recipe", "--family", "depth_ladder_opd", "--teacher-id", "m", "--student-id", "m", "--teacher-params-b", "4", "--student-params-b", "4", "--vram-gib", "64", "--unfreeze-top-k-anchor", "--json"],
            ["recipe", "--family", "depth_ladder_opd", "--teacher-id", "m", "--student-id", "m", "--teacher-params-b", "4", "--student-params-b", "4", "--vram-gib", "64", "--k1-rank-override-ratio", "nan", "--json"],
        ):
            with self.subTest(bad_cli=bad_cli):
                rc_b, _, err_b = _run_cli(bad_cli)
                self.assertTrue(rc_b == 2 and err_b.startswith("ERROR: "), err_b)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(os.path.realpath(tmp), "dl.json")
            Path(cfg).write_text(json.dumps({"family": "depth_ladder_opd", "teacher_id": "m", "student_id": "m", "teacher_params_b": 4.0, "student_params_b": 4.0, "vram_gib": 96.0, "k_max": 3, "math_code_ratio": 0.8, "if_tool_schema_ratio": 0.2, "k1_rank_override_ratio": 0.14, "depth_ladder_full_param": True}), encoding="utf-8")
            rc_in, out_in, err_in = _run_cli(["recipe", "--input", cfg, "--json"])
            pin = dr.loads_strict_json(out_in)
            self.assertEqual((rc_in, pin["depth_ladder"]["k_max"], pin["depth_ladder"]["full_parameter_training"], pin["vram_budget"]["anchor_shares_base_weights"]), (0, 3, True, False), err_in)


if __name__ == "__main__":
    unittest.main()
