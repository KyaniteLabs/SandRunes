#!/usr/bin/env python3
"""
Unit and hardening tests for tools/sandrune/distill_recipes.py (QT-11).

Runs cleanly under both `python3` and `python3 -O` using pure Python stdlib
with zero subprocess execution.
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
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import distill_recipes as dr  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = dr.main(argv)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


def _base_recipe_kwargs(**overrides: object) -> dict[str, object]:
    params: dict[str, object] = {
        "teacher_id": "Qwen/Qwen3-8B",
        "student_id": "Qwen/Qwen3-1.5B",
        "teacher_params_b": 8.0,
        "student_params_b": 1.5,
        "vram_gib": 48.0,
        "seq_len": 4096,
        "temperature": 2.0,
        "alpha_kl": 0.7,
        "lora_rank": 16,
        "dataset_tokens_m": 50.0,
        "output_dir": "./out",
    }
    params.update(overrides)
    return params


class TestRecipeFamiliesAndVram(unittest.TestCase):
    def test_all_eight_families_produce_valid_strict_json_recipes(self) -> None:
        expected = (
            "logit_kd",
            "drafter_mtp",
            "drafter_eagle3",
            "drafter_dflash2",
            "drafter_dspark",
            "drafter_lilicorr",
            "kloop_adapter",
            "depth_ladder_opd",
            "lora_merge_export",
        )
        self.assertEqual(dr.RECIPE_FAMILIES, expected)
        for family in expected:
            with self.subTest(family=family):
                recipe = dr.build_distillation_recipe(family, **_base_recipe_kwargs())
                self.assertEqual(recipe["schema"], "sandrune.distill_recipes_qt11.v1")
                self.assertEqual(recipe["family"], family)
                self.assertTrue(recipe["vram_budget"]["fits_vram"])
                self.assertLessEqual(recipe["vram_budget"]["total_vram_gib"], 48.0)
                self.assertTrue(recipe["export_commands"])
                for cmd in recipe["export_commands"]:
                    self.assertIs(cmd["shell"], False)
                    self.assertIsInstance(cmd["argv"], list)
                    self.assertTrue(all(isinstance(arg, str) for arg in cmd["argv"]))
                serialized = dr.dumps_strict_json(recipe)
                parsed = dr.loads_strict_json(serialized)
                self.assertEqual(parsed["family"], family)

    def test_unknown_family_rejected(self) -> None:
        with self.assertRaises(dr.DistillRecipeError) as ctx:
            dr.build_distillation_recipe("drafter_unknown", **_base_recipe_kwargs())
        self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_INPUT)

    def test_vram_online_fp16_without_checkpointing(self) -> None:
        recipe = dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(vram_gib=64.0))
        vb = recipe["vram_budget"]
        self.assertEqual(vb["strategy"], "online_fp16_teacher_lora")
        self.assertEqual(vb["teacher_mode"], "online_fp16")
        self.assertFalse(vb["gradient_checkpointing"])
        self.assertFalse(vb["offline_teacher_logit_cache"])
        self.assertGreater(vb["teacher_vram_gib"], 0.0)
        self.assertGreater(vb["optimizer_gib"], 0.0)

    def test_vram_selects_gradient_checkpointing_when_moderate(self) -> None:
        full = dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(vram_gib=128.0))
        full_total = full["vram_budget"]["total_vram_gib"]
        ckpt_total = full["vram_candidates"][1]["total_vram_gib"]
        self.assertLess(ckpt_total, full_total)
        mid_budget = (full_total + ckpt_total) / 2.0
        recipe = dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(vram_gib=mid_budget))
        vb = recipe["vram_budget"]
        self.assertEqual(vb["strategy"], "online_fp16_teacher_lora_ckpt")
        self.assertTrue(vb["gradient_checkpointing"])
        self.assertFalse(vb["offline_teacher_logit_cache"])

    def test_vram_selects_online_q4_teacher_qlora_ckpt(self) -> None:
        probe = dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(vram_gib=128.0))
        q4_cand = probe["vram_candidates"][2]
        fp16_ckpt_cand = probe["vram_candidates"][1]
        self.assertLess(q4_cand["total_vram_gib"], fp16_ckpt_cand["total_vram_gib"])
        budget = (q4_cand["total_vram_gib"] + fp16_ckpt_cand["total_vram_gib"]) / 2.0
        recipe = dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(vram_gib=budget))
        vb = recipe["vram_budget"]
        self.assertEqual(vb["strategy"], "online_q4_teacher_qlora_ckpt")
        self.assertEqual(vb["teacher_mode"], "online_q4")
        self.assertEqual(vb["student_precision"], "q4")
        self.assertTrue(vb["gradient_checkpointing"])
        self.assertFalse(vb["offline_teacher_logit_cache"])

    def test_vram_recommends_offline_teacher_logit_cache(self) -> None:
        probe = dr.build_distillation_recipe(
            "logit_kd",
            **_base_recipe_kwargs(teacher_params_b=32.0, student_params_b=3.0, vram_gib=128.0),
        )
        online_q4_total = probe["vram_candidates"][2]["total_vram_gib"]
        offline_q4_total = probe["vram_candidates"][4]["total_vram_gib"]
        self.assertLess(offline_q4_total, online_q4_total)
        tight_budget = offline_q4_total + 0.5
        recipe = dr.build_distillation_recipe(
            "logit_kd",
            **_base_recipe_kwargs(teacher_params_b=32.0, student_params_b=3.0, vram_gib=tight_budget),
        )
        vb = recipe["vram_budget"]
        self.assertEqual(vb["teacher_mode"], "offline_logit_cache")
        self.assertTrue(vb["offline_teacher_logit_cache"])
        self.assertEqual(vb["teacher_vram_gib"], 0.0)
        self.assertGreater(vb["offline_cache_disk_gib"], 0.0)
        self.assertTrue(any("offline teacher-logit caching" in r for r in recipe["recommendations"]))
        steps = [cmd["step"] for cmd in recipe["export_commands"]]
        self.assertIn("verify_offline_teacher_cache", steps)

    def test_vram_infeasible_fails_closed(self) -> None:
        with self.assertRaises(dr.DistillRecipeError) as ctx:
            dr.build_distillation_recipe(
                "logit_kd",
                **_base_recipe_kwargs(teacher_params_b=70.0, student_params_b=32.0, vram_gib=4.0),
            )
        self.assertEqual(ctx.exception.code, "INFEASIBLE_TRAINING_VRAM")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_lora_merge_export_vram_and_infeasible(self) -> None:
        ok_recipe = dr.build_distillation_recipe(
            "lora_merge_export",
            **_base_recipe_kwargs(teacher_params_b=8.0, student_params_b=3.0, vram_gib=12.0),
        )
        self.assertEqual(ok_recipe["vram_budget"]["teacher_vram_gib"], 0.0)
        self.assertEqual(ok_recipe["vram_budget"]["optimizer_gib"], 0.0)
        self.assertEqual(ok_recipe["hyperparameters"]["estimated_optimizer_steps"], 0)
        with self.assertRaises(dr.DistillRecipeError) as ctx:
            dr.build_distillation_recipe(
                "lora_merge_export",
                **_base_recipe_kwargs(teacher_params_b=8.0, student_params_b=8.0, vram_gib=2.0),
            )
        self.assertEqual(ctx.exception.code, "INFEASIBLE_TRAINING_VRAM")

    def test_loss_formulation_and_alpha_boundaries(self) -> None:
        recipe = dr.build_distillation_recipe(
            "drafter_eagle3",
            **_base_recipe_kwargs(temperature=3.0, alpha_kl=0.6),
        )
        loss = recipe["loss"]
        self.assertEqual(loss["formula"], "alpha_kl * T^2 * KL(p_T || q_T) + (1 - alpha_kl) * CE")
        self.assertAlmostEqual(loss["temperature_squared"], 9.0, places=6)
        self.assertAlmostEqual(loss["kl_scale_factor"], 5.4, places=6)
        self.assertAlmostEqual(loss["ce_scale_factor"], 0.4, places=6)

        pure_ce = dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(alpha_kl=0.0))
        self.assertEqual(pure_ce["loss"]["kl_scale_factor"], 0.0)
        self.assertEqual(pure_ce["loss"]["ce_scale_factor"], 1.0)

        pure_kl = dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(alpha_kl=1.0, temperature=2.5))
        self.assertAlmostEqual(pure_kl["loss"]["kl_scale_factor"], 6.25, places=6)
        self.assertEqual(pure_kl["loss"]["ce_scale_factor"], 0.0)

    def test_vram_scales_monotonically_with_rank_and_seq_len(self) -> None:
        r8 = dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(lora_rank=8, vram_gib=96.0))
        r64 = dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(lora_rank=64, vram_gib=96.0))
        self.assertGreater(r64["vram_budget"]["optimizer_gib"], r8["vram_budget"]["optimizer_gib"])
        self.assertGreater(r64["vram_budget"]["total_vram_gib"], r8["vram_budget"]["total_vram_gib"])

        s1k = dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(seq_len=1024, vram_gib=96.0))
        s8k = dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(seq_len=8192, vram_gib=96.0))
        self.assertGreater(s8k["vram_budget"]["activations_gib"], s1k["vram_budget"]["activations_gib"])

    def test_kloop_adapter_emits_kloop_artifact_path(self) -> None:
        recipe = dr.build_distillation_recipe("kloop_adapter", **_base_recipe_kwargs(output_dir="runs/kloop"))
        self.assertEqual(recipe["export_format"], "kloop")
        self.assertTrue(any(c["artifact_path"].endswith("adapter.kloop") for c in recipe["export_commands"]))

    def test_recipe_rejects_unsafe_output_dir_and_identifiers(self) -> None:
        for bad_dir in ("../escape", "out/../bad", "-flag", "out/-bad", "bad\ndir", ""):
            with self.subTest(output_dir=bad_dir):
                with self.assertRaises(dr.DistillRecipeError):
                    dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(output_dir=bad_dir))
        for bad_id in ("", "   ", "-model", "org/../secret", "bad\x00id", "bad\tid"):
            with self.subTest(teacher_id=bad_id):
                with self.assertRaises(dr.DistillRecipeError):
                    dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(teacher_id=bad_id))
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "real_out")
            os.mkdir(target)
            link = os.path.join(tmp, "sym_out")
            os.symlink(target, link)
            with self.assertRaises(dr.DistillRecipeError) as ctx:
                dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(output_dir=link))
            self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_PATH)


class TestEvaluateDistillationCheckpoint(unittest.TestCase):
    def test_identical_full_distribution_passes_with_zero_kl(self) -> None:
        res = dr.evaluate_distillation_checkpoint(
            teacher_top_probs=[0.5, 0.3, 0.2],
            student_top_probs=[0.5, 0.3, 0.2],
            teacher_ppl=10.0,
            student_ppl=10.1,
        )
        self.assertEqual(res["verdict"], "PASS")
        self.assertTrue(res["passed"])
        self.assertEqual(res["kl_divergence"], 0.0)
        self.assertFalse(res["tail_bucket_included"])
        self.assertAlmostEqual(res["ppl_delta_pct"], 1.0, places=6)

    def test_partial_topk_scalar_multiple_cannot_fake_zero_kl(self) -> None:
        res = dr.evaluate_distillation_checkpoint(
            teacher_top_probs=[0.4, 0.3],
            student_top_probs=[0.2, 0.15],
            teacher_ppl=10.0,
            student_ppl=10.0,
        )
        expected_kl = (
            0.4 * math.log(0.4 / 0.2)
            + 0.3 * math.log(0.3 / 0.15)
            + 0.3 * math.log(0.3 / 0.65)
        )
        self.assertTrue(res["tail_bucket_included"])
        self.assertAlmostEqual(res["teacher_residual_tail"], 0.3, places=9)
        self.assertAlmostEqual(res["student_residual_tail"], 0.65, places=9)
        self.assertAlmostEqual(res["kl_divergence"], expected_kl, places=9)
        self.assertGreater(res["kl_divergence"], 0.15)
        self.assertEqual(res["verdict"], "FAIL_KL")
        self.assertFalse(res["passed"])

    def test_partial_topk_exact_match_has_zero_kl(self) -> None:
        res = dr.evaluate_distillation_checkpoint(
            teacher_top_probs=[0.3, 0.2],
            student_top_probs=[0.3, 0.2],
            teacher_ppl=8.0,
            student_ppl=8.0,
        )
        self.assertTrue(res["tail_bucket_included"])
        self.assertEqual(res["kl_divergence"], 0.0)
        self.assertEqual(res["verdict"], "PASS")

    def test_single_entry_residual_tail_exact_math(self) -> None:
        res = dr.evaluate_distillation_checkpoint(
            teacher_top_probs=[0.8],
            student_top_probs=[0.5],
            teacher_ppl=10.0,
            student_ppl=10.0,
            max_kl=0.5,
        )
        expected = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
        self.assertAlmostEqual(res["kl_divergence"], expected, places=9)
        self.assertGreater(res["kl_divergence"], 0.0)
        self.assertEqual(res["verdict"], "PASS")

    def test_dict_input_with_disjoint_keys_smooths_and_fails_kl(self) -> None:
        res = dr.evaluate_distillation_checkpoint(
            teacher_top_probs={"tok_a": 0.5},
            student_top_probs={"tok_b": 0.5},
            teacher_ppl=10.0,
            student_ppl=10.0,
        )
        self.assertTrue(res["smoothed"])
        self.assertGreater(res["kl_divergence"], 1.0)
        self.assertEqual(res["verdict"], "FAIL_KL")

    def test_fail_ppl_when_kl_passes(self) -> None:
        res = dr.evaluate_distillation_checkpoint(
            teacher_top_probs=[0.6, 0.4],
            student_top_probs=[0.59, 0.41],
            teacher_ppl=10.0,
            student_ppl=10.5,
            max_kl=0.15,
            max_ppl_delta_pct=3.0,
        )
        self.assertTrue(res["kl_pass"])
        self.assertFalse(res["ppl_pass"])
        self.assertEqual(res["verdict"], "FAIL_PPL")
        self.assertEqual(res["failed_gates"], ["ppl"])

    def test_both_gates_failing_reports_both_in_failed_gates(self) -> None:
        res = dr.evaluate_distillation_checkpoint(
            teacher_top_probs=[0.9, 0.1],
            student_top_probs=[0.2, 0.8],
            teacher_ppl=10.0,
            student_ppl=12.0,
        )
        self.assertEqual(res["verdict"], "FAIL_KL")
        self.assertEqual(res["failed_gates"], ["kl", "ppl"])
        self.assertFalse(res["passed"])

    def test_exact_threshold_boundaries_pass(self) -> None:
        res = dr.evaluate_distillation_checkpoint(
            teacher_top_probs=[0.5, 0.5],
            student_top_probs=[0.5, 0.5],
            teacher_ppl=100.0,
            student_ppl=103.0,
            max_kl=0.0,
            max_ppl_delta_pct=3.0,
        )
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual(res["kl_divergence"], 0.0)
        self.assertAlmostEqual(res["ppl_delta_pct"], 3.0, places=9)

    def test_kl_non_negativity_across_varied_distributions(self) -> None:
        pairs = (
            ([0.1, 0.2, 0.7], [0.7, 0.2, 0.1]),
            ([0.333333, 0.333333, 0.333334], [0.333334, 0.333333, 0.333333]),
            ([0.99], [0.01]),
            ([0.01, 0.02], [0.4, 0.4]),
            ([1.0, 0.0], [0.0, 1.0]),
        )
        for t_p, s_p in pairs:
            res = dr.evaluate_distillation_checkpoint(
                teacher_top_probs=t_p,
                student_top_probs=s_p,
                teacher_ppl=5.0,
                student_ppl=5.0,
            )
            self.assertGreaterEqual(res["kl_divergence"], 0.0)
            self.assertTrue(math.isfinite(res["kl_divergence"]))

    def test_invalid_probability_inputs_rejected(self) -> None:
        bad_cases = (
            ([], []),
            ([0.0, 0.0], [0.5, 0.5]),
            ([0.5, 0.6], [0.5, 0.5]),
            ([-0.1, 0.5], [0.5, 0.5]),
            ([1.2], [0.5]),
            ([0.5], [0.5, 0.5]),
            ("0.5", "0.5"),
            ([True], [0.5]),
            ([float("nan")], [0.5]),
            ([float("inf")], [0.5]),
        )
        for t_p, s_p in bad_cases:
            with self.subTest(t_p=t_p, s_p=s_p):
                with self.assertRaises(dr.DistillRecipeError):
                    dr.evaluate_distillation_checkpoint(
                        teacher_top_probs=t_p,
                        student_top_probs=s_p,
                        teacher_ppl=10.0,
                        student_ppl=10.0,
                    )

    def test_subnormal_teacher_ppl_overflow_rejected(self) -> None:
        with self.assertRaises(dr.DistillRecipeError):
            dr.evaluate_distillation_checkpoint(
                teacher_top_probs=[0.5, 0.5],
                student_top_probs=[0.5, 0.5],
                teacher_ppl=1e-320,
                student_ppl=1e6,
            )


class TestPlanLoraMergeExport(unittest.TestCase):
    def test_valid_merge_unit_scale_and_custom_scale(self) -> None:
        plan1 = dr.plan_lora_merge_export(
            base_gguf="models/base.gguf",
            lora_path="adapters/lora.gguf",
            out_gguf="out/merged.gguf",
            scale=1.0,
        )
        self.assertEqual(plan1["schema"], dr.SCHEMA)
        self.assertEqual(plan1["quantized_out_gguf"], "out/merged.Q4_K_M.gguf")
        self.assertEqual(
            plan1["steps"][0]["argv"],
            ["llama-export-lora", "-m", "models/base.gguf", "--lora", "adapters/lora.gguf", "-o", "out/merged.gguf"],
        )
        self.assertIs(plan1["steps"][0]["shell"], False)
        self.assertIs(plan1["steps"][1]["shell"], False)

        plan2 = dr.plan_lora_merge_export(
            base_gguf="models/base.gguf",
            lora_path="adapters/lora.gguf",
            out_gguf="out/merged.gguf",
            scale=0.5,
        )
        self.assertEqual(
            plan2["steps"][0]["argv"],
            ["llama-export-lora", "-m", "models/base.gguf", "--lora-scaled", "adapters/lora.gguf:0.5", "-o", "out/merged.gguf"],
        )

    def test_rejects_traversal_leading_dash_and_control_chars(self) -> None:
        bad_paths = (
            "../base.gguf",
            "models/../base.gguf",
            "-base.gguf",
            "models/-base.gguf",
            "/tmp/x/.",
            "/tmp/x/./",
            ".",
            "models/bad\nname.gguf",
            "models/bad\x00.gguf",
            "models/bad\x7f.gguf",
            "",
            "   ",
        )
        for bad in bad_paths:
            with self.subTest(bad_path=bad):
                with self.assertRaises(dr.DistillRecipeError):
                    dr.plan_lora_merge_export(
                        base_gguf=bad,
                        lora_path="adapters/lora.gguf",
                        out_gguf="out/merged.gguf",
                    )

    def test_rejects_self_overwrite_variants(self) -> None:
        combos = (
            ("models/a.gguf", "models/b.gguf", "models/a.gguf"),
            ("models/a.gguf", "models/b.gguf", "./models/a.gguf"),
            ("models/a.gguf", "models/b.gguf", "models/b.gguf"),
            ("models/a.gguf", "models/a.gguf", "models/c.gguf"),
            ("m.Q4_K_M.gguf", "l.bin", "m.gguf"),
            ("models/m.Q4_K_M.gguf", "models/l.bin", "./models/m.gguf"),
            ("models/base.gguf", "models/m.Q4_K_M.gguf", "models/m.gguf"),
            ("models/base.gguf", "./models/m.Q4_K_M.gguf", "models/m.gguf"),
        )
        for base, lora, out in combos:
            with self.subTest(base=base, lora=lora, out=out):
                with self.assertRaises(dr.DistillRecipeError) as ctx:
                    dr.plan_lora_merge_export(base_gguf=base, lora_path=lora, out_gguf=out)
                self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_PATH)

    def test_rejects_quantized_out_symlink_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, "base.gguf")
            lora = os.path.join(tmp, "lora.bin")
            out = os.path.join(tmp, "m.gguf")
            quant_link = os.path.join(tmp, "m.Q4_K_M.gguf")
            Path(base).write_bytes(b"GGUF")
            Path(lora).write_bytes(b"LORA")
            os.symlink(base, quant_link)
            with self.assertRaises(dr.DistillRecipeError) as ctx:
                dr.plan_lora_merge_export(base_gguf=base, lora_path=lora, out_gguf=out)
            self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_PATH)

    def test_rejects_symlink_file_and_symlink_parent_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            real_dir = os.path.join(tmp, "real_dir")
            os.mkdir(real_dir)
            real_file = os.path.join(real_dir, "base.gguf")
            Path(real_file).write_bytes(b"GGUF")

            file_link = os.path.join(tmp, "link_base.gguf")
            os.symlink(real_file, file_link)

            dir_link = os.path.join(tmp, "link_dir")
            os.symlink(real_dir, dir_link)

            with self.assertRaises(dr.DistillRecipeError) as ctx1:
                dr.plan_lora_merge_export(
                    base_gguf=file_link,
                    lora_path=os.path.join(real_dir, "lora.gguf"),
                    out_gguf=os.path.join(real_dir, "out.gguf"),
                )
            self.assertEqual(ctx1.exception.code, dr.ERROR_INVALID_PATH)

            with self.assertRaises(dr.DistillRecipeError) as ctx2:
                dr.plan_lora_merge_export(
                    base_gguf=real_file,
                    lora_path=os.path.join(real_dir, "lora.gguf"),
                    out_gguf=os.path.join(dir_link, "out.gguf"),
                )
            self.assertEqual(ctx2.exception.code, dr.ERROR_INVALID_PATH)

    def test_rejects_lora_scaled_delimiters_and_bad_scale(self) -> None:
        with self.assertRaises(dr.DistillRecipeError):
            dr.plan_lora_merge_export(
                base_gguf="base.gguf",
                lora_path="a:0.1,b.gguf",
                out_gguf="out.gguf",
                scale=0.5,
            )
        for bad_scale in (0.0, -1.0, True, False, float("nan"), float("inf"), 1e7, 10**400):
            with self.subTest(scale=bad_scale):
                with self.assertRaises(dr.DistillRecipeError):
                    dr.plan_lora_merge_export(
                        base_gguf="base.gguf",
                        lora_path="lora.gguf",
                        out_gguf="out.gguf",
                        scale=bad_scale,
                    )


class TestHardeningAndStrictJson(unittest.TestCase):
    def test_rejects_bool_nan_inf_overflow_and_unbounded_floats(self) -> None:
        bad_params = (
            {"teacher_params_b": True},
            {"student_params_b": False},
            {"vram_gib": float("nan")},
            {"vram_gib": float("inf")},
            {"vram_gib": float("-inf")},
            {"teacher_params_b": 10**400},
            {"student_params_b": 1e6 + 1.0},
            {"student_params_b": 5e-324},
            {"student_params_b": 9e-7},
            {"vram_gib": 1e6 + 1.0},
            {"temperature": 1e6 + 1.0},
            {"temperature": 0.0},
            {"temperature": -2.0},
            {"alpha_kl": -0.01},
            {"alpha_kl": 1.01},
            {"lora_rank": True},
            {"lora_rank": 0},
            {"seq_len": True},
            {"seq_len": 0},
            {"dataset_tokens_m": 1e6 + 1.0},
            {"dataset_tokens_m": 0.0},
        )
        for patch in bad_params:
            with self.subTest(patch=patch):
                with self.assertRaises(dr.DistillRecipeError) as ctx:
                    dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(**patch))
                self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_INPUT)

    def test_subnormal_student_params_b_raises_invalid_input(self) -> None:
        with self.assertRaises(dr.DistillRecipeError) as ctx:
            dr.build_distillation_recipe(
                "logit_kd", **_base_recipe_kwargs(student_params_b=5e-324)
            )
        self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_INPUT)

        ok = dr.build_distillation_recipe(
            "logit_kd", **_base_recipe_kwargs(student_params_b=1e-6)
        )
        self.assertGreater(ok["compression_ratio"], 0.0)
        self.assertTrue(math.isfinite(ok["compression_ratio"]))

    def test_strict_json_rejects_duplicate_keys_1e400_constants_recursion_bom(self) -> None:
        with self.assertRaises(dr.DistillRecipeError):
            dr.loads_strict_json('{"a": 1, "a": 2}')
        with self.assertRaises(dr.DistillRecipeError):
            dr.loads_strict_json('{"x": 1e400}')
        for const in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(const=const):
                with self.assertRaises(dr.DistillRecipeError):
                    dr.loads_strict_json(f'{{"x": {const}}}')
        deep = ("[" * 2000) + "0" + ("]" * 2000)
        with self.assertRaises(dr.DistillRecipeError):
            dr.loads_strict_json(deep)
        with mock.patch.object(dr.json, "loads", side_effect=RecursionError("depth")):
            with self.assertRaises(dr.DistillRecipeError) as ctx:
                dr.loads_strict_json('{"ok": 1}')
            self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_JSON)
        with self.assertRaises(dr.DistillRecipeError):
            dr.loads_strict_json('\ufeff{"a": 1}')
        with self.assertRaises(dr.DistillRecipeError):
            dr.loads_strict_json(b'\xef\xbb\xbf{"a": 1}')

    def test_dumps_strict_json_disallows_nan_and_inf(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(dr.DistillRecipeError):
                    dr.dumps_strict_json({"v": bad})


class TestCliAndSourceHygiene(unittest.TestCase):
    def test_cli_recipe_eval_merge_json_roundtrips(self) -> None:
        rc, out, err = _run_cli([
            "recipe",
            "--family", "drafter_dspark",
            "--teacher-id", "teacher-8b",
            "--student-id", "dspark-1b",
            "--teacher-params-b", "8",
            "--student-params-b", "1",
            "--vram-gib", "48",
            "--json",
        ])
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(err, "")
        parsed = json.loads(out)
        self.assertEqual(parsed["schema"], dr.SCHEMA)
        self.assertEqual(parsed["family"], "drafter_dspark")

        with tempfile.TemporaryDirectory() as tmp:
            eval_path = os.path.join(os.path.realpath(tmp), "eval.json")
            Path(eval_path).write_text(
                json.dumps({
                    "teacher_top_probs": [0.6, 0.3],
                    "student_top_probs": [0.6, 0.3],
                    "teacher_ppl": 10.0,
                    "student_ppl": 10.1,
                }),
                encoding="utf-8",
            )
            rc, out, err = _run_cli(["eval", "--input", eval_path, "--json"])
            self.assertEqual(rc, 0, msg=err)
            self.assertEqual(json.loads(out)["verdict"], "PASS")

            recipe_path = os.path.join(os.path.realpath(tmp), "recipe.json")
            Path(recipe_path).write_text(
                json.dumps({
                    "family": "drafter_lilicorr",
                    "teacher_id": "t",
                    "student_id": "s",
                    "teacher_params_b": 7.0,
                    "student_params_b": 1.0,
                    "vram_gib": 32.0,
                }),
                encoding="utf-8",
            )
            rc, out, err = _run_cli(["recipe", "--input", recipe_path, "--json"])
            self.assertEqual(rc, 0, msg=err)
            self.assertEqual(json.loads(out)["family"], "drafter_lilicorr")

        rc, out, err = _run_cli([
            "merge",
            "--base-gguf", "base.gguf",
            "--lora-path", "lora.gguf",
            "--out-gguf", "merged.gguf",
            "--scale", "0.75",
            "--json",
        ])
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(json.loads(out)["scale"], 0.75)

    def test_cli_text_outputs_succeed(self) -> None:
        rc1, out1, _ = _run_cli([
            "recipe", "--family", "logit_kd", "--teacher-id", "t", "--student-id", "s",
            "--teacher-params-b", "4", "--student-params-b", "1", "--vram-gib", "32",
        ])
        self.assertEqual(rc1, 0)
        self.assertIn("family=logit_kd", out1)

        rc2, out2, _ = _run_cli([
            "merge", "--base-gguf", "a.gguf", "--lora-path", "b.gguf", "--out-gguf", "c.gguf",
        ])
        self.assertEqual(rc2, 0)
        self.assertIn("out_gguf=c.gguf", out2)

    def test_cli_errors_exit_2_with_single_line_error_prefix(self) -> None:
        cases = (
            ["recipe", "--unknown-flag"],
            [
                "recipe", "--family", "logit_kd", "--teacher-id", "t", "--student-id", "s",
                "--teacher-params-b", "70", "--student-params-b", "32", "--vram-gib", "4", "--json",
            ],
            ["merge", "--base-gguf", "a.gguf", "--lora-path", "b.gguf", "--out-gguf", "a.gguf"],
            ["merge", "--base-gguf", "../a.gguf", "--lora-path", "b.gguf", "--out-gguf", "c.gguf"],
            ["merge", "--base-gguf", "m.Q4_K_M.gguf", "--lora-path", "l.bin", "--out-gguf", "m.gguf"],
            ["merge", "--base-gguf", "b.gguf", "--lora-path", "m.Q4_K_M.gguf", "--out-gguf", "m.gguf"],
            ["merge", "--base-gguf", "b.gguf", "--lora-path", "l.bin", "--out-gguf", "/tmp/x/."],
            [
                "recipe", "--family", "logit_kd", "--teacher-id", "t", "--student-id", "s",
                "--teacher-params-b", "8", "--student-params-b", "5e-324", "--vram-gib", "32", "--json",
            ],
        )
        for argv in cases:
            with self.subTest(argv=argv):
                rc, _, err = _run_cli(argv)
                self.assertEqual(rc, 2)
                self.assertTrue(err.startswith("ERROR: "), msg=f"unexpected stderr: {err!r}")
                self.assertEqual(len(err.strip().splitlines()), 1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_real = os.path.realpath(tmp)
            dup_path = os.path.join(tmp_real, "dup.json")
            Path(dup_path).write_text('{"a": 1, "a": 2}', encoding="utf-8")
            rc, _, err = _run_cli(["eval", "--input", dup_path, "--json"])
            self.assertEqual(rc, 2)
            self.assertTrue(err.startswith("ERROR: "))
            self.assertEqual(len(err.strip().splitlines()), 1)

            bom_path = os.path.join(tmp_real, "bom.json")
            Path(bom_path).write_bytes(b'\xef\xbb\xbf{"teacher_top_probs":[0.5],"student_top_probs":[0.5],"teacher_ppl":5,"student_ppl":5}')
            rc, _, err = _run_cli(["eval", "--input", bom_path, "--json"])
            self.assertEqual(rc, 2)
            self.assertTrue(err.startswith("ERROR: "))
            self.assertEqual(len(err.strip().splitlines()), 1)

            sym_path = os.path.join(tmp, "sym.json")
            os.symlink(dup_path, sym_path)
            rc, _, err = _run_cli(["eval", "--input", sym_path, "--json"])
            self.assertEqual(rc, 2)
            self.assertTrue(err.startswith("ERROR: "))
            self.assertEqual(len(err.strip().splitlines()), 1)

    def test_files_are_strictly_ascii_and_library_is_clean(self) -> None:
        lib_path = TOOLS_DIR / "distill_recipes.py"
        test_path = TOOLS_DIR / "tests" / "test_distill_recipes.py"
        for p in (lib_path, test_path):
            raw = p.read_bytes()
            non_ascii = [b for b in raw if b > 127]
            self.assertEqual(non_ascii, [], msg=f"{p.name} contains non-ASCII bytes")

        lib_src = lib_path.read_text(encoding="ascii")
        self.assertNotIn("shell=True", lib_src)
        tree = ast.parse(lib_src, filename=str(lib_path))
        for node in ast.walk(tree):
            self.assertNotIsInstance(node, ast.Assert, msg="bare assert forbidden in library")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "subprocess")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "subprocess")


    def test_smol_playbook_options_and_fail_closed_validation(self) -> None:
        recipe = dr.build_distillation_recipe(
            "logit_kd",
            **_base_recipe_kwargs(
                lr_schedule="wsd_1sqrt",
                on_policy_ratio=0.5,
                think_mix_ratio=0.85,
                preference_loss="apo_zero",
                z_loss_weight=1e-4,
                exclude_embed_weight_decay=True,
            ),
        )
        hp = recipe["hyperparameters"]
        sched = hp["lr_schedule"]
        self.assertEqual(sched["name"], "wsd_1sqrt")
        self.assertEqual(sched["cooldown_shape"], "1-sqrt")
        self.assertTrue(sched["branchable_checkpoints"])
        self.assertAlmostEqual(
            sched["warmup_ratio"] + sched["stable_ratio"] + sched["decay_ratio"], 1.0, places=6
        )
        self.assertTrue(hp["exclude_embed_weight_decay"])
        self.assertAlmostEqual(hp["think_mix_ratio"], 0.85, places=6)
        self.assertAlmostEqual(recipe["loss"]["on_policy_ratio"], 0.5, places=6)
        self.assertEqual(recipe["loss"]["preference_loss"], "apo_zero")
        self.assertAlmostEqual(recipe["loss"]["z_loss_weight"], 1e-4, places=8)
        recs = " ".join(recipe["recommendations"])
        self.assertIn("On-policy KD", recs)
        self.assertIn("Dual-mode calibration mix", recs)
        self.assertIn("apo_zero", recs)
        self.assertIn("WSD schedule", recs)

        rc, out, err = _run_cli([
            "recipe", "--family", "drafter_dflash2",
            "--teacher-id", "qwen4", "--student-id", "dflash2",
            "--teacher-params-b", "35", "--student-params-b", "0.4", "--vram-gib", "48",
            "--lr-schedule", "wsd", "--on-policy-ratio", "0.25",
            "--think-mix-ratio", "0.15", "--preference-loss", "apo_down",
            "--z-loss-weight", "0.0001", "--json",
        ])
        self.assertEqual(rc, 0, err)
        parsed = json.loads(out)
        self.assertEqual(parsed["hyperparameters"]["lr_schedule"]["name"], "wsd")
        self.assertEqual(parsed["hyperparameters"]["lr_schedule"]["cooldown_shape"], "linear")
        self.assertEqual(parsed["loss"]["preference_loss"], "apo_down")

        for bad_kwargs in (
            {"lr_schedule": "step_bogus"},
            {"preference_loss": "simpo_bogus"},
            {"on_policy_ratio": 1.5},
            {"on_policy_ratio": -0.1},
            {"on_policy_ratio": True},
            {"think_mix_ratio": 1.1},
            {"think_mix_ratio": -0.01},
            {"z_loss_weight": -1e-4},
            {"exclude_embed_weight_decay": "yes"},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(dr.DistillRecipeError) as ctx:
                    dr.build_distillation_recipe("logit_kd", **_base_recipe_kwargs(**bad_kwargs))
                self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_INPUT)


class TestDepthLadderOpd(unittest.TestCase):
    def test_defaults_ladder_structure_and_strict_json(self) -> None:
        recipe = dr.build_distillation_recipe("depth_ladder_opd", **_base_recipe_kwargs())
        self.assertEqual(recipe["family"], "depth_ladder_opd")
        self.assertEqual(recipe["mode"], "self_teaching_opd")
        self.assertEqual(recipe["export_format"], "kloop")
        self.assertTrue(any(c["artifact_path"].endswith("adapter.kloop") for c in recipe["export_commands"]))

        dl = recipe["depth_ladder"]
        self.assertEqual(dl["k_max"], 4)
        self.assertEqual(dl["student_loop_counts"], [1, 2, 3])
        self.assertEqual(dl["teacher_loop_counts"], [2, 3, 4])
        self.assertFalse(dl["external_teacher_required"])
        self.assertFalse(dl["reward_model_required"])
        self.assertFalse(dl["tokenizer_alignment_required"])
        self.assertTrue(dl["freeze_top_k_anchor"])
        self.assertEqual(dl["prompt_mix"]["math_code_ratio"], 0.80)
        self.assertEqual(dl["prompt_mix"]["if_tool_schema_ratio"], 0.20)
        self.assertEqual(dl["prompt_mix"]["min_if_tool_schema_ratio"], 0.15)
        self.assertEqual(dl["k1_rank_override_ratio"], 0.10)
        self.assertEqual(dl["recommended_k1_rank_override_range"], [0.10, 0.15])
        self.assertIn("delta_t^(k)", dl["advantage_formula"])

        pairs = dl["pairs"]
        self.assertEqual(len(pairs), 3)
        self.assertEqual(pairs[0]["student_k"], 1)
        self.assertEqual(pairs[0]["teacher_k"], 2)
        self.assertEqual(pairs[0]["teacher_weights"], "live_student")
        self.assertTrue(pairs[0]["stop_gradient"])
        self.assertEqual(pairs[1]["student_k"], 2)
        self.assertEqual(pairs[1]["teacher_k"], 3)
        self.assertEqual(pairs[1]["teacher_weights"], "live_student")
        self.assertTrue(pairs[1]["stop_gradient"])
        self.assertEqual(pairs[2]["student_k"], 3)
        self.assertEqual(pairs[2]["teacher_k"], 4)
        self.assertEqual(pairs[2]["teacher_weights"], "frozen_top_k_anchor")
        self.assertTrue(pairs[2]["stop_gradient"])

        self.assertEqual(recipe["loss"]["on_policy_ratio"], 1.0)
        self.assertEqual(recipe["loss"]["teacher_signal"], "self_depth_token_logprob_delta")

        serialized = dr.dumps_strict_json(recipe)
        parsed = dr.loads_strict_json(serialized)
        self.assertEqual(parsed["depth_ladder"]["k_max"], 4)

    def test_frozen_top_k_anchor_enforcement_and_override(self) -> None:
        with self.assertRaises(dr.DistillRecipeError) as ctx:
            dr.build_distillation_recipe(
                "depth_ladder_opd",
                **_base_recipe_kwargs(freeze_top_k_anchor=False),
            )
        self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_INPUT)

        unfrozen = dr.build_distillation_recipe(
            "depth_ladder_opd",
            **_base_recipe_kwargs(
                freeze_top_k_anchor=False,
                allow_unfrozen_top_k_anchor=True,
            ),
        )
        self.assertFalse(unfrozen["depth_ladder"]["freeze_top_k_anchor"])
        self.assertTrue(unfrozen["depth_ladder"]["allow_unfrozen_top_k_anchor"])
        self.assertEqual(unfrozen["depth_ladder"]["pairs"][-1]["teacher_weights"], "live_student")
        self.assertTrue(any("unfrozen" in r.lower() for r in unfrozen["recommendations"]))

    def test_k_max_prompt_mix_and_nan_inf_fail_closed(self) -> None:
        bad_cases = (
            {"k_max": 1},
            {"k_max": 0},
            {"k_max": -2},
            {"k_max": 17},
            {"k_max": True},
            {"if_tool_schema_ratio": 0.14, "math_code_ratio": 0.86},
            {"if_tool_schema_ratio": 0.0, "math_code_ratio": 1.0},
            {"math_code_ratio": 0.70, "if_tool_schema_ratio": 0.20},
            {"math_code_ratio": 0.85, "if_tool_schema_ratio": 0.20},
            {"math_code_ratio": float("nan"), "if_tool_schema_ratio": 0.20},
            {"math_code_ratio": float("inf"), "if_tool_schema_ratio": 0.20},
            {"if_tool_schema_ratio": float("nan"), "math_code_ratio": 0.80},
            {"if_tool_schema_ratio": float("-inf"), "math_code_ratio": 0.80},
            {"k1_rank_override_ratio": -0.01},
            {"k1_rank_override_ratio": 1.01},
            {"k1_rank_override_ratio": float("nan")},
            {"k1_rank_override_ratio": float("inf")},
            {"k1_rank_override_ratio": True},
            {"freeze_top_k_anchor": "yes"},
            {"allow_unfrozen_top_k_anchor": 1},
            {"depth_ladder_full_param": "yes"},
        )
        for patch in bad_cases:
            with self.subTest(patch=patch):
                with self.assertRaises(dr.DistillRecipeError) as ctx:
                    dr.build_distillation_recipe(
                        "depth_ladder_opd",
                        **_base_recipe_kwargs(**patch),
                    )
                self.assertEqual(ctx.exception.code, dr.ERROR_INVALID_INPUT)

    def test_vram_accounting_lora_sharing_vs_full_param_anchor(self) -> None:
        lora_recipe = dr.build_distillation_recipe(
            "depth_ladder_opd",
            **_base_recipe_kwargs(student_params_b=1.5, vram_gib=64.0, depth_ladder_full_param=False),
        )
        vb_lora = lora_recipe["vram_budget"]
        self.assertTrue(vb_lora["anchor_shares_base_weights"])
        self.assertEqual(vb_lora["anchor_vram_gib"], 0.0)
        self.assertEqual(vb_lora["teacher_vram_gib"], 0.0)
        self.assertGreater(vb_lora["rollout_activations_gib"], 0.0)

        full_recipe = dr.build_distillation_recipe(
            "depth_ladder_opd",
            **_base_recipe_kwargs(student_params_b=1.5, vram_gib=64.0, depth_ladder_full_param=True),
        )
        vb_full = full_recipe["vram_budget"]
        self.assertFalse(vb_full["anchor_shares_base_weights"])
        self.assertGreater(vb_full["anchor_vram_gib"], 0.0)
        self.assertEqual(vb_full["teacher_vram_gib"], vb_full["anchor_vram_gib"])
        self.assertAlmostEqual(vb_full["anchor_vram_gib"], vb_full["student_vram_gib"], places=4)
        self.assertGreater(vb_full["rollout_activations_gib"], 0.0)
        self.assertGreater(vb_full["total_vram_gib"], vb_lora["total_vram_gib"])

        with self.assertRaises(dr.DistillRecipeError) as ctx:
            dr.build_distillation_recipe(
                "depth_ladder_opd",
                **_base_recipe_kwargs(student_params_b=32.0, vram_gib=4.0),
            )
        self.assertEqual(ctx.exception.code, dr.ERROR_INFEASIBLE_TRAINING_VRAM)

    def test_cli_depth_ladder_opd_json_and_error_cases(self) -> None:
        rc, out, err = _run_cli([
            "recipe",
            "--family", "depth_ladder_opd",
            "--teacher-id", "looped-4b",
            "--student-id", "looped-4b",
            "--teacher-params-b", "4",
            "--student-params-b", "4",
            "--vram-gib", "64",
            "--k-max", "5",
            "--math-code-ratio", "0.85",
            "--if-tool-schema-ratio", "0.15",
            "--k1-rank-override-ratio", "0.12",
            "--json",
        ])
        self.assertEqual(rc, 0, msg=err)
        parsed = dr.loads_strict_json(out)
        self.assertEqual(parsed["family"], "depth_ladder_opd")
        self.assertEqual(parsed["depth_ladder"]["k_max"], 5)
        self.assertEqual(parsed["depth_ladder"]["student_loop_counts"], [1, 2, 3, 4])
        self.assertEqual(parsed["depth_ladder"]["prompt_mix"]["if_tool_schema_ratio"], 0.15)
        self.assertEqual(parsed["depth_ladder"]["k1_rank_override_ratio"], 0.12)

        for bad_cli in (
            [
                "recipe", "--family", "depth_ladder_opd",
                "--teacher-id", "m", "--student-id", "m",
                "--teacher-params-b", "4", "--student-params-b", "4", "--vram-gib", "64",
                "--k-max", "1", "--json",
            ],
            [
                "recipe", "--family", "depth_ladder_opd",
                "--teacher-id", "m", "--student-id", "m",
                "--teacher-params-b", "4", "--student-params-b", "4", "--vram-gib", "64",
                "--math-code-ratio", "0.90", "--if-tool-schema-ratio", "0.10", "--json",
            ],
            [
                "recipe", "--family", "depth_ladder_opd",
                "--teacher-id", "m", "--student-id", "m",
                "--teacher-params-b", "4", "--student-params-b", "4", "--vram-gib", "64",
                "--unfreeze-top-k-anchor", "--json",
            ],
            [
                "recipe", "--family", "depth_ladder_opd",
                "--teacher-id", "m", "--student-id", "m",
                "--teacher-params-b", "4", "--student-params-b", "4", "--vram-gib", "64",
                "--k1-rank-override-ratio", "nan", "--json",
            ],
        ):
            with self.subTest(bad_cli=bad_cli):
                rc_bad, _, err_bad = _run_cli(bad_cli)
                self.assertEqual(rc_bad, 2)
                self.assertTrue(err_bad.startswith("ERROR: "), msg=err_bad)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(os.path.realpath(tmp), "dl.json")
            Path(cfg_path).write_text(
                json.dumps({
                    "family": "depth_ladder_opd",
                    "teacher_id": "m",
                    "student_id": "m",
                    "teacher_params_b": 4.0,
                    "student_params_b": 4.0,
                    "vram_gib": 96.0,
                    "k_max": 3,
                    "math_code_ratio": 0.8,
                    "if_tool_schema_ratio": 0.2,
                    "k1_rank_override_ratio": 0.14,
                    "depth_ladder_full_param": True,
                }),
                encoding="utf-8",
            )
            rc_in, out_in, err_in = _run_cli(["recipe", "--input", cfg_path, "--json"])
            self.assertEqual(rc_in, 0, msg=err_in)
            parsed_in = dr.loads_strict_json(out_in)
            self.assertEqual(parsed_in["depth_ladder"]["k_max"], 3)
            self.assertTrue(parsed_in["depth_ladder"]["full_parameter_training"])
            self.assertFalse(parsed_in["vram_budget"]["anchor_shares_base_weights"])

    def test_k1_rank_override_outside_recommended_window_adds_note(self) -> None:
        recipe = dr.build_distillation_recipe(
            "depth_ladder_opd",
            **_base_recipe_kwargs(k1_rank_override_ratio=0.25),
        )
        self.assertTrue(any("k1_rank_override_ratio" in r for r in recipe["recommendations"]))


if __name__ == "__main__":
    unittest.main()
