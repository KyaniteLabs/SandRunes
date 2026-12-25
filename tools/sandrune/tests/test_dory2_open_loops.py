#!/usr/bin/env python3
"""Unit tests for Dory 2.0 open loops (items 6, 7, and 8)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import distill_recipes as dr  # noqa: E402
import quant_planner as qp  # noqa: E402


class TestLoopMoeRouteReplayWiring(unittest.TestCase):
    def test_header_and_model_guards_exist_and_are_ascii(self) -> None:
        hdr = REPO_ROOT / "src/models/kloop_moe_route_replay.hpp"
        self.assertTrue(hdr.is_file(), "kloop_moe_route_replay.hpp missing")
        hdr_txt = hdr.read_text(encoding="utf-8")
        hdr_txt.encode("ascii")
        self.assertIn("SANDRUNE_LOOP_MOE_ROUTE_REPLAY", hdr_txt)
        self.assertIn("MINICPM5_LOOP_REPULSION_BETA > 0", hdr_txt)

        mcpm_txt = (REPO_ROOT / "src/models/minicpm5-moe.cpp").read_text(encoding="utf-8")
        self.assertIn('#include "kloop_moe_route_replay.hpp"', mcpm_txt)
        self.assertIn("SANDRUNE_LOOP_MOE_ROUTE_REPLAY: external route replay env is forbidden with .kloop v3", mcpm_txt)
        self.assertIn("ffn_moe_logits_replayed", mcpm_txt)

        lfm2_txt = (REPO_ROOT / "src/models/lfm2.cpp").read_text(encoding="utf-8")
        self.assertIn('#include "kloop_moe_route_replay.hpp"', lfm2_txt)
        self.assertIn("ffn_moe_logits_replayed", lfm2_txt)

        env_doc = (REPO_ROOT / "docs/sandrune/ENV-VARS.md").read_text(encoding="utf-8")
        self.assertIn("`SANDRUNE_LOOP_MOE_ROUTE_REPLAY`", env_doc)

        cli_txt = (REPO_ROOT / "tools/sandrune/sandrune").read_text(encoding="utf-8")
        self.assertIn('"SANDRUNE_LOOP_MOE_ROUTE_REPLAY"', cli_txt)
        self.assertIn("--loop-moe-route-replay", cli_txt)


class TestQuantPlannerMultiloop(unittest.TestCase):
    def test_loop_cond_classification_and_norm_protection(self) -> None:
        self.assertEqual(qp.classify_tensor("blk.0.loop_cond.proj.weight"), "loop_cond")
        self.assertEqual(qp.classify_tensor("blk.0.c_gamma.weight"), "loop_cond")
        self.assertEqual(qp.classify_tensor("blk.0.c_beta.weight"), "loop_cond")
        self.assertEqual(qp.classify_tensor("blk.0.c_gate.weight"), "loop_cond")
        self.assertEqual(qp.classify_tensor("blk.0.exit_gate.weight"), "loop_cond")
        self.assertEqual(qp.classify_tensor("blk.0.adaln_proj.weight"), "loop_cond")
        # Norm tensors must stay f16 protected even if related to loop blocks.
        self.assertEqual(qp.classify_tensor("blk.0.attn_norm.weight"), "norm")
        self.assertEqual(qp.CLASS_FLOOR["loop_cond"], "iq2_xs")
        self.assertLess(qp.CLASS_PRIOR["loop_cond"], qp.CLASS_PRIOR["ffn"])

    def test_tight_budget_allocates_fewer_bits_to_loop_cond_than_shared_ffn(self) -> None:
        spec = {
            "schema": qp.QUANT_PLANNER_SCHEMA,
            "quality_track": "cross_vendor",
            "device": None,
            "budget": {"target_bpw": 5.5},
            "tensors": [
                {"name": "blk.0.attn_norm.weight", "shape": [256], "dtype": "f16"},
                {"name": "blk.0.ffn_gate.weight", "shape": [1024, 512], "dtype": "f16"},
                {"name": "blk.0.loop_cond.weight", "shape": [1024, 512], "dtype": "f16"},
            ],
        }
        receipt = qp.plan_quant(spec)
        by_name = {t["name"]: t for t in receipt["tensors"]}
        self.assertEqual(by_name["blk.0.attn_norm.weight"]["to"], "f16")
        self.assertLess(
            qp.DTYPE_BPW[by_name["blk.0.loop_cond.weight"]["to"]],
            qp.DTYPE_BPW[by_name["blk.0.ffn_gate.weight"]["to"]],
        )

    def test_per_loop_entries_averaged_evenly_and_validation(self) -> None:
        spec = {
            "schema": qp.QUANT_PLANNER_SCHEMA,
            "quality_track": "cross_vendor",
            "device": None,
            "budget": {"target_bpw": 6.0},
            "sensitivity": {
                "format": "imatrix",
                "loop_k_max": 4,
                "per_loop_entries": {
                    "1": {"blk.0.ffn_gate.weight": 1.0, "blk.0.ffn_up.weight": 0.2},
                    "2": {"blk.0.ffn_gate.weight": 2.0, "blk.0.ffn_up.weight": 0.2},
                    "3": {"blk.0.ffn_gate.weight": 3.0, "blk.0.ffn_up.weight": 0.2},
                    "4": {"blk.0.ffn_gate.weight": 4.0, "blk.0.ffn_up.weight": 0.2},
                },
            },
            "tensors": [
                {"name": "blk.0.ffn_gate.weight", "shape": [512, 256], "dtype": "f16"},
                {"name": "blk.0.ffn_up.weight", "shape": [512, 256], "dtype": "f16"},
            ],
        }
        receipt = qp.plan_quant(spec)
        by_name = {t["name"]: t for t in receipt["tensors"]}
        self.assertAlmostEqual(by_name["blk.0.ffn_gate.weight"]["sensitivity"], 2.5, places=6)
        self.assertAlmostEqual(by_name["blk.0.ffn_up.weight"]["sensitivity"], 0.2, places=6)

        bad_missing_loop = json.loads(json.dumps(spec))
        del bad_missing_loop["sensitivity"]["per_loop_entries"]["3"]
        with self.assertRaises(qp.QuantPlanError):
            qp.plan_quant(bad_missing_loop)

        bad_mismatch = json.loads(json.dumps(spec))
        del bad_mismatch["sensitivity"]["per_loop_entries"]["2"]["blk.0.ffn_up.weight"]
        with self.assertRaises(qp.QuantPlanError):
            qp.plan_quant(bad_mismatch)

    def test_multiloop_calibration_schedule_and_cli(self) -> None:
        sched = qp.build_multiloop_calibration_schedule(k_max=4, total_windows=576, seq_len=1024)
        self.assertEqual(sched["windows_per_loop"], 144)
        self.assertEqual(len(sched["loops"]), 4)
        for row in sched["loops"]:
            self.assertEqual(row["general_text"], 48)
            self.assertEqual(row["chat"], 48)
            self.assertEqual(row["on_policy_replies"], 48)
            self.assertEqual(row["tokens"], 144 * 1024)

        with self.assertRaises(qp.QuantPlanError):
            qp.build_multiloop_calibration_schedule(k_max=4, total_windows=575, seq_len=1024)
        with self.assertRaises(qp.QuantPlanError):
            qp.build_multiloop_calibration_schedule(general_ratio=0.5, chat_ratio=0.5, on_policy_ratio=0.5)

        spec = {
            "schema": qp.QUANT_PLANNER_SCHEMA,
            "quality_track": "cross_vendor",
            "device": None,
            "budget": {"target_bpw": 6.0},
            "tensors": [{"name": "blk.0.ffn_gate.weight", "shape": [256, 256], "dtype": "f16"}],
        }
        with tempfile.TemporaryDirectory() as td:
            td_r = Path(td).resolve()
            sp = td_r / "spec.json"
            outp = td_r / "out.json"
            sp.write_text(json.dumps(spec), encoding="utf-8")
            rc = qp.main(["--spec", str(sp), "--multiloop-calib-k", "4", "--out", str(outp)])
            self.assertEqual(rc, 0)
            written = json.loads(outp.read_text(encoding="utf-8"))
            self.assertEqual(written["calibration_schedule"]["windows_per_loop"], 144)


class TestDistillRecipesGrpoAndK1Override(unittest.TestCase):
    def test_kloop_adapter_includes_within_step_k1_mixing(self) -> None:
        recipe = dr.build_distillation_recipe(
            "kloop_adapter",
            teacher_id="teacher-a",
            student_id="student-a",
            teacher_params_b=4.0,
            student_params_b=4.0,
            vram_gib=24.0,
            k_max=4,
            k1_rank_override_ratio=0.12,
        )
        lt = recipe["loop_training"]
        self.assertEqual(lt["k_max"], 4)
        self.assertAlmostEqual(lt["k1_rank_override_ratio"], 0.12, places=6)
        self.assertEqual(lt["recommended_k1_rank_override_range"], [0.10, 0.15])
        self.assertTrue(lt["within_step_k1_mixing"]["enabled"])
        self.assertEqual(lt["within_step_k1_mixing"]["synchronized_step_time_multiplier"], 1.0)

    def test_grpo_loop_routing_filters_and_buckets_4111(self) -> None:
        prompts = [
            {"id": "zero", "mean_k1_reward": 0.0},
            {"id": "perfect", "mean_k1_reward": 1.0},
            {"id": "p1", "mean_k1_reward": 0.90},
            {"id": "p2", "mean_k1_reward": 0.85},
            {"id": "p3", "mean_k1_reward": 0.75},
            {"id": "p4", "mean_k1_reward": 0.60},
            {"id": "p5", "mean_k1_reward": 0.40},
            {"id": "p6", "mean_k1_reward": 0.20},
            {"id": "p7", "mean_k1_reward": 0.10, "reward_uncertainty": 0.95},
        ]
        res = dr.plan_grpo_loop_routing(prompts)
        self.assertEqual(res["filtered_zero_reward_ids"], ["zero"])
        self.assertEqual(res["filtered_perfect_reward_ids"], ["perfect"])
        self.assertEqual(res["retained_count"], 7)
        self.assertEqual(res["bucket_counts"], {"1": 4, "2": 1, "3": 1, "4": 1})
        self.assertEqual(res["rlvr_hyperparameters"]["tis_clip_range"], [0.2, 5.0])
        self.assertEqual(res["rlvr_hyperparameters"]["max_prob_divergence_ratio"], 2.0)

        with self.assertRaises(dr.DistillRecipeError):
            dr.plan_grpo_loop_routing([{"id": "bad", "mean_k1_reward": float("nan")}])
        with self.assertRaises(dr.DistillRecipeError):
            dr.plan_grpo_loop_routing(prompts, q_weight=0.5, u_weight=0.8)

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td).resolve() / "prompts.json"
            inp.write_text(json.dumps({"prompts": prompts}), encoding="utf-8")
            rc = dr.main(["grpo-route", "--input", str(inp), "--json"])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
