#!/usr/bin/env python3
"""Unit tests for Dory 2.0 open loops (items 6, 7, and 8)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
import distill_recipes as dr  # noqa: E402
import quant_planner as qp  # noqa: E402


class TestDory2OpenLoops(unittest.TestCase):
    def test_loop_moe_route_replay_wiring_ascii(self) -> None:
        hdr = _ts.REPO_ROOT / "src/models/kloop_moe_route_replay.hpp"
        self.assertTrue(hdr.is_file(), "kloop_moe_route_replay.hpp missing")
        hdr_txt = hdr.read_text(encoding="utf-8")
        hdr_txt.encode("ascii")
        self.assertTrue("SANDRUNE_LOOP_MOE_ROUTE_REPLAY" in hdr_txt and "MINICPM5_LOOP_REPULSION_BETA > 0" in hdr_txt)
        mcpm = (_ts.REPO_ROOT / "src/models/minicpm5-moe.cpp").read_text(encoding="utf-8")
        self.assertTrue('#include "kloop_moe_route_replay.hpp"' in mcpm and "SANDRUNE_LOOP_MOE_ROUTE_REPLAY: external route replay env is forbidden with .kloop v3" in mcpm and "ffn_moe_logits_replayed" in mcpm)
        lfm2 = (_ts.REPO_ROOT / "src/models/lfm2.cpp").read_text(encoding="utf-8")
        self.assertTrue('#include "kloop_moe_route_replay.hpp"' in lfm2 and "ffn_moe_logits_replayed" in lfm2)
        self.assertIn("`SANDRUNE_LOOP_MOE_ROUTE_REPLAY`", (_ts.REPO_ROOT / "docs/sandrune/ENV-VARS.md").read_text(encoding="utf-8"))
        cli = (_ts.SANDRUNE_DIR / "sandrune").read_text(encoding="utf-8")
        self.assertTrue('"SANDRUNE_LOOP_MOE_ROUTE_REPLAY"' in cli and "--loop-moe-route-replay" in cli)

    def test_quant_planner_multiloop_and_calib_schedule(self) -> None:
        for name in ("blk.0.loop_cond.proj.weight", "blk.0.c_gamma.weight", "blk.0.c_beta.weight", "blk.0.c_gate.weight", "blk.0.exit_gate.weight", "blk.0.adaln_proj.weight"):
            self.assertEqual(qp.classify_tensor(name), "loop_cond")
        self.assertTrue(qp.classify_tensor("blk.0.attn_norm.weight") == "norm" and qp.CLASS_FLOOR["loop_cond"] == "iq2_xs" and qp.CLASS_PRIOR["loop_cond"] < qp.CLASS_PRIOR["ffn"])

        tight = qp.plan_quant({"schema": qp.QUANT_PLANNER_SCHEMA, "quality_track": "cross_vendor", "device": None, "budget": {"target_bpw": 5.5},
                               "tensors": [{"name": "blk.0.attn_norm.weight", "shape": [256], "dtype": "f16"}, {"name": "blk.0.ffn_gate.weight", "shape": [1024, 512], "dtype": "f16"}, {"name": "blk.0.loop_cond.weight", "shape": [1024, 512], "dtype": "f16"}]})
        bt = {t["name"]: t for t in tight["tensors"]}
        self.assertTrue(bt["blk.0.attn_norm.weight"]["to"] == "f16" and qp.DTYPE_BPW[bt["blk.0.loop_cond.weight"]["to"]] < qp.DTYPE_BPW[bt["blk.0.ffn_gate.weight"]["to"]])

        spec = {"schema": qp.QUANT_PLANNER_SCHEMA, "quality_track": "cross_vendor", "device": None, "budget": {"target_bpw": 6.0},
                "sensitivity": {"format": "imatrix", "loop_k_max": 4, "per_loop_entries": {str(k): {"blk.0.ffn_gate.weight": float(k), "blk.0.ffn_up.weight": 0.2} for k in range(1, 5)}},
                "tensors": [{"name": "blk.0.ffn_gate.weight", "shape": [512, 256], "dtype": "f16"}, {"name": "blk.0.ffn_up.weight", "shape": [512, 256], "dtype": "f16"}]}
        bs = {t["name"]: t for t in qp.plan_quant(spec)["tensors"]}
        self.assertAlmostEqual(bs["blk.0.ffn_gate.weight"]["sensitivity"], 2.5, places=6)
        self.assertAlmostEqual(bs["blk.0.ffn_up.weight"]["sensitivity"], 0.2, places=6)
        b1, b2 = json.loads(json.dumps(spec)), json.loads(json.dumps(spec))
        del b1["sensitivity"]["per_loop_entries"]["3"]
        del b2["sensitivity"]["per_loop_entries"]["2"]["blk.0.ffn_up.weight"]
        for bad in (b1, b2):
            with self.assertRaises(qp.QuantPlanError):
                qp.plan_quant(bad)

        sched = qp.build_multiloop_calibration_schedule(k_max=4, total_windows=576, seq_len=1024)
        self.assertTrue(sched["windows_per_loop"] == 144 and len(sched["loops"]) == 4 and all((r["general_text"], r["chat"], r["on_policy_replies"], r["tokens"]) == (48, 48, 48, 144 * 1024) for r in sched["loops"]))
        with self.assertRaises(qp.QuantPlanError):
            qp.build_multiloop_calibration_schedule(k_max=4, total_windows=575, seq_len=1024)
        with self.assertRaises(qp.QuantPlanError):
            qp.build_multiloop_calibration_schedule(general_ratio=0.5, chat_ratio=0.5, on_policy_ratio=0.5)
        with tempfile.TemporaryDirectory() as td:
            tdr = Path(td).resolve()
            sp, outp = tdr / "spec.json", tdr / "out.json"
            sp.write_text(json.dumps({"schema": qp.QUANT_PLANNER_SCHEMA, "quality_track": "cross_vendor", "device": None, "budget": {"target_bpw": 6.0}, "tensors": [{"name": "blk.0.ffn_gate.weight", "shape": [256, 256], "dtype": "f16"}]}), encoding="utf-8")
            self.assertEqual(qp.main(["--spec", str(sp), "--multiloop-calib-k", "4", "--out", str(outp)]), 0)
            self.assertEqual(json.loads(outp.read_text(encoding="utf-8"))["calibration_schedule"]["windows_per_loop"], 144)

    def test_distill_k1_override_and_grpo_routing(self) -> None:
        lt = dr.build_distillation_recipe("kloop_adapter", teacher_id="teacher-a", student_id="student-a", teacher_params_b=4.0, student_params_b=4.0, vram_gib=24.0, k_max=4, k1_rank_override_ratio=0.12)["loop_training"]
        self.assertEqual((lt["k_max"], lt["recommended_k1_rank_override_range"], lt["within_step_k1_mixing"]["enabled"], lt["within_step_k1_mixing"]["synchronized_step_time_multiplier"]), (4, [0.10, 0.15], True, 1.0))
        self.assertAlmostEqual(lt["k1_rank_override_ratio"], 0.12, places=6)

        prompts = [
            {"id": "zero", "mean_k1_reward": 0.0}, {"id": "perfect", "mean_k1_reward": 1.0},
            {"id": "p1", "mean_k1_reward": 0.90}, {"id": "p2", "mean_k1_reward": 0.85}, {"id": "p3", "mean_k1_reward": 0.75},
            {"id": "p4", "mean_k1_reward": 0.60}, {"id": "p5", "mean_k1_reward": 0.40}, {"id": "p6", "mean_k1_reward": 0.20},
            {"id": "p7", "mean_k1_reward": 0.10, "reward_uncertainty": 0.95},
        ]
        res = dr.plan_grpo_loop_routing(prompts)
        self.assertEqual((res["filtered_zero_reward_ids"], res["filtered_perfect_reward_ids"], res["retained_count"], res["bucket_counts"], res["rlvr_hyperparameters"]["tis_clip_range"], res["rlvr_hyperparameters"]["max_prob_divergence_ratio"]),
                         (["zero"], ["perfect"], 7, {"1": 4, "2": 1, "3": 1, "4": 1}, [0.2, 5.0], 2.0))
        with self.assertRaises(dr.DistillRecipeError):
            dr.plan_grpo_loop_routing([{"id": "bad", "mean_k1_reward": float("nan")}])
        with self.assertRaises(dr.DistillRecipeError):
            dr.plan_grpo_loop_routing(prompts, q_weight=0.5, u_weight=0.8)
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td).resolve() / "prompts.json"
            inp.write_text(json.dumps({"prompts": prompts}), encoding="utf-8")
            self.assertEqual(dr.main(["grpo-route", "--input", str(inp), "--json"]), 0)


if __name__ == "__main__":
    unittest.main()
