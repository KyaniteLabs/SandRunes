#!/usr/bin/env python3
"""
Unit and fail-closed regression tests for tools/sandrune/moe_placement.py
(MO-04 trace-driven expert placement planner).

Runs cleanly under both `python3` and `python3 -O` using pure Python stdlib.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import moe_placement as mop  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
MIB = 1024 * 1024


def _skewed_trace() -> dict[str, list[dict[str, object]]]:
    """4-layer trace: L0 hottest (skewed), L2 perfectly uniform, L3 cold."""
    return {
        "layers": [
            {"layer": 0, "expert_hits": {"0": 900, "1": 60, "2": 40}, "expert_bytes": 100 * MIB},
            {"layer": 1, "expert_hits": {"0": 450, "1": 250, "2": 100}, "expert_bytes": 100 * MIB},
            {"layer": 2, "expert_hits": {"0": 100, "1": 100, "2": 100}, "expert_bytes": 100 * MIB},
            {"layer": 3, "expert_hits": {"0": 10, "1": 5, "2": 5}, "expert_bytes": 100 * MIB},
        ]
    }


def _plan(trace: object, **kwargs: object) -> mop.PlacementPlan:
    params: dict[str, object] = {
        "vram_budget_bytes": 256 * MIB,
        "shared_non_moe_bytes": 32 * MIB,
    }
    params.update(kwargs)
    return mop.plan_from_trace(trace, **params)  # type: ignore[arg-type]


class TestMoEPlacementPlanning(unittest.TestCase):
    def test_skewed_trace_hot_on_gpu_cold_on_cpu(self) -> None:
        plan = _plan(_skewed_trace())
        self.assertEqual(plan.gpu_layers, (0, 1))
        self.assertEqual(plan.cpu_layers, (2, 3))
        self.assertEqual(plan.gpu_hits, 1800)
        self.assertEqual(plan.cpu_hits, 320)
        self.assertEqual(
            mop.offload_overrides(plan.cpu_layers),
            ["blk.2.ffn_.*_exps.=CPU", "blk.3.ffn_.*_exps.=CPU"],
        )

    def test_strict_vram_budget_invariant(self) -> None:
        for vram_mib, shared_mib in ((256, 32), (320, 0), (192, 16), (4096, 512), (137, 1)):
            plan = _plan(
                _skewed_trace(),
                vram_budget_bytes=vram_mib * MIB,
                shared_non_moe_bytes=shared_mib * MIB,
            )
            used = plan.shared_non_moe_bytes + plan.gpu_expert_bytes + plan.moe_cache_bytes
            self.assertLessEqual(used, plan.vram_budget_bytes)
            self.assertGreaterEqual(plan.gpu_expert_budget_bytes, plan.gpu_expert_bytes)
            self.assertEqual(
                plan.moe_cache_bytes, plan.moe_cache_mib * MIB, "moe cache must be MiB-aligned"
            )
            headroom = plan.vram_budget_bytes - plan.shared_non_moe_bytes - plan.gpu_expert_bytes
            self.assertGreaterEqual(headroom, 0)
            expected_cache_mib = (headroom // MIB) if plan.cpu_layers else 0
            self.assertEqual(plan.moe_cache_mib, expected_cache_mib)

    def test_full_fit_zero_offload(self) -> None:
        plan = _plan(
            _skewed_trace(),
            vram_budget_bytes=1024 * MIB,
            shared_non_moe_bytes=32 * MIB,
        )
        self.assertEqual(plan.cpu_layers, ())
        self.assertEqual(plan.gpu_layers, (0, 1, 2, 3))
        self.assertEqual(plan.gpu_expert_bytes, 400 * MIB)
        self.assertEqual(plan.moe_cache_mib, 0)
        self.assertEqual(plan.moe_cache_bytes, 0)
        self.assertEqual(mop.offload_overrides(plan.cpu_layers), [])
        self.assertNotIn("-ot", mop.build_cli_argv(plan))
        self.assertAlmostEqual(plan.gpu_hit_rate, 1.0)
        self.assertAlmostEqual(plan.moe_cache_cpu_share, 0.0)
        self.assertAlmostEqual(plan.predicted_speedup, 5.0, places=6)

    def test_ram_budget_infeasible_fails_closed(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            _plan(
                _skewed_trace(),
                vram_budget_bytes=256 * MIB,
                shared_non_moe_bytes=32 * MIB,
                ram_budget_bytes=64 * MIB,
            )
        self.assertIn("infeasible", str(ctx.exception))

    def test_ram_budget_feasible_passes(self) -> None:
        plan = _plan(
            _skewed_trace(),
            vram_budget_bytes=256 * MIB,
            shared_non_moe_bytes=32 * MIB,
            ram_budget_bytes=256 * MIB,
        )
        self.assertLessEqual(plan.cpu_expert_bytes, plan.ram_budget_bytes)
        self.assertEqual(plan.cpu_expert_bytes, 200 * MIB)


class TestMoEPlacementFailClosed(unittest.TestCase):
    def test_empty_trace_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _plan({"layers": []})
        with self.assertRaises(ValueError):
            _plan({})

    def test_duplicate_layer_rejected(self) -> None:
        trace = _skewed_trace()
        trace["layers"].append(dict(trace["layers"][1]))
        with self.assertRaises(ValueError) as ctx:
            _plan(trace)
        self.assertIn("duplicate layer index 1", str(ctx.exception))

    def test_negative_layer_rejected(self) -> None:
        trace = {"layers": [{"layer": -1, "expert_hits": {"0": 1}, "expert_bytes": MIB}]}
        with self.assertRaises(ValueError):
            _plan(trace)

    def test_negative_hits_rejected(self) -> None:
        trace = {"layers": [{"layer": 0, "expert_hits": {"0": -5}, "expert_bytes": MIB}]}
        with self.assertRaises(ValueError):
            _plan(trace)

    def test_shared_ge_vram_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _plan(_skewed_trace(), shared_non_moe_bytes=256 * MIB)
        with self.assertRaises(ValueError):
            _plan(_skewed_trace(), shared_non_moe_bytes=300 * MIB)

    def test_nonpositive_budgets_and_bandwidths_rejected(self) -> None:
        for kwargs in (
            {"vram_budget_bytes": 0},
            {"vram_budget_bytes": -1},
            {"ram_budget_bytes": 0},
            {"ram_budget_bytes": -8 * MIB},
            {"gpu_bw_gbps": 0.0},
            {"gpu_bw_gbps": -200.0},
            {"cpu_bw_gbps": 0.0},
            {"cpu_bw_gbps": -40.0},
        ):
            with self.assertRaises(ValueError, msg=f"kwargs={kwargs!r}"):
                _plan(_skewed_trace(), **kwargs)

    def test_nan_inf_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _plan(_skewed_trace(), gpu_bw_gbps=float("nan"))
        with self.assertRaises(ValueError):
            _plan(_skewed_trace(), cpu_bw_gbps=float("inf"))
        trace = {"layers": [{"layer": 0, "expert_hits": {"0": float("nan")}, "expert_bytes": MIB}]}
        with self.assertRaises(ValueError):
            _plan(trace)

    def test_bool_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _plan(_skewed_trace(), vram_budget_bytes=True)
        with self.assertRaises(ValueError):
            _plan(_skewed_trace(), ram_budget_bytes=False)
        trace = {"layers": [{"layer": 0, "expert_hits": {"0": True}, "expert_bytes": MIB}]}
        with self.assertRaises(ValueError):
            _plan(trace)

    def test_zero_expert_bytes_rejected(self) -> None:
        trace = {"layers": [{"layer": 0, "expert_hits": {"0": 5}, "expert_bytes": 0}]}
        with self.assertRaises(ValueError):
            _plan(trace)

    def test_huge_int_overflow_rejected(self) -> None:
        huge_weight_trace = {
            "layers": [
                {"layer": 0, "expert_hits": {"0": 10**200}, "expert_bytes": 10**200}
            ]
        }
        with self.assertRaises(ValueError):
            _plan(huge_weight_trace)

        huge_bytes_trace = {
            "layers": [
                {"layer": 0, "expert_hits": {"0": 1}, "expert_bytes": 10**309}
            ]
        }
        with self.assertRaises(ValueError):
            _plan(huge_bytes_trace)

    def test_empty_and_control_char_expert_keys_rejected(self) -> None:
        for bad_key in ("", "   ", "0\x00", "0\n1", "0\r", "0\t", "0\x7f", "\x1b[31m"):
            with self.subTest(bad_key=bad_key):
                trace = {"layers": [{"layer": 0, "expert_hits": {bad_key: 5}, "expert_bytes": MIB}]}
                with self.assertRaises(ValueError):
                    _plan(trace)


class TestMoEPlacementEstimates(unittest.TestCase):
    def test_speedup_gt_uniform_on_skewed_trace(self) -> None:
        plan = _plan(_skewed_trace())
        self.assertGreater(plan.predicted_speedup, 1.0)
        self.assertAlmostEqual(plan.predicted_speedup, 2120.0 / 680.0, places=6)
        self.assertGreater(plan.gpu_hit_rate, plan.moe_cache_cpu_share)
        self.assertLess(plan.placed_time_ms, plan.uniform_offload_time_ms)

    def test_deterministic_tie_breaking(self) -> None:
        # L2 and L7 have identical density; only one fits, lower index wins.
        trace = {
            "layers": [
                {"layer": 7, "expert_hits": {"0": 50}, "expert_bytes": 50 * MIB},
                {"layer": 2, "expert_hits": {"0": 50}, "expert_bytes": 50 * MIB},
            ]
        }
        plan_a = _plan(trace, vram_budget_bytes=64 * MIB, shared_non_moe_bytes=8 * MIB)
        plan_b = _plan(trace, vram_budget_bytes=64 * MIB, shared_non_moe_bytes=8 * MIB)
        self.assertEqual(plan_a.gpu_layers, (2,))
        self.assertEqual(plan_a.cpu_layers, (7,))
        self.assertEqual(mop.plan_to_dict(plan_a), mop.plan_to_dict(plan_b))
        self.assertEqual(
            json.dumps(mop.plan_to_dict(plan_a), sort_keys=True),
            json.dumps(mop.plan_to_dict(plan_b), sort_keys=True),
        )

    def test_gini_and_density_stats(self) -> None:
        plan = _plan(_skewed_trace())
        stats = {s.layer: s for s in plan.layer_stats}
        self.assertEqual([s.layer for s in plan.layer_stats], [0, 1, 2, 3])
        # Perfectly uniform layer has gini 0.0.
        self.assertAlmostEqual(stats[2].gini, 0.0)
        self.assertAlmostEqual(stats[2].top_expert_share, 1.0 / 3.0)
        # Heavily skewed layer: gini well above uniform, one dominant expert.
        self.assertGreater(stats[0].gini, 0.5)
        self.assertAlmostEqual(stats[0].top_expert_share, 0.9)
        self.assertAlmostEqual(stats[0].density, 1000.0 / (100 * MIB))
        # Zero-hit layer would have zero density; verify density ordering holds.
        self.assertGreater(stats[0].density, stats[1].density)
        self.assertGreater(stats[1].density, stats[3].density)

    def test_moe_cache_cpu_share_matches_offloaded_demand(self) -> None:
        plan = _plan(_skewed_trace())
        self.assertAlmostEqual(plan.moe_cache_cpu_share, 320.0 / 2120.0)
        self.assertAlmostEqual(plan.gpu_hit_rate + plan.moe_cache_cpu_share, 1.0)
        self.assertGreater(plan.moe_cache_mib, 0)
        self.assertEqual(plan.moe_cache_bytes, 24 * MIB)

    def test_plan_document_deterministic_json(self) -> None:
        plan = _plan(_skewed_trace())
        doc = mop.plan_to_dict(plan)
        self.assertEqual(doc["schema"], mop.SCHEMA)
        self.assertEqual(
            json.dumps(doc, sort_keys=True), json.dumps(mop.plan_to_dict(plan), sort_keys=True)
        )
        self.assertEqual(doc["cli_flags"]["moe_cache_mib"], plan.moe_cache_mib)
        self.assertEqual(len(doc["layers"]), 4)


class TestMoEPlacementCLI(unittest.TestCase):
    def test_cli_json_subprocess_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "trace.json"
            trace_path.write_text(json.dumps(_skewed_trace()), encoding="ascii")
            proc = subprocess.run(
                [
                    sys.executable, "-m", "tools.sandrune.moe_placement",
                    "--trace", str(trace_path),
                    "--vram-gib", str(256 * MIB / mop.GIB_BYTES),
                    "--shared-gib", str(32 * MIB / mop.GIB_BYTES),
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertEqual(doc["schema"], mop.SCHEMA)
        self.assertEqual(doc["placement"]["gpu_layers"], [0, 1])
        self.assertEqual(doc["placement"]["cpu_layers"], [2, 3])
        self.assertEqual(doc["cli_flags"]["moe_cache_mib"], 24)
        self.assertIn("blk.2.ffn_.*_exps.=CPU", doc["cli_flags"]["argv"])
        self.assertGreater(doc["estimate"]["predicted_speedup_vs_uniform_cmoe"], 1.0)

    def test_cli_fail_closed_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "bad.json"
            trace_path.write_text(json.dumps({"layers": []}), encoding="ascii")
            proc = subprocess.run(
                [
                    sys.executable, "-m", "tools.sandrune.moe_placement",
                    "--trace", str(trace_path),
                    "--vram-gib", "16",
                    "--shared-gib", "1",
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ERROR", proc.stderr)
        self.assertNotIn("ERROR", proc.stdout)

    def test_cli_vram_gib_overflow_exits_2_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "trace.json"
            trace_path.write_text(json.dumps(_skewed_trace()), encoding="ascii")
            proc = subprocess.run(
                [
                    sys.executable, "-m", "tools.sandrune.moe_placement",
                    "--trace", str(trace_path),
                    "--vram-gib", "1e305",
                    "--shared-gib", "1",
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("ERROR", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
