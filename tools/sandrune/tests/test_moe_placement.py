#!/usr/bin/env python3
"""Unit and fail-closed regression tests for tools/sandrune/moe_placement.py (MO-04)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

sys.path.insert(0, str(_ts.SANDRUNE_DIR))
import moe_placement as mop  # noqa: E402

MIB = 1024 * 1024


def _skewed_trace() -> dict[str, list[dict[str, object]]]:
    return {"layers": [
        {"layer": 0, "expert_hits": {"0": 900, "1": 60, "2": 40}, "expert_bytes": 100 * MIB},
        {"layer": 1, "expert_hits": {"0": 450, "1": 250, "2": 100}, "expert_bytes": 100 * MIB},
        {"layer": 2, "expert_hits": {"0": 100, "1": 100, "2": 100}, "expert_bytes": 100 * MIB},
        {"layer": 3, "expert_hits": {"0": 10, "1": 5, "2": 5}, "expert_bytes": 100 * MIB},
    ]}


def _plan(trace: object, **kw: object) -> mop.PlacementPlan:
    return mop.plan_from_trace(trace, **{"vram_budget_bytes": 256 * MIB, "shared_non_moe_bytes": 32 * MIB, **kw})  # type: ignore[arg-type]


def _cli(trace_obj: object, vram_gib: str, shared_gib: str, *extra: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "trace.json"
        p.write_text(json.dumps(trace_obj), encoding="ascii")
        return subprocess.run([sys.executable, "-m", "tools.sandrune.moe_placement", "--trace", str(p), "--vram-gib", vram_gib, "--shared-gib", shared_gib, *extra, "--json"], cwd=str(_ts.REPO_ROOT), capture_output=True, text=True, timeout=120)


class TestMoEPlacement(unittest.TestCase):
    def test_planning_budgets_ties_stats_and_json(self) -> None:
        plan = _plan(_skewed_trace())
        self.assertEqual((plan.gpu_layers, plan.cpu_layers, plan.gpu_hits, plan.cpu_hits, mop.offload_overrides(plan.cpu_layers)), ((0, 1), (2, 3), 1800, 320, ["blk.2.ffn_.*_exps.=CPU", "blk.3.ffn_.*_exps.=CPU"]))
        self.assertTrue(plan.predicted_speedup > 1.0 and plan.gpu_hit_rate > plan.moe_cache_cpu_share and plan.placed_time_ms < plan.uniform_offload_time_ms and plan.moe_cache_mib > 0)
        self.assertAlmostEqual(plan.predicted_speedup, 2120.0 / 680.0, places=6)
        self.assertAlmostEqual(plan.moe_cache_cpu_share, 320.0 / 2120.0)
        self.assertAlmostEqual(plan.gpu_hit_rate + plan.moe_cache_cpu_share, 1.0)
        self.assertEqual(plan.moe_cache_bytes, 24 * MIB)

        for vram_mib, shared_mib in ((256, 32), (320, 0), (192, 16), (4096, 512), (137, 1)):
            p = _plan(_skewed_trace(), vram_budget_bytes=vram_mib * MIB, shared_non_moe_bytes=shared_mib * MIB)
            used = p.shared_non_moe_bytes + p.gpu_expert_bytes + p.moe_cache_bytes
            hr = p.vram_budget_bytes - p.shared_non_moe_bytes - p.gpu_expert_bytes
            self.assertTrue(used <= p.vram_budget_bytes and p.gpu_expert_budget_bytes >= p.gpu_expert_bytes and p.moe_cache_bytes == p.moe_cache_mib * MIB and hr >= 0 and p.moe_cache_mib == ((hr // MIB) if p.cpu_layers else 0))

        full = _plan(_skewed_trace(), vram_budget_bytes=1024 * MIB, shared_non_moe_bytes=32 * MIB)
        self.assertEqual((full.cpu_layers, full.gpu_layers, full.gpu_expert_bytes, full.moe_cache_mib, full.moe_cache_bytes, mop.offload_overrides(full.cpu_layers)), ((), (0, 1, 2, 3), 400 * MIB, 0, 0, []))
        self.assertNotIn("-ot", mop.build_cli_argv(full))
        self.assertAlmostEqual(full.gpu_hit_rate, 1.0)
        self.assertAlmostEqual(full.moe_cache_cpu_share, 0.0)
        self.assertAlmostEqual(full.predicted_speedup, 5.0, places=6)

        with self.assertRaisesRegex(ValueError, "infeasible"):
            _plan(_skewed_trace(), ram_budget_bytes=64 * MIB)
        feas = _plan(_skewed_trace(), ram_budget_bytes=256 * MIB)
        self.assertTrue(feas.cpu_expert_bytes <= feas.ram_budget_bytes and feas.cpu_expert_bytes == 200 * MIB)

        tie = {"layers": [{"layer": 7, "expert_hits": {"0": 50}, "expert_bytes": 50 * MIB}, {"layer": 2, "expert_hits": {"0": 50}, "expert_bytes": 50 * MIB}]}
        pa, pb = _plan(tie, vram_budget_bytes=64 * MIB, shared_non_moe_bytes=8 * MIB), _plan(tie, vram_budget_bytes=64 * MIB, shared_non_moe_bytes=8 * MIB)
        self.assertEqual((pa.gpu_layers, pa.cpu_layers, mop.plan_to_dict(pa)), ((2,), (7,), mop.plan_to_dict(pb)))
        self.assertEqual(json.dumps(mop.plan_to_dict(pa), sort_keys=True), json.dumps(mop.plan_to_dict(pb), sort_keys=True))

        stats = {s.layer: s for s in plan.layer_stats}
        self.assertEqual([s.layer for s in plan.layer_stats], [0, 1, 2, 3])
        self.assertAlmostEqual(stats[2].gini, 0.0)
        self.assertAlmostEqual(stats[2].top_expert_share, 1.0 / 3.0)
        self.assertTrue(stats[0].gini > 0.5 and stats[0].density > stats[1].density > stats[3].density)
        self.assertAlmostEqual(stats[0].top_expert_share, 0.9)
        self.assertAlmostEqual(stats[0].density, 1000.0 / (100 * MIB))

        doc = mop.plan_to_dict(plan)
        self.assertEqual((doc["schema"], doc["cli_flags"]["moe_cache_mib"], len(doc["layers"])), (mop.SCHEMA, plan.moe_cache_mib, 4))
        self.assertEqual(json.dumps(doc, sort_keys=True), json.dumps(mop.plan_to_dict(plan), sort_keys=True))

    def test_fail_closed_validation(self) -> None:
        dup = _skewed_trace()
        dup["layers"].append(dict(dup["layers"][1]))
        with self.assertRaisesRegex(ValueError, "duplicate layer index 1"):
            _plan(dup)
        bad_traces = [
            {"layers": []}, {}, {"layers": [{"layer": -1, "expert_hits": {"0": 1}, "expert_bytes": MIB}]},
            {"layers": [{"layer": 0, "expert_hits": {"0": -5}, "expert_bytes": MIB}]},
            {"layers": [{"layer": 0, "expert_hits": {"0": float("nan")}, "expert_bytes": MIB}]},
            {"layers": [{"layer": 0, "expert_hits": {"0": True}, "expert_bytes": MIB}]},
            {"layers": [{"layer": 0, "expert_hits": {"0": 5}, "expert_bytes": 0}]},
            {"layers": [{"layer": 0, "expert_hits": {"0": 10**200}, "expert_bytes": 10**200}]},
            {"layers": [{"layer": 0, "expert_hits": {"0": 1}, "expert_bytes": 10**309}]},
        ]
        for t in bad_traces:
            with self.assertRaises(ValueError):
                _plan(t)
        for bad_key in ("", "   ", "0\x00", "0\n1", "0\r", "0\t", "0\x7f", "\x1b[31m"):
            with self.subTest(bad_key=bad_key), self.assertRaises(ValueError):
                _plan({"layers": [{"layer": 0, "expert_hits": {bad_key: 5}, "expert_bytes": MIB}]})
        for kw in (
            {"shared_non_moe_bytes": 256 * MIB}, {"shared_non_moe_bytes": 300 * MIB},
            {"vram_budget_bytes": 0}, {"vram_budget_bytes": -1}, {"ram_budget_bytes": 0}, {"ram_budget_bytes": -8 * MIB},
            {"gpu_bw_gbps": 0.0}, {"gpu_bw_gbps": -200.0}, {"cpu_bw_gbps": 0.0}, {"cpu_bw_gbps": -40.0},
            {"gpu_bw_gbps": float("nan")}, {"cpu_bw_gbps": float("inf")}, {"vram_budget_bytes": True}, {"ram_budget_bytes": False},
        ):
            with self.assertRaises(ValueError, msg=f"kw={kw!r}"):
                _plan(_skewed_trace(), **kw)

    def test_cli(self) -> None:
        ok = _cli(_skewed_trace(), str(256 * MIB / mop.GIB_BYTES), str(32 * MIB / mop.GIB_BYTES))
        self.assertEqual(ok.returncode, 0, msg=ok.stderr)
        doc = json.loads(ok.stdout)
        self.assertEqual((doc["schema"], doc["placement"]["gpu_layers"], doc["placement"]["cpu_layers"], doc["cli_flags"]["moe_cache_mib"]), (mop.SCHEMA, [0, 1], [2, 3], 24))
        self.assertTrue("blk.2.ffn_.*_exps.=CPU" in doc["cli_flags"]["argv"] and doc["estimate"]["predicted_speedup_vs_uniform_cmoe"] > 1.0)
        bad = _cli({"layers": []}, "16", "1")
        self.assertTrue(bad.returncode != 0 and "ERROR" in bad.stderr and "ERROR" not in bad.stdout)
        ovf = _cli(_skewed_trace(), "1e305", "1")
        self.assertTrue(ovf.returncode == 2 and "ERROR" in ovf.stderr and "Traceback" not in ovf.stderr)

    def test_moe_cache_fit_and_host_mib_planning(self) -> None:
        partial = _plan(_skewed_trace())
        self.assertTrue(partial.moe_cache_fit)
        self.assertIsNone(partial.moe_cache_host_mib)
        self.assertIn("--moe-cache-fit", mop.build_cli_argv(partial))

        full = _plan(_skewed_trace(), vram_budget_bytes=1024 * MIB, shared_non_moe_bytes=32 * MIB)
        self.assertFalse(full.moe_cache_fit)
        self.assertNotIn("--moe-cache-fit", mop.build_cli_argv(full))

        tiered = _plan(_skewed_trace(), ram_budget_bytes=64 * MIB, allow_disk_backed_host_cache=True)
        self.assertTrue(tiered.moe_cache_fit)
        self.assertEqual(tiered.moe_cache_host_mib, 64)
        argv_t = mop.build_cli_argv(tiered)
        self.assertIn("--moe-cache-fit", argv_t)
        self.assertEqual(argv_t[argv_t.index("--moe-cache-host-mib") + 1], "64")

        uma16 = mop.plan_moe_cache_fit(19.71, 0.35, vram_budget_gib=12.0, is_uma=True, active_gib=1.8)
        self.assertTrue(uma16["fits"] and not uma16["fits_directly"] and uma16["moe_cache_fit"])
        self.assertIsNone(uma16["moe_cache_host_mib"])
        self.assertEqual((uma16["load_mode"], uma16["flags"]), ("mmap", ["--moe-cache-fit", "--load-mode", "mmap"]))
        self.assertEqual(uma16["est_device_cache_mib"], 5248)

        partial = mop.plan_moe_cache_fit(19.71, 0.35, vram_budget_gib=12.0, is_uma=True, active_gib=1.8, n_layers=40)
        self.assertTrue(partial["fits"])
        self.assertEqual(partial["partial_ncmoe"], 29)
        self.assertEqual(partial["est_device_cache_mib"], 0)
        self.assertEqual(partial["flags"], ["--moe-cache-fit", "--load-mode", "mmap"])

        # Two thin GPU expert layers can fit even when there is less than 512 MiB for a cache.
        tight_uma = mop.plan_moe_cache_fit(6.0, vram_budget_gib=5.5, is_uma=True, n_layers=36)
        self.assertTrue(tight_uma["fits"])
        self.assertEqual(tight_uma["partial_ncmoe"], 34)

        # Reserving all mapped experts can consume all the remaining shared RAM.
        small_uma = mop.plan_moe_cache_fit(3.0, vram_budget_gib=3.2, is_uma=True, n_layers=8)
        self.assertFalse(small_uma["fits"])
        self.assertEqual(small_uma["flags"], [])

        dgpu_32 = mop.plan_moe_cache_fit(19.71, 0.35, vram_budget_gib=5.4, host_ram_gib=32.0, is_uma=False, active_gib=1.8)
        self.assertTrue(dgpu_32["fits"] and dgpu_32["moe_cache_fit"])
        self.assertIsNone(dgpu_32["moe_cache_host_mib"])
        self.assertEqual(dgpu_32["flags"], ["--moe-cache-fit"])

        dgpu_16 = mop.plan_moe_cache_fit(19.71, 0.35, vram_budget_gib=5.4, host_ram_gib=16.0, is_uma=False, active_gib=1.8)
        self.assertTrue(dgpu_16["fits"] and dgpu_16["moe_cache_fit"])
        self.assertIsNotNone(dgpu_16["moe_cache_host_mib"])
        self.assertGreaterEqual(int(dgpu_16["moe_cache_host_mib"]), 512)
        self.assertIn("--moe-cache-fit", dgpu_16["flags"])
        self.assertIn("--moe-cache-host-mib", dgpu_16["flags"])

        direct = mop.plan_moe_cache_fit(19.71, 0.35, vram_budget_gib=24.0, host_ram_gib=32.0, is_uma=False, active_gib=1.8)
        self.assertTrue(direct["fits"] and direct["fits_directly"] and not direct["moe_cache_fit"])
        self.assertEqual(direct["flags"], [])

        refused = mop.plan_moe_cache_fit(19.71, 0.35, vram_budget_gib=1.2, host_ram_gib=16.0, is_uma=False, active_gib=1.8)
        self.assertFalse(refused["fits"] or refused["moe_cache_fit"])


class TestDistinctExpertPlacement(unittest.TestCase):
    """arxiv:2612.47734: layers touching more distinct experts per verify block win GPU residency under partial offload."""

    def _pair_trace(self) -> dict[str, list[dict[str, object]]]:
        return {"layers": [
            {"layer": 0, "expert_hits": {"0": 150, "1": 150}, "expert_bytes": 100 * MIB},
            {"layer": 1, "expert_hits": {"0": 200, "1": 100}, "expert_bytes": 100 * MIB},
        ]}

    def _pair_plan(self, **kw: object) -> mop.PlacementPlan:
        return _plan(self._pair_trace(), vram_budget_bytes=160 * MIB, shared_non_moe_bytes=32 * MIB, **kw)  # type: ignore[arg-type]

    def test_backward_compat_defaults_unchanged(self) -> None:
        omitted = self._pair_plan()
        self.assertEqual(omitted, self._pair_plan(distinct_experts_per_block=None, prioritize_distinct_experts=True))
        self.assertEqual((omitted.gpu_layers, omitted.cpu_layers), ((0,), (1,)))
        self.assertTrue(all(s.distinct_experts == 0.0 and s.distinct_density == 0.0 for s in omitted.layer_stats))
        skewed = _plan(_skewed_trace())
        self.assertEqual(skewed, _plan(_skewed_trace(), distinct_experts_per_block=None))
        doc = mop.plan_to_dict(skewed)
        self.assertEqual([l["distinct_experts"] for l in doc["layers"]], [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([l["distinct_density"] for l in doc["layers"]], [0.0, 0.0, 0.0, 0.0])
        self.assertIn("density", doc["layers"][0])
        self.assertIn("placement", doc["layers"][0])

    def test_distinct_experts_beat_equal_density_layers(self) -> None:
        base = self._pair_plan()
        self.assertEqual((base.gpu_layers, base.cpu_layers), ((0,), (1,)))
        boosted = self._pair_plan(distinct_experts_per_block={1: 4, 0: 1})
        self.assertEqual((boosted.gpu_layers, boosted.cpu_layers), ((1,), (0,)))
        stats = {s.layer: s for s in boosted.layer_stats}
        self.assertEqual(stats[1].distinct_experts, 4.0)
        self.assertAlmostEqual(stats[1].distinct_density, 4.0 / (100 * MIB))
        self.assertEqual(stats[0].distinct_experts, 1.0)
        self.assertAlmostEqual(stats[0].distinct_density, 1.0 / (100 * MIB))
        self.assertEqual(self._pair_plan(distinct_experts_per_block={"1": 4, "0": 1.0}), boosted)
        equal = self._pair_plan(distinct_experts_per_block={0: 2, 1: 2})
        self.assertEqual((equal.gpu_layers, equal.cpu_layers), ((0,), (1,)))

    def test_prioritize_false_restores_pure_density_ordering(self) -> None:
        flag_off = self._pair_plan(distinct_experts_per_block={1: 4, 0: 1}, prioritize_distinct_experts=False)
        self.assertEqual((flag_off.gpu_layers, flag_off.cpu_layers), ((0,), (1,)))
        stats = {s.layer: s for s in flag_off.layer_stats}
        self.assertEqual(stats[1].distinct_experts, 4.0)
        doc = mop.plan_to_dict(flag_off)
        self.assertEqual((doc["layers"][1]["distinct_experts"], doc["layers"][1]["distinct_density"]), (4.0, round(4.0 / (100 * MIB), 9)))
        self.assertEqual(doc["placement"]["gpu_layers"], [0])

    def test_zero_expert_bytes_never_divides_by_zero(self) -> None:
        self.assertEqual(mop._distinct_density(3.0, 0), 0.0)
        self.assertEqual(mop._distinct_density(0.0, 0), 0.0)
        self.assertEqual(mop._distinct_density(4.0, 100 * MIB), 4.0 / (100 * MIB))
        s = mop.LayerStats(9, 10, 0, 0.5, 0.9, 0.0, distinct_experts=3.0)
        self.assertEqual((s.distinct_experts, s.distinct_density), (3.0, 0.0))

    def test_distinct_map_fail_closed(self) -> None:
        for bad in (
            {9: 2}, {0: -1.0}, {0: float("nan")}, {0: float("inf")}, {0: True}, {0: "2"}, {0: None},
            {-3: 1}, {"-3": 1}, {"0 ": 1}, {"0x10": 2}, {True: 1}, {1.5: 1}, {None: 1}, "3", 7,
            {"0": 1, 0: 2},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _plan(_skewed_trace(), distinct_experts_per_block=bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            _plan(_skewed_trace(), prioritize_distinct_experts=1)  # type: ignore[arg-type]

    def test_cli_distinct_expert_flags(self) -> None:
        args = (str(160 * MIB / mop.GIB_BYTES), str(32 * MIB / mop.GIB_BYTES))
        ok = _cli(self._pair_trace(), *args, "--distinct-experts-per-block", json.dumps({"1": 4, "0": 1}))
        self.assertEqual(ok.returncode, 0, msg=ok.stderr)
        doc = json.loads(ok.stdout)
        self.assertEqual((doc["placement"]["gpu_layers"], doc["placement"]["cpu_layers"]), ([1], [0]))
        self.assertEqual(doc["layers"][1]["distinct_experts"], 4.0)
        self.assertEqual(doc["layers"][1]["distinct_density"], round(4.0 / (100 * MIB), 9))
        off = _cli(self._pair_trace(), *args, "--distinct-experts-per-block", json.dumps({"1": 4, "0": 1}), "--no-prioritize-distinct-experts")
        self.assertEqual(json.loads(off.stdout)["placement"]["gpu_layers"], [0])
        bad = _cli(self._pair_trace(), *args, "--distinct-experts-per-block", "{not json")
        self.assertTrue(bad.returncode != 0 and "ERROR" in bad.stderr and "Traceback" not in bad.stderr)
        notmap = _cli(self._pair_trace(), *args, "--distinct-experts-per-block", "[1, 2]")
        self.assertTrue(notmap.returncode != 0 and "ERROR" in notmap.stderr)
        with self.assertRaisesRegex(ValueError, "missing trace layers"):
            _plan(self._pair_trace(), distinct_experts_per_block={0: 1})
        partial = _cli(self._pair_trace(), *args, "--distinct-experts-per-block", json.dumps({"0": 1}))
        self.assertEqual(partial.returncode, 2, msg=partial.stderr)
        self.assertTrue("ERROR" in partial.stderr and "Traceback" not in partial.stderr)
        dup = _cli(self._pair_trace(), *args, "--distinct-experts-per-block", '{"0": 1, "0": 999, "1": 2}')
        self.assertEqual(dup.returncode, 2, msg=dup.stderr)
        self.assertTrue("ERROR" in dup.stderr and "duplicate" in dup.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
