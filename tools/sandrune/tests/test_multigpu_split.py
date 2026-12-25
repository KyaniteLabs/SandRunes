#!/usr/bin/env python3
"""Tests for SandRunes KE-14 local multi-GPU split planner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from multigpu_split import (  # noqa: E402
    GpuDevice,
    ModelLayout,
    SCHEMA,
    plan_multigpu_split,
    usable_vram,
)

_PY = sys.executable
_MODULE = "tools.sandrune.multigpu_split"


def _gpu(index: int, vram: int, bw: float = 400.0, pcie: float = 32.0, name: str = "gpu") -> GpuDevice:
    return GpuDevice(index=index, name=f"{name}{index}", vram_free_bytes=vram,
                     mem_bw_gbps=bw, pcie_bw_gbps=pcie)


def _model(n_layers: int = 32, layer_bytes: int = 1 << 28, non_layer: int = 1 << 27,
           kv: int = 1 << 26, hidden: int = 1 << 13) -> ModelLayout:
    return ModelLayout(n_layers=n_layers, layer_bytes=layer_bytes,
                       non_layer_bytes=non_layer, kv_bytes_per_layer=kv,
                       hidden_bytes_per_token=hidden)


class TestPlanner(unittest.TestCase):
    def test_schema(self):
        self.assertEqual(SCHEMA, "sandrune.multigpu_split_ke14.v1")

    def test_single_gpu_fit_none_mode(self):
        m = _model()
        need = m.n_layers * (m.layer_bytes + m.kv_bytes_per_layer) + m.non_layer_bytes
        r = plan_multigpu_split([_gpu(0, int(need / 0.9) + (1 << 20))], m)
        self.assertEqual(r["split_mode"], "none")
        self.assertEqual(r["stage_hops"], 0)
        self.assertEqual(r["main_gpu"], 0)
        self.assertEqual(len(r["used_gpus"]), 1)
        self.assertEqual(r["used_gpus"][0]["layer_range"], [0, m.n_layers])

    def test_main_gpu_by_bandwidth(self):
        m = _model()
        need = m.n_layers * (m.layer_bytes + m.kv_bytes_per_layer) + m.non_layer_bytes
        r = plan_multigpu_split([_gpu(0, need * 4, bw=300.0), _gpu(1, need * 4, bw=800.0)], m)
        self.assertEqual(r["main_gpu"], 1)
        self.assertEqual(r["split_mode"], "none")

    def test_main_gpu_tiebreak_vram_then_index(self):
        m = _model()
        need = m.n_layers * (m.layer_bytes + m.kv_bytes_per_layer) + m.non_layer_bytes
        r = plan_multigpu_split(
            [_gpu(2, need * 3, bw=500.0), _gpu(1, need * 2, bw=500.0)], m)
        self.assertEqual(r["main_gpu"], 2)
        r2 = plan_multigpu_split(
            [_gpu(3, need * 2, bw=500.0), _gpu(1, need * 2, bw=500.0)], m)
        self.assertEqual(r2["main_gpu"], 1)

    def test_asymmetric_two_gpu_split(self):
        m = _model(n_layers=80, layer_bytes=1 << 28, kv=1 << 26, non_layer=1 << 27)
        big = _gpu(0, 24 << 30, bw=800.0)
        small = _gpu(1, 10 << 30, bw=600.0)
        r = plan_multigpu_split([big, small], m)
        self.assertEqual(r["split_mode"], "layer")
        self.assertEqual(r["stage_hops"], 1)
        r0 = r["used_gpus"][0]
        r1 = r["used_gpus"][1]
        n0 = r0["layer_range"][1] - r0["layer_range"][0]
        n1 = r1["layer_range"][1] - r1["layer_range"][0]
        self.assertGreater(n0, n1)

    def test_three_gpu_contiguous_ranges(self):
        m = _model(n_layers=60, layer_bytes=1 << 28, kv=1 << 26, non_layer=1 << 27)
        devs = [_gpu(0, 20 << 30, bw=900.0), _gpu(1, 10 << 30, bw=500.0),
                _gpu(2, 30 << 30, bw=700.0)]
        r = plan_multigpu_split(devs, m)
        self.assertEqual(r["stage_hops"], 2)
        ranges = [tuple(g["layer_range"]) for g in r["used_gpus"]]
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], 60)
        for a, b in zip(ranges, ranges[1:]):
            self.assertEqual(a[1], b[0])
        self.assertEqual(sum(b - a for a, b in ranges), 60)

    def test_tensor_split_sums_to_one(self):
        m = _model(n_layers=60, layer_bytes=1 << 28, kv=1 << 26, non_layer=1 << 27)
        devs = [_gpu(0, 20 << 30), _gpu(1, 10 << 30), _gpu(2, 30 << 30)]
        r = plan_multigpu_split(devs, m)
        self.assertAlmostEqual(sum(r["tensor_split"]), 1.0, places=9)

    def test_vram_budget_invariant(self):
        m = _model(n_layers=48, layer_bytes=1 << 28, kv=1 << 26, non_layer=1 << 27)
        devs = [_gpu(0, 16 << 30), _gpu(1, 12 << 30)]
        r = plan_multigpu_split(devs, m)
        for g in r["used_gpus"]:
            self.assertLessEqual(g["assigned_bytes"], g["usable_vram_bytes"])

    def test_row_split_requires_pcie_and_flag(self):
        m = _model(n_layers=80, layer_bytes=1 << 28, kv=1 << 26, non_layer=1 << 27)
        devs = [_gpu(0, 20 << 30, pcie=64.0), _gpu(1, 20 << 30, pcie=64.0)]
        r = plan_multigpu_split(devs, m, prefer_row_split=True)
        self.assertEqual(r["split_mode"], "row")
        r2 = plan_multigpu_split(devs, m, prefer_row_split=False)
        self.assertEqual(r2["split_mode"], "layer")
        slow = [_gpu(0, 20 << 30, pcie=16.0), _gpu(1, 20 << 30, pcie=16.0)]
        r3 = plan_multigpu_split(slow, m, prefer_row_split=True)
        self.assertEqual(r3["split_mode"], "layer")

    def test_infeasible_raises(self):
        m = _model(n_layers=100, layer_bytes=1 << 30, kv=1 << 28, non_layer=1 << 27)
        with self.assertRaises(ValueError) as ctx:
            plan_multigpu_split([_gpu(0, 4 << 30), _gpu(1, 4 << 30)], m)
        self.assertIn("INFEASIBLE_VRAM", str(ctx.exception))

    def test_main_gpu_must_hold_non_layer(self):
        m = _model(non_layer=(1 << 32))
        with self.assertRaises(ValueError) as ctx:
            plan_multigpu_split([_gpu(0, 4 << 30), _gpu(1, 8 << 30)], m)
        self.assertIn("INFEASIBLE_VRAM", str(ctx.exception))

    def test_cli_flags_emitted(self):
        m = _model(n_layers=64, layer_bytes=1 << 28, kv=1 << 26, non_layer=1 << 27)
        r = plan_multigpu_split([_gpu(0, 24 << 30), _gpu(1, 8 << 30)], m)
        self.assertIn("--split-mode", r["cli"]["split_mode"])
        self.assertTrue(r["cli"]["tensor_split"].startswith("--tensor-split "))
        self.assertEqual(r["cli"]["main_gpu"], "--main-gpu 0")

    def test_receipt_json_strict(self):
        m = _model(n_layers=64, layer_bytes=1 << 28, kv=1 << 26, non_layer=1 << 27)
        r = plan_multigpu_split([_gpu(0, 24 << 30), _gpu(1, 8 << 30)], m)
        json.dumps(r, allow_nan=False)
        self.assertEqual(r["schema"], SCHEMA)

    def test_transport_estimate_present(self):
        m = _model(n_layers=64, layer_bytes=1 << 28, kv=1 << 26, non_layer=1 << 27)
        r = plan_multigpu_split([_gpu(0, 20 << 30), _gpu(1, 8 << 30)], m)
        self.assertGreater(r["transport"]["stage_hops"], 0)
        self.assertGreater(r["estimate"]["plan_ms_per_token"], 0.0)
        self.assertGreater(r["estimate"]["plan_tps"], 0.0)
        self.assertGreater(r["estimate"]["naive_equal_tps"], 0.0)


class TestHardening(unittest.TestCase):
    def test_reject_bool(self):
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 30)], _model(), reserve_frac=True)
        with self.assertRaises(ValueError):
            plan_multigpu_split([GpuDevice(True, "g", 1 << 30, 1.0, 1.0)], _model())

    def test_reject_nan_inf(self):
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 30, bw=float("nan"))], _model())
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 30, pcie=float("inf"))], _model())
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 30)], _model(), reserve_frac=float("nan"))

    def test_reject_overflow(self):
        with self.assertRaises(OverflowError):
            plan_multigpu_split([_gpu(0, 10 ** 400)], _model())

    def test_reject_duplicate_index(self):
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 30), _gpu(0, 1 << 30)], _model())

    def test_reject_empty_devices(self):
        with self.assertRaises(ValueError):
            plan_multigpu_split([], _model())

    def test_reject_control_char_name(self):
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 30, name="bad\x01gpu")], _model())
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 30, name="bad\ngpu")], _model())

    def test_no_str_400_crash_on_float(self):
        # 1e400 in JSON parses to inf, rejected by validation.
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1, bw=1e400)], _model())

    def test_reject_zero_bandwidth(self):
        m = _model()
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 32, bw=0.0)], m)
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 32, bw=0)], m)
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 32, pcie=0.0)], m)
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 32, pcie=0)], m)

    def test_reject_extreme_bandwidth_overflow_underflow(self):
        m = _model(n_layers=2, layer_bytes=1024, non_layer=512, kv=256, hidden=128)
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 20, bw=1e308)], m, reserve_frac=0.0)
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 20, bw=5e-324)], m, reserve_frac=0.0)
        with self.assertRaises(ValueError):
            plan_multigpu_split(
                [_gpu(0, 2000, bw=400.0, pcie=5e-324), _gpu(1, 2000, bw=400.0, pcie=5e-324)],
                m,
                reserve_frac=0.0,
            )

    def test_huge_pcie_bw_with_normal_mem_bw_stays_finite(self):
        m = _model(n_layers=4, layer_bytes=100, non_layer=50, kv=0, hidden=64)
        r = plan_multigpu_split(
            [_gpu(0, 250, bw=400.0, pcie=1e308), _gpu(1, 200, bw=400.0, pcie=1e308)],
            m,
            reserve_frac=0.0,
        )
        json.dumps(r, allow_nan=False)
        self.assertGreater(r["estimate"]["plan_tps"], 0.0)

    def test_reject_all_zero_model_bytes(self):
        m = ModelLayout(
            n_layers=4,
            layer_bytes=0,
            non_layer_bytes=0,
            kv_bytes_per_layer=0,
            hidden_bytes_per_token=64,
        )
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 20)], m)

    def test_large_n_layers_is_o1(self):
        n = 10 ** 8
        m = ModelLayout(
            n_layers=n,
            layer_bytes=10,
            non_layer_bytes=100,
            kv_bytes_per_layer=2,
            hidden_bytes_per_token=64,
        )
        devs = [_gpu(0, 10 ** 9, bw=800.0), _gpu(1, 10 ** 9, bw=400.0)]
        t0 = time.monotonic()
        r = plan_multigpu_split(devs, m, reserve_frac=0.0)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.0)
        ranges = [tuple(g["layer_range"]) for g in r["used_gpus"]]
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], n)
        self.assertEqual(sum(b - a for a, b in ranges), n)

    def test_usable_vram_exact_int64_max(self):
        int64_max = (1 << 63) - 1
        d = _gpu(0, int64_max)
        self.assertEqual(usable_vram(d, 0.0), int64_max)
        self.assertLessEqual(usable_vram(d, 5e-324), int64_max)
        self.assertEqual(usable_vram(d, 5e-324), int64_max - 1)
        self.assertEqual(usable_vram(_gpu(0, 100), 0.10), 90)

    def test_reject_int64_max_plus_one(self):
        int64_max = (1 << 63) - 1
        m = _model(n_layers=1, layer_bytes=10, non_layer=0, kv=0, hidden=8)
        r = plan_multigpu_split([_gpu(0, int64_max)], m, reserve_frac=0.0)
        self.assertEqual(r["used_gpus"][0]["usable_vram_bytes"], int64_max)
        with self.assertRaises(OverflowError):
            plan_multigpu_split([_gpu(0, 1 << 63)], m, reserve_frac=0.0)

    def test_exact_int_capacity_comparison_at_int64_max(self):
        int64_max = (1 << 63) - 1
        m = ModelLayout(
            n_layers=1,
            layer_bytes=int64_max,
            non_layer_bytes=1,
            kv_bytes_per_layer=0,
            hidden_bytes_per_token=8,
        )
        with self.assertRaises(ValueError) as ctx:
            plan_multigpu_split([_gpu(0, int64_max)], m, reserve_frac=0.0)
        self.assertIn("INFEASIBLE_VRAM", str(ctx.exception))

    def test_tight_feasible_split_100_50(self):
        m = ModelLayout(
            n_layers=10,
            layer_bytes=10,
            non_layer_bytes=50,
            kv_bytes_per_layer=0,
            hidden_bytes_per_token=8,
        )
        r = plan_multigpu_split(
            [_gpu(0, 100, bw=800.0), _gpu(1, 50, bw=400.0)],
            m,
            reserve_frac=0.0,
        )
        self.assertEqual(r["split_mode"], "layer")
        self.assertEqual(r["stage_hops"], 1)
        counts = [g["layer_range"][1] - g["layer_range"][0] for g in r["used_gpus"]]
        self.assertEqual(counts, [5, 5])
        for g in r["used_gpus"]:
            self.assertLessEqual(g["assigned_bytes"], g["usable_vram_bytes"])

    def test_indivisible_layers_infeasible(self):
        m = ModelLayout(
            n_layers=3,
            layer_bytes=10,
            non_layer_bytes=0,
            kv_bytes_per_layer=0,
            hidden_bytes_per_token=8,
        )
        with self.assertRaises(ValueError) as ctx:
            plan_multigpu_split([_gpu(0, 15), _gpu(1, 15)], m, reserve_frac=0.0)
        self.assertIn("INFEASIBLE_VRAM", str(ctx.exception))

    def test_main_gpu_zero_layers_no_crash(self):
        m = ModelLayout(
            n_layers=10,
            layer_bytes=10,
            non_layer_bytes=50,
            kv_bytes_per_layer=0,
            hidden_bytes_per_token=8,
        )
        r = plan_multigpu_split(
            [_gpu(0, 50, bw=900.0), _gpu(1, 100, bw=400.0)],
            m,
            reserve_frac=0.0,
        )
        self.assertEqual(r["main_gpu"], 0)
        self.assertEqual(r["stage_hops"], 0)
        self.assertEqual(r["used_gpus"][0]["layer_range"], [0, 0])
        self.assertEqual(r["used_gpus"][0]["assigned_bytes"], 50)
        self.assertEqual(r["used_gpus"][1]["layer_range"], [0, 10])
        self.assertEqual(r["used_gpus"][1]["assigned_bytes"], 100)
        self.assertEqual(r["tensor_split"], [0.0, 1.0])

    def test_stage_hops_excludes_zero_layer_main(self):
        m = ModelLayout(
            n_layers=10,
            layer_bytes=10,
            non_layer_bytes=50,
            kv_bytes_per_layer=0,
            hidden_bytes_per_token=8,
        )
        r = plan_multigpu_split(
            [_gpu(0, 50, bw=900.0), _gpu(1, 60, bw=500.0), _gpu(2, 60, bw=400.0)],
            m,
            reserve_frac=0.0,
        )
        self.assertEqual(r["main_gpu"], 0)
        self.assertEqual(r["stage_hops"], 1)
        counts = [g["layer_range"][1] - g["layer_range"][0] for g in r["used_gpus"]]
        self.assertEqual(counts, [0, 5, 5])

    def test_tensor_split_index_order_and_exact_sum(self):
        m = ModelLayout(
            n_layers=30,
            layer_bytes=10,
            non_layer_bytes=0,
            kv_bytes_per_layer=0,
            hidden_bytes_per_token=8,
        )
        devs = [
            _gpu(5, 100, bw=300.0),
            _gpu(1, 100, bw=800.0),
            _gpu(3, 100, bw=500.0),
        ]
        r = plan_multigpu_split(devs, m, reserve_frac=0.0)
        self.assertEqual([g["index"] for g in r["used_gpus"]], [1, 3, 5])
        self.assertAlmostEqual(sum(r["tensor_split"]), 1.0, places=9)
        cli_vals = [float(x) for x in r["cli"]["tensor_split"].split()[1].split(",")]
        self.assertEqual(cli_vals, r["tensor_split"])

    def test_reject_empty_and_whitespace_name(self):
        for bad in ("", "   ", "\t"):
            with self.assertRaises(ValueError):
                plan_multigpu_split([GpuDevice(0, bad, 1 << 30, 400.0, 32.0)], _model())

    def test_reject_non_bool_prefer_row_split(self):
        with self.assertRaises(ValueError):
            plan_multigpu_split([_gpu(0, 1 << 32)], _model(), prefer_row_split="false")  # type: ignore[arg-type]


class TestCli(unittest.TestCase):
    def _run_cli(self, spec: dict) -> subprocess.CompletedProcess:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(spec, fh)
            path = fh.name
        try:
            return subprocess.run(
                [_PY, "-m", _MODULE, "--spec", path, "--json"],
                capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(_HERE)),
            )
        finally:
            os.unlink(path)

    def _spec(self, devs=None, model=None) -> dict:
        m = model or _model(n_layers=64, layer_bytes=1 << 28, kv=1 << 26, non_layer=1 << 27)
        devs = devs or [_gpu(0, 24 << 30), _gpu(1, 8 << 30)]
        return {
            "schema": SCHEMA,
            "devices": [
                {"index": d.index, "name": d.name, "vram_free_bytes": d.vram_free_bytes,
                 "mem_bw_gbps": d.mem_bw_gbps, "pcie_bw_gbps": d.pcie_bw_gbps,
                 "is_uma": d.is_uma}
                for d in devs
            ],
            "model": {"n_layers": m.n_layers, "layer_bytes": m.layer_bytes,
                      "non_layer_bytes": m.non_layer_bytes,
                      "kv_bytes_per_layer": m.kv_bytes_per_layer,
                      "hidden_bytes_per_token": m.hidden_bytes_per_token},
        }

    def test_cli_success_roundtrip(self):
        p = self._run_cli(self._spec())
        self.assertEqual(p.returncode, 0, p.stderr)
        r = json.loads(p.stdout)
        self.assertEqual(r["schema"], SCHEMA)
        self.assertIn("--main-gpu", r["cli"]["main_gpu"])

    def test_cli_infeasible_exit_2(self):
        p = self._run_cli(self._spec(devs=[_gpu(0, 1 << 28)], model=_model()))
        self.assertEqual(p.returncode, 2)
        self.assertIn("ERROR:", p.stderr)
        self.assertIn("INFEASIBLE_VRAM", p.stderr)

    def test_cli_missing_file_exit_2(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            fh.write("{}")
            path = fh.name
        os.unlink(path)
        p = subprocess.run([_PY, "-m", _MODULE, "--spec", path],
                           capture_output=True, text=True,
                           cwd=os.path.dirname(os.path.dirname(_HERE)))
        self.assertEqual(p.returncode, 2)
        self.assertIn("ERROR:", p.stderr)

    def test_cli_rejects_nan_json(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            fh.write('{"devices": [{"index": 0, "mem_bw_gbps": NaN, "name": "g",'
                     ' "vram_free_bytes": 1, "pcie_bw_gbps": 1}],'
                     ' "model": {"n_layers": 1, "layer_bytes": 1,'
                     ' "non_layer_bytes": 1, "kv_bytes_per_layer": 1,'
                     ' "hidden_bytes_per_token": 1}}')
            path = fh.name
        try:
            p = subprocess.run([_PY, "-m", _MODULE, "--spec", path, "--json"],
                               capture_output=True, text=True,
                               cwd=os.path.dirname(os.path.dirname(_HERE)))
            self.assertEqual(p.returncode, 2)
            self.assertIn("ERROR:", p.stderr)
        finally:
            os.unlink(path)

    def test_cli_rejects_infinity_and_1e400(self):
        for bad in ('{"x": Infinity}', '{"x": 1e400}'):
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
                fh.write(bad)
                path = fh.name
            try:
                p = subprocess.run([_PY, "-m", _MODULE, "--spec", path],
                                   capture_output=True, text=True,
                                   cwd=os.path.dirname(os.path.dirname(_HERE)))
                self.assertEqual(p.returncode, 2)
                self.assertIn("ERROR:", p.stderr)
            finally:
                os.unlink(path)

    def _run_raw_cli(self, raw: str, extra: tuple[str, ...] = ("--json",)) -> subprocess.CompletedProcess:
        with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as fh:
            fh.write(raw.encode("utf-8"))
            path = fh.name
        try:
            return subprocess.run(
                [_PY, "-m", _MODULE, "--spec", path, *extra],
                capture_output=True, text=True,
                cwd=os.path.dirname(os.path.dirname(_HERE)),
            )
        finally:
            os.unlink(path)

    def test_cli_rejects_strict_json_violations(self):
        base_dev = '{"index": 0, "name": "g", "vram_free_bytes": 1000, "mem_bw_gbps": 400, "pcie_bw_gbps": 32}'
        base_model = '{"n_layers": 1, "layer_bytes": 10, "non_layer_bytes": 0, "kv_bytes_per_layer": 0, "hidden_bytes_per_token": 8}'
        cases = [
            f'{{"devices": [{base_dev}], "model": {base_model}, "devices": [{base_dev}]}}',
            f'\ufeff{{"devices": [{base_dev}], "model": {base_model}}}',
            "[]",
            "null",
            f'{{"devices": [{{"index": 0, "index": 1, "name": "g", "vram_free_bytes": 1000, "mem_bw_gbps": 400, "pcie_bw_gbps": 32}}], "model": {base_model}}}',
            f'{{"devices": [{{"index": 0, "name": "g", "vram_free_bytes": {1 << 63}, "mem_bw_gbps": 400, "pcie_bw_gbps": 32}}], "model": {base_model}}}',
            f'{{"devices": [{{"index": 0, "name": "g", "vram_free_bytes": {"9" * 50}, "mem_bw_gbps": 400, "pcie_bw_gbps": 32}}], "model": {base_model}}}',
        ]
        for raw in cases:
            p = self._run_raw_cli(raw)
            self.assertEqual(p.returncode, 2, f"expected exit 2 for {raw[:60]!r}, got {p.returncode}: {p.stdout} {p.stderr}")
            self.assertIn("ERROR:", p.stderr)

    def test_cli_rejects_string_bools(self):
        spec_uma = self._spec()
        spec_uma["devices"][0]["is_uma"] = "false"
        p = self._run_cli(spec_uma)
        self.assertEqual(p.returncode, 2)
        self.assertIn("is_uma", p.stderr)

        spec_row = self._spec()
        spec_row["prefer_row_split"] = "false"
        p2 = self._run_cli(spec_row)
        self.assertEqual(p2.returncode, 2)
        self.assertIn("prefer_row_split", p2.stderr)

    def test_cli_rejects_zero_and_extreme_bw(self):
        for bw_field in ("mem_bw_gbps", "pcie_bw_gbps"):
            spec = self._spec()
            spec["devices"][0][bw_field] = 0.0
            p = self._run_cli(spec)
            self.assertEqual(p.returncode, 2)
            self.assertNotIn("Traceback", p.stderr)
            self.assertIn("ERROR:", p.stderr)

        for bad_bw in (1e308, 5e-324):
            spec = self._spec(devs=[_gpu(0, 1 << 32, bw=bad_bw)], model=_model(n_layers=1, layer_bytes=1024, non_layer=0, kv=0, hidden=8))
            p = self._run_cli(spec)
            self.assertEqual(p.returncode, 2)
            self.assertNotIn("Traceback", p.stderr)
            self.assertIn("ERROR:", p.stderr)

    def test_cli_human_readable_output(self):
        raw = json.dumps(self._spec())
        p = self._run_raw_cli(raw, extra=())
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("KE-14 split plan", p.stdout)
        self.assertIn("--split-mode", p.stdout)
        self.assertIn("--main-gpu", p.stdout)
        self.assertIn("--tensor-split", p.stdout)
        with self.assertRaises(json.JSONDecodeError):
            json.loads(p.stdout)


if __name__ == "__main__":
    unittest.main()
