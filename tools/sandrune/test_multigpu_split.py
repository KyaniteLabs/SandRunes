#!/usr/bin/env python3
"""Tests for SandRunes KE-14 local multi-GPU split planner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from multigpu_split import (  # noqa: E402
    GpuDevice,
    ModelLayout,
    SCHEMA,
    plan_multigpu_split,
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


if __name__ == "__main__":
    unittest.main()
