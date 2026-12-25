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

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from multigpu_split import GpuDevice, ModelLayout, SCHEMA, plan_multigpu_split, usable_vram  # noqa: E402


def _gpu(index: int, vram: int, bw: float = 400.0, pcie: float = 32.0, name: str = "gpu") -> GpuDevice:
    return GpuDevice(index=index, name=f"{name}{index}", vram_free_bytes=vram, mem_bw_gbps=bw, pcie_bw_gbps=pcie)


def _model(n_layers: int = 32, layer_bytes: int = 1 << 28, non_layer: int = 1 << 27, kv: int = 1 << 26, hidden: int = 1 << 13) -> ModelLayout:
    return ModelLayout(n_layers=n_layers, layer_bytes=layer_bytes, non_layer_bytes=non_layer, kv_bytes_per_layer=kv, hidden_bytes_per_token=hidden)


class TestPlannerAndHardening(unittest.TestCase):
    def test_planner_modes_ties_ranges_and_estimates(self) -> None:
        self.assertEqual(SCHEMA, "sandrune.multigpu_split_ke14.v1")
        m = _model()
        need = m.n_layers * (m.layer_bytes + m.kv_bytes_per_layer) + m.non_layer_bytes
        r1 = plan_multigpu_split([_gpu(0, int(need / 0.9) + (1 << 20))], m)
        self.assertEqual((r1["split_mode"], r1["stage_hops"], r1["main_gpu"], len(r1["used_gpus"]), r1["used_gpus"][0]["layer_range"]), ("none", 0, 0, 1, [0, m.n_layers]))
        self.assertEqual(plan_multigpu_split([_gpu(0, need * 4, bw=300.0), _gpu(1, need * 4, bw=800.0)], m)["main_gpu"], 1)
        self.assertEqual(plan_multigpu_split([_gpu(2, need * 3, bw=500.0), _gpu(1, need * 2, bw=500.0)], m)["main_gpu"], 2)
        self.assertEqual(plan_multigpu_split([_gpu(3, need * 2, bw=500.0), _gpu(1, need * 2, bw=500.0)], m)["main_gpu"], 1)
        ra = plan_multigpu_split([_gpu(0, 24 << 30, bw=800.0), _gpu(1, 10 << 30, bw=600.0)], _model(80))
        self.assertTrue((ra["split_mode"], ra["stage_hops"]) == ("layer", 1) and (ra["used_gpus"][0]["layer_range"][1] - ra["used_gpus"][0]["layer_range"][0]) > (ra["used_gpus"][1]["layer_range"][1] - ra["used_gpus"][1]["layer_range"][0]))
        r3 = plan_multigpu_split([_gpu(0, 20 << 30, bw=900.0), _gpu(1, 10 << 30, bw=500.0), _gpu(2, 30 << 30, bw=700.0)], _model(60))
        rngs = [tuple(g["layer_range"]) for g in r3["used_gpus"]]
        self.assertTrue((r3["stage_hops"], rngs[0][0], rngs[-1][1], sum(b - a for a, b in rngs)) == (2, 0, 60, 60) and all(a[1] == b[0] for a, b in zip(rngs, rngs[1:])))
        self.assertAlmostEqual(sum(r3["tensor_split"]), 1.0, places=9)
        r4 = plan_multigpu_split([_gpu(0, 16 << 30), _gpu(1, 12 << 30)], _model(48))
        self.assertTrue(all(g["assigned_bytes"] <= g["usable_vram_bytes"] for g in r4["used_gpus"]))
        self.assertEqual(plan_multigpu_split([_gpu(0, 20 << 30, pcie=64.0), _gpu(1, 20 << 30, pcie=64.0)], _model(80), prefer_row_split=True)["split_mode"], "row")
        self.assertEqual(plan_multigpu_split([_gpu(0, 20 << 30, pcie=64.0), _gpu(1, 20 << 30, pcie=64.0)], _model(80), prefer_row_split=False)["split_mode"], "layer")
        self.assertEqual(plan_multigpu_split([_gpu(0, 20 << 30, pcie=16.0), _gpu(1, 20 << 30, pcie=16.0)], _model(80), prefer_row_split=True)["split_mode"], "layer")
        for devs, mod in (([_gpu(0, 4 << 30), _gpu(1, 4 << 30)], _model(100, 1 << 30, 1 << 27, 1 << 28)), ([_gpu(0, 4 << 30), _gpu(1, 8 << 30)], _model(non_layer=1 << 32))):
            with self.assertRaises(ValueError) as ctx:
                plan_multigpu_split(devs, mod)
            self.assertIn("INFEASIBLE_VRAM", str(ctx.exception))
        rc = plan_multigpu_split([_gpu(0, 24 << 30), _gpu(1, 8 << 30)], _model(64))
        json.dumps(rc, allow_nan=False)
        self.assertTrue("--split-mode" in rc["cli"]["split_mode"] and rc["cli"]["tensor_split"].startswith("--tensor-split ") and rc["cli"]["main_gpu"] == "--main-gpu 0")
        rt = plan_multigpu_split([_gpu(0, 20 << 30), _gpu(1, 8 << 30)], _model(64))
        self.assertTrue(rt["transport"]["stage_hops"] > 0 and min(rt["estimate"]["plan_ms_per_token"], rt["estimate"]["plan_tps"], rt["estimate"]["naive_equal_tps"]) > 0.0)

    def test_edge_cases_and_rejections(self) -> None:
        i64 = (1 << 63) - 1
        m_small = _model(2, 1024, 512, 256, 128)
        for fn in (
            lambda: plan_multigpu_split([_gpu(0, 1 << 30)], _model(), reserve_frac=True),
            lambda: plan_multigpu_split([GpuDevice(True, "g", 1 << 30, 1.0, 1.0)], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1 << 30, bw=float("nan"))], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1 << 30, pcie=float("inf"))], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1 << 30)], _model(), reserve_frac=float("nan")),
            lambda: plan_multigpu_split([_gpu(0, 1 << 30), _gpu(0, 1 << 30)], _model()),
            lambda: plan_multigpu_split([], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1 << 30, name="bad\x01gpu")], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1 << 30, name="bad\ngpu")], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1, bw=1e400)], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1 << 32, bw=0.0)], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1 << 32, bw=0)], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1 << 32, pcie=0.0)], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1 << 32, pcie=0)], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1 << 20, bw=1e308)], m_small, reserve_frac=0.0),
            lambda: plan_multigpu_split([_gpu(0, 1 << 20, bw=5e-324)], m_small, reserve_frac=0.0),
            lambda: plan_multigpu_split([_gpu(0, 2000, pcie=5e-324), _gpu(1, 2000, pcie=5e-324)], m_small, reserve_frac=0.0),
            lambda: plan_multigpu_split([_gpu(0, 1 << 20)], ModelLayout(4, 0, 0, 0, 64)),
            lambda: plan_multigpu_split([_gpu(0, i64)], ModelLayout(1, i64, 1, 0, 8), reserve_frac=0.0),
            lambda: plan_multigpu_split([_gpu(0, 15), _gpu(1, 15)], ModelLayout(3, 10, 0, 0, 8), reserve_frac=0.0),
            lambda: plan_multigpu_split([GpuDevice(0, "", 1 << 30, 400.0, 32.0)], _model()),
            lambda: plan_multigpu_split([GpuDevice(0, "   ", 1 << 30, 400.0, 32.0)], _model()),
            lambda: plan_multigpu_split([GpuDevice(0, "\t", 1 << 30, 400.0, 32.0)], _model()),
            lambda: plan_multigpu_split([_gpu(0, 1 << 32)], _model(), prefer_row_split="false"),  # type: ignore[arg-type]
        ):
            with self.assertRaises(ValueError):
                fn()
        for bad_v in (10 ** 400, 1 << 63):
            with self.assertRaises(OverflowError):
                plan_multigpu_split([_gpu(0, bad_v)], _model(1, 10, 0, 0, 8), reserve_frac=0.0)
        self.assertGreater(plan_multigpu_split([_gpu(0, 250, pcie=1e308), _gpu(1, 200, pcie=1e308)], _model(4, 100, 50, 0, 64), reserve_frac=0.0)["estimate"]["plan_tps"], 0.0)
        t0 = time.monotonic()
        rb = plan_multigpu_split([_gpu(0, 10**9, bw=800.0), _gpu(1, 10**9, bw=400.0)], ModelLayout(10**8, 10, 100, 2, 64), reserve_frac=0.0)
        self.assertTrue(time.monotonic() - t0 < 1.0 and rb["used_gpus"][0]["layer_range"][0] == 0 and rb["used_gpus"][-1]["layer_range"][1] == 10**8)
        self.assertEqual((usable_vram(_gpu(0, i64), 0.0), usable_vram(_gpu(0, i64), 5e-324), usable_vram(_gpu(0, 100), 0.10)), (i64, i64 - 1, 90))
        self.assertEqual(plan_multigpu_split([_gpu(0, i64)], _model(1, 10, 0, 0, 8), reserve_frac=0.0)["used_gpus"][0]["usable_vram_bytes"], i64)
        rt = plan_multigpu_split([_gpu(0, 100, bw=800.0), _gpu(1, 50, bw=400.0)], ModelLayout(10, 10, 50, 0, 8), reserve_frac=0.0)
        self.assertEqual((rt["split_mode"], rt["stage_hops"], [g["layer_range"][1] - g["layer_range"][0] for g in rt["used_gpus"]]), ("layer", 1, [5, 5]))
        rz = plan_multigpu_split([_gpu(0, 50, bw=900.0), _gpu(1, 100, bw=400.0)], ModelLayout(10, 10, 50, 0, 8), reserve_frac=0.0)
        self.assertEqual((rz["main_gpu"], rz["stage_hops"], rz["used_gpus"][0]["layer_range"], rz["used_gpus"][0]["assigned_bytes"], rz["used_gpus"][1]["layer_range"], rz["used_gpus"][1]["assigned_bytes"], rz["tensor_split"]), (0, 0, [0, 0], 50, [0, 10], 100, [0.0, 1.0]))
        rsh = plan_multigpu_split([_gpu(0, 50, bw=900.0), _gpu(1, 60, bw=500.0), _gpu(2, 60, bw=400.0)], ModelLayout(10, 10, 50, 0, 8), reserve_frac=0.0)
        self.assertEqual((rsh["main_gpu"], rsh["stage_hops"], [g["layer_range"][1] - g["layer_range"][0] for g in rsh["used_gpus"]]), (0, 1, [0, 5, 5]))
        rio = plan_multigpu_split([_gpu(5, 100, bw=300.0), _gpu(1, 100, bw=800.0), _gpu(3, 100, bw=500.0)], ModelLayout(30, 10, 0, 0, 8), reserve_frac=0.0)
        self.assertEqual(([g["index"] for g in rio["used_gpus"]], [float(x) for x in rio["cli"]["tensor_split"].split()[1].split(",")]), ([1, 3, 5], rio["tensor_split"]))


class TestCli(unittest.TestCase):
    def _run_raw(self, raw: bytes | str, extra: tuple[str, ...] = ("--json",)) -> subprocess.CompletedProcess:
        with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as fh:
            fh.write(raw if isinstance(raw, bytes) else raw.encode("utf-8"))
            path = fh.name
        try:
            return subprocess.run([sys.executable, "-m", "tools.sandrune.multigpu_split", "--spec", path, *extra], capture_output=True, text=True, cwd=str(_ts.REPO_ROOT))
        finally:
            os.unlink(path)

    def _spec(self, devs=None, model=None) -> dict:
        m = model or _model(64)
        devs = devs or [_gpu(0, 24 << 30), _gpu(1, 8 << 30)]
        return {"schema": SCHEMA, "devices": [{"index": d.index, "name": d.name, "vram_free_bytes": d.vram_free_bytes, "mem_bw_gbps": d.mem_bw_gbps, "pcie_bw_gbps": d.pcie_bw_gbps, "is_uma": d.is_uma} for d in devs],
                "model": {"n_layers": m.n_layers, "layer_bytes": m.layer_bytes, "non_layer_bytes": m.non_layer_bytes, "kv_bytes_per_layer": m.kv_bytes_per_layer, "hidden_bytes_per_token": m.hidden_bytes_per_token}}

    def test_cli_roundtrip_human_and_errors(self) -> None:
        p = self._run_raw(json.dumps(self._spec()))
        self.assertTrue(p.returncode == 0 and json.loads(p.stdout)["schema"] == SCHEMA and "--main-gpu" in json.loads(p.stdout)["cli"]["main_gpu"], p.stderr)
        ph = self._run_raw(json.dumps(self._spec()), extra=())
        self.assertTrue(ph.returncode == 0 and all(s in ph.stdout for s in ("KE-14 split plan", "--split-mode", "--main-gpu", "--tensor-split")))
        with self.assertRaises(json.JSONDecodeError):
            json.loads(ph.stdout)
        pi = self._run_raw(json.dumps(self._spec([_gpu(0, 1 << 28)], _model())))
        self.assertTrue(pi.returncode == 2 and "ERROR:" in pi.stderr and "INFEASIBLE_VRAM" in pi.stderr)
        pm = subprocess.run([sys.executable, "-m", "tools.sandrune.multigpu_split", "--spec", "/nonexistent/ke14.json"], capture_output=True, text=True, cwd=str(_ts.REPO_ROOT))
        self.assertTrue(pm.returncode == 2 and "ERROR:" in pm.stderr)
        bd = '{"index": 0, "name": "g", "vram_free_bytes": 1000, "mem_bw_gbps": 400, "pcie_bw_gbps": 32}'
        bm = '{"n_layers": 1, "layer_bytes": 10, "non_layer_bytes": 0, "kv_bytes_per_layer": 0, "hidden_bytes_per_token": 8}'
        for raw in (
            '{"devices": [{"index": 0, "mem_bw_gbps": NaN, "name": "g", "vram_free_bytes": 1, "pcie_bw_gbps": 1}], "model": ' + bm + '}',
            '{"x": Infinity}', '{"x": 1e400}', f'{{"devices": [{bd}], "model": {bm}, "devices": [{bd}]}}',
            f'\ufeff{{"devices": [{bd}], "model": {bm}}}', "[]", "null",
            f'{{"devices": [{{"index": 0, "index": 1, "name": "g", "vram_free_bytes": 1000, "mem_bw_gbps": 400, "pcie_bw_gbps": 32}}], "model": {bm}}}',
            f'{{"devices": [{{"index": 0, "name": "g", "vram_free_bytes": {1 << 63}, "mem_bw_gbps": 400, "pcie_bw_gbps": 32}}], "model": {bm}}}',
            f'{{"devices": [{{"index": 0, "name": "g", "vram_free_bytes": {"9" * 50}, "mem_bw_gbps": 400, "pcie_bw_gbps": 32}}], "model": {bm}}}',
        ):
            r = self._run_raw(raw)
            self.assertTrue(r.returncode == 2 and "ERROR:" in r.stderr, raw[:50])
        for mutate, needle in (
            (lambda s: s["devices"][0].__setitem__("is_uma", "false"), "is_uma"),
            (lambda s: s.__setitem__("prefer_row_split", "false"), "prefer_row_split"),
            (lambda s: s["devices"][0].__setitem__("mem_bw_gbps", 0.0), "ERROR:"),
            (lambda s: s["devices"][0].__setitem__("pcie_bw_gbps", 0.0), "ERROR:"),
        ):
            sp = self._spec()
            mutate(sp)
            r = self._run_raw(json.dumps(sp))
            self.assertTrue(r.returncode == 2 and needle in r.stderr and "Traceback" not in r.stderr)
        for bad_bw in (1e308, 5e-324):
            r = self._run_raw(json.dumps(self._spec([_gpu(0, 1 << 32, bw=bad_bw)], _model(1, 1024, 0, 0, 8))))
            self.assertTrue(r.returncode == 2 and "ERROR:" in r.stderr and "Traceback" not in r.stderr)


if __name__ == "__main__":
    unittest.main()
