#!/usr/bin/env python3
"""Unit tests for tools.sandrune.mesh_parallel (SV-04)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

from tools.sandrune import mesh_parallel as mp

GB = 1_000_000_000
MB = 1_000_000


def _peer(pid: str, free_gb: float = 20.0, mem_bw: float = 100.0, link_bw: float = 10.0, rtt_ms: float = 0.5, healthy: bool = True) -> mp.MeshPeer:
    return mp.MeshPeer(peer_id=pid, free_vram_bytes=int(free_gb * GB), mem_bw_gbps=mem_bw, link_bw_gbps=link_bw, link_rtt_ms=rtt_ms, healthy=healthy)


def _dense(n_layers: int = 32, layer_mb: int = 500, non_layer_mb: int = 500, kv_mb: int = 10, hidden: int = 8192) -> mp.ModelSpec:
    return mp.ModelSpec(n_layers=n_layers, layer_bytes=layer_mb * MB, non_layer_bytes=non_layer_mb * MB, kv_bytes_per_layer=kv_mb * MB, hidden_bytes_per_token=hidden)


def _moe(n_layers: int = 16, layer_mb: int = 1500, non_layer_mb: int = 500, kv_mb: int = 10, hidden: int = 4096, n_experts: int = 8, active: int = 2) -> mp.ModelSpec:
    return mp.ModelSpec(n_layers=n_layers, layer_bytes=layer_mb * MB, non_layer_bytes=non_layer_mb * MB, kv_bytes_per_layer=kv_mb * MB, hidden_bytes_per_token=hidden, is_moe=True, n_experts=n_experts, active_experts=active)


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "tools.sandrune.mesh_parallel", *args], cwd=_ts.REPO_ROOT, capture_output=True, text=True)


class TestMeshParallel(unittest.TestCase):
    def _assert_vram_ok(self, plan: object) -> None:
        for st in plan.stages:
            self.assertLessEqual(st["assigned_vram_bytes"], st["usable_vram_bytes"])

    def test_local_and_pipeline_plans(self) -> None:
        local = mp.plan_mesh_parallel([_peer("node-a", 24, 200), _peer("node-b", 12, 80)], _dense(16, 500, 400, 10), mode="auto")
        self.assertEqual((local.schema, local.mode, len(local.stages), local.stages[0]["peer_id"], local.network_ms, len(local.hops)), (mp.SCHEMA, "local", 1, "node-a", 0.0, 0))
        self._assert_vram_ok(local)

        p2 = mp.plan_mesh_parallel([_peer("p0", 12, 150), _peer("p1", 12, 100)], _dense(32, 500, 500, 10), mode="pipeline", reserve_frac=0.10)
        self.assertEqual((p2.mode, len(p2.stages), sum(s["layer_count"] for s in p2.stages), p2.stages[0]["layers_start"], p2.stages[-1]["layers_end"], len(p2.hops)), ("pipeline", 2, 32, 0, 31, 2))
        self.assertEqual(p2.stages[0]["layers_end"] + 1, p2.stages[1]["layers_start"])
        self.assertGreater(p2.tokens_per_sec, 0.0)
        self._assert_vram_ok(p2)

        p3 = mp.plan_mesh_parallel([_peer("p0", 10, 200), _peer("p1", 10, 120), _peer("p2", 10, 80)], _dense(36, 550, 600, 15), mode="auto", reserve_frac=0.10)
        self.assertEqual((p3.mode, len(p3.stages), sum(s["layer_count"] for s in p3.stages), len(p3.hops)), ("pipeline", 3, 36, 3))
        self.assertGreater(p3.network_ms, 0.0)
        self._assert_vram_ok(p3)

    def test_moe_routing_and_act_quant(self) -> None:
        fast = [_peer("m0", 18, 100, 40.0, 0.05), _peer("m1", 18, 100, 40.0, 0.05)]
        m = _moe()
        pa = mp.plan_mesh_parallel(fast, m, mode="auto", act_quant="q8_0")
        pp = mp.plan_mesh_parallel(fast, m, mode="pipeline", act_quant="q8_0")
        pe = mp.plan_mesh_parallel(fast, m, mode="expert", act_quant="q8_0")
        self.assertLess(pe.step_ms, pp.step_ms)
        self.assertIn(pa.mode, ("expert", "tensor"))
        self.assertLessEqual(pa.step_ms, pp.step_ms)
        self.assertEqual(sum(s["experts_assigned"] for s in pe.stages), m.n_experts)

        slow_rtt = [_peer("m0", 18, 100, 10.0, 5.0), _peer("m1", 18, 100, 10.0, 5.0)]
        pa2 = mp.plan_mesh_parallel(slow_rtt, m, mode="auto", act_quant="q8_0")
        pe2 = mp.plan_mesh_parallel(slow_rtt, m, mode="expert", act_quant="q8_0")
        self.assertEqual(pa2.mode, "pipeline")
        self.assertLess(pa2.step_ms, pe2.step_ms)

        qp = [_peer("p0", 12, 100, 1.0, 0.1), _peer("p1", 12, 100, 1.0, 0.1)]
        qm = _dense(32, 500, 400, 5, hidden=65536)
        pf, p8, p4 = [mp.plan_mesh_parallel(qp, qm, mode="pipeline", act_quant=q) for q in ("f16", "q8_0", "q4_0")]
        self.assertEqual((pf.act_bytes_per_hop, p8.act_bytes_per_hop, p4.act_bytes_per_hop), (65536, int(65536 * 0.53125), int(65536 * 0.28125)))
        self.assertTrue(p4.network_ms < p8.network_ms < pf.network_ms)
        self.assertTrue(p4.step_ms < p8.step_ms < pf.step_ms)

    def test_tensor_gate_unhealthy_and_expert_guard(self) -> None:
        m = _dense(32, 500, 400, 5)
        with self.assertRaisesRegex(ValueError, "TENSOR_MODE_REQUIRES_40GBPS"):
            mp.plan_mesh_parallel([_peer("t0", 14, 200, 40.0, 0.05), _peer("t1", 14, 200, 39.9, 0.05)], m, mode="tensor")
        ok = mp.plan_mesh_parallel([_peer("t0", 14, 200, 40.0, 0.05), _peer("t1", 14, 200, 100.0, 0.05)], m, mode="tensor")
        self.assertEqual((ok.mode, len(ok.stages)), ("tensor", 2))
        self._assert_vram_ok(ok)

        up = mp.plan_mesh_parallel([_peer("dead", 64, 500, healthy=False), _peer("live-a", 12, 150), _peer("live-b", 12, 120)], _dense(32, 500, 400, 10), mode="auto")
        self.assertEqual(up.excluded_unhealthy_peers, ("dead",))
        self.assertNotIn("dead", {s["peer_id"] for s in up.stages})

        with self.assertRaisesRegex(ValueError, "EXPERT_MODE_REQUIRES_MOE"):
            mp.plan_mesh_parallel([_peer("a", 12), _peer("b", 12)], _dense(), mode="expert")

    def test_failover_and_stage_timeout(self) -> None:
        base = mp.plan_mesh_parallel([_peer("n0", 16, 200), _peer("n1", 16, 150), _peer("n2", 16, 100)], _dense(32, 500, 400, 10), mode="pipeline")
        self.assertEqual(len(base.stages), 2)
        fp = base.failover_plan("n1")
        self.assertTrue(fp.is_failover)
        self.assertEqual((fp.failover_from_peer, sum(s["layer_count"] for s in fp.stages)), ("n1", 32))
        self.assertNotIn("n1", {s["peer_id"] for s in fp.stages})

        pipe = mp.plan_mesh_parallel([_peer("big", 24, 200), _peer("small", 12, 100)], _dense(20, 500, 400, 10), mode="pipeline")
        deg = pipe.failover_plan("small")
        self.assertEqual((deg.mode, deg.degraded), ("local", True))

        tight_peers = [_peer("a", 12, 150), _peer("b", 12, 120)]
        tight_model = _dense(32, 500, 400, 10)
        tb = mp.plan_mesh_parallel(tight_peers, tight_model, mode="pipeline")
        with self.assertRaisesRegex(ValueError, "INFEASIBLE_CLUSTER"):
            tb.failover_plan("b")
        with self.assertRaisesRegex(ValueError, "INFEASIBLE_CLUSTER"):
            mp.failover_plan(tight_peers, tight_model, "a", mode="pipeline")
        self.assertFalse(tb.failover_by_peer["b"]["feasible"])

        sp = mp.plan_mesh_parallel([_peer("a", 20)], _dense(4, 100), stage_timeout_ms=1.0)
        self.assertTrue(sp.stage_timeout_exceeded and any("stage_timeout_ms" in w for w in sp.warnings))
        with self.assertRaisesRegex(ValueError, "unknown failed_peer_id"):
            sp.failover_plan("ghost")
        with self.assertRaises(ValueError):
            sp.failover_plan("bad\nid")
        loose = mp.plan_mesh_parallel([_peer("a", 20)], _dense(16, 500, 400, 10), stage_timeout_ms=5000.0)
        self.assertEqual((loose.stage_timeout_exceeded, loose.warnings), (False, ()))

    def test_validation_rejections(self) -> None:
        m2 = _dense(n_layers=2)
        pa = [_peer("a")]
        huge = 10**400
        calls = [
            lambda: mp.MeshPeer("a", True, 100.0, 10.0, 0.5),
            lambda: mp.MeshPeer("a", 10 * GB, False, 10.0, 0.5),
            lambda: mp.MeshPeer("a", 10 * GB, 100.0, True, 0.5),
            lambda: mp.MeshPeer("a", 10 * GB, 100.0, 10.0, False),
            lambda: mp.MeshPeer("a", 10 * GB, 100.0, 10.0, 0.5, healthy=1),
            lambda: mp.ModelSpec(True, 100, 0, 0, 64),
            lambda: mp.plan_mesh_parallel(pa, m2, reserve_frac=False),
            lambda: mp.plan_mesh_parallel(pa, m2, stage_timeout_ms=True),
            lambda: mp.MeshPeer("a", huge, 100.0, 10.0, 0.5),
            lambda: mp.MeshPeer("a", 10 * GB, huge, 10.0, 0.5),
            lambda: mp.MeshPeer("a", 10 * GB, 100.0, huge, 0.5),
            lambda: mp.ModelSpec(4, huge, 0, 0, 64),
            lambda: mp.plan_mesh_parallel(pa, m2, stage_timeout_ms=huge),
            lambda: _peer("a", free_gb=0),
            lambda: _peer("a", mem_bw=0.0),
            lambda: _peer("a", link_bw=-1.0),
            lambda: _peer("a", rtt_ms=-0.1),
            lambda: mp.plan_mesh_parallel(pa, m2, reserve_frac=1.0),
            lambda: mp.plan_mesh_parallel(pa, m2, reserve_frac=-0.1),
            lambda: mp.plan_mesh_parallel(pa, m2, stage_timeout_ms=0.0),
        ]
        for fn in calls:
            with self.subTest(fn=fn):
                with self.assertRaises(ValueError):
                    fn()
        for bad in (math.nan, math.inf, -math.inf):
            for fn in (
                lambda b=bad: mp.MeshPeer("a", 10 * GB, b, 10.0, 0.5),
                lambda b=bad: mp.MeshPeer("a", 10 * GB, 100.0, b, 0.5),
                lambda b=bad: mp.MeshPeer("a", 10 * GB, 100.0, 10.0, b),
                lambda b=bad: mp.plan_mesh_parallel(pa, m2, reserve_frac=b),
                lambda b=bad: mp.plan_mesh_parallel(pa, m2, stage_timeout_ms=b),
            ):
                with self.assertRaises(ValueError):
                    fn()
        for bad_id in ("", "   ", "a\nb", "a\x00b", "a\x1bb", "a\x7fb", " a", "a "):
            with self.assertRaises(ValueError):
                _peer(bad_id)
        with self.assertRaisesRegex(ValueError, "duplicate peer_id"):
            mp.plan_mesh_parallel([_peer("dup"), _peer("dup", healthy=False)], m2)

    def test_json_receipt_and_cli(self) -> None:
        text = mp.plan_mesh_parallel([_peer("a", 12), _peer("b", 12)], _dense(32, 500, 400, 10), mode="pipeline").to_json()
        self.assertTrue(text.isascii())
        loaded = json.loads(text, parse_constant=mp._reject_json_constant)
        self.assertEqual((loaded["schema"], loaded["mode"], loaded["act_quant"], loaded["stage_count"]), (mp.SCHEMA, "pipeline", "q8_0", 2))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for bad_val in ("NaN", "Infinity", "-Infinity"):
                p = root / f"bad_{bad_val}.json"
                p.write_text('{"peers":[{"peer_id":"a","free_vram_bytes":10000000000,' f'"mem_bw_gbps":{bad_val},"link_bw_gbps":10,"link_rtt_ms":0.5}}' '],"model":{"n_layers":2,"layer_bytes":1000,"non_layer_bytes":0,"kv_bytes_per_layer":0,"hidden_bytes_per_token":64}}', encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "non-finite JSON constant"):
                    mp.load_spec_json(p)

            spec = {"peers": [_peer("n0", 16, 200).to_dict(), _peer("n1", 16, 150).to_dict(), _peer("n2", 16, 100).to_dict()], "model": _dense(32, 500, 400, 10).to_dict(), "mode": "pipeline", "act_quant": "q4_0"}
            sp = root / "spec.json"
            sp.write_text(json.dumps(spec), encoding="utf-8")
            r_ok = _cli("--spec", str(sp), "--json")
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            out = json.loads(r_ok.stdout, parse_constant=mp._reject_json_constant)
            self.assertEqual((out["schema"], out["act_quant"]), (mp.SCHEMA, "q4_0"))

            r_fail = _cli("--spec", str(sp), "--fail-peer", "n1", "--json")
            self.assertEqual(r_fail.returncode, 0, r_fail.stderr)
            of = json.loads(r_fail.stdout, parse_constant=mp._reject_json_constant)
            self.assertEqual((of["is_failover"], of["failover_from_peer"]), (True, "n1"))

            bad_utf8 = root / "bad.json"
            bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
            huge_spec = root / "huge.json"
            huge_spec.write_text('{"peers":[{"peer_id":"a","free_vram_bytes":' + ("9" * 401) + ',"mem_bw_gbps":100,"link_bw_gbps":10,"link_rtt_ms":0.5}],"model":{"n_layers":2,"layer_bytes":1000,"non_layer_bytes":0,"kv_bytes_per_layer":0,"hidden_bytes_per_token":64}}', encoding="utf-8")
            infeas = root / "infeas.json"
            infeas.write_text(json.dumps({"peers": [_peer("a", 12).to_dict(), _peer("b", 12).to_dict()], "model": _dense(32, 500, 400, 10).to_dict()}), encoding="utf-8")
            for args, needle in (
                (("--spec", str(root / "missing.json")), "ERROR:"),
                (("--spec", str(bad_utf8)), "ERROR:"),
                (("--spec", str(huge_spec)), "ERROR:"),
                (("--spec", str(infeas), "--fail-peer", "b"), "INFEASIBLE_CLUSTER"),
            ):
                r = _cli(*args)
                self.assertEqual(r.returncode, 2)
                self.assertIn(needle, r.stderr)


if __name__ == "__main__":
    unittest.main()
