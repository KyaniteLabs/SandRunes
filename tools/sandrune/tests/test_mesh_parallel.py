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

from tools.sandrune import mesh_parallel as mp

GB = 1_000_000_000


def _peer(
    peer_id: str,
    free_gb: float = 20.0,
    mem_bw: float = 100.0,
    link_bw: float = 10.0,
    rtt_ms: float = 0.5,
    healthy: bool = True,
) -> mp.MeshPeer:
    return mp.MeshPeer(
        peer_id=peer_id,
        free_vram_bytes=int(free_gb * GB),
        mem_bw_gbps=mem_bw,
        link_bw_gbps=link_bw,
        link_rtt_ms=rtt_ms,
        healthy=healthy,
    )


def _dense_model(
    n_layers: int = 32,
    layer_mb: int = 500,
    non_layer_mb: int = 500,
    kv_mb_per_layer: int = 10,
    hidden_bytes: int = 8192,
) -> mp.ModelSpec:
    mb = 1_000_000
    return mp.ModelSpec(
        n_layers=n_layers,
        layer_bytes=layer_mb * mb,
        non_layer_bytes=non_layer_mb * mb,
        kv_bytes_per_layer=kv_mb_per_layer * mb,
        hidden_bytes_per_token=hidden_bytes,
    )


def _moe_model(
    n_layers: int = 16,
    layer_mb: int = 1500,
    non_layer_mb: int = 500,
    kv_mb_per_layer: int = 10,
    hidden_bytes: int = 4096,
    n_experts: int = 8,
    active_experts: int = 2,
) -> mp.ModelSpec:
    mb = 1_000_000
    return mp.ModelSpec(
        n_layers=n_layers,
        layer_bytes=layer_mb * mb,
        non_layer_bytes=non_layer_mb * mb,
        kv_bytes_per_layer=kv_mb_per_layer * mb,
        hidden_bytes_per_token=hidden_bytes,
        is_moe=True,
        n_experts=n_experts,
        active_experts=active_experts,
    )


class TestMeshParallel(unittest.TestCase):
    def test_single_node_local_short_circuit(self) -> None:
        peers = [_peer("node-a", free_gb=24, mem_bw=200), _peer("node-b", free_gb=12, mem_bw=80)]
        model = _dense_model(n_layers=16, layer_mb=500, non_layer_mb=400, kv_mb_per_layer=10)
        plan = mp.plan_mesh_parallel(peers, model, mode="auto")
        self.assertEqual(plan.schema, mp.SCHEMA)
        self.assertEqual(plan.mode, "local")
        self.assertEqual(len(plan.stages), 1)
        self.assertEqual(plan.stages[0]["peer_id"], "node-a")
        self.assertEqual(plan.network_ms, 0.0)
        self.assertEqual(len(plan.hops), 0)
        self.assertLessEqual(plan.stages[0]["assigned_vram_bytes"], plan.stages[0]["usable_vram_bytes"])

    def test_two_peer_pipeline_obeys_vram_budget(self) -> None:
        peers = [_peer("p0", free_gb=12, mem_bw=150), _peer("p1", free_gb=12, mem_bw=100)]
        model = _dense_model(n_layers=32, layer_mb=500, non_layer_mb=500, kv_mb_per_layer=10)
        plan = mp.plan_mesh_parallel(peers, model, mode="pipeline", reserve_frac=0.10)
        self.assertEqual(plan.mode, "pipeline")
        self.assertEqual(len(plan.stages), 2)
        total_layers = sum(s["layer_count"] for s in plan.stages)
        self.assertEqual(total_layers, 32)
        self.assertEqual(plan.stages[0]["layers_start"], 0)
        self.assertEqual(plan.stages[-1]["layers_end"], 31)
        self.assertEqual(plan.stages[0]["layers_end"] + 1, plan.stages[1]["layers_start"])
        for st in plan.stages:
            self.assertLessEqual(st["assigned_vram_bytes"], st["usable_vram_bytes"])
        self.assertGreater(plan.tokens_per_sec, 0.0)
        self.assertEqual(len(plan.hops), 2)

    def test_three_peer_pipeline_obeys_vram_budget(self) -> None:
        peers = [
            _peer("p0", free_gb=10, mem_bw=200),
            _peer("p1", free_gb=10, mem_bw=120),
            _peer("p2", free_gb=10, mem_bw=80),
        ]
        model = _dense_model(n_layers=36, layer_mb=550, non_layer_mb=600, kv_mb_per_layer=15)
        plan = mp.plan_mesh_parallel(peers, model, mode="auto", reserve_frac=0.10)
        self.assertEqual(plan.mode, "pipeline")
        self.assertEqual(len(plan.stages), 3)
        self.assertEqual(sum(s["layer_count"] for s in plan.stages), 36)
        self.assertEqual(len(plan.hops), 3)
        for st in plan.stages:
            self.assertLessEqual(st["assigned_vram_bytes"], st["usable_vram_bytes"])
        self.assertGreater(plan.network_ms, 0.0)

    def test_moe_expert_selected_on_fast_link(self) -> None:
        peers = [
            _peer("m0", free_gb=18, mem_bw=100, link_bw=40.0, rtt_ms=0.05),
            _peer("m1", free_gb=18, mem_bw=100, link_bw=40.0, rtt_ms=0.05),
        ]
        model = _moe_model()
        plan_auto = mp.plan_mesh_parallel(peers, model, mode="auto", act_quant="q8_0")
        plan_pipe = mp.plan_mesh_parallel(peers, model, mode="pipeline", act_quant="q8_0")
        plan_exp = mp.plan_mesh_parallel(peers, model, mode="expert", act_quant="q8_0")
        self.assertLess(plan_exp.step_ms, plan_pipe.step_ms)
        self.assertIn(plan_auto.mode, ("expert", "tensor"))
        self.assertLessEqual(plan_auto.step_ms, plan_pipe.step_ms)
        self.assertEqual(sum(s["experts_assigned"] for s in plan_exp.stages), model.n_experts)

    def test_moe_pipeline_beats_expert_on_high_rtt_link(self) -> None:
        peers = [
            _peer("m0", free_gb=18, mem_bw=100, link_bw=10.0, rtt_ms=5.0),
            _peer("m1", free_gb=18, mem_bw=100, link_bw=10.0, rtt_ms=5.0),
        ]
        model = _moe_model()
        plan_auto = mp.plan_mesh_parallel(peers, model, mode="auto", act_quant="q8_0")
        plan_exp = mp.plan_mesh_parallel(peers, model, mode="expert", act_quant="q8_0")
        self.assertEqual(plan_auto.mode, "pipeline")
        self.assertLess(plan_auto.step_ms, plan_exp.step_ms)

    def test_quantized_activation_transfer_speedup(self) -> None:
        peers = [
            _peer("p0", free_gb=12, mem_bw=100, link_bw=1.0, rtt_ms=0.1),
            _peer("p1", free_gb=12, mem_bw=100, link_bw=1.0, rtt_ms=0.1),
        ]
        model = _dense_model(n_layers=32, layer_mb=500, non_layer_mb=400, kv_mb_per_layer=5, hidden_bytes=65536)
        p_f16 = mp.plan_mesh_parallel(peers, model, mode="pipeline", act_quant="f16")
        p_q8 = mp.plan_mesh_parallel(peers, model, mode="pipeline", act_quant="q8_0")
        p_q4 = mp.plan_mesh_parallel(peers, model, mode="pipeline", act_quant="q4_0")
        self.assertEqual(p_f16.act_bytes_per_hop, 65536)
        self.assertEqual(p_q8.act_bytes_per_hop, int(65536 * 0.53125))
        self.assertEqual(p_q4.act_bytes_per_hop, int(65536 * 0.28125))
        self.assertLess(p_q4.network_ms, p_q8.network_ms)
        self.assertLess(p_q8.network_ms, p_f16.network_ms)
        self.assertLess(p_q4.step_ms, p_q8.step_ms)
        self.assertLess(p_q8.step_ms, p_f16.step_ms)

    def test_tensor_mode_link_bw_gate(self) -> None:
        slow_peers = [
            _peer("t0", free_gb=14, mem_bw=200, link_bw=40.0, rtt_ms=0.05),
            _peer("t1", free_gb=14, mem_bw=200, link_bw=39.9, rtt_ms=0.05),
        ]
        fast_peers = [
            _peer("t0", free_gb=14, mem_bw=200, link_bw=40.0, rtt_ms=0.05),
            _peer("t1", free_gb=14, mem_bw=200, link_bw=100.0, rtt_ms=0.05),
        ]
        model = _dense_model(n_layers=32, layer_mb=500, non_layer_mb=400, kv_mb_per_layer=5)
        with self.assertRaisesRegex(ValueError, "TENSOR_MODE_REQUIRES_40GBPS"):
            mp.plan_mesh_parallel(slow_peers, model, mode="tensor")
        plan_ok = mp.plan_mesh_parallel(fast_peers, model, mode="tensor")
        self.assertEqual(plan_ok.mode, "tensor")
        self.assertEqual(len(plan_ok.stages), 2)
        for st in plan_ok.stages:
            self.assertLessEqual(st["assigned_vram_bytes"], st["usable_vram_bytes"])

    def test_unhealthy_peers_excluded(self) -> None:
        peers = [
            _peer("dead", free_gb=64, mem_bw=500, healthy=False),
            _peer("live-a", free_gb=12, mem_bw=150, healthy=True),
            _peer("live-b", free_gb=12, mem_bw=120, healthy=True),
        ]
        model = _dense_model(n_layers=32, layer_mb=500, non_layer_mb=400, kv_mb_per_layer=10)
        plan = mp.plan_mesh_parallel(peers, model, mode="auto")
        self.assertEqual(plan.excluded_unhealthy_peers, ("dead",))
        stage_ids = {s["peer_id"] for s in plan.stages}
        self.assertNotIn("dead", stage_ids)

    def test_failover_reroutes_and_degrades(self) -> None:
        peers = [
            _peer("n0", free_gb=16, mem_bw=200),
            _peer("n1", free_gb=16, mem_bw=150),
            _peer("n2", free_gb=16, mem_bw=100),
        ]
        model = _dense_model(n_layers=32, layer_mb=500, non_layer_mb=400, kv_mb_per_layer=10)
        base = mp.plan_mesh_parallel(peers, model, mode="pipeline")
        self.assertEqual(len(base.stages), 2)
        fp = base.failover_plan("n1")
        self.assertTrue(fp.is_failover)
        self.assertEqual(fp.failover_from_peer, "n1")
        self.assertNotIn("n1", {s["peer_id"] for s in fp.stages})
        self.assertEqual(sum(s["layer_count"] for s in fp.stages), 32)

        # Degrade pipeline -> local when remaining single peer fits.
        big_peers = [_peer("big", free_gb=24, mem_bw=200), _peer("small", free_gb=12, mem_bw=100)]
        small_model = _dense_model(n_layers=20, layer_mb=500, non_layer_mb=400, kv_mb_per_layer=10)
        pipe = mp.plan_mesh_parallel(big_peers, small_model, mode="pipeline")
        degraded = pipe.failover_plan("small")
        self.assertEqual(degraded.mode, "local")
        self.assertTrue(degraded.degraded)

    def test_infeasible_failover_fails_closed(self) -> None:
        peers = [_peer("a", free_gb=12, mem_bw=150), _peer("b", free_gb=12, mem_bw=120)]
        model = _dense_model(n_layers=32, layer_mb=500, non_layer_mb=400, kv_mb_per_layer=10)
        base = mp.plan_mesh_parallel(peers, model, mode="pipeline")
        with self.assertRaisesRegex(ValueError, "INFEASIBLE_CLUSTER"):
            base.failover_plan("b")
        with self.assertRaisesRegex(ValueError, "INFEASIBLE_CLUSTER"):
            mp.failover_plan(peers, model, "a", mode="pipeline")
        self.assertFalse(base.failover_by_peer["b"]["feasible"])

    def test_bool_rejection_everywhere(self) -> None:
        with self.assertRaises(ValueError):
            mp.MeshPeer("a", True, 100.0, 10.0, 0.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mp.MeshPeer("a", 10 * GB, False, 10.0, 0.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mp.MeshPeer("a", 10 * GB, 100.0, True, 0.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mp.MeshPeer("a", 10 * GB, 100.0, 10.0, False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mp.MeshPeer("a", 10 * GB, 100.0, 10.0, 0.5, healthy=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mp.ModelSpec(True, 100, 0, 0, 64)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mp.plan_mesh_parallel([_peer("a")], _dense_model(n_layers=2), reserve_frac=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mp.plan_mesh_parallel([_peer("a")], _dense_model(n_layers=2), stage_timeout_ms=True)  # type: ignore[arg-type]

    def test_nan_and_inf_rejection(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                mp.MeshPeer("a", 10 * GB, bad, 10.0, 0.5)
            with self.assertRaises(ValueError):
                mp.MeshPeer("a", 10 * GB, 100.0, bad, 0.5)
            with self.assertRaises(ValueError):
                mp.MeshPeer("a", 10 * GB, 100.0, 10.0, bad)
            with self.assertRaises(ValueError):
                mp.plan_mesh_parallel([_peer("a")], _dense_model(n_layers=2), reserve_frac=bad)
            with self.assertRaises(ValueError):
                mp.plan_mesh_parallel([_peer("a")], _dense_model(n_layers=2), stage_timeout_ms=bad)

    def test_huge_int_overflow_rejection(self) -> None:
        huge = 10**400
        with self.assertRaises(ValueError):
            mp.MeshPeer("a", huge, 100.0, 10.0, 0.5)
        with self.assertRaises(ValueError):
            mp.MeshPeer("a", 10 * GB, huge, 10.0, 0.5)
        with self.assertRaises(ValueError):
            mp.MeshPeer("a", 10 * GB, 100.0, huge, 0.5)
        with self.assertRaises(ValueError):
            mp.ModelSpec(4, huge, 0, 0, 64)
        with self.assertRaises(ValueError):
            mp.plan_mesh_parallel([_peer("a")], _dense_model(n_layers=2), stage_timeout_ms=huge)

    def test_non_positive_and_bounds_rejection(self) -> None:
        with self.assertRaises(ValueError):
            _peer("a", free_gb=0)
        with self.assertRaises(ValueError):
            _peer("a", mem_bw=0.0)
        with self.assertRaises(ValueError):
            _peer("a", link_bw=-1.0)
        with self.assertRaises(ValueError):
            _peer("a", rtt_ms=-0.1)
        with self.assertRaises(ValueError):
            mp.plan_mesh_parallel([_peer("a")], _dense_model(n_layers=2), reserve_frac=1.0)
        with self.assertRaises(ValueError):
            mp.plan_mesh_parallel([_peer("a")], _dense_model(n_layers=2), reserve_frac=-0.1)
        with self.assertRaises(ValueError):
            mp.plan_mesh_parallel([_peer("a")], _dense_model(n_layers=2), stage_timeout_ms=0.0)

    def test_peer_id_duplicate_empty_and_control_char_rejection(self) -> None:
        for bad_id in ("", "   ", "a\nb", "a\x00b", "a\x1bb", "a\x7fb", " a", "a "):
            with self.assertRaises(ValueError):
                _peer(bad_id)
        with self.assertRaisesRegex(ValueError, "duplicate peer_id"):
            mp.plan_mesh_parallel([_peer("dup"), _peer("dup", healthy=False)], _dense_model(n_layers=2))

    def test_dense_model_rejects_expert_mode(self) -> None:
        peers = [_peer("a", free_gb=12), _peer("b", free_gb=12)]
        with self.assertRaisesRegex(ValueError, "EXPERT_MODE_REQUIRES_MOE"):
            mp.plan_mesh_parallel(peers, _dense_model(), mode="expert")

    def test_json_parse_constant_rejects_nan_infinity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for bad_val in ("NaN", "Infinity", "-Infinity"):
                p = Path(td) / f"bad_{bad_val}.json"
                p.write_text(
                    '{"peers": [{"peer_id": "a", "free_vram_bytes": 10000000000, '
                    f'"mem_bw_gbps": {bad_val}, "link_bw_gbps": 10, "link_rtt_ms": 0.5}}], '
                    '"model": {"n_layers": 2, "layer_bytes": 1000, "non_layer_bytes": 0, '
                    '"kv_bytes_per_layer": 0, "hidden_bytes_per_token": 64}}',
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "non-finite JSON constant"):
                    mp.load_spec_json(p)

    def test_strict_json_receipt_and_ascii(self) -> None:
        peers = [_peer("a", free_gb=12), _peer("b", free_gb=12)]
        model = _dense_model(n_layers=32, layer_mb=500, non_layer_mb=400, kv_mb_per_layer=10)
        plan = mp.plan_mesh_parallel(peers, model, mode="pipeline")
        text = plan.to_json()
        self.assertTrue(text.isascii())
        loaded = json.loads(text, parse_constant=mp._reject_json_constant)
        self.assertEqual(loaded["schema"], mp.SCHEMA)
        self.assertEqual(loaded["mode"], "pipeline")
        self.assertEqual(loaded["act_quant"], "q8_0")
        self.assertEqual(loaded["stage_count"], 2)

    def test_cli_json_and_fail_peer(self) -> None:
        spec = {
            "peers": [
                _peer("n0", free_gb=16, mem_bw=200).to_dict(),
                _peer("n1", free_gb=16, mem_bw=150).to_dict(),
                _peer("n2", free_gb=16, mem_bw=100).to_dict(),
            ],
            "model": _dense_model(n_layers=32, layer_mb=500, non_layer_mb=400, kv_mb_per_layer=10).to_dict(),
            "mode": "pipeline",
            "act_quant": "q4_0",
        }
        with tempfile.TemporaryDirectory() as td:
            spec_path = Path(td) / "spec.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.mesh_parallel", "--spec", str(spec_path), "--json"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout, parse_constant=mp._reject_json_constant)
            self.assertEqual(out["schema"], mp.SCHEMA)
            self.assertEqual(out["act_quant"], "q4_0")

            proc_fail = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tools.sandrune.mesh_parallel",
                    "--spec",
                    str(spec_path),
                    "--fail-peer",
                    "n1",
                    "--json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_fail.returncode, 0, proc_fail.stderr)
            out_fail = json.loads(proc_fail.stdout, parse_constant=mp._reject_json_constant)
            self.assertTrue(out_fail["is_failover"])
            self.assertEqual(out_fail["failover_from_peer"], "n1")

    def test_cli_exit_2_on_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.json"
            r_miss = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.mesh_parallel", "--spec", str(missing)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_miss.returncode, 2)
            self.assertIn("ERROR:", r_miss.stderr)

            bad_utf8 = Path(td) / "bad.json"
            bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
            r_utf8 = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.mesh_parallel", "--spec", str(bad_utf8)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_utf8.returncode, 2)
            self.assertIn("ERROR:", r_utf8.stderr)

            huge_spec = Path(td) / "huge.json"
            huge_spec.write_text(
                '{"peers": [{"peer_id": "a", "free_vram_bytes": ' + ("9" * 401)
                + ', "mem_bw_gbps": 100, "link_bw_gbps": 10, "link_rtt_ms": 0.5}], '
                '"model": {"n_layers": 2, "layer_bytes": 1000, "non_layer_bytes": 0, '
                '"kv_bytes_per_layer": 0, "hidden_bytes_per_token": 64}}',
                encoding="utf-8",
            )
            r_huge = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.mesh_parallel", "--spec", str(huge_spec)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_huge.returncode, 2)
            self.assertIn("ERROR:", r_huge.stderr)

            infeas_spec = Path(td) / "infeas.json"
            infeas_spec.write_text(
                json.dumps({
                    "peers": [_peer("a", free_gb=12).to_dict(), _peer("b", free_gb=12).to_dict()],
                    "model": _dense_model(n_layers=32, layer_mb=500, non_layer_mb=400, kv_mb_per_layer=10).to_dict(),
                }),
                encoding="utf-8",
            )
            r_inf = subprocess.run(
                [sys.executable, "-m", "tools.sandrune.mesh_parallel", "--spec", str(infeas_spec), "--fail-peer", "b"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_inf.returncode, 2)
            self.assertIn("INFEASIBLE_CLUSTER", r_inf.stderr)

    def test_failover_rejects_unknown_and_invalid_peer_id(self) -> None:
        plan = mp.plan_mesh_parallel([_peer("a", free_gb=20)], _dense_model(n_layers=4, layer_mb=100))
        with self.assertRaisesRegex(ValueError, "unknown failed_peer_id"):
            plan.failover_plan("ghost")
        with self.assertRaises(ValueError):
            plan.failover_plan("bad\nid")

    def test_stage_timeout_flag_and_warning(self) -> None:
        peers = [_peer("a", free_gb=20, mem_bw=100)]
        model = _dense_model(n_layers=16, layer_mb=500, non_layer_mb=400, kv_mb_per_layer=10)
        tight = mp.plan_mesh_parallel(peers, model, stage_timeout_ms=1.0)
        self.assertTrue(tight.stage_timeout_exceeded)
        self.assertTrue(any("stage_timeout_ms" in w for w in tight.warnings))
        loose = mp.plan_mesh_parallel(peers, model, stage_timeout_ms=5000.0)
        self.assertFalse(loose.stage_timeout_exceeded)
        self.assertEqual(loose.warnings, ())


if __name__ == "__main__":
    unittest.main()
