#!/usr/bin/env python3
"""
Runtime and CLI integration tests for SV-04 wiring in mesh_split.py & sandrune split.

Covers:
  - Live loopback TCP RPC peer probing (healthy, unreachable, dedup, DNS rebinding)
  - Public / link-local / cloud metadata host fail-closed rejection (169.254.169.254, 8.8.8.8, etc.)
  - build_parallel_exec_plan(): --rpc + --tensor-split argv, sum == 1.0 within 5e-4,
    [RPC_0..RPC_N, local] ordering, local short-circuit, link-budget timeout flag,
    trusted_only & DERP gating
  - Fail-closed vs --allow-fallback re-planning (including infeasible survivor refusal)
  - sandrune split --dry-run / --verify-peers / --allow-fallback / --exec CLI integration
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import importlib.machinery
import importlib.util
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
import unittest
from unittest import mock

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mesh_split  # noqa: E402


def _load_sandrune_cli():
    loader = importlib.machinery.SourceFileLoader("_sandrune_cli_runtime_test", str(_HERE / "sandrune"))
    spec = importlib.util.spec_from_loader("_sandrune_cli_runtime_test", loader)
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load tools/sandrune/sandrune")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_sandrune_cli_runtime_test"] = mod
    loader.exec_module(mod)
    return mod


@contextmanager
def _loopback_tcp_listener():
    """Start a minimal live TCP listener on 127.0.0.1:<ephemeral>."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.2)
    port = int(srv.getsockname()[1])
    stop = threading.Event()

    def _accept_loop() -> None:
        while not stop.is_set():
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.close()
            except OSError:
                pass

    thread = threading.Thread(target=_accept_loop, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        stop.set()
        try:
            srv.close()
        except OSError:
            pass
        thread.join(timeout=1.5)


def _unused_loopback_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


def _make_node(
    node_id: str,
    name: str,
    host: str,
    port: int,
    *,
    budget_gib: float = 16.0,
    bw_gbs: float = 150.0,
    is_local: bool = False,
    role: str = "rpc-worker",
    transport: str = "loopback",
    source: str = "saved",
    link_mode: str = "direct",
    tailnet_verified: bool = False,
    latency_ms: float = 0.5,
) -> dict:
    return {
        "id": node_id,
        "node_id": node_id,
        "name": name,
        "host": host,
        "port": 8080,
        "scheme": "http",
        "role": role,
        "status": "online",
        "online": True,
        "is_local": is_local,
        "transport": transport,
        "source": source,
        "link_mode": link_mode,
        "tailnet_verified": tailnet_verified,
        "safe_budget_gib": budget_gib,
        "peak_bw_gbs": bw_gbs,
        "latency_ms": latency_ms,
        "rpc": {"active": True, "port": port, "free_gib": budget_gib},
    }


def _extract_flag_value(argv: list[str], flag: str) -> str:
    idx = argv.index(flag)
    return argv[idx + 1]


class TestProbeRpcPeers(unittest.TestCase):
    def test_healthy_loopback_peers_and_dedup(self) -> None:
        with _loopback_tcp_listener() as p1, _loopback_tcp_listener() as p2:
            ep1 = f"127.0.0.1:{p1}"
            ep2 = f"127.0.0.1:{p2}"
            res = mesh_split.probe_rpc_peers([ep1, ep2, ep1], timeout=1.0)
            self.assertEqual(list(res.keys()), [ep1, ep2])
            for ep in (ep1, ep2):
                entry = res[ep]
                self.assertTrue(entry["reachable"])
                self.assertEqual(entry["pinned_ip"], "127.0.0.1")
                self.assertEqual(entry["transport"], "loopback")
                self.assertIsNotNone(entry["rtt_ms"])
                self.assertGreaterEqual(entry["rtt_ms"], 0.0)
                self.assertIsNone(entry["error"])

    def test_unreachable_loopback_peer_reports_down(self) -> None:
        dead_port = _unused_loopback_port()
        ep = f"127.0.0.1:{dead_port}"
        res = mesh_split.probe_rpc_peers([ep], timeout=0.5)
        self.assertIn(ep, res)
        self.assertFalse(res[ep]["reachable"])
        self.assertIsNone(res[ep]["rtt_ms"])
        self.assertTrue(res[ep]["error"])

    def test_rejects_public_metadata_and_malformed_hosts(self) -> None:
        bad_endpoints = [
            "169.254.169.254:50052",
            "169.254.0.1:50052",
            "8.8.8.8:50052",
            "1.1.1.1:50052",
            "[fe80::1]:50052",
            "0.0.0.0:50052",
            "evil.example.com:50052",
            "http://127.0.0.1:50052",
            "127.0.0.1:50052\n",
            "",
        ]
        for bad in bad_endpoints:
            with self.assertRaises(ValueError, msg=bad):
                mesh_split.probe_rpc_peers([bad], timeout=0.5)

        for bad_timeout in (0.0, -1.0, 99.0, float("nan"), True):
            with self.assertRaises(ValueError, msg=repr(bad_timeout)):
                mesh_split.probe_rpc_peers(["127.0.0.1:50052"], timeout=bad_timeout)

    def test_dns_rebinding_to_metadata_or_public_rejected(self) -> None:
        for rebind_ip in ("169.254.169.254", "8.8.8.8"):
            fake_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (rebind_ip, 50052))]
            with mock.patch.object(mesh_split.mesh.socket, "getaddrinfo", return_value=fake_info):
                with self.assertRaises(ValueError, msg=rebind_ip):
                    mesh_split.probe_rpc_peers(["rogue.ts.net:50052"], timeout=0.5)


class TestBuildParallelExecPlan(unittest.TestCase):
    def test_healthy_loopback_peers_emit_valid_argv_and_unit_sum(self) -> None:
        with _loopback_tcp_listener() as p1, _loopback_tcp_listener() as p2:
            nodes = [
                _make_node("peer-a", "LoopA", "127.0.0.1", p1, budget_gib=14.0, bw_gbs=200.0),
                _make_node("peer-b", "LoopB", "127.0.0.1", p2, budget_gib=14.0, bw_gbs=120.0),
            ]
            spec = mesh_split.estimate_model_requirements(
                "test-20G", weights_gib=20.0, n_layers=40, n_ctx=8192, allow_fs_probe=False,
            )
            plan = mesh_split.build_parallel_exec_plan(
                nodes,
                spec,
                strategy="pipeline",
                verify_peers=True,
                probe_timeout_s=1.0,
            )
            self.assertEqual(plan["schema"], "sandrune.mesh_parallel_exec.v1")
            self.assertEqual(plan["strategy"], "rpc_split")
            self.assertEqual(plan["parallel_mode"], "pipeline")
            self.assertTrue(plan["is_split"])
            self.assertFalse(plan["is_failover"])
            self.assertTrue(plan["link_budget"]["ok"])

            argv = plan["llama_server_argv"]
            rpc_val = _extract_flag_value(argv, "--rpc")
            ts_val = _extract_flag_value(argv, "--tensor-split")
            rpc_items = rpc_val.split(",")
            weights = [float(x) for x in ts_val.split(",")]
            self.assertEqual(len(rpc_items), 2)
            self.assertEqual(set(rpc_items), {f"127.0.0.1:{p1}", f"127.0.0.1:{p2}"})
            self.assertEqual(len(weights), 2)
            self.assertLessEqual(abs(sum(weights) - 1.0), 5e-4)
            for ep in rpc_items:
                self.assertTrue(plan["probe_results"][ep]["reachable"])

    def test_three_loopback_peers_tensor_split_sums_within_5e4(self) -> None:
        with _loopback_tcp_listener() as p1, _loopback_tcp_listener() as p2, _loopback_tcp_listener() as p3:
            nodes = [
                _make_node("peer-1", "N1", "127.0.0.1", p1, budget_gib=12.0, bw_gbs=100.0),
                _make_node("peer-2", "N2", "127.0.0.1", p2, budget_gib=12.0, bw_gbs=100.0),
                _make_node("peer-3", "N3", "127.0.0.1", p3, budget_gib=12.0, bw_gbs=100.0),
            ]
            spec = mesh_split.estimate_model_requirements(
                "test-24G", weights_gib=24.0, n_layers=36, n_ctx=4096, allow_fs_probe=False,
            )
            plan = mesh_split.build_parallel_exec_plan(
                nodes,
                spec,
                strategy="pipeline",
                verify_peers=True,
                probe_timeout_s=1.0,
            )
            weights = [float(x) for x in plan["tensor_split_arg"].split(",")]
            self.assertEqual(len(weights), 3)
            self.assertLessEqual(abs(sum(weights) - 1.0), 5e-4)
            # Every peer is replaceable by the remaining two since 2 * 12 * 0.9 = 21.6 < 24 -> none feasible solo
            self.assertIsInstance(plan["failover_order"], list)

    def test_remote_plus_local_ordering_matches_llama_cpp(self) -> None:
        with _loopback_tcp_listener() as p_remote:
            nodes = [
                _make_node(
                    "peer-local", "LocalBox", "127.0.0.1", 50052,
                    budget_gib=18.0, bw_gbs=300.0, is_local=True, role="serving", source="local",
                ),
                _make_node(
                    "peer-remote", "RemoteBox", "127.0.0.1", p_remote,
                    budget_gib=18.0, bw_gbs=150.0, is_local=False, role="rpc-worker", source="saved",
                ),
            ]
            spec = mesh_split.estimate_model_requirements(
                "test-26G", weights_gib=26.0, n_layers=64, n_ctx=8192, allow_fs_probe=False,
            )
            plan = mesh_split.build_parallel_exec_plan(
                nodes,
                spec,
                strategy="pipeline",
                verify_peers=True,
                probe_timeout_s=1.0,
            )
            self.assertEqual(plan["rpc_endpoints"], [f"127.0.0.1:{p_remote}"])
            self.assertEqual(plan["tensor_split_order"], ["RemoteBox", "LocalBox"])
            weights = [float(x) for x in plan["tensor_split_arg"].split(",")]
            self.assertEqual(len(weights), 2)
            self.assertLessEqual(abs(sum(weights) - 1.0), 5e-4)

    def test_unreachable_peer_fails_closed_without_fallback(self) -> None:
        dead_port = _unused_loopback_port()
        with _loopback_tcp_listener() as alive_port:
            nodes = [
                _make_node("peer-alive", "Alive", "127.0.0.1", alive_port, budget_gib=20.0, bw_gbs=120.0),
                _make_node("peer-dead", "Dead", "127.0.0.1", dead_port, budget_gib=20.0, bw_gbs=200.0),
            ]
            spec = mesh_split.estimate_model_requirements(
                "test-22G", weights_gib=22.0, n_layers=40, n_ctx=4096, allow_fs_probe=False,
            )
            with self.assertRaises(mesh_split.RpcPreflightError) as ctx:
                mesh_split.build_parallel_exec_plan(
                    nodes,
                    spec,
                    strategy="pipeline",
                    verify_peers=True,
                    allow_fallback=False,
                    probe_timeout_s=0.5,
                )
            self.assertIn(f"127.0.0.1:{dead_port}", str(ctx.exception))
            self.assertEqual(len(ctx.exception.dead_peers), 1)
            self.assertEqual(ctx.exception.dead_peers[0]["name"], "Dead")

    def test_unreachable_peer_fallback_replans_onto_surviving_peer(self) -> None:
        dead_port = _unused_loopback_port()
        with _loopback_tcp_listener() as alive_port:
            # Survivor (24G * 0.9 = 21.6G usable) fits the 10G model cleanly alone.
            nodes = [
                _make_node("peer-alive", "Alive", "127.0.0.1", alive_port, budget_gib=24.0, bw_gbs=120.0),
                _make_node("peer-dead", "Dead", "127.0.0.1", dead_port, budget_gib=24.0, bw_gbs=200.0),
            ]
            spec = mesh_split.estimate_model_requirements(
                "test-10G", weights_gib=10.0, n_layers=32, n_ctx=4096, allow_fs_probe=False,
            )
            plan = mesh_split.build_parallel_exec_plan(
                nodes,
                spec,
                strategy="pipeline",
                verify_peers=True,
                allow_fallback=True,
                probe_timeout_s=0.5,
            )
            self.assertTrue(plan["is_failover"])
            self.assertEqual(plan["parallel_mode"], "local")
            self.assertEqual(plan["rpc_endpoints"], [f"127.0.0.1:{alive_port}"])
            self.assertEqual(len(plan["dropped_peers"]), 1)
            self.assertEqual(plan["dropped_peers"][0]["name"], "Dead")
            weights = [float(x) for x in plan["tensor_split_arg"].split(",")]
            self.assertLessEqual(abs(sum(weights) - 1.0), 5e-4)

    def test_unreachable_peer_fallback_refuses_when_survivor_too_small(self) -> None:
        dead_port = _unused_loopback_port()
        with _loopback_tcp_listener() as alive_port:
            nodes = [
                _make_node("peer-alive", "Alive", "127.0.0.1", alive_port, budget_gib=14.0, bw_gbs=120.0),
                _make_node("peer-dead", "Dead", "127.0.0.1", dead_port, budget_gib=14.0, bw_gbs=200.0),
            ]
            spec = mesh_split.estimate_model_requirements(
                "test-20G", weights_gib=20.0, n_layers=40, n_ctx=4096, allow_fs_probe=False,
            )
            with self.assertRaises(ValueError) as ctx:
                mesh_split.build_parallel_exec_plan(
                    nodes,
                    spec,
                    strategy="pipeline",
                    verify_peers=True,
                    allow_fallback=True,
                    probe_timeout_s=0.5,
                )
            self.assertIn("INFEASIBLE_CLUSTER", str(ctx.exception))

    def test_public_and_metadata_nodes_rejected_even_with_fallback(self) -> None:
        spec = mesh_split.estimate_model_requirements(
            "test-10G", weights_gib=10.0, n_layers=32, n_ctx=4096, allow_fs_probe=False,
        )
        for bad_ip in ("169.254.169.254", "8.8.8.8"):
            nodes = [
                _make_node(
                    "peer-bad", "BadHost", bad_ip, 50052,
                    budget_gib=32.0, bw_gbs=200.0, transport="tailnet", source="saved",
                ),
            ]
            for verify in (False, True):
                with self.assertRaises(ValueError, msg=f"{bad_ip} verify={verify}"):
                    mesh_split.build_parallel_exec_plan(
                        nodes,
                        spec,
                        strategy="auto",
                        verify_peers=verify,
                        allow_fallback=True,
                        probe_timeout_s=0.5,
                    )

    def test_local_short_circuit_and_stage_timeout_budget(self) -> None:
        nodes = [
            _make_node(
                "peer-local", "LocalBox", "127.0.0.1", 50052,
                budget_gib=32.0, bw_gbs=400.0, is_local=True, role="serving", source="local",
            ),
        ]
        spec = mesh_split.estimate_model_requirements(
            "test-8G", weights_gib=8.0, n_layers=32, n_ctx=4096, allow_fs_probe=False,
        )
        ok_plan = mesh_split.build_parallel_exec_plan(nodes, spec, strategy="auto", stage_timeout_ms=5000.0)
        self.assertEqual(ok_plan["strategy"], "local")
        self.assertEqual(ok_plan["parallel_mode"], "local")
        self.assertFalse(ok_plan["is_split"])
        self.assertNotIn("--rpc", ok_plan["llama_server_argv"])
        self.assertTrue(ok_plan["link_budget"]["ok"])

        slow_plan = mesh_split.build_parallel_exec_plan(nodes, spec, strategy="auto", stage_timeout_ms=0.01)
        self.assertFalse(slow_plan["link_budget"]["ok"])
        self.assertTrue(slow_plan["link_budget"]["stage_timeout_exceeded"])
        self.assertTrue(slow_plan["warnings"])

    def test_untrusted_mdns_excluded_and_derp_gated(self) -> None:
        nodes = [
            _make_node(
                "peer-local", "LocalBox", "127.0.0.1", 50052,
                budget_gib=32.0, bw_gbs=400.0, is_local=True, role="serving", source="local",
            ),
            _make_node(
                "peer-mdns", "RogueLan", "192.168.1.99", 50052,
                budget_gib=128.0, bw_gbs=900.0, transport="lan", source="mdns", tailnet_verified=False,
            ),
            _make_node(
                "peer-derp", "DerpBox", "100.64.0.9", 50052,
                budget_gib=64.0, bw_gbs=200.0, transport="tailnet", source="tailnet",
                link_mode="relay:lax", tailnet_verified=True,
            ),
        ]
        spec = mesh_split.estimate_model_requirements(
            "test-8G", weights_gib=8.0, n_layers=32, n_ctx=4096, allow_fs_probe=False,
        )
        plan = mesh_split.build_parallel_exec_plan(nodes, spec, strategy="auto", allow_derp=False)
        reasons = {e["name"]: e["reason"] for e in plan["excluded_nodes"]}
        self.assertEqual(reasons.get("RogueLan"), "untrusted_node")
        self.assertEqual(reasons.get("DerpBox"), "derp_relay_blocked")
        self.assertEqual(plan["derp_blocked_count"], 1)


class TestSandruneSplitCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _load_sandrune_cli()

    def _make_args(self, **overrides) -> argparse.Namespace:
        defaults = {
            "model": "20G",
            "weights_gib": None,
            "layers": 40,
            "ctx": 4096,
            "kv": "q8_0",
            "strategy": "pipeline",
            "max_nodes": 4,
            "allow_derp": False,
            "act_quant": "q8_0",
            "stage_timeout_ms": 5000.0,
            "verify_peers": False,
            "allow_fallback": False,
            "probe_timeout": 0.5,
            "no_mdns": True,
            "no_tailnet": True,
            "preview": False,
            "dry_run": True,
            "do_exec": False,
            "json": True,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_cli_dry_run_json_healthy_loopback(self) -> None:
        with _loopback_tcp_listener() as p1, _loopback_tcp_listener() as p2:
            topo = {
                "nodes": [
                    _make_node("peer-a", "LoopA", "127.0.0.1", p1, budget_gib=14.0, bw_gbs=200.0),
                    _make_node("peer-b", "LoopB", "127.0.0.1", p2, budget_gib=14.0, bw_gbs=120.0),
                ]
            }
            fake_mesh = mock.Mock()
            fake_mesh.discover_mesh_topology.return_value = topo
            out = io.StringIO()
            with mock.patch.object(self.cli, "_load_mesh_module", return_value=fake_mesh), redirect_stdout(out):
                self.cli.cmd_split(self._make_args(verify_peers=True))
            payload = json.loads(out.getvalue())
            self.assertEqual(payload["schema"], "sandrune.mesh_parallel_exec.v1")
            self.assertEqual(payload["strategy"], "rpc_split")
            argv = payload["llama_server_argv"]
            weights = [float(x) for x in _extract_flag_value(argv, "--tensor-split").split(",")]
            self.assertLessEqual(abs(sum(weights) - 1.0), 5e-4)

    def test_cli_verify_peers_fails_closed_then_recovers_with_fallback(self) -> None:
        dead_port = _unused_loopback_port()
        with _loopback_tcp_listener() as alive_port:
            topo = {
                "nodes": [
                    _make_node("peer-alive", "Alive", "127.0.0.1", alive_port, budget_gib=24.0, bw_gbs=120.0),
                    _make_node("peer-dead", "Dead", "127.0.0.1", dead_port, budget_gib=24.0, bw_gbs=200.0),
                ]
            }
            fake_mesh = mock.Mock()
            fake_mesh.discover_mesh_topology.return_value = topo

            err = io.StringIO()
            with mock.patch.object(self.cli, "_load_mesh_module", return_value=fake_mesh), redirect_stderr(err):
                with self.assertRaises(SystemExit) as exc:
                    self.cli.cmd_split(self._make_args(model="10G", layers=32, verify_peers=True, allow_fallback=False))
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("unreachable", err.getvalue().lower())

            out = io.StringIO()
            with mock.patch.object(self.cli, "_load_mesh_module", return_value=fake_mesh), redirect_stdout(out):
                self.cli.cmd_split(self._make_args(model="10G", layers=32, verify_peers=True, allow_fallback=True))
            payload = json.loads(out.getvalue())
            self.assertTrue(payload["is_failover"])
            self.assertEqual(payload["rpc_endpoints"], [f"127.0.0.1:{alive_port}"])

    def test_cli_rejects_metadata_and_public_ips_and_conflicting_flags(self) -> None:
        for bad_ip in ("169.254.169.254", "8.8.8.8"):
            topo = {"nodes": [_make_node("peer-bad", "Bad", bad_ip, 50052, budget_gib=32.0, transport="tailnet")]}
            fake_mesh = mock.Mock()
            fake_mesh.discover_mesh_topology.return_value = topo
            err = io.StringIO()
            with mock.patch.object(self.cli, "_load_mesh_module", return_value=fake_mesh), redirect_stderr(err):
                with self.assertRaises(SystemExit) as exc:
                    self.cli.cmd_split(self._make_args(model="10G", layers=32, verify_peers=True, allow_fallback=True))
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("rejected", err.getvalue().lower())

        err2 = io.StringIO()
        with redirect_stderr(err2):
            with self.assertRaises(SystemExit) as exc2:
                self.cli.cmd_split(self._make_args(dry_run=True, do_exec=True))
        self.assertEqual(exc2.exception.code, 2)

    def test_cli_dry_run_text_output(self) -> None:
        with _loopback_tcp_listener() as p1, _loopback_tcp_listener() as p2:
            topo = {
                "nodes": [
                    _make_node("peer-a", "LoopA", "127.0.0.1", p1, budget_gib=14.0, bw_gbs=200.0),
                    _make_node("peer-b", "LoopB", "127.0.0.1", p2, budget_gib=14.0, bw_gbs=120.0),
                ]
            }
            fake_mesh = mock.Mock()
            fake_mesh.discover_mesh_topology.return_value = topo
            out = io.StringIO()
            with mock.patch.object(self.cli, "_load_mesh_module", return_value=fake_mesh), redirect_stdout(out):
                self.cli.cmd_split(self._make_args(json=False, verify_peers=True))
            text = out.getvalue()
            self.assertIn("Parallel Plan (SV-04):", text)
            self.assertIn("--rpc", text)
            self.assertIn("--tensor-split", text)
            self.assertIn("ready", text)

    def test_cli_subprocess_split_help_and_dry_run(self) -> None:
        sandrune_bin = str(_HERE / "sandrune")
        help_res = subprocess.run(
            [sys.executable, sandrune_bin, "split", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(help_res.returncode, 0, help_res.stderr)
        for flag in ("--dry-run", "--exec", "--verify-peers", "--allow-fallback", "--probe-timeout"):
            self.assertIn(flag, help_res.stdout)

        dry_res = subprocess.run(
            [
                sys.executable, sandrune_bin, "split", "2G",
                "--dry-run", "--json", "--no-mdns", "--no-tailnet",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if dry_res.returncode == 0:
            payload = json.loads(dry_res.stdout)
            self.assertEqual(payload["schema"], "sandrune.mesh_parallel_exec.v1")
            self.assertEqual(payload["strategy"], "local")
            self.assertIn("llama_server_argv", payload)
        else:
            # When no local sandrune-node beacon is running, --dry-run must fail
            # closed with exit code 2 and a structured ERROR message (no traceback).
            self.assertEqual(dry_res.returncode, 2, dry_res.stderr)
            self.assertIn("INFEASIBLE_CLUSTER", dry_res.stderr)
            self.assertNotIn("Traceback", dry_res.stderr)


if __name__ == "__main__":
    unittest.main()
