#!/usr/bin/env python3
"""Runtime and CLI integration tests for SV-04 wiring in mesh_split.py & sandrune split."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
import json
import os
import socket
import tempfile
import threading
import unittest
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import mesh_split  # noqa: E402


@contextmanager
def _loopback_tcp_listener():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.2)
    stop = threading.Event()

    def _loop() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
                conn.close()
            except socket.timeout:
                continue
            except OSError:
                break

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    try:
        yield int(srv.getsockname()[1])
    finally:
        stop.set()
        try:
            srv.close()
        except OSError:
            pass
        t.join(timeout=1.5)


def _node(nid: str, name: str, host: str, port: int, *, budget_gib: float = 16.0, bw_gbs: float = 150.0,
          is_local: bool = False, role: str = "rpc-worker", transport: str = "loopback",
          source: str = "saved", link_mode: str = "direct", tailnet_verified: bool = False, latency_ms: float = 0.5) -> dict:
    return {"id": nid, "node_id": nid, "name": name, "host": host, "port": 8080, "scheme": "http", "role": role,
            "status": "online", "online": True, "is_local": is_local, "transport": transport, "source": source,
            "link_mode": link_mode, "tailnet_verified": tailnet_verified, "safe_budget_gib": budget_gib,
            "peak_bw_gbs": bw_gbs, "latency_ms": latency_ms, "rpc": {"active": True, "port": port, "free_gib": budget_gib}}


def _spec(name: str, weights_gib: float, n_layers: int = 40, n_ctx: int = 4096) -> dict:
    return mesh_split.estimate_model_requirements(name, weights_gib=weights_gib, n_layers=n_layers, n_ctx=n_ctx, allow_fs_probe=False)


class TestProbeRpcPeers(unittest.TestCase):
    def test_healthy_unreachable_and_rejections(self) -> None:
        with _loopback_tcp_listener() as p1, _loopback_tcp_listener() as p2:
            e1, e2 = f"127.0.0.1:{p1}", f"127.0.0.1:{p2}"
            res = mesh_split.probe_rpc_peers([e1, e2, e1], timeout=1.0)
            self.assertEqual(list(res.keys()), [e1, e2])
            for ep in (e1, e2):
                x = res[ep]
                self.assertTrue(x["reachable"] and x["pinned_ip"] == "127.0.0.1" and x["transport"] == "loopback" and x["rtt_ms"] is not None and x["rtt_ms"] >= 0.0 and x["error"] is None)
        dead_ep = f"127.0.0.1:{_ts.pick_free_port()}"
        dr = mesh_split.probe_rpc_peers([dead_ep], timeout=0.5)[dead_ep]
        self.assertTrue((not dr["reachable"]) and dr["rtt_ms"] is None and bool(dr["error"]))
        for bad in ("169.254.169.254:50052", "169.254.0.1:50052", "8.8.8.8:50052", "1.1.1.1:50052", "[fe80::1]:50052", "0.0.0.0:50052", "evil.example.com:50052", "http://127.0.0.1:50052", "127.0.0.1:50052\n", ""):
            with self.assertRaises(ValueError, msg=bad):
                mesh_split.probe_rpc_peers([bad], timeout=0.5)
        for bad_t in (0.0, -1.0, 99.0, float("nan"), True):
            with self.assertRaises(ValueError):
                mesh_split.probe_rpc_peers(["127.0.0.1:50052"], timeout=bad_t)
        for rip in ("169.254.169.254", "8.8.8.8"):
            with mock.patch.object(mesh_split.mesh.socket, "getaddrinfo", return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", (rip, 50052))]):
                with self.assertRaises(ValueError):
                    mesh_split.probe_rpc_peers(["rogue.ts.net:50052"], timeout=0.5)


class TestBuildParallelExecPlan(unittest.TestCase):
    def test_loopback_plans_ordering_and_unit_sum(self) -> None:
        with _loopback_tcp_listener() as p1, _loopback_tcp_listener() as p2, _loopback_tcp_listener() as p3:
            n2 = [_node("peer-a", "LoopA", "127.0.0.1", p1, budget_gib=14.0, bw_gbs=200.0), _node("peer-b", "LoopB", "127.0.0.1", p2, budget_gib=14.0, bw_gbs=120.0)]
            plan = mesh_split.build_parallel_exec_plan(n2, _spec("test-20G", 20.0, 40, 8192), strategy="pipeline", verify_peers=True, probe_timeout_s=1.0)
            self.assertTrue((plan["schema"], plan["strategy"], plan["parallel_mode"], plan["is_split"], plan["is_failover"], plan["link_budget"]["ok"]) == ("sandrune.mesh_parallel_exec.v1", "rpc_split", "pipeline", True, False, True))
            argv = plan["llama_server_argv"]
            ri = argv[argv.index("--rpc") + 1].split(",")
            ws = [float(x) for x in argv[argv.index("--tensor-split") + 1].split(",")]
            self.assertTrue(len(ri) == 2 and set(ri) == {f"127.0.0.1:{p1}", f"127.0.0.1:{p2}"} and len(ws) == 2 and abs(sum(ws) - 1.0) <= 5e-4 and all(plan["probe_results"][e]["reachable"] for e in ri))
            n3 = [_node(f"peer-{i}", f"N{i}", "127.0.0.1", p, budget_gib=12.0, bw_gbs=100.0) for i, p in enumerate((p1, p2, p3), 1)]
            p3_r = mesh_split.build_parallel_exec_plan(n3, _spec("test-24G", 24.0, 36, 4096), strategy="pipeline", verify_peers=True, probe_timeout_s=1.0)
            w3 = [float(x) for x in p3_r["tensor_split_arg"].split(",")]
            self.assertTrue(len(w3) == 3 and abs(sum(w3) - 1.0) <= 5e-4 and isinstance(p3_r["failover_order"], list))
            nl = [_node("peer-local", "LocalBox", "127.0.0.1", 50052, budget_gib=18.0, bw_gbs=300.0, is_local=True, role="serving", source="local"), _node("peer-remote", "RemoteBox", "127.0.0.1", p1, budget_gib=18.0, bw_gbs=150.0)]
            pl = mesh_split.build_parallel_exec_plan(nl, _spec("test-26G", 26.0, 64, 8192), strategy="pipeline", verify_peers=True, probe_timeout_s=1.0)
            self.assertTrue(pl["rpc_endpoints"] == [f"127.0.0.1:{p1}"] and pl["tensor_split_order"] == ["RemoteBox", "LocalBox"] and abs(sum(float(x) for x in pl["tensor_split_arg"].split(",")) - 1.0) <= 5e-4)

    def test_unreachable_fail_closed_fallback_and_gates(self) -> None:
        dp = _ts.pick_free_port()
        with _loopback_tcp_listener() as ap:
            n_tight = [_node("peer-alive", "Alive", "127.0.0.1", ap, budget_gib=20.0, bw_gbs=120.0), _node("peer-dead", "Dead", "127.0.0.1", dp, budget_gib=20.0, bw_gbs=200.0)]
            with self.assertRaises(mesh_split.RpcPreflightError) as ctx:
                mesh_split.build_parallel_exec_plan(n_tight, _spec("test-22G", 22.0), strategy="pipeline", verify_peers=True, allow_fallback=False, probe_timeout_s=0.5)
            self.assertTrue(f"127.0.0.1:{dp}" in str(ctx.exception) and len(ctx.exception.dead_peers) == 1 and ctx.exception.dead_peers[0]["name"] == "Dead")
            n_fit = [_node("peer-alive", "Alive", "127.0.0.1", ap, budget_gib=24.0, bw_gbs=120.0), _node("peer-dead", "Dead", "127.0.0.1", dp, budget_gib=24.0, bw_gbs=200.0)]
            pf = mesh_split.build_parallel_exec_plan(n_fit, _spec("test-10G", 10.0, 32), strategy="pipeline", verify_peers=True, allow_fallback=True, probe_timeout_s=0.5)
            self.assertTrue(pf["is_failover"] and pf["parallel_mode"] == "local" and pf["rpc_endpoints"] == [f"127.0.0.1:{ap}"] and pf["dropped_peers"][0]["name"] == "Dead" and abs(sum(float(x) for x in pf["tensor_split_arg"].split(",")) - 1.0) <= 5e-4)
            n_small = [_node("peer-alive", "Alive", "127.0.0.1", ap, budget_gib=14.0, bw_gbs=120.0), _node("peer-dead", "Dead", "127.0.0.1", dp, budget_gib=14.0, bw_gbs=200.0)]
            with self.assertRaises(ValueError) as ce:
                mesh_split.build_parallel_exec_plan(n_small, _spec("test-20G", 20.0), strategy="pipeline", verify_peers=True, allow_fallback=True, probe_timeout_s=0.5)
            self.assertIn("INFEASIBLE_CLUSTER", str(ce.exception))
        for bad_ip in ("169.254.169.254", "8.8.8.8"):
            for v in (False, True):
                with self.assertRaises(ValueError):
                    mesh_split.build_parallel_exec_plan([_node("peer-bad", "Bad", bad_ip, 50052, budget_gib=32.0, bw_gbs=200.0, transport="tailnet")], _spec("test-10G", 10.0, 32), strategy="auto", verify_peers=v, allow_fallback=True, probe_timeout_s=0.5)
        loc = [_node("peer-local", "LocalBox", "127.0.0.1", 50052, budget_gib=32.0, bw_gbs=400.0, is_local=True, role="serving", source="local")]
        okp = mesh_split.build_parallel_exec_plan(loc, _spec("test-8G", 8.0, 32), strategy="auto", stage_timeout_ms=5000.0)
        slp = mesh_split.build_parallel_exec_plan(loc, _spec("test-8G", 8.0, 32), strategy="auto", stage_timeout_ms=0.01)
        self.assertTrue((okp["strategy"], okp["parallel_mode"], okp["is_split"], okp["link_budget"]["ok"]) == ("local", "local", False, True) and "--rpc" not in okp["llama_server_argv"])
        self.assertTrue((not slp["link_budget"]["ok"]) and slp["link_budget"]["stage_timeout_exceeded"] and slp["warnings"])
        gate = mesh_split.build_parallel_exec_plan(
            [*loc, _node("peer-mdns", "RogueLan", "192.168.1.99", 50052, budget_gib=128.0, bw_gbs=900.0, transport="lan", source="mdns"),
             _node("peer-derp", "DerpBox", "100.64.0.9", 50052, budget_gib=64.0, bw_gbs=200.0, transport="tailnet", source="tailnet", link_mode="relay:lax", tailnet_verified=True)],
            _spec("test-8G", 8.0, 32), strategy="auto", allow_derp=False,
        )
        reasons = {e["name"]: e["reason"] for e in gate["excluded_nodes"]}
        self.assertEqual((reasons.get("RogueLan"), reasons.get("DerpBox"), gate["derp_blocked_count"]), ("untrusted_node", "derp_relay_blocked", 1))


class TestSandruneSplitCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _ts.load_cli_module("_sandrune_cli_runtime_test", "sandrune")

    def _args(self, **ov) -> argparse.Namespace:
        d = dict(model="20G", weights_gib=None, layers=40, ctx=4096, kv="q8_0", strategy="pipeline", max_nodes=4, allow_derp=False,
                 act_quant="q8_0", stage_timeout_ms=5000.0, verify_peers=False, allow_fallback=False, probe_timeout=0.5,
                 no_mdns=True, no_tailnet=True, preview=False, dry_run=True, do_exec=False, json=True)
        d.update(ov)
        return argparse.Namespace(**d)

    def test_cli_dry_run_fallback_errors_and_subprocess(self) -> None:
        with _loopback_tcp_listener() as p1, _loopback_tcp_listener() as p2:
            fm = mock.Mock(discover_mesh_topology=mock.Mock(return_value={"nodes": [_node("peer-a", "LoopA", "127.0.0.1", p1, budget_gib=14.0, bw_gbs=200.0), _node("peer-b", "LoopB", "127.0.0.1", p2, budget_gib=14.0, bw_gbs=120.0)]}))
            out, txt = io.StringIO(), io.StringIO()
            with mock.patch.object(self.cli, "_load_mesh_module", return_value=fm), redirect_stdout(out):
                self.cli.cmd_split(self._args(verify_peers=True))
            pl = json.loads(out.getvalue())
            av = pl["llama_server_argv"]
            self.assertTrue(pl["schema"] == "sandrune.mesh_parallel_exec.v1" and pl["strategy"] == "rpc_split" and abs(sum(float(x) for x in av[av.index("--tensor-split") + 1].split(",")) - 1.0) <= 5e-4)
            with mock.patch.object(self.cli, "_load_mesh_module", return_value=fm), redirect_stdout(txt):
                self.cli.cmd_split(self._args(json=False, verify_peers=True))
            self.assertTrue(all(s in txt.getvalue() for s in ("Parallel Plan (SV-04):", "--rpc", "--tensor-split", "ready")))

        dp = _ts.pick_free_port()
        with _loopback_tcp_listener() as ap:
            fm = mock.Mock(discover_mesh_topology=mock.Mock(return_value={"nodes": [_node("peer-alive", "Alive", "127.0.0.1", ap, budget_gib=24.0, bw_gbs=120.0), _node("peer-dead", "Dead", "127.0.0.1", dp, budget_gib=24.0, bw_gbs=200.0)]}))
            err, out = io.StringIO(), io.StringIO()
            with mock.patch.object(self.cli, "_load_mesh_module", return_value=fm), redirect_stderr(err), self.assertRaises(SystemExit) as ex:
                self.cli.cmd_split(self._args(model="10G", layers=32, verify_peers=True, allow_fallback=False))
            self.assertTrue(ex.exception.code == 2 and "unreachable" in err.getvalue().lower())
            with mock.patch.object(self.cli, "_load_mesh_module", return_value=fm), redirect_stdout(out):
                self.cli.cmd_split(self._args(model="10G", layers=32, verify_peers=True, allow_fallback=True))
            pl = json.loads(out.getvalue())
            self.assertTrue(pl["is_failover"] and pl["rpc_endpoints"] == [f"127.0.0.1:{ap}"])

        for bad_ip in ("169.254.169.254", "8.8.8.8"):
            fm = mock.Mock(discover_mesh_topology=mock.Mock(return_value={"nodes": [_node("peer-bad", "Bad", bad_ip, 50052, budget_gib=32.0, transport="tailnet")]}))
            err = io.StringIO()
            with mock.patch.object(self.cli, "_load_mesh_module", return_value=fm), redirect_stderr(err), self.assertRaises(SystemExit) as ex:
                self.cli.cmd_split(self._args(model="10G", layers=32, verify_peers=True, allow_fallback=True))
            self.assertTrue(ex.exception.code == 2 and "rejected" in err.getvalue().lower())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ex2:
            self.cli.cmd_split(self._args(dry_run=True, do_exec=True))
        self.assertEqual(ex2.exception.code, 2)

        hr = _ts.run_cli(["split", "--help"], timeout=15)
        self.assertTrue(hr.returncode == 0 and all(f in hr.stdout for f in ("--dry-run", "--exec", "--verify-peers", "--allow-fallback", "--probe-timeout")), hr.stderr)
        with tempfile.TemporaryDirectory() as td:
            clean_env = {**os.environ, "XDG_CONFIG_HOME": td}
            dr = _ts.run_cli(["split", "2G", "--dry-run", "--json", "--no-mdns", "--no-tailnet"], timeout=15, env=clean_env)
        if dr.returncode == 0:
            pl = json.loads(dr.stdout)
            self.assertTrue(pl["schema"] == "sandrune.mesh_parallel_exec.v1" and pl["strategy"] == "local" and "llama_server_argv" in pl)
        else:
            self.assertTrue(dr.returncode == 2 and "INFEASIBLE_CLUSTER" in dr.stderr and "Traceback" not in dr.stderr, dr.stderr)


if __name__ == "__main__":
    unittest.main()
