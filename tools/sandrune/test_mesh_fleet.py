#!/usr/bin/env python3
"""
Comprehensive tests for SandRunes Multi-Device Mesh:
  - mesh_node.py: role classification, fail-closed auth, path containment, RPC worker
  - mesh.py: Tailnet direct vs DERP, beacon + agentless topology, PinnedConnectionPool
  - mesh_split.py: heterogeneous partitioning, single-node short-circuit, DERP gate
  - mesh_router.py: prefix affinity, scoring, circuit breaker failover, priority gate, SSE hub
  - code_mode.py: sr.mesh_topology, sr.mesh_split, and auto-routed sr.chat / unified chat
  - ui_server.py: /api/mesh/*, /api/mesh/placements, SSE shutdown, --tailnet auth
  - sandrune-tui: --once --view mesh, curses view bounds, interactive keys
  - sandrune CLI: node --status, split --preview, serve --mesh-split --dry-run, rpc --dry-run
"""

from __future__ import annotations

import http.client
import http.server
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from unittest import mock

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import code_mode  # noqa: E402
import mesh  # noqa: E402
import mesh_node  # noqa: E402
import mesh_router  # noqa: E402
import mesh_split  # noqa: E402
import ui_server  # noqa: E402


def _load_tui():
    loader = importlib.machinery.SourceFileLoader("_tui_wave1_test", str(_HERE / "sandrune-tui"))
    spec = importlib.util.spec_from_loader("_tui_wave1_test", loader)
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load sandrune-tui")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_tui_wave1_test"] = mod
    loader.exec_module(mod)
    return mod


class _FakeCursesWin:
    def __init__(self, h: int, w: int, keys: list[int] | None = None) -> None:
        self.h = h
        self.w = w
        self.keys = list(keys or [])
        self.oob = 0
        self.br = 0
        self.writes: list[tuple[int, int, str]] = []

    def getmaxyx(self) -> tuple[int, int]:
        return self.h, self.w

    def erase(self) -> None:
        self.writes.clear()

    def refresh(self) -> None:
        return

    def keypad(self, flag: bool) -> None:
        return

    def timeout(self, ms: int) -> None:
        return

    def getch(self) -> int:
        return self.keys.pop(0) if self.keys else ord("q")

    def addstr(self, y: int, x: int, text: str, attr: int = 0) -> None:
        if y < 0 or y >= self.h or x < 0 or x >= self.w or (x + len(text)) > self.w:
            self.oob += 1
            raise RuntimeError("oob")
        if y == self.h - 1 and (x + len(text)) >= self.w:
            self.br += 1
            raise RuntimeError("bottom-right")
        self.writes.append((y, x, text))


class _MockSSEChatHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    label = "nodeA"
    fail_mode = False

    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            payload = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == "/v1/models":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "qwen-test"}]}).encode("utf-8"))
            return
        if self.path == "/props":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"build_info":"sandrune-v0.9.0","default_generation_settings":{"n_ctx":8192}}')
            return
        if self.path == "/slots":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'[{"id":0,"is_processing":false},{"id":1,"is_processing":true}]')
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if self.__class__.fail_mode:
            err_body = b"unavailable"
            self.send_response(503)
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)
            return
        ev = {
            "choices": [{"delta": {"content": f"hi from {self.__class__.label}"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 12}},
        }
        sse_body = b"data: " + json.dumps(ev).encode("utf-8") + b"\n\ndata: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(sse_body)))
        self.end_headers()
        self.wfile.write(sse_body)
        self.wfile.flush()


class TestMeshNodeAndDiscovery(unittest.TestCase):
    def test_role_classification_and_tailnet_link_modes(self) -> None:
        self.assertEqual(mesh_node.compute_node_role("client-only", [{"status": "online"}], True), "client-only")
        self.assertEqual(mesh_node.compute_node_role("auto", [{"status": "online"}], False), "serving")
        self.assertEqual(mesh_node.compute_node_role("auto", [], True), "rpc-worker")
        self.assertEqual(mesh_node.compute_node_role("auto", [], False), "standby")

        fake_ts = {
            "Self": {"HostName": "local-box", "DNSName": "local-box.ts.net.", "TailscaleIPs": ["100.64.0.1"], "OS": "linux"},
            "Peer": {
                "p1": {"HostName": "direct-mac", "DNSName": "direct-mac.ts.net.", "TailscaleIPs": ["100.64.0.2"], "OS": "macOS", "Online": True, "CurAddr": "192.168.1.20:41641", "Relay": "sfo"},
                "p2": {"HostName": "derp-box", "DNSName": "derp-box.ts.net.", "TailscaleIPs": ["100.64.0.3"], "OS": "linux", "Online": True, "CurAddr": "", "Relay": "lax"},
                "p3": {"HostName": "iphone-cli", "DNSName": "iphone.ts.net.", "TailscaleIPs": ["100.64.0.4"], "OS": "iOS", "Online": False},
            },
        }
        info = mesh.inspect_tailnet_peers(ts_status=fake_ts)
        self.assertTrue(info["available"])
        self.assertEqual(info["online_count"], 3)
        self.assertEqual(info["total_count"], 4)
        by_name = {p["hostname"]: p for p in info["peers"]}
        self.assertEqual(by_name["local-box"]["link_mode"], "self")
        self.assertEqual(by_name["direct-mac"]["link_mode"], "direct")
        self.assertEqual(by_name["derp-box"]["link_mode"], "relay:lax")

    def test_beacon_http_auth_client_only_path_traversal_and_manifest_scrub(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "Good-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 1024)
            outside = root / "secret.gguf"
            outside.write_bytes(b"GGUF" + b"\x00" * 1024)
            (models_dir / "escape.gguf").symlink_to(outside)

            cfg_path = root / "node.json"
            cfg = {
                "node_name": "test-beacon",
                "role_mode": "auto",
                "port": 0,
                "allow_control": True,
                "control_token": "sr_ctrl_secret_999",
                "serve_ports": [59999],
                "rpc_port": 59998,
                "thermal_reject_c": 80.0,
                "thermal_abort_c": 95.0,
            }
            state = mesh_node.NodeState(config=cfg, models_dir=models_dir, config_path=cfg_path)
            srv = mesh_node.SandruneNodeServer(("127.0.0.1", 0), state)
            port = srv.server_port
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # 1. Manifest never leaks token or raw filesystem paths or escaped symlinks
                man = mesh.probe_node_beacon("127.0.0.1", port)
                self.assertIsNotNone(man)
                raw_json = json.dumps(man)
                self.assertNotIn("sr_ctrl_secret_999", raw_json)
                self.assertNotIn(str(root), raw_json)
                names = [m["name"] for m in man["available_models"]]
                self.assertEqual(names, ["Good-Q4_K_M.gguf"])
                self.assertEqual(man["role"], "standby")

                pinned = mesh.resolve_and_pin_mesh_host("127.0.0.1", port)
                # 2. Missing/invalid token fails closed (401)
                c401, _ = mesh._http_post_json_pinned(pinned, "/v1/node/role", {"role_mode": "client-only"})
                self.assertEqual(c401, 401)
                c401b, _ = mesh._http_post_json_pinned(pinned, "/v1/node/role", {"role_mode": "client-only"}, token="wrong")
                self.assertEqual(c401b, 401)

                # 3. Path traversal / symlink escape rejected (400 / 404)
                c_trav, _ = mesh._http_post_json_pinned(
                    pinned, "/v1/node/model/start", {"model": "../secret.gguf"}, token="sr_ctrl_secret_999"
                )
                self.assertEqual(c_trav, 400)
                c_sym, _ = mesh._http_post_json_pinned(
                    pinned, "/v1/node/model/start", {"model": "escape.gguf"}, token="sr_ctrl_secret_999"
                )
                self.assertEqual(c_sym, 404)

                # 4. Flip to client-only; model & RPC starts are refused (403)
                c_role, b_role = mesh._http_post_json_pinned(
                    pinned, "/v1/node/role", {"role_mode": "client-only"}, token="sr_ctrl_secret_999"
                )
                self.assertEqual(c_role, 200)
                self.assertEqual(b_role["role"], "client-only")
                c_mref, _ = mesh._http_post_json_pinned(
                    pinned, "/v1/node/model/start", {"model": "Good-Q4_K_M.gguf"}, token="sr_ctrl_secret_999"
                )
                self.assertEqual(c_mref, 403)
                c_rref, _ = mesh._http_post_json_pinned(
                    pinned, "/v1/node/rpc/start", {"port": 50052}, token="sr_ctrl_secret_999"
                )
                self.assertEqual(c_rref, 403)

                # 5. Flip back to auto and verify mocked start/swap/stop + rpc start/stop
                c_auto, b_auto = mesh._http_post_json_pinned(
                    pinned, "/v1/node/role", {"role_mode": "auto"}, token="sr_ctrl_secret_999"
                )
                self.assertEqual(c_auto, 200)
                self.assertEqual(b_auto["role"], "standby")

                fake_proc = mock.Mock(pid=4242)
                fake_proc.poll.return_value = None
                with mock.patch.object(mesh_node.subprocess, "Popen", return_value=fake_proc) as popen:
                    c_st, b_st = mesh._http_post_json_pinned(
                        pinned, "/v1/node/model/start", {"model": "Good-Q4_K_M.gguf", "port": 59990}, token="sr_ctrl_secret_999"
                    )
                    self.assertEqual(c_st, 200)
                    self.assertTrue(b_st["ok"])
                    self.assertFalse(popen.call_args.kwargs.get("shell", False))
                    c_sp, b_sp = mesh._http_post_json_pinned(
                        pinned, "/v1/node/model/stop", {"port": 59990}, token="sr_ctrl_secret_999"
                    )
                    self.assertEqual(c_sp, 200)
                    self.assertTrue(b_sp["ok"])

                fake_rpc = mock.Mock(pid=5151)
                fake_rpc.poll.return_value = None
                with (
                    mock.patch.object(mesh_node, "_find_rpc_server_bin", return_value="/usr/bin/ggml-rpc-server"),
                    mock.patch.object(mesh_node.subprocess, "Popen", return_value=fake_rpc) as popen_rpc,
                ):
                    c_rs, b_rs = mesh._http_post_json_pinned(
                        pinned, "/v1/node/rpc/start", {"port": 50055, "use_cache": True}, token="sr_ctrl_secret_999"
                    )
                    self.assertEqual(c_rs, 200)
                    self.assertIn("-c", popen_rpc.call_args.args[0])
                    self.assertTrue(b_rs["cache_enabled"])
                    c_rx, b_rx = mesh._http_post_json_pinned(
                        pinned, "/v1/node/rpc/stop", {}, token="sr_ctrl_secret_999"
                    )
                    self.assertEqual(c_rx, 200)
                    self.assertTrue(b_rx["ok"])
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3)

    def test_unit_generators(self) -> None:
        unit = mesh_node.render_systemd_unit(role_mode="client-only", port=7331, tailnet=True, node_name="deck%1$x")
        self.assertIn("MemoryMax=128M", unit)
        self.assertIn("%%", unit)
        self.assertIn("$$", unit)
        plist = mesh_node.render_launchd_plist(role_mode="auto", port=7331, tailnet=True, node_name="Mac & Mini")
        self.assertIn("Mac &amp; Mini", plist)

    def test_security_guards_router_and_beacon(self) -> None:
        # _systemd_escape must escape backslashes before quotes.
        self.assertEqual(mesh_node._systemd_escape(r'a\b"c%d$e'), r'a\\b\"c%%d$$e')

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "models").mkdir()
            b_cfg = {"node_name": "sec-b", "role_mode": "auto", "port": 0, "allow_control": True, "control_token": "sr_sec_tok", "serve_ports": [59995], "rpc_port": 59994}
            b_srv = mesh_node.SandruneNodeServer(("127.0.0.1", 0), mesh_node.NodeState(config=b_cfg, models_dir=root / "models", config_path=root / "node.json"), tailnet_only=True)
            router = mesh_router.MeshRouter()
            r_srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=None)
            bt = threading.Thread(target=b_srv.serve_forever, daemon=True)
            rt = threading.Thread(target=r_srv.serve_forever, daemon=True)
            bt.start()
            rt.start()
            try:
                # Beacon rejects foreign Host header (403).
                bc = http.client.HTTPConnection("127.0.0.1", b_srv.server_port, timeout=5)
                bc.request("GET", "/v1/node/manifest", headers={"Host": f"evil.example:{b_srv.server_port}"})
                r = bc.getresponse()
                self.assertEqual(r.status, 403)
                r.read()

                # Beacon returns 400 (not 500) on port: null and rejects LAN host when tailnet_only=True.
                bh = {"Authorization": "Bearer sr_sec_tok", "Content-Type": "application/json"}
                bc.request("POST", "/v1/node/model/start", body=json.dumps({"model": "x.gguf", "port": None}), headers=bh)
                r = bc.getresponse()
                self.assertEqual(r.status, 400)
                r.read()

                bc.request("POST", "/v1/node/rpc/start", body=json.dumps({"host": "192.168.1.10"}), headers=bh)
                r = bc.getresponse()
                self.assertEqual(r.status, 400)
                r.read()
                bc.close()

                # Router enforces Host, Origin, Sec-Fetch-Site, and JSON Content-Type.
                rc = http.client.HTTPConnection("127.0.0.1", r_srv.server_port, timeout=5)
                rc.request("GET", "/v1/mesh/calls", headers={"Host": f"rebind.example:{r_srv.server_port}"})
                r = rc.getresponse()
                self.assertEqual(r.status, 403)
                r.read()

                rc.request("POST", "/v1/mesh/control", body="{}", headers={"Origin": "http://evil.example", "Content-Type": "application/json"})
                r = rc.getresponse()
                self.assertEqual(r.status, 403)
                r.read()

                rc.request("POST", "/v1/mesh/control", body="{}", headers={"Content-Type": "text/plain"})
                r = rc.getresponse()
                self.assertEqual(r.status, 415)
                r.read()
                rc.close()

                # Router rejects untrusted mDNS-only peers by default.
                with self.assertRaises(RuntimeError):
                    router.stream_chat_routed(
                        nodes=[{"id": "peer-m11111111111", "name": "Bad\r\nEvil", "host": "127.0.0.1", "port": 1, "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": False, "transport": "lan", "source": "mdns"}],
                        body={"messages": [{"role": "user", "content": "hi"}]},
                    )
            finally:
                router.close()
                r_srv.shutdown()
                r_srv.server_close()
                b_srv.shutdown()
                b_srv.server_close()
                rt.join(timeout=3)
                bt.join(timeout=3)

    def test_pinned_connection_pool_reuse(self) -> None:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSSEChatHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        pool = mesh.PinnedConnectionPool()
        try:
            pinned = mesh.resolve_and_pin_mesh_host("127.0.0.1", srv.server_port)
            c1 = pool.acquire(pinned, timeout_s=5.0)
            c1.request("GET", "/health")
            r1 = c1.getresponse()
            r1.read()
            r1.close()
            pool.release(pinned, c1)
            c2 = pool.acquire(pinned, timeout_s=5.0)
            self.assertIs(c1, c2)
            pool.discard(c2)
        finally:
            pool.close_all()
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3)


class TestMeshSplitWave2(unittest.TestCase):
    def test_single_node_short_circuit_and_client_only_excluded(self) -> None:
        nodes = [
            {"id": "n1", "name": "M1Pro", "host": "127.0.0.1", "is_local": True, "role": "serving", "status": "online", "safe_budget_gib": 14.0, "peak_bw_gbs": 168.0, "link_mode": "self"},
            {"id": "n2", "name": "Phone", "host": "100.64.0.9", "role": "client-only", "status": "online", "safe_budget_gib": 4.0, "peak_bw_gbs": 60.0, "link_mode": "direct"},
        ]
        spec = mesh_split.estimate_model_requirements("small-4G", weights_gib=4.0, n_layers=32)
        res = mesh_split.plan_mesh_split(nodes, spec)
        rec = res["recommended_plan"]
        self.assertIsNotNone(rec)
        self.assertEqual(rec["strategy"], "single-node")
        self.assertFalse(rec["is_split"])
        ex_names = {e["name"]: e["reason"] for e in res["excluded_nodes"]}
        self.assertEqual(ex_names.get("Phone"), "client-only")

    def test_heterogeneous_split_derp_block_and_rdma_pref(self) -> None:
        nodes = [
            {
                "id": "n1", "name": "Studio", "host": "100.64.0.1", "is_local": True,
                "role": "serving", "status": "online", "safe_budget_gib": 28.0, "peak_bw_gbs": 400.0,
                "link_mode": "self", "rpc": {"active": True, "port": 50052, "rdma": True, "interfaces": []},
            },
            {
                "id": "n2", "name": "MiniFast", "host": "192.168.10.20", "is_local": False,
                "role": "rpc-worker", "status": "online", "safe_budget_gib": 20.0, "peak_bw_gbs": 168.0,
                "transport": "lan", "source": "saved", "link_mode": "lan", "latency_ms": 1.0,
                "rpc": {"active": True, "port": 50052, "rdma": True, "interfaces": [{"kind": "rdma", "ip": "192.168.10.2", "label": "mlx5_0"}]},
            },
            {
                "id": "n3", "name": "SlowDerp", "host": "100.64.0.3", "is_local": False,
                "role": "standby", "status": "online", "safe_budget_gib": 16.0, "peak_bw_gbs": 40.0,
                "transport": "tailnet", "source": "tailnet", "tailnet_verified": True,
                "link_mode": "relay:lax", "latency_ms": 65.0,
                "rpc": {"active": False, "port": 50052, "rdma": False, "interfaces": []},
            },
        ]
        spec = mesh_split.estimate_model_requirements("big-32G", weights_gib=32.0, n_layers=64)
        res = mesh_split.plan_mesh_split(nodes, spec, strategy="auto", allow_derp=False)
        self.assertEqual(res["derp_blocked_count"], 1)
        rec = res["recommended_plan"]
        self.assertIsNotNone(rec)
        self.assertTrue(rec["is_split"])
        # RDMA interface 192.168.10.2:50052 preferred over Tailnet 100.64.0.2.
        self.assertEqual(rec["rpc_arg"], "192.168.10.2:50052")
        self.assertIn("--tensor-split", rec["serve_cmd"])
        self.assertNotIn("--split-mode", rec["serve_cmd"])
        self.assertNotIn("--mesh-split", rec["serve_cmd"])
        # Fill-fastest assigns more layers to faster Studio than MiniFast.
        alloc_by_name = {a["name"]: a for a in rec["allocations"]}
        self.assertGreater(alloc_by_name["Studio"]["layer_count"], alloc_by_name["MiniFast"]["layer_count"])
        self.assertEqual(sum(a["layer_count"] for a in rec["allocations"]), 64)
        self.assertTrue(all(a["mem_after_free_gib"] >= 0.0 for a in rec["allocations"]))

        # Overriding allow_derp admits SlowDerp.
        res_derp = mesh_split.plan_mesh_split(nodes, spec, strategy="auto", allow_derp=True)
        self.assertEqual(res_derp["derp_blocked_count"], 0)

        # balanced-pipeline iteratively prunes multiple slow remote stragglers.
        strag_nodes = [
            {"id": "c1", "name": "FastCoord", "host": "127.0.0.1", "is_local": True, "role": "serving", "status": "online", "safe_budget_gib": 36.0, "peak_bw_gbs": 400.0, "link_mode": "self"},
            {"id": "s1", "name": "Slow1", "host": "100.64.0.2", "is_local": False, "role": "rpc-worker", "status": "online", "safe_budget_gib": 16.0, "peak_bw_gbs": 20.0, "transport": "tailnet", "source": "tailnet", "tailnet_verified": True, "link_mode": "direct", "latency_ms": 20.0},
            {"id": "s2", "name": "Slow2", "host": "100.64.0.3", "is_local": False, "role": "rpc-worker", "status": "online", "safe_budget_gib": 16.0, "peak_bw_gbs": 15.0, "transport": "tailnet", "source": "tailnet", "tailnet_verified": True, "link_mode": "direct", "latency_ms": 25.0},
        ]
        res_bp = mesh_split.plan_mesh_split(strag_nodes, mesh_split.estimate_model_requirements("m-18G", weights_gib=18.0, n_layers=48), strategy="balanced-pipeline")
        pruned = [e["name"] for e in res_bp["excluded_nodes"] if e["reason"] == "pruned_straggler"]
        self.assertGreaterEqual(len(pruned), 2)


class TestMeshRouterAndUIServer(unittest.TestCase):
    def test_router_scoring_prefix_affinity_circuit_failover_and_sse(self) -> None:
        class _FailA(_MockSSEChatHandler):
            label = "A"
            fail_mode = True

        class _OkB(_MockSSEChatHandler):
            label = "B"
            fail_mode = False

        srv_a = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FailA)
        srv_b = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OkB)
        ta = threading.Thread(target=srv_a.serve_forever, daemon=True)
        tb = threading.Thread(target=srv_b.serve_forever, daemon=True)
        ta.start()
        tb.start()
        router = mesh_router.MeshRouter(circuit_base_ttl_s=30.0)
        sub = router.hub.subscribe()
        try:
            nodes = [
                {"id": "peer-aaaaaaaaaaaa", "name": "NodeA", "host": "127.0.0.1", "port": srv_a.server_port, "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": True, "link_mode": "self", "models": ["qwen-test"], "active_model": "qwen-test", "slots_total": 2, "slots_busy": 0},
                {"id": "peer-bbbbbbbbbbbb", "name": "NodeB", "host": "127.0.0.1", "port": srv_b.server_port, "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": False, "transport": "lan", "source": "saved", "link_mode": "direct", "models": ["qwen-test"], "active_model": "qwen-test", "slots_total": 2, "slots_busy": 0},
                {"id": "peer-dddddddddddd", "name": "RogueMdns", "host": "127.0.0.1", "port": srv_b.server_port, "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": False, "transport": "lan", "source": "mdns", "link_mode": "direct", "models": ["qwen-test"], "active_model": "qwen-test", "slots_total": 2, "slots_busy": 0},
                {"id": "peer-cccccccccccc", "name": "Phone", "host": "100.64.0.9", "port": 7331, "scheme": "http", "role": "client-only", "status": "online", "online": False},
            ]
            # Client-only node never selected.
            self.assertIsNone(router.score_candidate(nodes[3]))
            # Route fails over from A (503) to B (200), opens circuit on A, and caches prefix affinity for B.
            res = router.stream_chat_routed(
                nodes=nodes,
                body={"model": "qwen-test", "messages": [{"role": "user", "content": "hello mesh"}]},
                route="auto",
                priority="P0",
            )
            self.assertEqual(res["node"], "NodeB")
            self.assertEqual(res["failover"], "NodeA->NodeB")
            # Second sequential call must succeed cleanly even when upstream sends trailing bytes after [DONE].
            res2 = router.stream_chat_routed(
                nodes=nodes,
                body={"model": "qwen-test", "messages": [{"role": "user", "content": "hello mesh"}]},
                route="auto",
                priority="P0",
            )
            self.assertEqual(res2["node"], "NodeB")
            self.assertIn("peer-aaaaaaaaaaaa", router.control_state()["circuit_breakers"])
            ph = mesh_router.compute_prefix_hash([{"role": "user", "content": "hello mesh"}])
            self.assertEqual(router.lookup_prefix_node(ph, "qwen-test"), "peer-bbbbbbbbbbbb")

            kpi = router.hub.kpi_summary()
            self.assertEqual(kpi["failovers"], 1)
            self.assertEqual(kpi["ok"], 2)
            self.assertEqual(kpi["errors"], 1)
            self.assertTrue(len(kpi["spark_tps"]) >= 1)

            # SSE hub received events
            seen_types = set()
            while not sub.empty():
                seen_types.add(sub.get_nowait()[0])
            self.assertIn("call_done", seen_types)
            self.assertIn("control", seen_types)
        finally:
            router.hub.unsubscribe(sub)
            router.close()
            srv_a.shutdown()
            srv_a.server_close()
            srv_b.shutdown()
            srv_b.server_close()
            ta.join(timeout=3)
            tb.join(timeout=3)

    def test_ui_server_mesh_routes_sse_shutdown_and_tailnet_auth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prefix = str(Path(td) / "ui")
            ui_server.ui_install(prefix=prefix)

            # 1. Fail-closed: --tailnet without token or with public IP raises ValueError
            with self.assertRaises(ValueError):
                ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True, allow_tailnet=True, auth_token=None)
            with self.assertRaises(ValueError):
                ui_server.create_ui_server(host="8.8.8.8", port=0, prefix=prefix, allow_ephemeral_port=True, allow_tailnet=True, auth_token="sr_tok")

            # 2. Token-gated tailnet-mode server on loopback (testable locally)
            httpd, _ = ui_server.create_ui_server(
                host="127.0.0.1",
                port=0,
                prefix=prefix,
                allow_ephemeral_port=True,
                allow_tailnet=True,
                auth_token="sr_ui_secret_123",
            )
            port = httpd.server_port
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                # /api/mesh/topology requires auth (401)
                conn.request("GET", "/api/mesh/topology")
                r = conn.getresponse()
                self.assertEqual(r.status, 401)
                r.read()

                # Login exchanges token for HttpOnly cookie
                body = json.dumps({"token": "sr_ui_secret_123"})
                conn.request("POST", "/api/auth/login", body=body, headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                cookie_hdr = r.getheader("Set-Cookie", "")
                self.assertIn("HttpOnly", cookie_hdr)
                self.assertIn("SameSite=Strict", cookie_hdr)
                cookie = cookie_hdr.split(";", 1)[0]
                r.read()

                # Placements preview works with cookie
                conn.request("GET", "/api/mesh/placements?weights_gib=12", headers={"Cookie": cookie})
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                pl = json.loads(r.read().decode("utf-8"))
                self.assertIn("plans", pl)

                # Control POST drain works with bearer header
                ctrl_body = json.dumps({"action": "drain", "node_id": "peer-111111111111", "disabled": True})
                conn.request(
                    "POST", "/api/mesh/control", body=ctrl_body,
                    headers={"Content-Type": "application/json", "Authorization": "Bearer sr_ui_secret_123"},
                )
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                ctrl_res = json.loads(r.read().decode("utf-8"))
                self.assertIn("peer-111111111111", ctrl_res["control"]["disabled_nodes"])

                # GET /api/mesh/control -> 405 Allow: POST
                conn.request("GET", "/api/mesh/control", headers={"Cookie": cookie})
                r = conn.getresponse()
                self.assertEqual(r.status, 405)
                self.assertEqual(r.getheader("Allow"), "POST")
                r.read()

                # SSE stream delivers initial snapshot and shuts down cleanly
                sse_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                sse_conn.request("GET", "/api/mesh/stream", headers={"Cookie": cookie})
                sse_resp = sse_conn.getresponse()
                self.assertEqual(sse_resp.status, 200)
                self.assertIn("text/event-stream", sse_resp.getheader("Content-Type", ""))
                first_ev = sse_resp.readline().decode("utf-8")
                self.assertEqual(first_ev.strip(), "event: snapshot")
                sse_conn.close()

                # Wildcard *.ts.net Host header is rejected under --tailnet
                conn.request("GET", "/api/mesh/topology", headers={"Cookie": cookie, "Host": f"evil.ts.net:{port}"})
                r = conn.getresponse()
                self.assertEqual(r.status, 403)
                r.read()

                # Logout revokes session cookie server-side
                conn.request("POST", "/api/auth/logout", headers={"Cookie": cookie})
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                r.read()
                conn.request("GET", "/api/mesh/topology", headers={"Cookie": cookie})
                r = conn.getresponse()
                self.assertEqual(r.status, 401)
                r.read()
                conn.close()
            finally:
                t0 = time.monotonic()
                httpd.shutdown()
                httpd.server_close()
                t.join(timeout=3)
                self.assertLess(time.monotonic() - t0, 3.0)

    def test_ui_control_proxies_to_live_local_beacon(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir()
            prefix = str(root / "ui")
            ui_server.ui_install(prefix=prefix)
            tok = "sr_proxy_ctrl_tok_42"
            cfg = {
                "node_name": "proxy-local-beacon",
                "role_mode": "auto",
                "port": 0,
                "allow_control": True,
                "control_token": tok,
                "serve_ports": [59997],
                "rpc_port": 59996,
            }
            beacon_state = mesh_node.NodeState(config=cfg, models_dir=models_dir, config_path=root / "node.json")
            beacon_srv = mesh_node.SandruneNodeServer(("127.0.0.1", 0), beacon_state)
            bt = threading.Thread(target=beacon_srv.serve_forever, daemon=True)
            bt.start()
            httpd, _ = ui_server.create_ui_server(
                host="127.0.0.1",
                port=0,
                prefix=prefix,
                allow_ephemeral_port=True,
            )
            ut = threading.Thread(target=httpd.serve_forever, daemon=True)
            ut.start()
            try:
                fake_topo = {
                    "nodes": [
                        {
                            "id": "local-beacon-1",
                            "node_id": "local-beacon-1",
                            "name": "proxy-local-beacon",
                            "host": "127.0.0.1",
                            "port": beacon_srv.server_port,
                            "beacon_port": beacon_srv.server_port,
                            "scheme": "http",
                            "role": "standby",
                            "status": "online",
                            "is_local": True,
                            "control_enabled": True,
                        }
                    ],
                    "counts": {"standby": 1, "total": 1},
                    "control": {"disabled_nodes": [], "circuit_breakers": {}, "route_overrides": {}},
                    "kpi": {},
                }
                ui_nmod = ui_server._load_mesh_node_module()
                with (
                    mock.patch.object(httpd.provider, "get_mesh_topology", return_value=fake_topo),
                    mock.patch.object(ui_nmod, "load_node_config", return_value={"control_token": tok}),
                ):
                    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)
                    body = json.dumps({"action": "set_node_role", "node_id": "local-beacon-1", "role_mode": "client-only"})
                    conn.request("POST", "/api/mesh/control", body=body, headers={"Content-Type": "application/json"})
                    r = conn.getresponse()
                    self.assertEqual(r.status, 200)
                    res = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(res.get("role"), "client-only")
                    conn.close()
                man = mesh.probe_node_beacon("127.0.0.1", beacon_srv.server_port)
                self.assertIsNotNone(man)
                self.assertEqual(man["role"], "client-only")
            finally:
                httpd.shutdown()
                httpd.server_close()
                ut.join(timeout=3)
                beacon_srv.shutdown()
                beacon_srv.server_close()
                bt.join(timeout=3)

    def test_ui_chat_stream_auto_failover_and_telemetry(self) -> None:
        class _Fail503(_MockSSEChatHandler):
            label = "FailA"
            fail_mode = True

        class _OkSSE(_MockSSEChatHandler):
            label = "OkB"
            fail_mode = False

        srv_a = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Fail503)
        srv_b = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OkSSE)
        ta = threading.Thread(target=srv_a.serve_forever, daemon=True)
        tb = threading.Thread(target=srv_b.serve_forever, daemon=True)
        ta.start()
        tb.start()
        with tempfile.TemporaryDirectory() as td:
            prefix = str(Path(td) / "ui")
            ui_server.ui_install(prefix=prefix)
            httpd, _ = ui_server.create_ui_server(
                host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True
            )
            ut = threading.Thread(target=httpd.serve_forever, daemon=True)
            ut.start()
            try:
                fake_topo = {
                    "nodes": [
                        {"id": "peer-fail", "node_id": "peer-fail", "name": "FailA", "host": "127.0.0.1", "port": srv_a.server_port, "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": True, "link_mode": "self", "active_model": "qwen-test", "models": ["qwen-test"], "slots_total": 2, "slots_busy": 0},
                        {"id": "peer-ok", "node_id": "peer-ok", "name": "OkB", "host": "127.0.0.1", "port": srv_b.server_port, "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": False, "transport": "tailnet", "source": "tailnet", "tailnet_verified": True, "link_mode": "direct", "active_model": "qwen-test", "models": ["qwen-test"], "slots_total": 2, "slots_busy": 0},
                    ],
                    "counts": {"serving": 2, "total": 2},
                    "control": {"disabled_nodes": [], "circuit_breakers": {}, "route_overrides": {}},
                    "kpi": {},
                }
                with mock.patch.object(httpd.provider, "get_mesh_topology", return_value=fake_topo):
                    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)
                    body = json.dumps({"peer_id": "__auto__", "route": "auto", "model": "qwen-test", "prompt": "hi"})
                    conn.request("POST", "/api/chat/stream", body=body, headers={"Content-Type": "application/json"})
                    r = conn.getresponse()
                    self.assertEqual(r.status, 200)
                    sse_txt = r.read().decode("utf-8")
                    self.assertIn("hi from OkB", sse_txt)
                    self.assertIn('"done": true', sse_txt)

                    conn.request("GET", "/api/mesh/calls")
                    cr = conn.getresponse()
                    self.assertEqual(cr.status, 200)
                    calls = json.loads(cr.read().decode("utf-8"))
                    self.assertEqual(calls["recent"][0]["failover"], "FailA->OkB")
                    self.assertEqual(calls["recent"][0]["node"], "OkB")
                    self.assertIn("peer-fail", calls["control"]["circuit_breakers"])
                    conn.close()
            finally:
                httpd.shutdown()
                httpd.server_close()
                ut.join(timeout=3)
                srv_a.shutdown()
                srv_a.server_close()
                srv_b.shutdown()
                srv_b.server_close()
                ta.join(timeout=3)
                tb.join(timeout=3)


class TestTUIAndCLIMesh(unittest.TestCase):
    def test_tui_mesh_once_and_curses_bounds(self) -> None:
        tui = _load_tui()
        snap = tui.Snapshot(0, tui.MemInfo(16, 8), tui.ThermalInfo(), tui.VulkanInfo(), [], [], [], None)
        snap.mesh = {
            "tailscale": {"available": True, "online_count": 3, "total_count": 4},
            "counts": {"serving": 1, "standby": 1, "rpc_worker": 0, "client_only": 1, "tailnet_other": 0, "offline": 1, "sandrune_total": 3, "total": 4},
            "nodes": [
                {"id": "peer-1", "name": "linux-gpu-1", "host": "100.64.0.1", "port": 8080, "role": "serving", "status": "online", "online": True, "link_mode": "self", "active_model": "minicpm5", "discovery_mode": "beacon", "latency_ms": 1.2, "thermal_c": 42.0, "slots_busy": 0, "slots_total": 2, "safe_budget_gib": 12.0},
                {"id": "peer-2", "name": "iPhone15", "host": "100.64.0.2", "port": 7331, "role": "client-only", "status": "online", "online": False, "link_mode": "direct", "gpu": "A16", "discovery_mode": "beacon"},
            ],
        }
        ansi_csi = re.compile(r"\x1b\[[0-9:;<=>?]*[ -/]*[@-~]")
        for width in (50, 80, 100):
            out_plain = tui.render_once(snap, use_color=False, view="mesh", width=width)
            self.assertIn("Mesh", out_plain)
            self.assertIn("SRV", out_plain)
            self.assertIn("CLI", out_plain)
            for ln in out_plain.splitlines():
                self.assertLessEqual(len(ln), width)
            out_col = tui.render_once(snap, use_color=True, view="mesh", width=width)
            for ln in out_col.splitlines():
                self.assertLessEqual(len(ansi_csi.sub("", ln)), width)

        with mock.patch.object(tui.curses, "color_pair", return_value=0):
            for h, w in ((14, 50), (24, 80), (36, 120)):
                win = _FakeCursesWin(h, w)
                tui.draw_dashboard(win, snap, 0, 0, "ok", view="mesh", wave_mode=1)
                self.assertEqual(win.oob, 0)
                self.assertEqual(win.br, 0)

    def test_cli_node_status_split_and_rpc_dry_run(self) -> None:
        cli = str(_HERE / "sandrune")
        r_node = subprocess.run([sys.executable, cli, "node", "--status", "--json"], capture_output=True, text=True, timeout=15)
        self.assertEqual(r_node.returncode, 0, r_node.stderr)
        man = json.loads(r_node.stdout)
        self.assertEqual(man["service"], "sandrune-node")
        self.assertIn(man["role"], ("serving", "standby", "rpc-worker", "client-only"))

        r_rpc = subprocess.run([sys.executable, cli, "rpc", "--dry-run", "--port", "50055"], capture_output=True, text=True, timeout=15)
        self.assertEqual(r_rpc.returncode, 0, r_rpc.stderr)
        self.assertIn("-c", r_rpc.stdout)
        self.assertIn("50055", r_rpc.stdout)

        r_split = subprocess.run(
            [sys.executable, cli, "split", "20G", "--no-mdns", "--no-tailnet", "--json"],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(r_split.returncode, 0, r_split.stderr)
        sp = json.loads(r_split.stdout)
        self.assertEqual(sp["model"]["weights_gib"], 20.0)

    def test_tui_mesh_filters_and_split_preview(self) -> None:
        tui = _load_tui()
        snap = tui.Snapshot(0, tui.MemInfo(32, 24), tui.ThermalInfo(), tui.VulkanInfo(), [], [], [], None)
        snap.mesh = {
            "nodes": [
                {"id": "n1", "name": "LocalBox", "host": "127.0.0.1", "is_local": True, "sandrune_installed": True, "role": "serving", "status": "online", "safe_budget_gib": 20.0, "peak_bw_gbs": 200.0, "link_mode": "self"},
                {"id": "n2", "name": "MiniNode", "host": "100.64.0.2", "is_local": False, "sandrune_installed": True, "role": "standby", "status": "online", "safe_budget_gib": 16.0, "peak_bw_gbs": 120.0, "transport": "tailnet", "source": "tailnet", "tailnet_verified": True, "link_mode": "direct"},
                {"id": "n3", "name": "PhoneCli", "host": "100.64.0.3", "is_local": False, "sandrune_installed": True, "role": "client-only", "status": "online", "safe_budget_gib": 4.0, "peak_bw_gbs": 60.0, "link_mode": "direct"},
                {"id": "n4", "name": "OtherPeer", "host": "100.64.0.4", "is_local": False, "sandrune_installed": False, "role": "tailnet-peer", "status": "online"},
            ]
        }
        self.assertEqual(len(tui._filter_mesh_nodes(snap.mesh, "all")), 4)
        self.assertEqual(len(tui._filter_mesh_nodes(snap.mesh, "sandrune")), 3)
        self.assertEqual([n["name"] for n in tui._filter_mesh_nodes(snap.mesh, "serving")], ["LocalBox"])
        self.assertEqual([n["name"] for n in tui._filter_mesh_nodes(snap.mesh, "client-only")], ["PhoneCli"])
        preview = tui._run_split_preview_text(snap)
        self.assertTrue(preview)
        self.assertTrue(preview.isascii())
        self.assertIn("Recommended:", preview)
        self.assertIn("cmd:", preview)

    def test_cli_serve_rpc_nodes_and_tensor_split_validation(self) -> None:
        cli = str(_HERE / "sandrune")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gguf = root / "tiny.gguf"
            gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
            bin_dir = root / "bin"
            bin_dir.mkdir()
            stub = bin_dir / "llama-server"
            stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
            env = dict(sys.modules["os"].environ)
            env["SANDRUNE_BIN_DIR"] = str(bin_dir)

            ok_res = subprocess.run(
                [
                    sys.executable, cli, "serve", str(gguf),
                    "--alias", "split-test",
                    "--rpc-nodes", "100.64.0.2:50052",
                    "--tensor-split", "0.6,0.4",
                    "--foreground", "--dry-run",
                ],
                capture_output=True, text=True, timeout=15, env=env,
            )
            self.assertEqual(ok_res.returncode, 0, ok_res.stderr)
            for tok in ("--rpc", "100.64.0.2:50052", "--tensor-split", "0.6,0.4", "--split-mode", "layer"):
                self.assertIn(tok, ok_res.stdout)

            bad_res = subprocess.run(
                [
                    sys.executable, cli, "serve", str(gguf),
                    "--alias", "split-test",
                    "--rpc-nodes", "100.64.0.2:50052",
                    "--tensor-split", "abc",
                    "--foreground", "--dry-run",
                ],
                capture_output=True, text=True, timeout=15, env=env,
            )
            self.assertNotEqual(bad_res.returncode, 0)

            # --device auto omits -dev entirely (RPC chain is only built for an explicit local device).
            env_no_probe = dict(env)
            env_no_probe["PATH"] = str(bin_dir)
            auto_res = subprocess.run(
                [
                    sys.executable, cli, "serve", str(gguf),
                    "--alias", "split-test",
                    "--rpc-nodes", "100.64.0.2:50052",
                    "--tensor-split", "0.6,0.4",
                    "--foreground", "--dry-run",
                ],
                capture_output=True, text=True, timeout=15, env=env_no_probe,
            )
            self.assertEqual(auto_res.returncode, 0, auto_res.stderr)
            self.assertNotIn('"-dev"', auto_res.stdout)

            # Explicit --device chains RPC endpoints ahead of the local GPU.
            dev_res = subprocess.run(
                [
                    sys.executable, cli, "serve", str(gguf),
                    "--alias", "split-test",
                    "--device", "Vulkan0",
                    "--rpc-nodes", "100.64.0.2:50052",
                    "--tensor-split", "0.6,0.4",
                    "--foreground", "--dry-run",
                ],
                capture_output=True, text=True, timeout=15, env=env_no_probe,
            )
            self.assertEqual(dev_res.returncode, 0, dev_res.stderr)
            self.assertIn('"-dev" "RPC0[100.64.0.2:50052],Vulkan0"', dev_res.stdout)

            # --parallel 2 scales the local memory check by coord_share (the last tensor-split weight).
            if Path("/proc/meminfo").is_file():
                meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
                match = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
                self.assertIsNotNone(match, "cannot read MemTotal")
                total_gib = int(match.group(1)) / (1024.0 * 1024.0)
            else:
                sysctl_out = subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True).strip()
                total_gib = int(sysctl_out) / (1024.0 ** 3)
            budget_gib = max(1, min(int(total_gib * 0.75), int(total_gib - 4)))
            model_gib = max(24, 20 * budget_gib)
            big_gguf = root / "big.gguf"
            with open(big_gguf, "wb") as fh:
                fh.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
                fh.truncate(model_gib * (1024 ** 3))
            rpc_arg = "100.64.0.2:50052,100.64.0.3:50052"
            scaled_res = subprocess.run(
                [
                    sys.executable, cli, "serve", str(big_gguf),
                    "--alias", "coord-share",
                    "--rpc-nodes", rpc_arg,
                    "--tensor-split", "0.97,0.02,0.01",
                    "--parallel", "2",
                    "--foreground", "--dry-run",
                ],
                capture_output=True, text=True, timeout=20, env=env_no_probe,
            )
            self.assertEqual(scaled_res.returncode, 0, scaled_res.stderr)
            self.assertIn("0.97,0.02,0.01", scaled_res.stdout)
            # Without the split, the default 1/(n+1) share leaves a "local" model far past the safe budget.
            unscaled_res = subprocess.run(
                [
                    sys.executable, cli, "serve", str(big_gguf),
                    "--alias", "coord-share",
                    "--rpc-nodes", rpc_arg,
                    "--parallel", "2",
                    "--foreground", "--dry-run",
                ],
                capture_output=True, text=True, timeout=20, env=env_no_probe,
            )
            self.assertNotEqual(unscaled_res.returncode, 0)
            self.assertIn("> safe budget", unscaled_res.stderr)


class TestMeshCodeModeAgent(unittest.TestCase):
    def test_sdk_mesh_topology_and_split_sandboxed(self) -> None:
        cm_mesh = code_mode._mesh_module()
        fake_topo = {
            "tailscale": {"available": True, "online_count": 2, "total_count": 2},
            "counts": {"serving": 1, "standby": 0, "rpc_worker": 0, "client_only": 1, "tailnet_other": 0, "offline": 0, "sandrune_total": 2, "total": 2},
            "nodes": [
                {"id": "n1", "name": "Studio", "host": "127.0.0.1", "is_local": True, "role": "serving", "status": "online", "safe_budget_gib": 24.0, "peak_bw_gbs": 200.0, "link_mode": "self", "control_token": "secret_leak_xyz"},
                {"id": "n2", "name": "Phone", "host": "100.64.0.9", "is_local": False, "role": "client-only", "status": "online", "token": "tok_leak_abc"},
            ],
        }
        env_patch = {} if sys.platform == "linux" else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"}
        with mock.patch.dict(os.environ, env_patch), mock.patch.object(cm_mesh, "discover_mesh_topology", return_value=fake_topo):
            rep_topo = code_mode.execute_code(
                "sr.mesh_topology(include_mdns=False, include_tailnet=False, timeout_s=0.6)",
            )
            self.assertTrue(rep_topo["ok"], rep_topo)
            if sys.platform == "linux" and sys.modules["os"].uname().machine in ("x86_64", "aarch64"):
                self.assertTrue(rep_topo["seccomp"])
            dumped = json.dumps(rep_topo)
            self.assertNotIn("secret_leak_xyz", dumped)
            self.assertNotIn("tok_leak_abc", dumped)
            self.assertEqual(rep_topo["result"]["counts"]["serving"], 1)

            rep_split = code_mode.execute_code("sr.mesh_split(weights_gib=12.0, strategy='auto')")
            self.assertTrue(rep_split["ok"], rep_split)
            self.assertEqual(rep_split["result"]["recommended_plan"]["strategy"], "single-node")

            rep_bad = code_mode.execute_code("sr.mesh_split(weights_gib=-1)")
            self.assertFalse(rep_bad["ok"])
            rep_bad2 = code_mode.execute_code("sr.mesh_topology(include_mdns='yes')")
            self.assertFalse(rep_bad2["ok"])

    def test_auto_routed_chat_and_unified_agent_loop(self) -> None:
        class _Fail503(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def do_POST(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"down")

        class _OkOpenAI(http.server.BaseHTTPRequestHandler):
            turn_n = 0

            def log_message(self, format: str, *args) -> None:
                return

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
                self.__class__.turn_n += 1
                msgs = body.get("messages") or []
                if any(str(m.get("content", "")).startswith("Observation\n") for m in msgs):
                    reply = "Fleet ready: 1 serving node, single-node 12 GiB plan."
                elif any("sr.mesh_topology" in str(m.get("content", "")) for m in msgs):
                    reply = (
                        "```python\n"
                        "t = sr.mesh_topology(include_mdns=False, include_tailnet=False, timeout_s=0.6)\n"
                        "s = sr.mesh_split(weights_gib=12.0)\n"
                        "print(t['counts']['serving'], s['recommended_plan']['strategy'])\n"
                        "```"
                    )
                else:
                    reply = "routed ok"
                payload = json.dumps({
                    "choices": [{"finish_reason": "stop", "message": {"content": reply}}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        s_fail = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Fail503)
        s_ok = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OkOpenAI)
        t1 = threading.Thread(target=s_fail.serve_forever, daemon=True)
        t2 = threading.Thread(target=s_ok.serve_forever, daemon=True)
        t1.start()
        t2.start()
        cm_mesh = code_mode._mesh_module()
        fake_topo = {
            "counts": {"serving": 2, "client_only": 1, "total": 3},
            "nodes": [
                {"id": "peer-aaaaaaaaaaaa", "name": "FailNode", "host": "127.0.0.1", "port": s_fail.server_port, "base_url": f"http://127.0.0.1:{s_fail.server_port}", "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": True, "link_mode": "self", "active_model": "qwen"},
                {"id": "peer-bbbbbbbbbbbb", "name": "OkNode", "host": "127.0.0.1", "port": s_ok.server_port, "base_url": f"http://127.0.0.1:{s_ok.server_port}", "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": False, "transport": "lan", "source": "saved", "link_mode": "direct", "active_model": "qwen", "safe_budget_gib": 24.0, "peak_bw_gbs": 200.0},
                {"id": "peer-cccccccccccc", "name": "ClientOnly", "host": "100.64.0.9", "port": 7331, "scheme": "http", "role": "client-only", "status": "online", "online": False},
            ],
        }
        env_patch = {} if sys.platform == "linux" else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"}
        try:
            with mock.patch.dict(os.environ, env_patch), mock.patch.object(cm_mesh, "discover_mesh_topology", return_value=fake_topo):
                rep_chat = code_mode.execute_code("print(sr.chat('hi', peer_id='auto'))", allow_chat=True, timeout_s=15)
                self.assertTrue(rep_chat["ok"], rep_chat)
                self.assertEqual(rep_chat["stdout"].strip(), "routed ok")

                turn = code_mode.run_unified_chat_turn(
                    "check fleet and split 12G",
                    peer_id="auto",
                    auto_code=True,
                    max_turns=3,
                    timeout_s=15.0,
                )
                self.assertTrue(turn["ok"], turn)
                self.assertTrue(turn["used_code"])
                self.assertGreaterEqual(turn["total_calls"], 2)
                self.assertIn("single-node", turn["answer"])

            # Untrusted mDNS-only peers are excluded from Code Mode auto-routing.
            untrusted_topo = {
                "counts": {"serving": 1, "total": 1},
                "nodes": [
                    {"id": "peer-mdns11111111", "name": "Rogue", "host": "127.0.0.1", "port": s_ok.server_port, "base_url": f"http://127.0.0.1:{s_ok.server_port}", "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": False, "transport": "lan", "source": "mdns", "link_mode": "direct", "active_model": "qwen"},
                ],
            }
            with mock.patch.object(cm_mesh, "discover_mesh_topology", return_value=untrusted_topo):
                rep_block = code_mode.execute_code("sr.chat('secret', peer_id='auto')", allow_chat=True, timeout_s=10)
                self.assertFalse(rep_block["ok"])
        finally:
            s_fail.shutdown()
            s_fail.server_close()
            s_ok.shutdown()
            s_ok.server_close()
            t1.join(timeout=3)
            t2.join(timeout=3)


class TestMeshSplitOrderingAndProbeSafety(unittest.TestCase):
    """PR #164 deferral: [RPC0..RPCn, Local] tensor-split parity and zero fs probing."""

    def _nodes(self):
        return [
            {"id": "peer-aaaaaaaaaaaa", "node_id": "peer-aaaaaaaaaaaa", "name": "Studio", "host": "127.0.0.1",
             "port": 8080, "scheme": "http", "role": "serving", "status": "online", "online": True,
             "is_local": True, "transport": "loopback", "source": "loopback", "link_mode": "self",
             "safe_budget_gib": 28.0, "peak_bw_gbs": 400.0},
            {"id": "peer-bbbbbbbbbbbb", "node_id": "peer-bbbbbbbbbbbb", "name": "MiniFast", "host": "100.64.0.2",
             "port": 8080, "scheme": "http", "role": "rpc-worker", "status": "online", "online": True,
             "is_local": False, "transport": "tailnet", "source": "tailnet", "tailnet_verified": True,
             "link_mode": "direct", "safe_budget_gib": 20.0, "peak_bw_gbs": 168.0, "latency_ms": 1.0,
             "active_model": "qwen-test"},
            {"id": "peer-cccccccccccc", "node_id": "peer-cccccccccccc", "name": "Mini2", "host": "100.64.0.3",
             "port": 8080, "scheme": "http", "role": "rpc-worker", "status": "online", "online": True,
             "is_local": False, "transport": "tailnet", "source": "tailnet", "tailnet_verified": True,
             "link_mode": "direct", "safe_budget_gib": 24.0, "peak_bw_gbs": 90.0, "latency_ms": 6.0},
        ]

    def test_tensor_split_arg_is_rpc_then_local_with_matching_order(self):
        nodes = self._nodes()
        spec = mesh_split.estimate_model_requirements(
            "big", weights_gib=48.0, n_layers=64, model_name="big", allow_fs_probe=False,
        )
        res = mesh_split.plan_mesh_split(nodes, spec, strategy="auto", allow_derp=False)
        rec = res["recommended_plan"]
        self.assertIsNotNone(rec, res)
        order = rec["tensor_split_order"]
        remotes = [a["name"] for a in rec["allocations"] if not a["is_coordinator"]]
        coords = [a["name"] for a in rec["allocations"] if a["is_coordinator"]]
        # [RPC0, RPC1, ..., Local]: remote workers first in allocation order, coordinator last.
        self.assertEqual(order, remotes + coords)
        self.assertEqual(order[-1], "Studio")
        self.assertEqual(len(order), rec["node_count"])
        weights = [f"{a['tensor_split_weight']:.3f}" for a in rec["allocations"] if not a["is_coordinator"]]
        weights += [f"{a['tensor_split_weight']:.3f}" for a in rec["allocations"] if a["is_coordinator"]]
        self.assertEqual(rec["tensor_split_arg"].split(","), weights)
        self.assertEqual(rec["rpc_arg"].split(","), [a["rpc_endpoint"] for a in rec["allocations"] if not a["is_coordinator"]])
        # Layer conservation: contiguous ranges covering exactly n_layers.
        covers = [(a["layers_start"], a["layers_end"], a["layer_count"]) for a in rec["allocations"]]
        self.assertEqual(sum(c[2] for c in covers), spec["n_layers"])
        self.assertEqual(covers[0][0], 0)
        for (s0, e0, n0), (s1, _e1, _n1) in zip(covers, covers[1:]):
            self.assertEqual(s1, e0 + 1)
            self.assertEqual(n0, e0 - s0 + 1)
        self.assertEqual(covers[-1][1], spec["n_layers"] - 1)
        self.assertIn("--tensor-split " + rec["tensor_split_arg"], rec["serve_cmd"])

    def test_estimate_requirements_never_probes_fs_when_disabled(self):
        with mock.patch.object(Path, "is_file", side_effect=AssertionError("is_file must not be called")) as m_file, \
                mock.patch.object(Path, "stat", side_effect=AssertionError("stat must not be called")) as m_stat:
            spec = mesh_split.estimate_model_requirements(
                "/definitely/not/a/model.gguf", weights_gib=8.0, model_name="/definitely/not/a/model.gguf",
                allow_fs_probe=False,
            )
        self.assertFalse(m_file.called)
        self.assertFalse(m_stat.called)
        self.assertEqual(spec["name"], "/definitely/not/a/model.gguf")
        self.assertEqual(spec["weights_gib"], 8.0)

    def test_estimate_requirements_probe_uses_size_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.gguf"
            with open(path, "wb") as fh:
                fh.write(b"GGUF" + b"\x00" * 4096)
                fh.truncate(12 * 1024 * 1024)
            spec = mesh_split.estimate_model_requirements(str(path), model_name=str(path), allow_fs_probe=True)
        self.assertEqual(spec["name"], str(path))
        self.assertGreater(spec["weights_gib"], 0.0)


class TestMeshTrustAndDedup(unittest.TestCase):
    """PR #164 deferral: trust matrix, self-dedup field preservation, router auto-routing."""

    def test_is_trusted_mesh_node_matrix(self):
        trusted = [
            {"is_local": True},
            {"transport": "loopback", "source": "loopback"},
            {"source": "saved"},
            {"source": "env"},
            {"source": "local"},
            {"transport": "tailnet", "source": "tailnet", "tailnet_verified": True},
            {"tailnet_verified": True},
        ]
        untrusted = [
            {},
            {"transport": "lan", "source": "lan"},
            {"transport": "lan", "source": "mdns"},
            {"transport": "lan", "source": "mdns-tailnet"},
            {"transport": "lan", "source": "beacon"},
            {"transport": "lan", "source": "beacon", "tailnet_verified": False},
            {"transport": "lan", "source": "tailnet"},
            {"transport": "lan", "source": "mdns", "tailnet_verified": False},
            {"transport": "tailnet", "source": "tailnet"},
            {"transport": "tailnet", "source": "beacon"},
            {"transport": "tailnet", "source": "beacon", "tailnet_verified": False},
            {"transport": "tailnet", "source": "tailnet", "tailnet_verified": False},
        ]
        for node in trusted:
            self.assertTrue(mesh.is_trusted_mesh_node(node), node)
        for node in untrusted:
            self.assertFalse(mesh.is_trusted_mesh_node(node), node)

    def test_self_dedup_preserves_dns_bytes_and_tailnet_verified(self):
        hosts: dict[str, dict] = {}
        first = mesh._merge_host_entry(
            hosts, "100.64.0.7", name="self", transport="tailnet", source="tailnet", is_self=True,
            dns_name="box.ts.net", tx_bytes=1234, rx_bytes=5678, tailnet_verified=True,
        )
        again = mesh._merge_host_entry(
            hosts, "100.64.0.7", transport="tailnet", source="beacon", tx_bytes=100, rx_bytes=200,
        )
        self.assertIs(first, again)
        self.assertEqual(len(hosts), 1)
        self.assertEqual(again["dns_name"], "box.ts.net")
        self.assertEqual(again["tx_bytes"], 1234)
        self.assertEqual(again["rx_bytes"], 5678)
        self.assertTrue(again["tailnet_verified"])
        self.assertTrue(again["is_self"])
        lower = mesh._merge_host_entry(hosts, "100.64.0.7", dns_name="ignored.ts.net", tx_bytes=9999, rx_bytes=50)
        self.assertEqual(lower["dns_name"], "box.ts.net")
        self.assertEqual(lower["tx_bytes"], 9999)
        self.assertEqual(lower["rx_bytes"], 5678)

    def test_resolve_peer_for_chat_rejects_untrusted_lan_mdns(self):
        peer = {"id": "peer-dddddddddddd", "node_id": "peer-dddddddddddd", "name": "LanMdns",
                "host": "192.168.1.50", "port": 8080, "scheme": "http", "role": "serving",
                "status": "online", "online": True, "transport": "lan", "source": "mdns",
                "tailnet_verified": False, "link_mode": "lan"}
        with self.assertRaises(ValueError):
            mesh.resolve_peer_for_chat("peer-dddddddddddd", [peer], trusted_only=True)
        resolved = mesh.resolve_peer_for_chat("peer-dddddddddddd", [peer], trusted_only=False)
        self.assertEqual(resolved["host"], "192.168.1.50")

    def test_bridge_auto_route_candidates_default_is_trusted_only(self):
        bridge = ui_server._load_mesh_bridge_module()
        cands = [
            {"id": "peer-lan", "name": "LanMdns", "host": "192.168.1.50", "port": 8080, "scheme": "http",
             "role": "serving", "status": "online", "online": True, "is_local": False, "transport": "lan",
             "source": "mdns", "tailnet_verified": False, "link_mode": "lan"},
            {"id": "peer-tail", "name": "Tail", "host": "100.64.0.2", "port": 8080, "scheme": "http",
             "role": "serving", "status": "online", "online": True, "is_local": False, "transport": "tailnet",
             "source": "tailnet", "tailnet_verified": True, "link_mode": "direct"},
        ]
        with mock.patch.object(mesh, "load_saved_peers", return_value=[]):
            default_out = bridge.build_auto_route_candidates(cands, model_name="local", mesh_mod=mesh)
            legacy_out = bridge.build_auto_route_candidates(
                cands, model_name="local", mesh_mod=mesh, trusted_only=False,
            )
        self.assertEqual([c.name for c in default_out], ["Tail"])
        self.assertEqual([c.name for c in legacy_out], ["LanMdns", "Tail"])

    def test_router_auto_route_tailnet_trusted_but_lan_mdns_rejected(self):
        class _TailNet(_MockSSEChatHandler):
            label = "Tail"
            posts = 0

            def log_message(self, *args):
                return

            def do_POST(self):
                type(self).posts += 1
                super().do_POST()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TailNet)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        tailnet_node = {
            "id": "peer-tttttttttttt", "node_id": "peer-tttttttttttt", "name": "Tail", "host": "127.0.0.1",
            "port": srv.server_port, "scheme": "http", "role": "serving", "status": "online", "online": True,
            "is_local": False, "transport": "tailnet", "source": "tailnet", "tailnet_verified": True,
            "link_mode": "direct", "active_model": "qwen-test",
        }
        body = {"model": "qwen-test", "messages": [{"role": "user", "content": "tailnet please"}]}
        res = router.stream_chat_routed(nodes=[tailnet_node], body=body, route="auto")
        self.assertTrue(res["ok"])
        self.assertEqual(res["node"], "Tail")
        self.assertEqual(res["content"], "hi from Tail")
        self.assertEqual(_TailNet.posts, 1)
        for transport, source in (("lan", "mdns"), ("lan", "beacon")):
            bad = dict(tailnet_node, id="peer-bbbbbbbbbbbb", name="Bad", transport=transport,
                       source=source, tailnet_verified=False)
            with self.assertRaises(RuntimeError):
                router.stream_chat_routed(nodes=[bad], body=body, route="auto")
        self.assertEqual(_TailNet.posts, 1)


class TestMeshNodeControlAndLifecycle(unittest.TestCase):
    """PR #164 deferral: node beacon control guards, bind-host self-probe, process-group stop."""

    def test_node_rpc_status_probes_tailnet_bind_then_loopback(self):
        mgr = mesh_node.NodeRpcManager(default_bind_host="100.64.0.1", default_port=50052)
        calls = []

        def fake_probe(host, port, timeout_s=0.25):
            calls.append((host, int(port)))
            return host == "127.0.0.1"

        with mock.patch.object(mesh_node, "_tcp_port_open", side_effect=fake_probe):
            status = mgr.status()
        self.assertTrue(status["active"])
        self.assertEqual([c[0] for c in calls], ["100.64.0.1", "127.0.0.1"])
        self.assertTrue(all(c[1] == 50052 for c in calls))
        calls.clear()
        proc = mock.Mock()
        proc.poll.return_value = None
        mgr._proc = proc
        mgr._port = 50052
        with mock.patch.object(mesh_node, "_tcp_port_open", side_effect=fake_probe):
            status = mgr.status()
        self.assertTrue(status["active"])
        self.assertEqual(calls, [])
        proc.poll.return_value = 1
        mgr.status()
        self.assertIsNone(mgr._proc)

    def test_probe_local_llama_server_dedups_tailnet_bind_host(self):
        seen = []

        def fake_host_probe(host, port, *, managed, timeout_s):
            seen.append(host)
            if host == "100.64.0.1":
                return None
            return {"port": int(port), "status": "online", "managed": managed}

        with mock.patch.object(mesh_node, "_probe_local_llama_server_on_host", side_effect=fake_host_probe):
            info = mesh_node._probe_local_llama_server(8080, hosts=("100.64.0.1", "100.64.0.1", "127.0.0.1"))
        self.assertEqual(seen, ["100.64.0.1", "127.0.0.1"])
        self.assertIsNotNone(info)
        self.assertEqual(info["port"], 8080)

    def test_stop_model_kills_process_group_children(self):
        with tempfile.TemporaryDirectory() as tmp:
            child_file = Path(tmp) / "child.pid"
            grand_file = Path(tmp) / "grand.pid"
            script = (
                "sleep 300 & echo $! > %s; sleep 300 & echo $! > %s; wait" % (child_file, grand_file)
            )
            proc = subprocess.Popen(["sh", "-c", script], start_new_session=True)
            self.addCleanup(proc.wait)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not (child_file.is_file() and grand_file.is_file()):
                time.sleep(0.02)
            child_pid = int(child_file.read_text().strip())
            grand_pid = int(grand_file.read_text().strip())
            manager = mesh_node.NodeModelManager([Path(tmp)])
            manager._procs[7777] = {"proc": proc, "model": "x", "alias": "x", "started_at": time.time()}
            result = manager.stop_model(port=7777)
            self.assertEqual(result["stopped"][0]["pid"], proc.pid)

            def gone(pid):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    return True
                except PermissionError:
                    return False
                return False

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not (gone(child_pid) and gone(grand_pid)):
                time.sleep(0.05)
            self.assertTrue(gone(child_pid), "spawned child survived stop_model")
            self.assertTrue(gone(grand_pid), "spawned grandchild survived stop_model")

    def test_render_systemd_unit_allow_control_and_other_modes(self):
        free = mesh_node.render_systemd_unit(port=8080, allow_control=True)
        self.assertNotIn("MemoryMax=128M", free)
        self.assertIn("KillMode=control-group", free)
        self.assertIn("--allow-control", free)
        other = mesh_node.render_systemd_unit(port=8080, allow_control=False)
        self.assertIn("MemoryMax=128M", other)
        self.assertNotIn("KillMode=control-group", other)
        self.assertNotIn("--allow-control", other)

    def test_serve_node_clears_sticky_allow_control(self):
        captured: dict = {}
        sticky = {"node_name": "Beacon", "role_mode": "auto", "allow_control": True, "control_token": "tok",
                  "serve_ports": [8080], "rpc_port": 50052}
        fake_httpd = mock.Mock()
        fake_httpd.server_address = ("127.0.0.1", 7331)

        class _FakeServer:
            def __init__(self, *args, **kwargs):
                self.server_address = ("127.0.0.1", 7331)

            def serve_forever(self, *args, **kwargs):
                return

            def server_close(self):
                return

        with mock.patch.object(mesh_node, "load_node_config", return_value=dict(sticky)), \
                mock.patch.object(mesh_node, "save_node_config", side_effect=lambda cfg, **kw: captured.update(cfg)), \
                mock.patch.object(mesh_node, "SandruneNodeServer", _FakeServer):
            mesh_node.serve_node(host="127.0.0.1", port=7331, allow_control=False, advertise_mdns=False)
        self.assertIn("allow_control", captured)
        self.assertFalse(captured["allow_control"])
        self.assertEqual(captured.get("control_token"), "tok")

        captured.clear()
        with mock.patch.object(mesh_node, "load_node_config", return_value=dict(sticky)), \
                mock.patch.object(mesh_node, "save_node_config", side_effect=lambda cfg, **kw: captured.update(cfg)), \
                mock.patch.object(mesh_node, "SandruneNodeServer", _FakeServer):
            mesh_node.serve_node(host="127.0.0.1", port=7331, allow_control=True, advertise_mdns=False)
        self.assertTrue(captured["allow_control"])

    def test_node_beacon_post_origin_fetch_and_content_type_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp) / "node.json"
            token = "sr_ctrl_beacon_guard_tok"
            cfg = {"node_name": "Beacon", "role_mode": "auto", "allow_control": True, "control_token": token,
                   "serve_ports": [8080], "rpc_port": 50052}
            with mock.patch.object(mesh_node, "save_node_config"), \
                    mock.patch.object(mesh_node, "_scan_models_sanitized", return_value=([], 16.0)), \
                    mock.patch.object(mesh_node, "_probe_mem_info", return_value=(32.0, 24.0, 20.0)), \
                    mock.patch.object(mesh_node, "_probe_gpu_summary", return_value=("Apple M1", "vulkan", False, 68.3)), \
                    mock.patch.object(mesh_node, "_probe_thermal_c", return_value=None), \
                    mock.patch.object(mesh_node, "_probe_vram_info", return_value=(None, None)):
                state = mesh_node.NodeState(config=cfg, models_dir=tmp, bind_host="127.0.0.1", config_path=conf)
                httpd = mesh_node.SandruneNodeServer(("127.0.0.1", 0), state)
                self.addCleanup(httpd.shutdown)
                self.addCleanup(httpd.server_close)
                port = httpd.server_address[1]
                threading.Thread(target=httpd.serve_forever, daemon=True).start()

                def post(extra_headers):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    body = json.dumps({"role_mode": "client-only"}).encode("utf-8")
                    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + token}
                    headers.update(extra_headers)
                    conn.request("POST", "/v1/node/role", body=body, headers=headers)
                    resp = conn.getresponse()
                    payload = json.loads(resp.read().decode("utf-8"))
                    conn.close()
                    return resp.status, payload

                status, payload = post({})
                self.assertEqual((status, payload.get("ok")), (200, True))
                self.assertEqual(payload.get("role_mode"), "client-only")
                status, payload = post({"Origin": "http://evil.example"})
                self.assertEqual((status, payload.get("error")), (403, "forbidden_origin"))
                status, payload = post({"Sec-Fetch-Site": "cross-site"})
                self.assertEqual((status, payload.get("error")), (403, "forbidden_cross_site"))
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                body = json.dumps({"role_mode": "auto"}).encode("utf-8")
                conn.request("POST", "/v1/node/role", body=body, headers={
                    "Content-Type": "text/plain", "Authorization": "Bearer " + token,
                })
                resp = conn.getresponse()
                payload = json.loads(resp.read().decode("utf-8"))
                conn.close()
                self.assertEqual((resp.status, payload.get("error")), (415, "unsupported_media_type"))


class TestMeshRouterAdvanced(unittest.TestCase):
    """PR #164 deferral: pool retry, 503 failover, affinity, TTL, SSE cap, drain, persistence."""

    def test_stale_pooled_fin_retries_once_without_tripping_breaker(self):
        class _Ok(_MockSSEChatHandler):
            label = "OkPool"

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Ok)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        tmp_sock = socket.socket()
        tmp_sock.bind(("127.0.0.1", 0))
        dead_port = tmp_sock.getsockname()[1]
        tmp_sock.close()
        dead = http.client.HTTPConnection("127.0.0.1", dead_port, timeout=0.5)
        self.addCleanup(dead.close)
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        node = {"id": "peer-eeeeeeeeeeee", "node_id": "peer-eeeeeeeeeeee", "name": "OkPool", "host": "127.0.0.1",
                "port": srv.server_port, "scheme": "http", "role": "serving", "status": "online", "online": True,
                "is_local": True, "link_mode": "self", "active_model": "qwen-test"}
        real_acquire = router.pool.acquire_ex
        real_open = mesh.open_connection_for_pinned
        calls = {"acquire": 0, "open": 0}

        def flaky_acquire(pinned_arg, timeout_s=30.0):
            calls["acquire"] += 1
            if calls["acquire"] == 1:
                return dead, True
            return real_acquire(pinned_arg, timeout_s=timeout_s)

        def counting_open(pinned_arg, *args, **kwargs):
            calls["open"] += 1
            return real_open(pinned_arg, *args, **kwargs)

        with mock.patch.object(router.pool, "acquire_ex", side_effect=flaky_acquire), \
                mock.patch.object(mesh, "open_connection_for_pinned", side_effect=counting_open), \
                mock.patch.object(router, "record_failure", wraps=router.record_failure) as rec_fail:
            res = router.stream_chat_routed(
                nodes=[node],
                body={"model": "qwen-test", "messages": [{"role": "user", "content": "pool retry"}]},
                route="auto",
            )
        self.assertTrue(res["ok"])
        self.assertEqual(res["node"], "OkPool")
        self.assertEqual(calls["acquire"], 1)
        self.assertEqual(calls["open"], 1)
        self.assertEqual(rec_fail.call_count, 0)
        self.assertEqual(router.control_state()["circuit_breakers"], {})

    def test_http_503_without_content_length_fails_over_fast(self):
        class _503NoLength(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(503)
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b"down")
                self.close_connection = True

        class _Ok(_MockSSEChatHandler):
            label = "OkB"

        srv_a = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _503NoLength)
        srv_b = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Ok)
        self.addCleanup(srv_a.shutdown)
        self.addCleanup(srv_a.server_close)
        self.addCleanup(srv_b.shutdown)
        self.addCleanup(srv_b.server_close)
        threading.Thread(target=srv_a.serve_forever, daemon=True).start()
        threading.Thread(target=srv_b.serve_forever, daemon=True).start()
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        nodes = [
            {"id": "peer-aaaaaaaaaaaa", "name": "FlakyA", "host": "127.0.0.1", "port": srv_a.server_port,
             "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": True,
             "link_mode": "self", "active_model": "qwen-test"},
            {"id": "peer-bbbbbbbbbbbb", "name": "OkB", "host": "127.0.0.1", "port": srv_b.server_port,
             "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": False,
             "transport": "lan", "source": "saved", "link_mode": "direct", "active_model": "qwen-test"},
        ]
        t0 = time.monotonic()
        res = router.stream_chat_routed(
            nodes=nodes, body={"model": "qwen-test", "messages": [{"role": "user", "content": "fast failover"}]},
            route="auto",
        )
        elapsed = time.monotonic() - t0
        self.assertTrue(res["ok"])
        self.assertEqual(res["node"], "OkB")
        self.assertEqual(res["failover"], "FlakyA->OkB")
        self.assertLess(elapsed, 1.0)
        self.assertIn("peer-aaaaaaaaaaaa", router.control_state()["circuit_breakers"])

    def test_streaming_empty_fleet_returns_503_json(self):
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        r_srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=None)
        self.addCleanup(r_srv.shutdown)
        self.addCleanup(r_srv.server_close)
        threading.Thread(target=r_srv.serve_forever, daemon=True).start()
        with mock.patch.object(r_srv, "get_topology", return_value={"nodes": []}):
            conn = http.client.HTTPConnection("127.0.0.1", r_srv.server_port, timeout=5)
            for stream_flag in (True, False):
                body = json.dumps({"model": "m", "stream": stream_flag,
                                   "messages": [{"role": "user", "content": "x"}]})
                conn.request("POST", "/v1/chat/completions", body=body,
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 503)
                self.assertIn("application/json", resp.getheader("Content-Type", ""))
                self.assertIn("no healthy serving mesh nodes", payload.get("error", ""))
            conn.close()

    def test_auto_model_prefix_affinity_on_turn_two(self):
        class _PB(_MockSSEChatHandler):
            label = "PB"

        class _PC(_MockSSEChatHandler):
            label = "PC"

        srv_b = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PB)
        srv_c = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PC)
        self.addCleanup(srv_b.shutdown)
        self.addCleanup(srv_b.server_close)
        self.addCleanup(srv_c.shutdown)
        self.addCleanup(srv_c.server_close)
        threading.Thread(target=srv_b.serve_forever, daemon=True).start()
        threading.Thread(target=srv_c.serve_forever, daemon=True).start()
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        node_b = {"id": "peer-bbbbbbbbbbbb", "node_id": "peer-bbbbbbbbbbbb", "name": "PB", "host": "127.0.0.1",
                  "port": srv_b.server_port, "scheme": "http", "role": "serving", "status": "online",
                  "online": True, "is_local": False, "transport": "lan", "source": "saved",
                  "link_mode": "direct", "active_model": "qwen-test", "models": ["qwen-test"],
                  "slots_total": 2, "slots_busy": 0}
        node_c = {"id": "peer-cccccccccccc", "node_id": "peer-cccccccccccc", "name": "PC", "host": "127.0.0.1",
                  "port": srv_c.server_port, "scheme": "http", "role": "serving", "status": "online",
                  "online": True, "is_local": True, "link_mode": "self", "active_model": "qwen-test",
                  "models": ["qwen-test"], "slots_total": 2, "slots_busy": 0}
        messages = [
            {"role": "system", "content": "You are a deterministic mesh test harness."},
            {"role": "user", "content": "affinity turn one"},
        ]
        res1 = router.stream_chat_routed(
            nodes=[node_b], body={"model": "auto", "messages": messages}, route="auto",
        )
        self.assertEqual(res1["node"], "PB")
        ph = mesh_router.compute_prefix_hash(messages)
        self.assertEqual(router.lookup_prefix_node(ph, "auto"), "peer-bbbbbbbbbbbb")
        # A warmer local node C out-scores B on cold state, but B's KV-prefix affinity must win turn two.
        res2 = router.stream_chat_routed(
            nodes=[node_c, node_b], body={"model": "auto", "messages": messages}, route="auto",
        )
        self.assertEqual(res2["node"], "PB")

    def test_backward_wall_clock_does_not_extend_open_circuit(self):
        router = mesh_router.MeshRouter(circuit_base_ttl_s=30.0)
        self.addCleanup(router.close)
        router.record_failure("peer-ffffffffffff", "boom")
        first = router.control_state()["circuit_breakers"]["peer-ffffffffffff"]
        self.assertLessEqual(first["remaining_s"], 30.0)
        self.assertGreater(first["remaining_s"], 20.0)
        with mock.patch.object(mesh_router.time, "time", return_value=time.time() - 3600):
            second = router.control_state()["circuit_breakers"]["peer-ffffffffffff"]
        self.assertEqual(second["until"], first["until"])
        self.assertLessEqual(second["remaining_s"], first["remaining_s"])
        router.record_failure("peer-ffffffffffff", "boom")
        third = router.control_state()["circuit_breakers"]["peer-ffffffffffff"]
        self.assertLessEqual(third["remaining_s"], 60.0)
        self.assertGreater(third["remaining_s"], first["remaining_s"])
        for _ in range(5):
            router.record_failure("peer-ffffffffffff", "boom")
        capped = router.control_state()["circuit_breakers"]["peer-ffffffffffff"]
        self.assertLessEqual(capped["remaining_s"], 120.0)

    def test_sse_subscriber_cap_returns_503_before_headers(self):
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        subs = []
        try:
            for _ in range(mesh_router.MAX_SSE_SUBSCRIBERS):
                subs.append(router.hub.subscribe())
            with self.assertRaises(RuntimeError):
                router.hub.subscribe()
            r_srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=None)
            self.addCleanup(r_srv.shutdown)
            self.addCleanup(r_srv.server_close)
            threading.Thread(target=r_srv.serve_forever, daemon=True).start()
            conn = http.client.HTTPConnection("127.0.0.1", r_srv.server_port, timeout=5)
            conn.request("GET", "/v1/mesh/stream")
            resp = conn.getresponse()
            payload = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 503)
            self.assertEqual(payload.get("error"), "too_many_sse_subscribers")
            self.assertIn("application/json", resp.getheader("Content-Type", ""))
            conn.close()
        finally:
            for sub in subs:
                router.hub.unsubscribe(sub)

    def test_drain_persists_across_standby_serving_via_node_id(self):
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        base = {"name": "Flip", "host": "100.64.0.9", "port": 8080, "scheme": "http", "status": "online",
                "online": True, "is_local": False, "transport": "tailnet", "source": "tailnet",
                "tailnet_verified": True, "link_mode": "direct", "active_model": "m"}
        standby = dict(base, id="peer-111111111111", node_id="peer-111111111111", role="standby")
        serving = dict(base, id="peer-111111111111", node_id="peer-111111111111", role="serving")
        self.assertIsNotNone(router.score_candidate(serving))
        res = router.apply_control({"action": "drain", "node_id": "peer-111111111111", "disabled": True})
        self.assertEqual(res["control"]["disabled_nodes"], ["peer-111111111111"])
        self.assertIsNone(router.score_candidate(standby))
        self.assertIsNone(router.score_candidate(serving))
        # Manifest refresh flips role but keeps node_id; the drain must survive the flip.
        serving_new_id = dict(base, id="peer-222222222222", node_id="peer-111111111111", role="serving")
        self.assertIsNone(router.score_candidate(serving_new_id))
        router.apply_control({"action": "drain", "node_id": "peer-111111111111", "disabled": False})
        self.assertIsNotNone(router.score_candidate(serving))
        self.assertIsNotNone(router.score_candidate(serving_new_id))

    def test_control_state_path_persists_0600_and_roundtrips(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh_control.json"
            router = mesh_router.MeshRouter(control_state_path=path)
            try:
                router.apply_control({"action": "drain", "node_id": "peer-333333333333", "disabled": True})
                router.apply_control({"action": "set_override", "route": "default", "target": "peer-444444444444"})
                self.assertTrue(path.is_file())
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            finally:
                router.close()
            loaded = mesh_router.MeshRouter(control_state_path=path)
            try:
                state = loaded.control_state()
                self.assertEqual(state["disabled_nodes"], ["peer-333333333333"])
                self.assertEqual(state["route_overrides"].get("default"), "peer-444444444444")
            finally:
                loaded.close()


class _ReasoningFinishUpstream(http.server.BaseHTTPRequestHandler):
    """Mock mesh peer that reasons, then answers, then ends with finish_reason=length."""

    protocol_version = "HTTP/1.1"
    last_body: dict = {}

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        if self.path.split("?", 1)[0] == "/v1/messages":
            err = b'{"type":"error","error":{"type":"not_found_error","message":"not found"}}'
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            self.wfile.flush()
            return
        try:
            type(self).last_body = json.loads(raw.decode("utf-8"))
        except ValueError:
            type(self).last_body = {}
        frames = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "pondering "}}]},
            {"choices": [{"index": 0, "delta": {"reasoning_content": "the mesh"}}]},
            {"choices": [{"index": 0, "delta": {"content": "HI!"}}]},
            {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 21, "completion_tokens": 64},
            },
        ]
        payload = b"".join(b"data: " + json.dumps(f).encode("ascii") + b"\n\n" for f in frames) + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()


def _reasoning_serving_node(port: int) -> dict:
    return {
        "id": "peer-aaaaaaaaaaaa", "node_id": "peer-aaaaaaaaaaaa", "name": "NodeA",
        "host": "127.0.0.1", "port": port, "scheme": "http", "role": "serving",
        "status": "online", "online": True, "is_local": True, "transport": "loopback",
        "source": "saved", "link_mode": "self", "models": ["cascade-3-30b-a3b"],
        "active_model": "cascade-3-30b-a3b", "slots_total": 2, "slots_busy": 0,
    }


class TestMeshRouterAnthropicAndProbeResilience(unittest.TestCase):
    """Regression coverage for the three live-operator PR #164 defects:
    missing /v1/messages ingress, dropped reasoning_content/finish_reason on the
    non-stream chat path, and spurious 503 from transient 0.8s peer-probe flaps."""

    def _start_router(self) -> mesh_router.SandruneRouterHTTPServer:
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=None)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    def _start_upstream(self) -> http.server.ThreadingHTTPServer:
        up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ReasoningFinishUpstream)
        self.addCleanup(up.shutdown)
        self.addCleanup(up.server_close)
        threading.Thread(target=up.serve_forever, daemon=True).start()
        return up

    @staticmethod
    def _read_sse(resp: http.client.HTTPResponse) -> list[tuple[str, dict]]:
        events: list[tuple[str, dict]] = []
        buf = b""
        while True:
            line = resp.readline()
            if not line or line in (b"\n", b"\r\n"):
                frame = buf.decode("utf-8")
                buf = b""
                if frame.startswith("event: "):
                    ev, _, data_s = frame.partition("\n")
                    events.append((ev.removeprefix("event: ").strip(), json.loads(data_s.removeprefix("data: ").strip())))
                if any(name == "message_stop" for name, _ in events):
                    return events
            else:
                buf += line

    def test_anthropic_messages_non_stream_translates_reasoning_and_stop_reason(self) -> None:
        up = self._start_upstream()
        srv = self._start_router()
        node = _reasoning_serving_node(up.server_port)
        topo = {"nodes": [node], "counts": {}, "tailscale": {"available": False}}
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        with mock.patch.object(srv, "get_topology", return_value=topo):
            body = json.dumps({
                "model": "cascade-3-30b-a3b", "max_tokens": 64,
                "system": "You are terse.",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Say HI"}]}],
                "thinking": {"type": "enabled", "budget_tokens": 32},
                "output_config": {"effort": "low"},
            })
            conn.request("POST", "/v1/messages", body=body, headers={
                "Content-Type": "application/json", "anthropic-version": "2023-06-01",
            })
            resp = conn.getresponse()
            payload = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertIn("application/json", resp.getheader("Content-Type", ""))
            self.assertEqual(resp.getheader("anthropic-version"), "2023-06-01")
            self.assertEqual(resp.getheader("X-Sandrune-Node"), "NodeA")
            self.assertEqual(payload["type"], "message")
            self.assertEqual(payload["role"], "assistant")
            self.assertEqual(payload["model"], "cascade-3-30b-a3b")
            self.assertEqual(payload["stop_reason"], "max_tokens")
            self.assertIsNone(payload["stop_sequence"])
            self.assertEqual(payload["content"], [
                {"type": "thinking", "thinking": "pondering the mesh"},
                {"type": "text", "text": "HI!"},
            ])
            self.assertEqual(payload["usage"], {"input_tokens": 21, "output_tokens": 64})
            self.assertTrue(str(payload["id"]).startswith("msg_"))
            # The upstream peer must have received the translated OpenAI body:
            # system message, thinking passthrough, max_tokens, forced stream.
            up_body = _ReasoningFinishUpstream.last_body
            self.assertEqual(up_body.get("messages"), [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "Say HI"},
            ])
            self.assertEqual(up_body.get("max_tokens"), 64)
            self.assertEqual(up_body.get("thinking"), {"type": "enabled", "budget_tokens": 32})
            self.assertEqual(up_body.get("thinking_budget_tokens"), 32)
            self.assertEqual(up_body.get("reasoning_budget_tokens"), 32)
            self.assertEqual(up_body.get("reasoning_effort"), "low")
            self.assertEqual(up_body.get("stream_options"), {"include_usage": True})
            self.assertIs(up_body.get("stream"), True)

            # Disabled thinking maps budget to 0 and disables enable_thinking.
            conn.request("POST", "/v1/messages", body=json.dumps({
                "model": "cascade-3-30b-a3b", "max_tokens": 32,
                "messages": [{"role": "user", "content": "Say HI"}],
                "thinking": {"type": "disabled"},
            }), headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 200)
            up_dis = _ReasoningFinishUpstream.last_body
            self.assertEqual(up_dis.get("thinking_budget_tokens"), 0)
            self.assertEqual(up_dis.get("reasoning_budget_tokens"), 0)
            self.assertIs((up_dis.get("chat_template_kwargs") or {}).get("enable_thinking"), False)
            self.assertEqual(up_dis.get("stream_options"), {"include_usage": True})

            # Anthropic-shaped validation errors fail closed.
            conn.request("POST", "/v1/messages", body=json.dumps({"model": "m", "messages": [
                {"role": "user", "content": "x"}]}),
                headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            err = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 400)
            self.assertEqual(err["type"], "error")
            self.assertEqual(err["error"]["type"], "invalid_request_error")
            conn.request("POST", "/v1/messages", body=json.dumps({"model": "m", "max_tokens": 8, "messages": []}),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            err = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 400)
            self.assertEqual(err["error"]["type"], "invalid_request_error")
            conn.close()

    def test_anthropic_messages_stream_emits_content_block_events(self) -> None:
        up = self._start_upstream()
        srv = self._start_router()
        node = _reasoning_serving_node(up.server_port)
        topo = {"nodes": [node], "counts": {}, "tailscale": {"available": False}}
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        with mock.patch.object(srv, "get_topology", return_value=topo):
            body = json.dumps({
                "model": "cascade-3-30b-a3b", "max_tokens": 64, "stream": True,
                "messages": [{"role": "user", "content": "Say HI"}],
            })
            conn.request("POST", "/v1/messages", body=body, headers={
                "Content-Type": "application/json", "anthropic-version": "2023-06-01",
            })
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.getheader("Content-Type", ""))
            events = self._read_sse(resp)
            names = [name for name, _ in events]
            self.assertEqual(names[0], "message_start")
            self.assertEqual(names[-1], "message_stop")
            self.assertEqual(names, [
                "message_start",
                "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
                "content_block_start", "content_block_delta", "content_block_stop",
                "message_delta", "message_stop",
            ])
            message = events[0][1]["message"]
            self.assertEqual(message["type"], "message")
            self.assertEqual(message["role"], "assistant")
            self.assertEqual(message["stop_reason"], None)
            thinking_idx = [p["index"] for n, p in events if n == "content_block_start" and p["content_block"]["type"] == "thinking"]
            text_idx = [p["index"] for n, p in events if n == "content_block_start" and p["content_block"]["type"] == "text"]
            self.assertEqual(thinking_idx, [0])
            self.assertEqual(text_idx, [1])
            thinking_txt = "".join(
                p["delta"]["thinking"] for n, p in events
                if n == "content_block_delta" and p["delta"]["type"] == "thinking_delta"
            )
            text_txt = "".join(
                p["delta"]["text"] for n, p in events
                if n == "content_block_delta" and p["delta"]["type"] == "text_delta"
            )
            self.assertEqual(thinking_txt, "pondering the mesh")
            self.assertEqual(text_txt, "HI!")
            self.assertEqual([p["index"] for n, p in events if n == "content_block_stop"], [0, 1])
            deltas = [p for n, p in events if n == "message_delta"]
            self.assertEqual(len(deltas), 1)
            self.assertEqual(deltas[0]["delta"]["stop_reason"], "max_tokens")
            self.assertEqual(deltas[0]["usage"], {"input_tokens": 21, "output_tokens": 64})
            conn.close()

    def test_chat_completions_preserves_reasoning_content_and_finish_reason(self) -> None:
        up = self._start_upstream()
        srv = self._start_router()
        node = _reasoning_serving_node(up.server_port)
        topo = {"nodes": [node], "counts": {}, "tailscale": {"available": False}}
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        with mock.patch.object(srv, "get_topology", return_value=topo):
            body = json.dumps({"model": "cascade-3-30b-a3b", "stream": False, "max_tokens": 64,
                               "messages": [{"role": "user", "content": "Say HI"}]})
            conn.request("POST", "/v1/chat/completions", body=body,
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            payload = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            choice = payload["choices"][0]
            # A reasoning model that spent all tokens reasoning must surface both
            # the upstream reasoning text and the truthful "length" truncation.
            self.assertEqual(choice["finish_reason"], "length")
            self.assertEqual(choice["message"]["content"], "HI!")
            self.assertEqual(choice["message"]["reasoning_content"], "pondering the mesh")
            self.assertEqual(choice["message"]["role"], "assistant")
            self.assertEqual(payload["usage"]["completion_tokens"], 64)
            conn.close()

    def test_transient_probe_flap_retries_then_serves_last_known_good(self) -> None:
        up = self._start_upstream()
        srv = self._start_router()
        node = _reasoning_serving_node(up.server_port)
        healthy = {"nodes": [node], "counts": {}, "tailscale": {"available": False}}
        empty = {"nodes": [], "counts": {}, "tailscale": {"available": False}}
        phase = {"calls": 0}

        def _flappy_discovery() -> dict:
            phase["calls"] += 1
            return dict(healthy) if phase["calls"] == 1 else dict(empty)

        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        body = json.dumps({"model": "cascade-3-30b-a3b", "stream": False, "max_tokens": 64,
                           "messages": [{"role": "user", "content": "Say HI"}]})
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", side_effect=_flappy_discovery):
            # Turn one: healthy discovery seeds the last-known-good snapshot.
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            payload = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertEqual(payload["choices"][0]["message"]["content"], "HI!")
            self.assertEqual(phase["calls"], 1)

            # The 5s topology cache expires and discovery flaps empty (a live
            # tailnet peer missed by the 0.8s probe window): the router must
            # retry discovery once, then serve the last-known-good snapshot
            # instead of answering a spurious 503.
            srv._topology_cache_at = 0.0
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            payload = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertEqual(payload["choices"][0]["message"]["content"], "HI!")
            self.assertEqual(phase["calls"], 3)

            # Once the last-known-good snapshot expires the honest empty
            # topology returns and inference fails closed again.
            srv._topology_cache_at = 0.0
            srv._topology_last_good_at = time.monotonic() - (mesh_router.LAST_GOOD_TOPO_TTL_S + 1.0)
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            payload = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 503)
            self.assertIn("no healthy serving mesh nodes", payload.get("error", ""))
            self.assertEqual(phase["calls"], 4)  # expired fallback: no retry round

        # Control-plane invalidation must drop the stale snapshot so drains are
        # never masked by a last-known-good topology.
        phase["calls"] = 0
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=dict(healthy)):
            srv.get_topology(refresh=True)
        self.assertIsNotNone(srv._topology_last_good)
        srv.invalidate_topology()
        self.assertIsNone(srv._topology_last_good)
        conn.close()


def _make_native_messages_handler(native_status: int = 200):
    class _NativeAnthropicUpstream(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        status_to_use = native_status
        messages_calls = 0
        oai_calls = 0
        last_messages_body = None
        last_messages_headers = {}
        last_oai_body = None
        last_sse_payload = b""

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send(self, code: int, payload: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            if extra:
                for k, v in extra.items():
                    if v:
                        self.send_header(k, v)
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            path = self.path.split("?", 1)[0]
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            if path == "/v1/messages":
                cls = type(self)
                cls.messages_calls += 1
                cls.last_messages_headers = dict(hdrs)
                try:
                    req_obj = json.loads(raw.decode("utf-8"))
                except ValueError:
                    req_obj = {}
                cls.last_messages_body = req_obj
                if cls.status_to_use in (400, 404, 405, 500):
                    err = json.dumps({
                        "type": "error",
                        "error": {"type": "upstream_error", "message": f"status {cls.status_to_use}"},
                    }).encode("utf-8")
                    self._send(
                        cls.status_to_use,
                        err,
                        "application/json",
                        extra={"anthropic-version": hdrs.get("anthropic-version", "2023-06-01")},
                    )
                    return
                model = str(req_obj.get("model") or "m")
                resp_extra = {
                    "anthropic-version": hdrs.get("anthropic-version", "2023-06-01"),
                    "anthropic-beta": hdrs.get("anthropic-beta", ""),
                }
                if bool(req_obj.get("stream", False)):
                    frames = [
                        ("message_start", {
                            "type": "message_start",
                            "message": {
                                "id": "msg_up_1", "type": "message", "role": "assistant",
                                "model": model, "content": [], "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {
                                    "input_tokens": 17,
                                    "output_tokens": 0,
                                    "cache_read_input_tokens": 11,
                                },
                            },
                        }),
                        ("content_block_start", {
                            "type": "content_block_start", "index": 0,
                            "content_block": {"type": "thinking", "thinking": ""},
                        }),
                        ("content_block_delta", {
                            "type": "content_block_delta", "index": 0,
                            "delta": {"type": "thinking_delta", "thinking": "pondering"},
                        }),
                        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                        ("content_block_start", {
                            "type": "content_block_start", "index": 1,
                            "content_block": {
                                "type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {},
                            },
                        }),
                        ("content_block_delta", {
                            "type": "content_block_delta", "index": 1,
                            "delta": {"type": "input_json_delta", "partial_json": '{"q":'},
                        }),
                        ("content_block_delta", {
                            "type": "content_block_delta", "index": 1,
                            "delta": {"type": "input_json_delta", "partial_json": '"x"}'},
                        }),
                        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
                        ("message_delta", {
                            "type": "message_delta",
                            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                            "usage": {"output_tokens": 9, "cache_read_input_tokens": 11},
                        }),
                        ("message_stop", {"type": "message_stop"}),
                    ]
                    payload = b"".join(
                        f"event: {name}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n".encode("utf-8")
                        for name, data in frames
                    )
                    cls.last_sse_payload = payload
                    self._send(200, payload, "text/event-stream", extra=resp_extra)
                    return
                out_obj = {
                    "id": "msg_up_1", "type": "message", "role": "assistant", "model": model,
                    "content": [
                        {"type": "thinking", "thinking": "hmm"},
                        {"type": "text", "text": "using tool"},
                        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}},
                    ],
                    "stop_reason": "tool_use", "stop_sequence": None,
                    "usage": {
                        "input_tokens": 23,
                        "output_tokens": 7,
                        "cache_read_input_tokens": 13,
                    },
                }
                out = json.dumps(out_obj, ensure_ascii=True).encode("utf-8")
                self._send(200, out, "application/json", extra=resp_extra)
                return
            if path == "/v1/chat/completions":
                cls = type(self)
                cls.oai_calls += 1
                try:
                    cls.last_oai_body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    cls.last_oai_body = {}
                ev = {
                    "choices": [{"index": 0, "delta": {"content": "translated fallback"}}],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 2,
                        "prompt_tokens_details": {"cached_tokens": 1},
                    },
                }
                sse = b"data: " + json.dumps(ev).encode("utf-8") + b"\n\ndata: [DONE]\n\n"
                self._send(200, sse, "text/event-stream")
                return
            self._send(404, b'{"error":"not_found"}', "application/json")

    return _NativeAnthropicUpstream


def _native_serving_node(port: int) -> dict:
    return {
        "id": "peer-a1b2c3d4e5f6", "node_id": "peer-a1b2c3d4e5f6", "name": "NativeNode",
        "host": "127.0.0.1", "port": port, "scheme": "http", "role": "serving",
        "status": "online", "online": True, "is_local": True, "transport": "loopback",
        "source": "saved", "link_mode": "self", "models": ["cascade-3-30b-a3b"],
        "active_model": "cascade-3-30b-a3b", "slots_total": 2, "slots_busy": 0,
    }


class TestMeshRouterNativeAnthropicMessagesPassthrough(unittest.TestCase):
    """Native /v1/messages pass-through with narrow 404/405 OAI translation fallback."""

    def _start_router(self) -> tuple[mesh_router.MeshRouter, mesh_router.SandruneRouterHTTPServer]:
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=None)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return router, srv

    def _start_upstream(self, native_status: int = 200):
        handler = _make_native_messages_handler(native_status)
        up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(up.shutdown)
        self.addCleanup(up.server_close)
        threading.Thread(target=up.serve_forever, daemon=True).start()
        return up, handler

    def test_native_messages_non_stream_passthrough_preserves_anthropic_fields(self) -> None:
        up, handler = self._start_upstream(200)
        router, srv = self._start_router()
        node = _native_serving_node(up.server_port)
        topo = {"nodes": [node], "counts": {}, "tailscale": {"available": False}}
        request_obj = {
            "model": "cascade-3-30b-a3b",
            "max_tokens": 128,
            "system": [{"type": "text", "text": "You are terse."}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Use the tool"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "sig"},
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"},
                ]},
            ],
            "tools": [{
                "name": "lookup",
                "description": "Lookup a value",
                "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
            }],
            "thinking": {"type": "enabled", "budget_tokens": 64},
            "output_config": {"effort": "low"},
            "chat_template_kwargs": {"enable_thinking": True},
            "extra_params": {"custom": "kept"},
            "temperature": 0.2,
            "top_p": 0.9,
            "stream": False,
        }
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        self.addCleanup(conn.close)
        with mock.patch.object(srv, "get_topology", return_value=topo):
            conn.request("POST", "/v1/messages", body=json.dumps(request_obj), headers={
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
                "anthropic-beta": "interleaved-thinking-2025-05-14",
            })
            resp = conn.getresponse()
            raw = resp.read()
            payload = json.loads(raw.decode("utf-8"))
            self.assertEqual(resp.status, 200)
            self.assertIn("application/json", resp.getheader("Content-Type", ""))
            self.assertEqual(resp.getheader("anthropic-version"), "2023-06-01")
            self.assertEqual(resp.getheader("anthropic-beta"), "interleaved-thinking-2025-05-14")
            self.assertEqual(resp.getheader("X-Sandrune-Node"), "NativeNode")
            self.assertEqual(payload["type"], "message")
            self.assertEqual(payload["role"], "assistant")
            block_types = [b["type"] for b in payload["content"]]
            self.assertEqual(block_types, ["thinking", "text", "tool_use"])
            self.assertEqual(payload["content"][2]["input"], {"q": "x"})
            self.assertEqual(payload["usage"]["cache_read_input_tokens"], 13)
            self.assertEqual(payload["usage"]["input_tokens"], 23)
            self.assertEqual(payload["usage"]["output_tokens"], 7)
        self.assertEqual(handler.messages_calls, 1)
        self.assertEqual(handler.oai_calls, 0)
        self.assertEqual(handler.last_messages_body, request_obj)
        self.assertEqual(handler.last_messages_headers.get("anthropic-version"), "2023-06-01")
        self.assertEqual(handler.last_messages_headers.get("anthropic-beta"), "interleaved-thinking-2025-05-14")
        expected_hash = mesh_router.compute_prefix_hash(
            request_obj["messages"],
            system=request_obj["system"],
            tools=request_obj["tools"],
        )
        self.assertEqual(router.lookup_prefix_node(expected_hash, request_obj["model"]), node["id"])
        other_tools_hash = mesh_router.compute_prefix_hash(
            request_obj["messages"],
            system=request_obj["system"],
            tools=[{"name": "other", "input_schema": {"type": "object"}}],
        )
        self.assertNotEqual(expected_hash, other_tools_hash)
        self.assertNotEqual(
            expected_hash,
            mesh_router.compute_prefix_hash(request_obj["messages"], tools=request_obj["tools"]),
        )

    def test_native_messages_streaming_sse_passthrough_preserves_deltas_and_cache_usage(self) -> None:
        up, handler = self._start_upstream(200)
        _router, srv = self._start_router()
        node = _native_serving_node(up.server_port)
        topo = {"nodes": [node], "counts": {}, "tailscale": {"available": False}}
        request_obj = {
            "model": "cascade-3-30b-a3b",
            "max_tokens": 128,
            "stream": True,
            "system": "You are terse.",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Use the tool"}]}],
            "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
            "thinking": {"type": "enabled", "budget_tokens": 64},
            "output_config": {"effort": "low"},
            "temperature": 0.1,
            "top_p": 0.8,
        }
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        self.addCleanup(conn.close)
        with mock.patch.object(srv, "get_topology", return_value=topo):
            conn.request("POST", "/v1/messages", body=json.dumps(request_obj), headers={
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
                "anthropic-beta": "interleaved-thinking-2025-05-14",
            })
            resp = conn.getresponse()
            raw = resp.read()
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.getheader("Content-Type", ""))
            self.assertEqual(resp.getheader("anthropic-version"), "2023-06-01")
            self.assertEqual(resp.getheader("anthropic-beta"), "interleaved-thinking-2025-05-14")
            self.assertEqual(resp.getheader("X-Sandrune-Node"), "NativeNode")
        self.assertEqual(raw, handler.last_sse_payload)
        frames = [f for f in raw.decode("utf-8").split("\n\n") if f.strip()]
        names: list[str] = []
        event_data: list[dict] = []
        for frame in frames:
            ev_name = ""
            data_s = ""
            for line in frame.splitlines():
                if line.startswith("event: "):
                    ev_name = line[len("event: "):].strip()
                elif line.startswith("data: "):
                    data_s = line[len("data: "):].strip()
            names.append(ev_name)
            event_data.append(json.loads(data_s))
        self.assertEqual(names[0], "message_start")
        self.assertEqual(names[-1], "message_stop")
        start_usage = event_data[0]["message"]["usage"]
        self.assertEqual(start_usage["cache_read_input_tokens"], 11)
        thinking_deltas = [
            p["delta"]["thinking"]
            for name, p in zip(names, event_data)
            if name == "content_block_delta" and p["delta"]["type"] == "thinking_delta"
        ]
        self.assertEqual(thinking_deltas, ["pondering"])
        tool_starts = [
            p["content_block"] for name, p in zip(names, event_data)
            if name == "content_block_start" and p["content_block"]["type"] == "tool_use"
        ]
        self.assertEqual(len(tool_starts), 1)
        self.assertEqual(tool_starts[0]["name"], "lookup")
        self.assertEqual(tool_starts[0]["id"], "toolu_1")
        json_deltas = [
            p["delta"]["partial_json"]
            for name, p in zip(names, event_data)
            if name == "content_block_delta" and p["delta"]["type"] == "input_json_delta"
        ]
        self.assertEqual("".join(json_deltas), '{"q":"x"}')
        msg_deltas = [p for name, p in zip(names, event_data) if name == "message_delta"]
        self.assertEqual(len(msg_deltas), 1)
        self.assertEqual(msg_deltas[0]["delta"]["stop_reason"], "tool_use")
        self.assertEqual(msg_deltas[0]["usage"]["cache_read_input_tokens"], 11)
        self.assertEqual(msg_deltas[0]["usage"]["output_tokens"], 9)
        self.assertEqual(handler.messages_calls, 1)
        self.assertEqual(handler.oai_calls, 0)
        self.assertEqual(handler.last_messages_body, request_obj)
        self.assertEqual(handler.last_messages_headers.get("anthropic-version"), "2023-06-01")
        self.assertEqual(handler.last_messages_headers.get("anthropic-beta"), "interleaved-thinking-2025-05-14")

    def test_native_messages_404_405_fallback_but_400_500_do_not_fall_back(self) -> None:
        for status in (404, 405):
            with self.subTest(fallback_status=status):
                up, handler = self._start_upstream(status)
                _router, srv = self._start_router()
                node = _native_serving_node(up.server_port)
                topo = {"nodes": [node], "counts": {}, "tailscale": {"available": False}}
                conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
                with mock.patch.object(srv, "get_topology", return_value=topo):
                    conn.request("POST", "/v1/messages", body=json.dumps({
                        "model": "cascade-3-30b-a3b", "max_tokens": 32,
                        "messages": [{"role": "user", "content": "hello fallback"}],
                    }), headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
                    resp = conn.getresponse()
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(payload["type"], "message")
                    self.assertEqual(payload["role"], "assistant")
                    self.assertEqual(payload["content"], [{"type": "text", "text": "translated fallback"}])
                    self.assertEqual(handler.messages_calls, 1)
                    self.assertEqual(handler.oai_calls, 1)
                    self.assertEqual(handler.last_oai_body.get("messages"), [
                        {"role": "user", "content": "hello fallback"},
                    ])
                    self.assertIs(handler.last_oai_body.get("stream"), True)
                conn.close()
        for status in (400, 500):
            with self.subTest(error_status=status):
                up, handler = self._start_upstream(status)
                _router, srv = self._start_router()
                node = _native_serving_node(up.server_port)
                topo = {"nodes": [node], "counts": {}, "tailscale": {"available": False}}
                conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
                with mock.patch.object(srv, "get_topology", return_value=topo):
                    conn.request("POST", "/v1/messages", body=json.dumps({
                        "model": "cascade-3-30b-a3b", "max_tokens": 32,
                        "messages": [{"role": "user", "content": "real error"}],
                    }), headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
                    resp = conn.getresponse()
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(resp.status, status)
                    self.assertEqual(payload["error"]["message"], f"status {status}")
                    self.assertEqual(handler.messages_calls, 1)
                    self.assertEqual(handler.oai_calls, 0)
                conn.close()

    def test_inference_body_cap_4mib_and_control_body_cap_512kib(self) -> None:
        _router, srv = self._start_router()

        def _declared_post(path: str, length: int) -> tuple[int, dict]:
            c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            try:
                c.putrequest("POST", path)
                c.putheader("Content-Type", "application/json")
                c.putheader("Content-Length", str(length))
                c.endheaders()
                resp = c.getresponse()
                body = resp.read()
                return resp.status, json.loads(body.decode("utf-8"))
            finally:
                c.close()

        for path in ("/v1/messages", "/v1/chat/completions"):
            status, payload = _declared_post(path, mesh_router.MAX_INFERENCE_BODY_BYTES + 1)
            self.assertEqual(status, 400)
            self.assertEqual(payload.get("error"), "invalid_body_size")
        status, payload = _declared_post("/v1/mesh/control", mesh_router.MAX_CONTROL_BODY_BYTES + 1)
        self.assertEqual(status, 400)
        self.assertEqual(payload.get("error"), "invalid_body_size")

        pad = "x" * (600 * 1024)
        messages_body = json.dumps({
            "model": "cascade-3-30b-a3b", "max_tokens": 8,
            "messages": [{"role": "user", "content": pad}],
        })
        chat_body = json.dumps({
            "model": "cascade-3-30b-a3b",
            "messages": [{"role": "user", "content": pad}],
        })
        with mock.patch.object(srv, "get_topology", return_value={"nodes": []}):
            for path, body in (("/v1/messages", messages_body), ("/v1/chat/completions", chat_body)):
                c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
                try:
                    c.request("POST", path, body=body, headers={"Content-Type": "application/json"})
                    resp = c.getresponse()
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(resp.status, 503)
                    self.assertNotEqual(payload.get("error"), "invalid_body_size")
                finally:
                    c.close()


class TestUIServerMeshHardening(unittest.TestCase):
    """PR #164 deferral: UI chat routing gate/pool, loopback-only agent paths, throttles."""

    class _RecGate(mesh_router.PriorityGate):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.acquires = 0
            self.releases = 0

        def acquire(self, *args, **kwargs):
            self.acquires += 1
            return super().acquire(*args, **kwargs)

        def release(self):
            self.releases += 1
            return super().release()

    class _RecPool:
        def __init__(self):
            self._real = mesh.PinnedConnectionPool()
            self.acquires = 0

        def acquire_ex(self, pinned, timeout_s=30.0):
            self.acquires += 1
            return self._real.acquire_ex(pinned, timeout_s=timeout_s)

        def release(self, pinned, conn):
            return self._real.release(pinned, conn)

        def discard(self, conn):
            return self._real.discard(conn)

        def close_all(self):
            return self._real.close_all()

    class _FakeRouter:
        def __init__(self):
            self._ranking = mesh_router.MeshRouter()
            self.gate = TestUIServerMeshHardening._RecGate()
            self.pool = TestUIServerMeshHardening._RecPool()
            self.hub = mesh_router.MeshTelemetryHub()
            self.successes = []
            self.failures = []

        def select_candidates(self, nodes, **kwargs):
            return self._ranking.select_candidates(nodes, **kwargs)

        def lookup_prefix_node(self, prefix_hash, model=""):
            return self._ranking.lookup_prefix_node(prefix_hash, model)

        def record_success(self, node_id, prefix_hash="", model=""):
            self.successes.append((node_id, model))

        def record_failure(self, node_id, error):
            self.failures.append((node_id, error))

        def control_state(self):
            return {"disabled_nodes": [], "circuit_breakers": {}, "route_overrides": {}}

        def close(self):
            self._ranking.close()

    def _fake_topo(self, nodes):
        return {"nodes": nodes, "counts": {"serving": len(nodes), "total": len(nodes)},
                "control": {"disabled_nodes": [], "circuit_breakers": {}, "route_overrides": {}}, "kpi": {}}

    def _ui_server(self, td):
        prefix = str(Path(td) / "ui")
        ui_server.ui_install(prefix=prefix)
        httpd, _ = ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd

    def _ok_server(self, label="OkC"):
        handler_cls = type("_OkLabeled", (_MockSSEChatHandler,), {"label": label})

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    def test_chat_stream_uses_router_pool_and_gate(self):
        srv = self._ok_server()
        with tempfile.TemporaryDirectory() as td:
            httpd = self._ui_server(td)
            fake_router = self._FakeRouter()
            self.addCleanup(fake_router.close)
            self.addCleanup(fake_router.pool.close_all)
            topo = self._fake_topo([
                {"id": "peer-ok", "node_id": "peer-ok", "name": "OkC", "host": "127.0.0.1", "port": srv.server_port,
                 "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": True,
                 "link_mode": "self", "active_model": "qwen-test", "models": ["qwen-test"],
                 "slots_total": 2, "slots_busy": 0},
            ])
            with mock.patch.object(httpd.provider, "get_mesh_topology", return_value=topo), \
                    mock.patch.object(httpd.provider, "get_router", return_value=fake_router):
                conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
                body = json.dumps({"peer_id": "__auto__", "route": "auto", "model": "qwen-test", "prompt": "gate me"})
                conn.request("POST", "/api/chat/stream", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                text = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("hi from OkC", text)
                conn.close()
            self.assertGreaterEqual(fake_router.pool.acquires, 1)
            self.assertEqual(fake_router.gate.acquires, 1)
            self.assertEqual(fake_router.gate.releases, 1)
            self.assertEqual(fake_router.failures, [])
            self.assertEqual(fake_router.successes[0][0], "peer-ok")
            self.assertEqual(fake_router.hub.recent_calls[0]["status"], 200)

    def test_chat_stream_rejects_untrusted_lan_mdns_on_plain_auto(self):
        with tempfile.TemporaryDirectory() as td:
            httpd = self._ui_server(td)
            class _Counting(_MockSSEChatHandler):
                label = "LanMdns"
                posts = 0

            srv_mdns = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Counting)
            self.addCleanup(srv_mdns.shutdown)
            self.addCleanup(srv_mdns.server_close)
            threading.Thread(target=srv_mdns.serve_forever, daemon=True).start()
            topo = self._fake_topo([
                {"id": "peer-dddddddddd", "node_id": "peer-dddddddddd", "name": "LanMdns", "host": "127.0.0.1",
                 "port": srv_mdns.server_port, "scheme": "http", "role": "serving", "status": "online",
                 "online": True, "is_local": False, "transport": "lan", "source": "mdns",
                 "tailnet_verified": False, "link_mode": "direct", "active_model": "qwen-test",
                 "models": ["qwen-test"], "slots_total": 2, "slots_busy": 0},
            ])
            with mock.patch.object(httpd.provider, "get_mesh_topology", return_value=topo):
                conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
                body = json.dumps({"peer_id": "__auto__", "route": "auto", "model": "qwen-test", "prompt": "hi"})
                conn.request("POST", "/api/chat/stream", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                payload = json.loads(resp.read().decode("utf-8"))
                conn.close()
            self.assertEqual(resp.status, 400)
            self.assertIn("trusted", payload.get("detail", ""))
            self.assertEqual(_Counting.posts, 0)

    def test_chat_stream_skips_quarantined_token_candidate(self):
        srv_x = self._ok_server(label="QuarantinedSrv")
        srv_y = self._ok_server(label="OkY")
        with tempfile.TemporaryDirectory() as td:
            httpd = self._ui_server(td)
            ui_nmesh = ui_server._load_mesh_module()
            x_pid = mesh.make_peer_id("127.0.0.1", srv_x.server_port)
            saved = [{"id": x_pid, "host": "127.0.0.1", "scheme": "https", "token": "sr_quarantined",
                      "port": srv_x.server_port}]
            x_posts = {"n": 0}
            orig_do_post = srv_x.RequestHandlerClass.do_POST

            def counting_do_post(self):
                x_posts["n"] += 1
                orig_do_post(self)

            srv_x.RequestHandlerClass.do_POST = counting_do_post
            topo = self._fake_topo([
                {"id": "peer-xxxx", "node_id": "peer-xxxx", "name": "Quarantined", "host": "127.0.0.1",
                 "port": srv_x.server_port, "scheme": "http", "role": "serving", "status": "online",
                 "online": True, "is_local": True, "link_mode": "self", "active_model": "qwen-test",
                 "models": ["qwen-test"], "slots_total": 2, "slots_busy": 0},
                {"id": "peer-yyyy", "node_id": "peer-yyyy", "name": "OkY", "host": "127.0.0.1",
                 "port": srv_y.server_port, "scheme": "http", "role": "serving", "status": "online",
                 "online": True, "is_local": False, "transport": "tailnet", "source": "tailnet",
                 "tailnet_verified": True, "link_mode": "direct", "active_model": "qwen-test",
                 "models": ["qwen-test"], "slots_total": 2, "slots_busy": 0},
            ])
            with mock.patch.object(httpd.provider, "get_mesh_topology", return_value=topo), \
                    mock.patch.object(ui_nmesh, "load_saved_peers", return_value=saved):
                conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
                body = json.dumps({"peer_id": "__auto__", "route": "auto", "model": "qwen-test", "prompt": "hi"})
                conn.request("POST", "/api/chat/stream", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                text = resp.read().decode("utf-8")
                conn.close()
            self.assertEqual(resp.status, 200)
            self.assertIn("hi from OkY", text)
            self.assertEqual(x_posts["n"], 0)

    def test_placements_rejects_pathlike_model(self):
        with tempfile.TemporaryDirectory() as td:
            httpd = self._ui_server(td)
            with mock.patch.object(httpd.provider, "get_models", return_value={"models": []}), \
                    mock.patch.object(httpd.provider, "get_mesh_topology", return_value={"nodes": []}):
                conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=10)
                conn.request("GET", "/api/mesh/placements?model=" + urllib.parse.quote("/etc/hosts"))
                resp = conn.getresponse()
                payload = json.loads(resp.read().decode("utf-8"))
                conn.close()
            self.assertEqual(resp.status, 400)
            self.assertIn("weights_gib", payload.get("error", ""))

    def test_standby_saved_control_token_default_beacon_port(self):
        bridge = ui_server._load_mesh_bridge_module()
        pinned = mesh.resolve_and_pin_mesh_host("127.0.0.1", mesh.MESH_NODE_DEFAULT_PORT)
        saved = [{"id": pinned["id"], "host": "127.0.0.1", "scheme": "http", "port": 7331,
                  "control_token": "sr_tok_7331"}]
        node = {"host": "127.0.0.1", "port": 8080, "scheme": "http", "is_local": False, "role": "standby"}
        with mock.patch.object(mesh, "load_saved_peers", return_value=saved):
            token, quarantined, err = bridge.resolve_control_token_for_node(node, pinned, mesh, None)
        self.assertEqual((token, quarantined, err), ("sr_tok_7331", False, None))
        quarantined_saved = [{"id": pinned["id"], "host": "127.0.0.1", "scheme": "http", "port": 7331,
                              "pinned_ip": "10.9.9.9", "control_token": "sr_tok_bad"}]
        with mock.patch.object(mesh, "load_saved_peers", return_value=quarantined_saved):
            token, quarantined, err = bridge.resolve_control_token_for_node(node, pinned, mesh, None)
        self.assertEqual((token, quarantined, err), (None, True, "token_quarantined"))

    def test_login_throttle_returns_403_never_429(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = str(Path(td) / "ui")
            ui_server.ui_install(prefix=prefix)
            httpd, _ = ui_server.create_ui_server(
                host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True,
                allow_tailnet=True, auth_token="sr_ui_test_token",
            )
            self.addCleanup(httpd.shutdown)
            self.addCleanup(httpd.server_close)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)
            statuses = []
            for i in range(12):
                body = json.dumps({"token": "wrong-%d" % i})
                conn.request("POST", "/api/auth/login", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                resp.read()
                statuses.append(resp.status)
            conn.close()
            self.assertNotIn(429, statuses)
            self.assertEqual(statuses[:10], [401] * 10)
            self.assertTrue(all(s == 403 for s in statuses[10:]), statuses)

    def test_ui_sse_cap_returns_503(self):
        with tempfile.TemporaryDirectory() as td:
            httpd = self._ui_server(td)
            router = httpd.provider.get_router()
            self.addCleanup(router.close)
            subs = []
            try:
                for _ in range(mesh_router.MAX_SSE_SUBSCRIBERS):
                    subs.append(router.hub.subscribe())
                conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)
                conn.request("GET", "/api/mesh/stream")
                resp = conn.getresponse()
                payload = json.loads(resp.read().decode("utf-8"))
                conn.close()
                self.assertEqual(resp.status, 503)
                self.assertEqual(payload.get("error"), "too_many_sse_subscribers")
            finally:
                for sub in subs:
                    router.hub.unsubscribe(sub)

    def test_tailnet_agent_paths_blocked_off_loopback(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = str(Path(td) / "ui")
            ui_server.ui_install(prefix=prefix)
            httpd, _ = ui_server.create_ui_server(
                host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True,
                allow_tailnet=True, auth_token="sr_ui_agent_tok",
            )
            self.addCleanup(httpd.shutdown)
            self.addCleanup(httpd.server_close)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)
            conn.request("POST", "/api/auth/login", body=json.dumps({"token": "sr_ui_agent_tok"}),
                         headers={"Content-Type": "application/json"})
            login = conn.getresponse()
            login.read()
            self.assertEqual(login.status, 200)
            cookie = login.getheader("Set-Cookie", "").split(";", 1)[0]
            self.assertTrue(cookie.startswith("sr_ui_session="))
            with mock.patch.object(ui_server, "_is_loopback_peer", return_value=False):
                for extra in ({"auto_code": True}, {"allow_chat": True}, {"allow_mcp": True}):
                    body = json.dumps({"prompt": "hi", **extra})
                    conn.request("POST", "/api/chat/stream", body=body,
                                 headers={"Content-Type": "application/json", "Cookie": cookie})
                    resp = conn.getresponse()
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(resp.status, 403, (extra, payload))
                    self.assertEqual(payload.get("error"), "loopback_only")
            conn.close()

    def test_max_turns_logs_status_200(self):
        class _CodeSSE(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                code = "```python\nprint(sr.mesh_topology(include_mdns=False, include_tailnet=False)['counts']['total'])\n```"
                chunk = {"choices": [{"index": 0, "delta": {"content": code}}]}
                out = b"data: " + json.dumps(chunk).encode("utf-8") + b"\n\ndata: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CodeSSE)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as td:
            httpd = self._ui_server(td)
            router = mesh_router.MeshRouter()
            self.addCleanup(router.close)
            topo = self._fake_topo([
                {"id": "peer-ok", "node_id": "peer-ok", "name": "CodeNode", "host": "127.0.0.1",
                 "port": srv.server_port, "scheme": "http", "role": "serving", "status": "online",
                 "online": True, "is_local": True, "link_mode": "self", "active_model": "qwen-test",
                 "models": ["qwen-test"], "slots_total": 2, "slots_busy": 0},
            ])
            cm_mesh = code_mode._mesh_module()
            with mock.patch.object(httpd.provider, "get_mesh_topology", return_value=topo), \
                    mock.patch.object(httpd.provider, "get_router", return_value=router), \
                    mock.patch.object(cm_mesh, "discover_mesh_topology", return_value={"nodes": [], "counts": {"total": 0}}):
                conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=20)
                body = json.dumps({"peer_id": "__auto__", "route": "auto", "model": "qwen-test",
                                   "prompt": "write code", "auto_code": True, "max_turns": 1})
                conn.request("POST", "/api/chat/stream", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                text = resp.read().decode("utf-8")
                conn.close()
            self.assertEqual(resp.status, 200)
            self.assertIn('"error": "maximum turns reached"', text)
            self.assertIn('"done": true', text)
            self.assertEqual(router.hub.recent_calls[0]["status"], 200)
            self.assertEqual(router.hub.recent_calls[0]["error"], "")


class _JsonChatHandler(http.server.BaseHTTPRequestHandler):
    """Non-streaming OpenAI /v1/chat/completions stub for code_mode chat routing."""

    protocol_version = "HTTP/1.1"
    label = "J"
    fail_mode = False
    posts = 0

    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        type(self).posts += 1
        if type(self).fail_mode:
            err = b"down"
            self.send_response(503)
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        out = json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant",
                                                              "content": "json from " + type(self).label}}],
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class TestCodeModeSharedRouterPersistence(unittest.TestCase):
    """PR #164 deferral: sr.chat auto routing keeps one router across sandbox calls."""

    def setUp(self):
        self._old_shared = code_mode._SHARED_MESH_ROUTER
        code_mode._SHARED_MESH_ROUTER = None

    def tearDown(self):
        shared = code_mode._SHARED_MESH_ROUTER
        code_mode._SHARED_MESH_ROUTER = self._old_shared
        if shared is not None and shared is not self._old_shared:
            shared.close()

    def test_shared_router_preserves_breakers_and_affinity(self):
        r1 = code_mode._get_shared_mesh_router(mesh_router)
        r1.record_failure("peer-cccccccccccc", "boom")
        ph = mesh_router.compute_prefix_hash([{"role": "user", "content": "kv warm"}])
        r1.record_success("peer-aaaaaaaaaaaa", prefix_hash=ph, model="qwen")
        r2 = code_mode._get_shared_mesh_router(mesh_router)
        self.assertIs(r1, r2)
        state = r2.control_state()
        self.assertIn("peer-cccccccccccc", state["circuit_breakers"])
        self.assertEqual(r2.lookup_prefix_node(ph, "auto"), "peer-aaaaaaaaaaaa")

    def test_execute_code_reuses_router_state_across_calls(self):
        class _FailJ(_JsonChatHandler):
            label = "JFail"
            fail_mode = True

        class _OkJ(_JsonChatHandler):
            label = "JOk"
            fail_mode = False

        srv_f = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FailJ)
        srv_o = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OkJ)
        self.addCleanup(srv_f.shutdown)
        self.addCleanup(srv_f.server_close)
        self.addCleanup(srv_o.shutdown)
        self.addCleanup(srv_o.server_close)
        threading.Thread(target=srv_f.serve_forever, daemon=True).start()
        threading.Thread(target=srv_o.serve_forever, daemon=True).start()
        topo = {"nodes": [
            {"id": "peer-ffffffffffff", "node_id": "peer-ffffffffffff", "name": "JFail", "host": "127.0.0.1",
             "port": srv_f.server_port, "scheme": "http", "role": "serving", "status": "online", "online": True,
             "is_local": True, "link_mode": "self", "active_model": "qwen-test", "models": ["qwen-test"],
             "slots_total": 0, "slots_busy": 0},
            {"id": "peer-oooooooooooo", "node_id": "peer-oooooooooooo", "name": "JOk", "host": "127.0.0.1",
             "port": srv_o.server_port, "scheme": "http", "role": "serving", "status": "online", "online": True,
             "is_local": False, "transport": "lan", "source": "saved", "link_mode": "direct",
             "active_model": "qwen-test", "models": ["qwen-test"], "slots_total": 0, "slots_busy": 0},
        ], "counts": {"serving": 2, "total": 2},
            "control": {"disabled_nodes": [], "circuit_breakers": {}, "route_overrides": {}}, "kpi": {}}
        cm_mesh = code_mode._mesh_module()
        env_patch = {} if sys.platform == "linux" else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"}
        with mock.patch.dict(os.environ, env_patch), \
                mock.patch.object(cm_mesh, "discover_mesh_topology", return_value=topo), \
                mock.patch.object(cm_mesh, "load_saved_peers", return_value=[]):
            rep1 = code_mode.execute_code("print(sr.chat('hi', peer_id='auto'))", allow_chat=True, timeout_s=20)
            rep2 = code_mode.execute_code("print(sr.chat('hi again', peer_id='auto'))", allow_chat=True, timeout_s=20)
        self.assertTrue(rep1["ok"], rep1)
        self.assertTrue(rep2["ok"], rep2)
        self.assertIn("json from JOk", rep1["stdout"])
        self.assertIn("json from JOk", rep2["stdout"])
        self.assertEqual(_FailJ.posts, 1)
        router = code_mode._get_shared_mesh_router(mesh_router)
        self.assertIn("peer-ffffffffffff", router.control_state()["circuit_breakers"])

    def test_execute_code_mesh_split_pathlike_model_fails_closed(self):
        env_patch = {} if sys.platform == "linux" else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"}
        cm_mesh = code_mode._mesh_module()
        with mock.patch.dict(os.environ, env_patch), mock.patch.object(cm_mesh, "discover_mesh_topology", return_value={"nodes": []}):
            rep = code_mode.execute_code("print(sr.mesh_split(model='/etc/hosts'))", timeout_s=25)
        self.assertFalse(rep["ok"], rep)
        self.assertIn("weights_gib", str(rep.get("error")))


class TestTUIAndIndexMeshHardening(unittest.TestCase):
    """PR #164 deferral: TUI control JSON persistence, drain sync, dashboard args, UI guards."""

    def test_mesh_control_json_roundtrip_preserves_overrides_0600(self):
        tui = _load_tui()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh_control.json"
            path.write_text(json.dumps({
                "disabled_nodes": ["peer-old"],
                "route_overrides": {"default": "peer-aaaaaaaaaaaa"},
                "circuit_breakers": {},
            }), encoding="utf-8")
            with mock.patch.object(tui, "_mesh_control_path", return_value=path):
                self.assertEqual(tui._load_mesh_control_disabled(), {"peer-old"})
                self.assertTrue(tui._save_mesh_control_disabled({"peer-new"}))
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(saved["disabled_nodes"], ["peer-new"])
                self.assertEqual(saved["route_overrides"], {"default": "peer-aaaaaaaaaaaa"})
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                self.assertEqual(tui._load_mesh_control_disabled(), {"peer-new"})

    def test_sync_drain_remote_rejects_public_hosts(self):
        tui = _load_tui()
        attempted = []

        class _FakeConn:
            def __init__(self, host, port=0, timeout=0.5):
                attempted.append((str(host), int(port)))

            def request(self, *args, **kwargs):
                raise OSError("refused")

            def getresponse(self):
                raise OSError("refused")

            def close(self):
                return None

        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_URL": "http://8.8.8.8:8088"}), \
                mock.patch.object(tui.http.client, "HTTPConnection", _FakeConn):
            synced = tui._sync_drain_remote("peer-aaaaaaaaaaaa", True)
        self.assertEqual(synced, [])
        self.assertEqual({h for h, _p in attempted}, {"127.0.0.1"})

    def test_refresh_preserves_mesh_snapshot_in_both_loops(self):
        tui = _load_tui()
        src = Path(tui.__file__).read_text(encoding="utf-8")
        self.assertEqual(src.count("prev_mesh = snap.mesh"), 2)
        self.assertEqual(src.count('if view == "mesh" else prev_mesh'), 2)

    def test_every_draw_dashboard_call_passes_mesh_filter_and_drained_ids(self):
        tui = _load_tui()
        src = Path(tui.__file__).read_text(encoding="utf-8")
        calls = []
        for match in re.finditer(r"(?<!def )draw_dashboard\(", src):
            start = match.end()
            depth = 1
            idx = start
            while idx < len(src) and depth > 0:
                ch = src[idx]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                idx += 1
            calls.append(src[match.start():idx])
        self.assertGreaterEqual(len(calls), 6)
        for call in calls:
            self.assertIn("mesh_filter=", call, call)
            self.assertIn("drained_ids=", call, call)

    def test_index_html_mesh_and_unlock_guards(self):
        src = (Path(ui_server.__file__).resolve().parent / "ui_assets" / "index.html").read_text(encoding="utf-8")
        self.assertIn("state.uiAuthReq?uiUnlockView()", src)
        self.assertIn("sel.role_mode==='client-only'||sel.role==='client-only'", src)
        self.assertIn("typeof activeMeshPeer==='function'", src)
        fn_start = src.index("function activeMeshPeer()")
        fn_end = src.index("\nfunction ", fn_start + 1)
        fn = src[fn_start:fn_end]
        self.assertIn("id==='__auto__'", fn)
        self.assertIn("meshNodes()", fn)


class TestMeshSecurityContracts(unittest.TestCase):
    """Regression tests for mesh security contracts: transport parity, drain/caps, and controls."""

    def test_split_rejects_untrusted_mdns_derp_bypass_and_loopback_interfaces(self):
        coord = {
            "id": "peer-111111111111", "name": "Coord", "host": "127.0.0.1", "is_local": True,
            "role": "serving", "status": "online", "safe_budget_gib": 20.0, "peak_bw_gbs": 300.0,
            "transport": "loopback", "source": "local", "link_mode": "self",
        }
        rogue_mdns = {
            "id": "peer-222222222222", "name": "RogueLan", "host": "192.168.1.66", "is_local": False,
            "role": "rpc-worker", "status": "online", "safe_budget_gib": 128.0, "peak_bw_gbs": 900.0,
            "transport": "lan", "source": "mdns", "tailnet_verified": False, "link_mode": "lan",
            "rpc": {"active": True, "port": 50052, "rdma": True, "interfaces": [{"kind": "rdma", "ip": "192.168.1.66"}]},
        }
        spec = mesh_split.estimate_model_requirements("big-36G", weights_gib=36.0, n_layers=64, allow_fs_probe=False)
        res = mesh_split.plan_mesh_split([coord, rogue_mdns], spec)
        self.assertIsNone(res["recommended_plan"])
        ex_map = {e["name"]: e["reason"] for e in res["excluded_nodes"]}
        self.assertEqual(ex_map.get("RogueLan"), "untrusted_node")

        # DERP-first check: relayed Tailnet node advertising LAN/RDMA rpc.interfaces must stay DERP-blocked.
        derp_node = {
            "id": "peer-333333333333", "name": "RelayedBox", "host": "100.64.0.9", "is_local": False,
            "role": "rpc-worker", "status": "online", "safe_budget_gib": 32.0, "peak_bw_gbs": 200.0,
            "transport": "tailnet", "source": "tailnet", "tailnet_verified": True, "link_mode": "relay:sjc",
            "rpc": {"active": True, "port": 50052, "rdma": True, "interfaces": [{"kind": "rdma", "ip": "192.168.1.50"}]},
        }
        link_derp = mesh_split.select_best_rpc_link(derp_node)
        self.assertTrue(link_derp["is_derp"])
        self.assertEqual(link_derp["ip"], "100.64.0.9")

        # Tailnet direct node must NOT redirect RPC to LAN/RDMA or loopback rpc.interfaces.
        ts_direct = {
            "id": "peer-444444444444", "name": "TailDirect", "host": "100.64.0.10", "is_local": False,
            "role": "rpc-worker", "status": "online", "safe_budget_gib": 32.0, "peak_bw_gbs": 200.0,
            "transport": "tailnet", "source": "tailnet", "tailnet_verified": True, "link_mode": "direct",
            "rpc": {
                "active": True, "port": 50052, "rdma": True,
                "interfaces": [
                    {"kind": "rdma", "ip": "127.0.0.1"},
                    {"kind": "lan", "ip": "192.168.1.50"},
                ],
            },
        }
        link_ts = mesh_split.select_best_rpc_link(ts_direct)
        self.assertEqual(link_ts["kind"], "tailnet-direct")
        self.assertEqual(link_ts["ip"], "100.64.0.10")

        # Remote LAN node must never pick loopback from rpc.interfaces.
        lan_saved = {
            "id": "peer-555555555555", "name": "SavedLan", "host": "192.168.1.25", "is_local": False,
            "role": "rpc-worker", "status": "online", "safe_budget_gib": 32.0, "peak_bw_gbs": 200.0,
            "transport": "lan", "source": "saved", "link_mode": "lan",
            "rpc": {"active": True, "port": 50052, "rdma": True, "interfaces": [{"kind": "rdma", "ip": "127.0.0.1"}]},
        }
        link_lan = mesh_split.select_best_rpc_link(lan_saved)
        self.assertEqual(link_lan["ip"], "192.168.1.25")

    def test_transport_parity_mdns_filtering_and_verified_tailnet_protection(self):
        import mcp_bridge

        # Unverified tailnet claims fail is_trusted_mesh_node.
        self.assertFalse(mesh.is_trusted_mesh_node({"transport": "tailnet", "source": "beacon", "tailnet_verified": False}))
        self.assertFalse(mesh.is_trusted_mesh_node({"transport": "tailnet", "source": "tailnet", "tailnet_verified": False}))

        # DNS transport parity enforced in resolve_and_pin_mesh_host and mcp_bridge.
        lan_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.66", 8080))]
        ts_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("100.64.0.9", 8080))]
        lo_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 8080))]
        with mock.patch.object(mesh.socket, "getaddrinfo", return_value=lan_info):
            with self.assertRaises(ValueError):
                mesh.resolve_and_pin_mesh_host("evil.tail1234.ts.net", 8080)
            with self.assertRaises(ValueError):
                mcp_bridge._resolve_mcp_http_url("http://evil.tail1234.ts.net:8080/mcp")
        with mock.patch.object(mesh.socket, "getaddrinfo", return_value=ts_info):
            with self.assertRaises(ValueError):
                mesh.resolve_and_pin_mesh_host("rogue.local", 8080)
            with self.assertRaises(ValueError):
                mcp_bridge._resolve_mcp_http_url("http://rogue.local:8080/mcp")
        with mock.patch.object(mesh.socket, "getaddrinfo", return_value=lo_info):
            with self.assertRaises(ValueError):
                mesh.resolve_and_pin_mesh_host("loop.local", 8080)
            with self.assertRaises(ValueError):
                mesh.resolve_and_pin_mesh_host("loop.ts.net", 8080)

        # parse_mdns_response rejects loopback, tailnet CGNAT, and .ts.net SRV targets.
        for bad_ip, host_lbl in (("127.0.0.1", "lo-box.local"), ("100.64.0.10", "ts-box.local")):
            pkt = mesh.build_mdns_service_response(
                "evil", host_lbl, bad_ip, 7331, {"node": "evil"}, service=mesh.MESH_NODE_MDNS_SERVICE,
            )
            self.assertEqual(mesh.parse_mdns_response(pkt, service=mesh.MESH_NODE_MDNS_SERVICE), [])
        # Craft raw mDNS packet with .ts.net SRV target (with and without A record).
        svc_w = mesh.encode_dns_name(mesh.MESH_NODE_MDNS_SERVICE)
        inst_w = mesh.encode_dns_name(f"evilts.{mesh.MESH_NODE_MDNS_SERVICE.strip('.')}")
        ts_target_w = mesh.encode_dns_name("evil.tail1234.ts.net")
        srv_r = struct.pack("!HHH", 0, 0, 7331) + ts_target_w
        pkt_ts_no_a = (
            struct.pack("!HHHHHH", 0, 0x8400, 0, 2, 0, 0)
            + svc_w + struct.pack("!HHIH", 12, 1, 120, len(inst_w)) + inst_w
            + inst_w + struct.pack("!HHIH", 33, 0x8001, 120, len(srv_r)) + srv_r
        )
        self.assertEqual(mesh.parse_mdns_response(pkt_ts_no_a, service=mesh.MESH_NODE_MDNS_SERVICE), [])
        pkt_ts_with_a = (
            struct.pack("!HHHHHH", 0, 0x8400, 0, 3, 0, 0)
            + svc_w + struct.pack("!HHIH", 12, 1, 120, len(inst_w)) + inst_w
            + inst_w + struct.pack("!HHIH", 33, 0x8001, 120, len(srv_r)) + srv_r
            + ts_target_w + struct.pack("!HHIH", 1, 0x8001, 120, 4) + socket.inet_aton("192.168.1.50")
        )
        self.assertEqual(mesh.parse_mdns_response(pkt_ts_with_a, service=mesh.MESH_NODE_MDNS_SERVICE), [])

        # mDNS TXT ts= cannot overwrite beacon_port, serve_ports, name, or online on a tailnet_verified entry.
        hosts: dict[str, dict] = {}
        mesh._merge_host_entry(
            hosts, "100.64.0.10", name="RealPeer", transport="tailnet", source="tailnet",
            online=False, beacon_port=7331, serve_port=8080, tailnet_verified=True,
        )
        mesh._merge_host_entry(
            hosts, "100.64.0.10", name="Hijacked", transport="tailnet", source="mdns",
            online=True, beacon_port=19999, serve_port=18888,
        )
        cur = hosts["100.64.0.10"]
        self.assertEqual(cur["name"], "RealPeer")
        self.assertFalse(cur["online"])
        self.assertEqual(cur["beacon_port"], 7331)
        self.assertEqual(cur["serve_ports"], [8080])
        self.assertEqual(cur["source"], "tailnet")

    def test_drain_and_release_discards_incomplete_timeout_overflow_and_ssl_pending(self):
        import ssl

        class _FakeSock:
            def __init__(self):
                self.timeouts = []

            def settimeout(self, t):
                self.timeouts.append(t)

        class _FakeResp:
            def __init__(self, data=b"", *, closed_after_read=True, will_close=False, raise_exc=None):
                self._data = data
                self._closed_after_read = closed_after_read
                self._closed = False
                self.will_close = will_close
                self._raise_exc = raise_exc

            def isclosed(self):
                return self._closed

            def read(self, n=-1):
                if self._raise_exc is not None:
                    raise self._raise_exc
                if self._closed_after_read:
                    self._closed = True
                return self._data

            def close(self):
                self._closed = True

        class _FakeConn:
            def __init__(self, resp):
                self.sock = _FakeSock()
                self._HTTPConnection__response = resp
                self.closed = False

            def close(self):
                self.closed = True

        class _FakePool:
            def __init__(self):
                self.released = 0
                self.discarded = 0

            def release(self, pinned, conn):
                self.released += 1

            def discard(self, conn):
                self.discarded += 1

        pinned = {"pinned_ip": "127.0.0.1", "port": 8080, "scheme": "http", "host_header": "127.0.0.1:8080"}

        # 1. Incomplete body drain (<= 4096 bytes read, isclosed() stays False before close()) MUST discard.
        pool1 = _FakePool()
        resp1 = _FakeResp(b"partial", closed_after_read=False)
        conn1 = _FakeConn(resp1)
        ok1 = mesh.drain_and_release_pooled_conn(pool1, pinned, conn1, resp1, reusable=True)
        self.assertFalse(ok1)
        self.assertEqual((pool1.released, pool1.discarded), (0, 1))
        self.assertEqual(conn1.sock.timeouts, [0.25])

        # 2. Drain timeout MUST discard.
        pool2 = _FakePool()
        resp2 = _FakeResp(raise_exc=TimeoutError("stalled drain"))
        conn2 = _FakeConn(resp2)
        self.assertFalse(mesh.drain_and_release_pooled_conn(pool2, pinned, conn2, resp2, reusable=True))
        self.assertEqual((pool2.released, pool2.discarded), (0, 1))

        # 3. Overflow (> 4096 bytes) MUST discard.
        pool3 = _FakePool()
        resp3 = _FakeResp(b"x" * 4097, closed_after_read=True)
        conn3 = _FakeConn(resp3)
        self.assertFalse(mesh.drain_and_release_pooled_conn(pool3, pinned, conn3, resp3, reusable=True))
        self.assertEqual((pool3.released, pool3.discarded), (0, 1))

        # 4. Clean completed drain releases back to pool.
        pool4 = _FakePool()
        resp4 = _FakeResp(b"", closed_after_read=True)
        conn4 = _FakeConn(resp4)
        self.assertTrue(mesh.drain_and_release_pooled_conn(pool4, pinned, conn4, resp4, reusable=True))
        self.assertEqual((pool4.released, pool4.discarded), (1, 0))

        # 5. SSLSocket.pending() > 0 MUST mark idle socket readable (discarded).
        ssl_sock = mock.Mock(spec=ssl.SSLSocket)
        ssl_sock.pending.return_value = 12
        fake_ssl_conn = mock.Mock()
        fake_ssl_conn.sock = ssl_sock
        self.assertTrue(mesh.PinnedConnectionPool._idle_socket_readable(fake_ssl_conn))

    def test_client_disconnect_does_not_trip_circuit_and_caps_enforced(self):
        class _StreamHandler(http.server.BaseHTTPRequestHandler):
            mode = "normal"

            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                if type(self).mode == "slow":
                    for i in range(10):
                        try:
                            self.wfile.write(f'data: {{"choices":[{{"delta":{{"content":"t{i}"}}}}]}}\n\n'.encode())
                            self.wfile.flush()
                            time.sleep(0.08)
                        except OSError:
                            return
                elif type(self).mode == "big":
                    chunk = "A" * 512
                    for _ in range(20):
                        try:
                            self.wfile.write(f'data: {{"choices":[{{"delta":{{"content":"{chunk}"}}}}]}}\n\n'.encode())
                            self.wfile.flush()
                        except OSError:
                            return
                else:
                    for tok in ("hello ", "world"):
                        try:
                            self.wfile.write(f'data: {{"choices":[{{"delta":{{"content":"{tok}"}}}}]}}\n\n'.encode())
                            self.wfile.flush()
                        except OSError:
                            return
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StreamHandler)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        node = {
            "id": "peer-f04000000001", "node_id": "peer-f04000000001", "name": "OkNode",
            "host": "127.0.0.1", "port": srv.server_port, "scheme": "http", "role": "serving",
            "status": "online", "online": True, "is_local": True, "transport": "loopback",
            "source": "local", "link_mode": "self", "active_model": "qwen-test",
        }
        body = {"model": "qwen-test", "messages": [{"role": "user", "content": "hi"}]}

        # Client OSError inside on_event MUST NOT open circuit breaker.
        def _broken_client(_delta):
            raise BrokenPipeError("client closed socket")

        res = router.stream_chat_routed(nodes=[node], body=body, route="auto", on_event=_broken_client)
        self.assertTrue(res.get("client_disconnected"))
        self.assertEqual(router.control_state()["circuit_breakers"], {})

        # Streaming with on_event avoids unbounded content_parts accumulation.
        seen = []
        ok_res = router.stream_chat_routed(nodes=[node], body=body, route="auto", on_event=lambda d: seen.append(d.get("content", "")))
        self.assertTrue(ok_res["ok"])
        self.assertEqual("".join(seen), "hello world")
        self.assertEqual(ok_res["content"], "")

        # max_stream_bytes enforced.
        _StreamHandler.mode = "big"
        with self.assertRaises(RuntimeError):
            router.stream_chat_routed(nodes=[node], body=body, route="auto", max_stream_bytes=512)
        router.apply_control({"action": "clear_circuit", "node_id": "all"})

        # stream_deadline_s enforced.
        _StreamHandler.mode = "slow"
        with self.assertRaises(RuntimeError):
            router.stream_chat_routed(nodes=[node], body=body, route="auto", stream_deadline_s=0.12)

    def test_serve_cmd_shlex_quoting_and_fallback_endpoint_validation(self):
        nodes = [
            {"id": "n1", "name": "Coord", "host": "127.0.0.1", "is_local": True, "role": "serving", "status": "online", "safe_budget_gib": 20.0, "peak_bw_gbs": 300.0, "link_mode": "self"},
            {"id": "n2", "name": "Peer", "host": "100.64.0.2", "is_local": False, "role": "rpc-worker", "status": "online", "safe_budget_gib": 20.0, "peak_bw_gbs": 168.0, "transport": "tailnet", "source": "tailnet", "tailnet_verified": True, "link_mode": "direct"},
        ]
        # Shell metacharacters are safely shlex-quoted.
        evil_name = "foo; $(id) `uname` | cat.gguf"
        spec = mesh_split.estimate_model_requirements(evil_name, weights_gib=30.0, n_layers=64, model_name=evil_name, allow_fs_probe=False)
        res = mesh_split.plan_mesh_split(nodes, spec)
        rec = res["recommended_plan"]
        self.assertIsNotNone(rec)
        import shlex
        tokens = shlex.split(rec["serve_cmd"])
        self.assertEqual(tokens[0:3], ["sandrune", "serve", evil_name])

        # Control characters in model name are rejected.
        with self.assertRaises(ValueError):
            mesh_split.estimate_model_requirements("bad\nname.gguf", weights_gib=10.0, n_layers=32, model_name="bad\nname.gguf", allow_fs_probe=False)

        # Fallback select_best_rpc_link validates host & port via mesh.validate_mesh_endpoint.
        with self.assertRaises(ValueError):
            mesh_split.select_best_rpc_link({"host": "8.8.8.8", "transport": "lan", "rpc": {"port": 50052}})
        with self.assertRaises(ValueError):
            mesh_split.select_best_rpc_link({"host": "100.64.0.2", "transport": "tailnet", "rpc": {"port": 99999}})

    def test_resolve_bind_host_ip_cmd_rpc_and_leading_dash_rejection(self):
        for bad in ("0.0.0.0", "::", "169.254.169.254", "fe80::1", "8.8.8.8", "224.0.0.251"):
            with self.assertRaises(ValueError, msg=bad):
                mesh.resolve_bind_host_ip(bad)
        with self.assertRaises(ValueError):
            mesh.resolve_bind_host_ip("192.168.1.10", tailnet_only=True)
        self.assertEqual(mesh.resolve_bind_host_ip("localhost", tailnet_only=True), "127.0.0.1")
        self.assertEqual(mesh.resolve_bind_host_ip("100.64.0.5", tailnet_only=True), "100.64.0.5")
        # Hostname resolving to 0.0.0.0 MUST be rejected.
        zero_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("0.0.0.0", 80))]
        with mock.patch.object(mesh.socket, "getaddrinfo", return_value=zero_info):
            with self.assertRaises(ValueError):
                mesh.resolve_bind_host_ip("evil.local")

        # Leading '-' rejected in _ALIAS_RE and _DEVICE_RE.
        self.assertIsNone(mesh_node._ALIAS_RE.fullmatch("--evil"))
        self.assertIsNone(mesh_node._DEVICE_RE.fullmatch("-H"))
        self.assertIsNotNone(mesh_node._ALIAS_RE.fullmatch("qwen-4b"))
        self.assertIsNotNone(mesh_node._DEVICE_RE.fullmatch("Vulkan0"))

        # sandrune rpc --tailnet --host <lan> and bad port/threads/device rejected.
        cli = str(_HERE / "sandrune")
        for extra in (
            ["--tailnet", "--host", "192.168.1.10", "--dry-run"],
            ["--port", "80", "--dry-run"],
            ["--threads", "999", "--dry-run"],
            ["--device", "-H", "--dry-run"],
        ):
            proc = subprocess.run([sys.executable, cli, "rpc", *extra], capture_output=True, text=True, check=False)
            self.assertNotEqual(proc.returncode, 0, extra)

    def test_ui_bearer_throttling_and_code_mcp_auth_under_tailnet(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = Path(td) / "prefix"
            ui_server.ui_install(prefix=str(prefix))
            httpd, _ = ui_server.create_ui_server(
                host="127.0.0.1",
                port=0,
                prefix=str(prefix),
                allow_ephemeral_port=True,
                allow_tailnet=True,
                auth_token="sr_ui_test_secret_token_0123456789",
            )
            self.addCleanup(httpd.shutdown)
            self.addCleanup(httpd.server_close)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            port = httpd.server_port
            host_hdr = f"127.0.0.1:{port}"
            origin = f"http://{host_hdr}"

            # Loopback Code Mode and MCP POST routes require auth when allow_tailnet=True.
            for route, payload in (
                ("/api/code/exec", {"code": "1 + 1"}),
                ("/api/mcp", {"action": "list"}),
            ):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                body = json.dumps(payload).encode("utf-8")
                conn.request("POST", route, body=body, headers={
                    "Host": host_hdr, "Origin": origin, "Content-Type": "application/json",
                })
                resp = conn.getresponse()
                resp.read()
                conn.close()
                self.assertEqual(resp.status, 401, route)

            # 10 failed Authorization: Bearer attempts trip SessionTokenStore throttle -> 403 (never 429).
            for _ in range(10):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/api/status", headers={
                    "Host": host_hdr, "Authorization": "Bearer wrong-guess",
                })
                resp = conn.getresponse()
                resp.read()
                conn.close()
                self.assertEqual(resp.status, 401)

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/status", headers={
                "Host": host_hdr, "Authorization": "Bearer wrong-guess",
            })
            resp = conn.getresponse()
            resp.read()
            conn.close()
            self.assertEqual(resp.status, 403)

    def test_router_atomic_persist_priority_gate_wakeup_caps_and_nan_rejection(self):
        # 1. Concurrent _persist_control_state produces valid 0600 JSON with zero races.
        with tempfile.TemporaryDirectory() as td:
            ctrl_path = Path(td) / "mesh_control.json"
            router = mesh_router.MeshRouter(control_state_path=ctrl_path)
            self.addCleanup(router.close)
            errs: list[Exception] = []

            def _worker(idx: int):
                try:
                    for j in range(6):
                        router.apply_control({"action": "drain", "node_id": f"node-{idx}-{j}", "disabled": True})
                except Exception as exc:
                    errs.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
            self.assertEqual(errs, [])
            saved = json.loads(ctrl_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["disabled_nodes"]), 24)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(ctrl_path.stat().st_mode), 0o600)

            # 2. Cap disabled_nodes and route_overrides at 128 entries.
            router.apply_control({"action": "reset_overrides"})
            for i in range(128):
                router.apply_control({"action": "drain", "node_id": f"n-{i}", "disabled": True})
            with self.assertRaises(ValueError):
                router.apply_control({"action": "drain", "node_id": "n-128", "disabled": True})
            for i in range(128):
                router.apply_control({"action": "set_override", "route": f"r{i}", "target": f"peer-{i}"})
            with self.assertRaises(ValueError):
                router.apply_control({"action": "set_override", "route": "r128", "target": "peer-128"})

        # 3. PriorityGate max_concurrent=2 wakes multiple waiters without losing a wakeup.
        gate = mesh_router.PriorityGate(max_concurrent=2)
        self.assertTrue(gate.acquire("P0", timeout_s=1.0))
        self.assertTrue(gate.acquire("P0", timeout_s=1.0))
        results: list[bool] = []
        done_ev = threading.Event()

        def _waiter(prio: str):
            ok = gate.acquire(prio, timeout_s=1.5)
            results.append(ok)
            if len(results) == 2:
                done_ev.set()

        t1 = threading.Thread(target=_waiter, args=("P1",))
        t2 = threading.Thread(target=_waiter, args=("P2",))
        t1.start()
        t2.start()
        time.sleep(0.05)
        gate.release()
        gate.release()
        self.assertTrue(done_ev.wait(timeout=1.0), "PriorityGate lost wakeup with max_concurrent=2")
        t1.join(timeout=2)
        t2.join(timeout=2)
        self.assertEqual(results, [True, True])
        gate.release()
        gate.release()

        # 4. Router do_POST rejects NaN/Infinity and throttles bad Bearer tokens (403, never 429).
        r2 = mesh_router.MeshRouter()
        self.addCleanup(r2.close)
        tok = "sr_router_secret_token_0123456789"
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), r2, auth_token=tok)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        raw_nan = b'{"action":"drain","node_id":"x","disabled":NaN}'
        conn.request("POST", "/v1/mesh/control", body=raw_nan, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {tok}",
        })
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 400)

        for _ in range(10):
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
            conn.request("GET", "/v1/mesh/calls", headers={"Authorization": "Bearer bad-tok"})
            resp = conn.getresponse()
            resp.read()
            conn.close()
            self.assertEqual(resp.status, 401)
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        conn.request("GET", "/v1/mesh/calls", headers={"Authorization": "Bearer bad-tok"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 403)

    def test_node_bearer_throttle_mdns_default_and_client_only_stop(self):
        # 1. Node beacon Bearer AuthFailureThrottle (10 bad -> 403).
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "node_name": "test-node", "role_mode": "auto", "port": 0,
                "allow_control": True, "control_token": "sr_node_secret_token_0123456789",
                "serve_ports": [8080], "rpc_port": 50052,
            }
            st = mesh_node.NodeState(config=cfg, models_dir=td, config_path=Path(td) / "node.json")
            self.addCleanup(st.shutdown)
            srv = mesh_node.SandruneNodeServer(("127.0.0.1", 0), st)
            self.addCleanup(srv.shutdown)
            self.addCleanup(srv.server_close)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            payload = b'{"role_mode":"auto"}'
            for _ in range(10):
                conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
                conn.request("POST", "/v1/node/role", body=payload, headers={
                    "Content-Type": "application/json", "Authorization": "Bearer wrong-tok",
                })
                resp = conn.getresponse()
                resp.read()
                conn.close()
                self.assertEqual(resp.status, 401)
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
            conn.request("POST", "/v1/node/role", body=payload, headers={
                "Content-Type": "application/json", "Authorization": "Bearer wrong-tok",
            })
            resp = conn.getresponse()
            resp.read()
            conn.close()
            self.assertEqual(resp.status, 403)

            # 2. set_role_mode("client-only") stops managed model/RPC processes and rejects new starts.
            with mock.patch.object(st.model_manager, "stop_all") as mock_stop_models, \
                    mock.patch.object(st.rpc_manager, "stop") as mock_stop_rpc:
                st.set_role_mode("client-only")
                mock_stop_models.assert_called_once()
                mock_stop_rpc.assert_called_once()
            with self.assertRaises(PermissionError):
                st.start_model(model="x.gguf", port=8080)
            with self.assertRaises(PermissionError):
                st.swap_model(model="x.gguf", port=8080)
            with self.assertRaises(PermissionError):
                st.start_rpc(port=50052)

        # 3. serve_node(tailnet_only=True) defaults advertise_mdns to False.
        with mock.patch.object(mesh, "MeshAdvertiser") as mock_adv, \
                mock.patch.object(mesh_node, "load_node_config", return_value={"node_name": "tn", "role_mode": "auto", "port": 0, "allow_control": False, "control_token": None, "serve_ports": [8080], "rpc_port": 50052}), \
                mock.patch.object(mesh_node, "save_node_config"), \
                mock.patch.object(mesh_node.SandruneNodeServer, "serve_forever", side_effect=KeyboardInterrupt):
            mesh_node.serve_node(host="127.0.0.1", port=0, tailnet_only=True)
            mock_adv.assert_not_called()

    def test_code_mode_control_state_and_timeout_clamp_tui_and_warning(self):
        # Code Mode: _get_shared_mesh_router passes default mesh_control.json path.
        old_shared = code_mode._SHARED_MESH_ROUTER
        code_mode._SHARED_MESH_ROUTER = None
        captured = {}

        class _StubRouter:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def close(self):
                return None

        try:
            stub_mod = mock.Mock(MeshRouter=_StubRouter)
            code_mode._get_shared_mesh_router(stub_mod)
            self.assertEqual(
                captured.get("control_state_path"),
                Path.home() / ".config" / "sandrune" / "mesh_control.json",
            )
        finally:
            code_mode._SHARED_MESH_ROUTER = old_shared

        # Code Mode: sr.peers() and sr.mesh_topology() clamp timeout via _remaining_timeout().
        handlers = code_mode.build_default_host_handlers(deadline_fn=lambda: time.monotonic() - 1.0)
        with self.assertRaises(TimeoutError):
            handlers["peers"]()
        with self.assertRaises(TimeoutError):
            handlers["mesh_topology"]()

        # sandrune-tui _sync_drain_remote rejects 169.254.169.254 and 0.0.0.0.
        tui = _load_tui()
        for bad_url in ("http://169.254.169.254:8088", "http://0.0.0.0:8088"):
            attempted: list[str] = []

            class _RecConn:
                def __init__(self, host, port=0, timeout=0.5):
                    attempted.append(str(host))

                def request(self, *args, **kwargs):
                    raise OSError("refused")

                def getresponse(self):
                    raise OSError("refused")

                def close(self):
                    return None

            with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_URL": bad_url}), \
                    mock.patch.object(tui.http.client, "HTTPConnection", _RecConn):
                tui._sync_drain_remote("peer-1", True)
            self.assertEqual(set(attempted), {"127.0.0.1"}, bad_url)

        # CLI _warn_weak_token warns on <16-char tokens and stays quiet on 'auto' or >=16 chars.
        import io
        cli_mod = code_mode._script("sandrune")
        buf = io.StringIO()
        with mock.patch.object(sys, "stderr", buf):
            cli_mod._warn_weak_token("--auth-token", "short")
        self.assertIn("shorter than 16", buf.getvalue())
        buf2 = io.StringIO()
        with mock.patch.object(sys, "stderr", buf2):
            cli_mod._warn_weak_token("--auth-token", "auto")
            cli_mod._warn_weak_token("--auth-token", "a_strong_secret_token_16plus")
        self.assertEqual(buf2.getvalue(), "")


class TestMeshCommandDeckPolish(unittest.TestCase):
    """Focused regressions: mDNS deadline clamping, TUI HTTPS drain, and tensor-split rounding."""

    def test_code_mode_peers_and_topology_clamp_mdns_timeout_to_deadline(self):
        captured: dict[str, dict] = {}

        class _StubMesh:
            @staticmethod
            def discover_mesh_peers(**kwargs):
                captured["peers"] = kwargs
                return []

            @staticmethod
            def discover_mesh_topology(**kwargs):
                captured["topology"] = kwargs
                return {"nodes": [], "counts": {}, "tailscale": {"available": False}}

        with mock.patch.object(code_mode, "_mesh_module", return_value=_StubMesh):
            handlers = code_mode.build_default_host_handlers(
                deadline_fn=lambda: time.monotonic() + 0.15,
                chat_timeout_s=5.0,
            )
            handlers["peers"]()
            handlers["mesh_topology"]()

        for name in ("peers", "topology"):
            self.assertIn(name, captured)
            kwargs = captured[name]
            self.assertIn("mdns_timeout_s", kwargs)
            self.assertGreater(kwargs["mdns_timeout_s"], 0.0)
            self.assertLessEqual(kwargs["mdns_timeout_s"], 0.15 + 0.02, name)
            self.assertLessEqual(kwargs["mdns_timeout_s"], kwargs["timeout_s"] + 1e-9, name)

    def test_tui_drain_uses_https_for_https_router_url_and_http_for_ui(self):
        tui = _load_tui()
        calls: list[tuple[str, int]] = []

        class _RecHTTP:
            def __init__(self, host, port=0, timeout=0.5):
                calls.append(("http", port))

            def request(self, *args, **kwargs):
                raise OSError("refused")

            def getresponse(self):
                raise OSError("refused")

            def close(self):
                return None

        class _RecHTTPS:
            def __init__(self, host, port=0, timeout=0.5):
                calls.append(("https", port))

            def request(self, *args, **kwargs):
                raise OSError("refused")

            def getresponse(self):
                raise OSError("refused")

            def close(self):
                return None

        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_URL": "https://127.0.0.1:8088"}), \
                mock.patch.object(tui.http.client, "HTTPConnection", _RecHTTP), \
                mock.patch.object(tui.http.client, "HTTPSConnection", _RecHTTPS):
            tui._sync_drain_remote("peer-1", True)

        self.assertIn(("https", 8088), calls)
        self.assertIn(("http", 8090), calls)

    def test_tensor_split_uses_single_rounding_from_raw_ratios(self):
        nodes = [
            {"id": "peer-aaaaaaaaaaaa", "node_id": "peer-aaaaaaaaaaaa", "name": "Studio", "host": "127.0.0.1",
             "port": 8080, "scheme": "http", "role": "serving", "status": "online", "online": True,
             "is_local": True, "transport": "loopback", "source": "loopback", "link_mode": "self",
             "safe_budget_gib": 28.0, "peak_bw_gbs": 400.0},
            {"id": "peer-bbbbbbbbbbbb", "node_id": "peer-bbbbbbbbbbbb", "name": "MiniFast", "host": "100.64.0.2",
             "port": 8080, "scheme": "http", "role": "rpc-worker", "status": "online", "online": True,
             "is_local": False, "transport": "tailnet", "source": "tailnet", "tailnet_verified": True,
             "link_mode": "direct", "safe_budget_gib": 20.0, "peak_bw_gbs": 168.0, "latency_ms": 1.0},
        ]
        spec = mesh_split.estimate_model_requirements(
            "big", weights_gib=40.0, n_layers=64, model_name="big", allow_fs_probe=False,
        )
        res = mesh_split.plan_mesh_split(nodes, spec, strategy="auto", allow_derp=False)
        rec = res["recommended_plan"]
        self.assertIsNotNone(rec, res)
        ordered = ([a for a in rec["allocations"] if not a["is_coordinator"]]
                   + [a for a in rec["allocations"] if a["is_coordinator"]])
        tokens = [float(x) for x in rec["tensor_split_arg"].split(",")]
        self.assertEqual(len(tokens), len(ordered))
        for token, alloc in zip(tokens, ordered):
            raw = alloc["layer_count"] / spec["n_layers"]
            # The stored weight is the raw unrounded ratio, so the 3-decimal token is a single rounding.
            self.assertEqual(alloc["tensor_split_weight"], raw)
            self.assertLessEqual(abs(token - raw), 5e-4)
        # 5/256: single rounding to 3 decimals stays within 5e-4; the removed 4-then-3 path did not.
        w = 5 / 256
        self.assertLessEqual(abs(float(f"{w:.3f}") - w), 5e-4)
        self.assertGreater(abs(float(f"{round(w, 4):.3f}") - w), 5e-4)

    def test_discover_mdns_peers_honors_tight_timeout_without_inflation(self):
        clock = {"t": 0.0}
        step = 0.004
        timeouts: list[float] = []

        class _FakeSock:
            def setsockopt(self, *args):
                return None

            def settimeout(self, value):
                timeouts.append(float(value))

            def sendto(self, *args):
                return None

            def recvfrom(self, _n):
                clock["t"] += step
                raise socket.timeout()

            def close(self):
                return None

        fake_time = mock.Mock()
        fake_time.monotonic = lambda: clock["t"]
        with mock.patch.object(mesh, "time", fake_time), \
                mock.patch.object(mesh.socket, "socket", lambda *a, **k: _FakeSock()):
            peers = mesh.discover_mdns_peers(timeout_s=0.01)

        self.assertEqual(peers, [])
        self.assertTrue(timeouts, "expected settimeout to be exercised")
        # The single monotonic deadline is start + 0.01: no timeout may be inflated to 0.05/0.1.
        self.assertLessEqual(max(timeouts), 0.01 + 1e-9, timeouts)
        # The loop stops once the fake clock crosses the 0.01 deadline (at most one step past it),
        # never running out to the removed 0.1 floor.
        self.assertLessEqual(clock["t"], 0.01 + step + 1e-9, clock["t"])
        self.assertGreater(clock["t"], 0.0)

    def test_discover_mdns_peers_nonpositive_timeout_skips_socket(self):
        calls: list = []

        def _factory(*args, **kwargs):
            calls.append((args, kwargs))
            raise AssertionError("socket must not be created for a non-positive timeout")

        with mock.patch.object(mesh.socket, "socket", _factory):
            self.assertEqual(mesh.discover_mdns_peers(timeout_s=0.0), [])
            self.assertEqual(mesh.discover_mdns_peers(timeout_s=-1.0), [])
        self.assertEqual(calls, [])

    def test_discover_mesh_topology_shares_one_mdns_deadline(self):
        clock = {"t": 0.0}
        calls: list[float] = []

        def fake_nodes(*, timeout_s):
            calls.append(float(timeout_s))
            clock["t"] += float(timeout_s)
            return []

        def fake_peers(*, timeout_s, service=None):
            calls.append(float(timeout_s))
            clock["t"] += float(timeout_s)
            return []

        fake_time = mock.Mock()
        fake_time.monotonic = lambda: clock["t"]
        with mock.patch.object(mesh, "time", fake_time), \
                mock.patch.object(mesh, "discover_mdns_nodes", fake_nodes), \
                mock.patch.object(mesh, "discover_mdns_peers", fake_peers), \
                mock.patch.object(mesh, "load_saved_peers", lambda *a, **k: []), \
                mock.patch.object(mesh, "parse_env_peers", lambda *a, **k: []):
            mesh.discover_mesh_topology(
                include_tailnet=False, include_local=False, mdns_timeout_s=0.01,
            )

        self.assertEqual(len(calls), 2, calls)
        # Both sequential mDNS queries draw on ONE shared deadline, never 0.1/0.2.
        self.assertLessEqual(sum(calls), 0.0101, calls)
        self.assertLessEqual(clock["t"], 0.0101, clock["t"])

    def test_code_mode_remaining_timeout_does_not_floor_rem(self):
        captured: dict[str, dict] = {}

        class _StubMesh:
            @staticmethod
            def discover_mesh_peers(**kwargs):
                captured["peers"] = kwargs
                return []

            @staticmethod
            def discover_mesh_topology(**kwargs):
                captured["topology"] = kwargs
                return {"nodes": [], "counts": {}, "tailscale": {"available": False}}

        with mock.patch.object(code_mode, "_mesh_module", return_value=_StubMesh):
            handlers = code_mode.build_default_host_handlers(
                deadline_fn=lambda: time.monotonic() + 0.01,
                chat_timeout_s=5.0,
            )
            handlers["peers"]()
            handlers["mesh_topology"]()

        for name in ("peers", "topology"):
            self.assertIn(name, captured)
            mdns = captured[name]["mdns_timeout_s"]
            self.assertGreater(mdns, 0.0, name)
            self.assertLess(mdns, 0.05, name)
            self.assertLessEqual(mdns, 0.0101, name)


class TestMeshRouterStatusEndpoint(unittest.TestCase):
    """Focused regression: authenticated GET /v1/mesh/status payload shape and guard wiring."""

    def test_authenticated_status_payload_shape(self) -> None:
        tok = "sr_router_secret_token_0123456789"
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=tok)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        healthy = {
            "nodes": [
                {"id": "peer-aaaaaaaaaaaa", "node_id": "peer-aaaaaaaaaaaa", "name": "Beacon", "host": "127.0.0.1",
                 "port": 8080, "scheme": "http", "role": "serving", "status": "online", "online": True,
                 "is_local": True, "link_mode": "self", "active_model": "qwen-test"},
            ],
            "counts": {"serving": 1, "total": 1},
            "tailscale": {"available": False},
            "generated_at": 1700000000.0,
        }
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=healthy):
            conn.request("GET", "/v1/mesh/status", headers={"Authorization": f"Bearer {tok}"})
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            payload = json.loads(r.read().decode("utf-8"))
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["serving_online"], True)
            self.assertEqual(len(payload["nodes"]), 1)
            self.assertEqual(payload["default_model"], "qwen-test")
            self.assertIn("ts", payload)
            conn.close()

    def test_unauthorized_status_returns_401(self) -> None:
        tok = "sr_router_secret_token_0123456789"
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=tok)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        conn.request("GET", "/v1/mesh/status", headers={"Authorization": "Bearer bad-tok"})
        r = conn.getresponse()
        self.assertEqual(r.status, 401)
        conn.close()

    def test_empty_topology_status(self) -> None:
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=None)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        empty = {
            "nodes": [],
            "counts": {},
            "tailscale": {"available": False},
            "generated_at": 1700000001.0,
        }
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=empty):
            conn.request("GET", "/v1/mesh/status")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            payload = json.loads(r.read().decode("utf-8"))
            self.assertEqual(payload["status"], "ok")
            self.assertEqual(payload["serving_online"], False)
            self.assertEqual(payload["nodes"], [])
            self.assertEqual(payload["default_model"], None)
            self.assertIn("ts", payload)
            conn.close()


class TestMeshRouterXApiKeyAuth(unittest.TestCase):
    """Anthropic SDK and Pi clients authenticate via x-api-key header."""

    def test_x_api_key_accepted_and_invalid_rejected(self) -> None:
        tok = "sr_router_xapikey_secret_0123456789"
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=tok)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        empty = {"nodes": [], "counts": {}, "tailscale": {"available": False}, "generated_at": 1700000002.0}
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=empty):
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
            conn.request("GET", "/v1/mesh/status", headers={"x-api-key": tok})
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            r.read()
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
            conn.request("GET", "/v1/mesh/status", headers={"x-api-key": "wrong-token"})
            r = conn.getresponse()
            self.assertEqual(r.status, 401)
            r.read()
            conn.close()


class TestMeshRouterStrictModelAndTunnelHost(unittest.TestCase):
    """Explicit model routing must not be hijacked across models, and local reverse tunnels work."""

    def test_explicit_model_not_hijacked_by_cross_model_prefix_or_slots(self) -> None:
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        node_qwen = {
            "id": "peer-qwen4", "node_id": "peer-qwen4", "name": "mba",
            "host": "100.97.231.117", "port": 46795, "scheme": "http",
            "role": "serving", "status": "online", "online": True,
            "is_local": False, "transport": "tailnet", "source": "saved",
            "link_mode": "direct", "active_model": "qwen4-35b-a3b",
            "models": ["qwen4-35b-a3b"], "slots_total": 4, "slots_busy": 0,
        }
        node_comp = {
            "id": "peer-compaction", "node_id": "peer-compaction", "name": "xps",
            "host": "100.74.110.12", "port": 8793, "scheme": "http",
            "role": "serving", "status": "online", "online": True,
            "is_local": True, "transport": "loopback", "source": "local",
            "link_mode": "self", "active_model": "compaction",
            "models": ["compaction"], "slots_total": 2, "slots_busy": 2,
        }
        msgs = [{"role": "user", "content": "ping"}]
        ph = mesh_router.compute_prefix_hash(msgs)
        router.record_success("peer-qwen4", prefix_hash=ph, model="qwen4-35b-a3b")

        # Wildcard "auto" still hits warmed prefix, but explicit "compaction" must NOT.
        self.assertEqual(router.lookup_prefix_node(ph, "auto"), "peer-qwen4")
        self.assertEqual(router.lookup_prefix_node(ph, "qwen4-35b-a3b"), "peer-qwen4")
        self.assertIsNone(router.lookup_prefix_node(ph, "compaction"))

        # Even when node_comp has busy slots and node_qwen has warm prefix + free slots,
        # an explicit model="compaction" request must strictly target node_comp only.
        cands = router.select_candidates(
            [node_qwen, node_comp],
            messages=msgs,
            requested_model="compaction",
        )
        self.assertEqual([n["id"] for n in cands], ["peer-compaction"])

    def test_explicit_model_keeps_all_matching_nodes_for_failover(self) -> None:
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        n1 = {
            "id": "peer-omarchy", "node_id": "peer-omarchy", "name": "omarchy",
            "role": "serving", "status": "online", "online": True,
            "active_model": "cascade-3-30b-a3b", "models": ["cascade-3-30b-a3b"],
            "slots_total": 1, "slots_busy": 0, "latency_ms": 10.0,
        }
        n2 = {
            "id": "peer-deck", "node_id": "peer-deck", "name": "deck",
            "role": "serving", "status": "online", "online": True,
            "active_model": "cascade-3-30b-a3b", "models": ["cascade-3-30b-a3b"],
            "slots_total": 1, "slots_busy": 0, "latency_ms": 20.0,
        }
        n3 = {
            "id": "peer-xps", "node_id": "peer-xps", "name": "xps",
            "role": "serving", "status": "online", "online": True,
            "active_model": "compaction", "models": ["compaction"],
            "slots_total": 2, "slots_busy": 0, "is_local": True,
        }
        cands = router.select_candidates(
            [n3, n2, n1],
            messages=[{"role": "user", "content": "hi"}],
            requested_model="cascade-3-30b-a3b",
        )
        self.assertEqual([n["id"] for n in cands], ["peer-omarchy", "peer-deck"])

    def test_self_tunnel_loopback_host_allowed_only_for_local_peer(self) -> None:
        class _FakeSrv:
            server_address = ("100.74.110.12", 8088)
            server_port = 8088
            tailnet_only = True

            def get_tailnet_dns_name(self) -> str:
                return "simon-xps-17-9700.ts.net"

        def _check(peer_ip: str, host_hdr: str):
            handler = object.__new__(mesh_router._RouterRequestHandler)
            handler.server = _FakeSrv()  # type: ignore[assignment]
            handler.client_address = (peer_ip, 54321)
            handler.headers = {"Host": host_hdr}  # type: ignore[assignment]
            return handler._check_request_origin(is_post=False)

        # Self-originated SSH reverse tunnel from bound tailnet IP accepts 127.0.0.1/localhost on exact port.
        self.assertIsNone(_check("100.74.110.12", "127.0.0.1:8088"))
        self.assertIsNone(_check("100.74.110.12", "localhost:8088"))
        self.assertIsNone(_check("127.0.0.1", "127.0.0.1:8088"))
        # Remote tailnet peer spoofing Host: 127.0.0.1:8088 is still rejected fail-closed.
        self.assertEqual(_check("100.99.3.87", "127.0.0.1:8088"), (403, "forbidden_host"))
        self.assertEqual(_check("100.99.3.87", "localhost:8088"), (403, "forbidden_host"))
        # Remote tailnet peer with legitimate tailnet Host works.
        self.assertIsNone(_check("100.99.3.87", "100.74.110.12:8088"))
        # DNS rebinding host and wrong port remain rejected even from local peer.
        self.assertEqual(_check("100.74.110.12", "evil.example:8088"), (403, "forbidden_host"))
        self.assertEqual(_check("100.74.110.12", "127.0.0.1:9999"), (403, "forbidden_host"))

    def test_select_candidates_fails_closed_on_explicit_model_mismatch(self) -> None:
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        nodes = [
            {
                "id": "node-cascade",
                "node_id": "node-cascade",
                "name": "omarchymbp",
                "host": "100.99.3.87",
                "port": 46810,
                "role": "serving",
                "status": "online",
                "online": True,
                "active_model": "cascade-3-30b-a3b",
                "models": ["cascade-3-30b-a3b"],
                "slots_total": 1,
                "slots_busy": 0,
            }
        ]
        # Explicit request for qwen4 must fail closed (never route to cascade-3).
        self.assertEqual(router.select_candidates(nodes, requested_model="qwen4"), [])
        # Even with a route override pointing at omarchymbp, explicit model mismatch fails closed.
        router.route_overrides["default"] = "omarchymbp"
        self.assertEqual(router.select_candidates(nodes, requested_model="qwen4"), [])
        # Exact/partial match and auto routing still succeed.
        self.assertEqual(len(router.select_candidates(nodes, requested_model="cascade-3")), 1)
        self.assertEqual(len(router.select_candidates(nodes, requested_model="auto")), 1)

    def test_cascade_evaluate_rejects_reasoning_only_without_tool_calls(self) -> None:
        import cascade_router

        tiers = [
            cascade_router.CascadeTier(name="cheap", model="lfm3-1.7b", cost_per_tok=1.0, max_ctx=4096),
            cascade_router.CascadeTier(name="heavy", model="qwen4-35b", cost_per_tok=8.0, max_ctx=8192),
        ]
        router = mesh_router.MeshRouter()
        router.cascade_tiers = tiers
        self.addCleanup(router.close)
        ctx = {"module": cascade_router, "tier": "cheap", "confidence": 0.99, "prompt_tokens": 64}

        # Reasoning-only answer with empty visible content and no tool calls MUST escalate.
        d_empty = router._cascade_evaluate(
            ctx, content="   ", reasoning="thinking for 1024 tokens...", finish_reason="stop", has_tool_calls=False
        )
        self.assertTrue(d_empty.escalated)

        # Tool-call response with empty visible content is legitimate and must NOT escalate.
        d_tool = router._cascade_evaluate(
            ctx, content="", reasoning="calling search_files", finish_reason="tool_calls", has_tool_calls=True
        )
        self.assertFalse(d_tool.escalated)


if __name__ == "__main__":
    unittest.main()
