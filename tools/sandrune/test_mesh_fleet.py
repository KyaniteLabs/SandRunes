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
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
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
                "id": "n2", "name": "MiniFast", "host": "100.64.0.2", "is_local": False,
                "role": "rpc-worker", "status": "online", "safe_budget_gib": 20.0, "peak_bw_gbs": 168.0,
                "transport": "tailnet", "link_mode": "direct", "latency_ms": 1.0,
                "rpc": {"active": True, "port": 50052, "rdma": True, "interfaces": [{"kind": "rdma", "ip": "192.168.10.2", "label": "mlx5_0"}]},
            },
            {
                "id": "n3", "name": "SlowDerp", "host": "100.64.0.3", "is_local": False,
                "role": "standby", "status": "online", "safe_budget_gib": 16.0, "peak_bw_gbs": 40.0,
                "transport": "tailnet", "link_mode": "relay:lax", "latency_ms": 65.0,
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
            {"id": "s1", "name": "Slow1", "host": "100.64.0.2", "is_local": False, "role": "rpc-worker", "status": "online", "safe_budget_gib": 16.0, "peak_bw_gbs": 20.0, "transport": "tailnet", "link_mode": "direct", "latency_ms": 20.0},
            {"id": "s2", "name": "Slow2", "host": "100.64.0.3", "is_local": False, "role": "rpc-worker", "status": "online", "safe_budget_gib": 16.0, "peak_bw_gbs": 15.0, "transport": "tailnet", "link_mode": "direct", "latency_ms": 25.0},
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
                        {"id": "peer-ok", "node_id": "peer-ok", "name": "OkB", "host": "127.0.0.1", "port": srv_b.server_port, "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": False, "transport": "lan", "link_mode": "direct", "active_model": "qwen-test", "models": ["qwen-test"], "slots_total": 2, "slots_busy": 0},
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
                {"id": "peer-1", "name": "OmarchyMBP", "host": "100.64.0.1", "port": 8080, "role": "serving", "status": "online", "online": True, "link_mode": "self", "active_model": "minicpm5", "discovery_mode": "beacon", "latency_ms": 1.2, "thermal_c": 42.0, "slots_busy": 0, "slots_total": 2, "safe_budget_gib": 12.0},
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
                {"id": "n2", "name": "MiniNode", "host": "100.64.0.2", "is_local": False, "sandrune_installed": True, "role": "standby", "status": "online", "safe_budget_gib": 16.0, "peak_bw_gbs": 120.0, "link_mode": "direct"},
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
        with mock.patch.object(cm_mesh, "discover_mesh_topology", return_value=fake_topo):
            rep_topo = code_mode.execute_code(
                "sr.mesh_topology(include_mdns=False, include_tailnet=False, timeout_s=0.6)"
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
        try:
            with mock.patch.object(cm_mesh, "discover_mesh_topology", return_value=fake_topo):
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


if __name__ == "__main__":
    unittest.main()
