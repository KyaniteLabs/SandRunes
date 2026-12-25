#!/usr/bin/env python3
"""Tests for SandRunes Multi-Device Mesh (node, discovery, split, router, UI, TUI, CLI, Code Mode)."""

from __future__ import annotations

import http.client
import http.server
import io
import json
import os
from pathlib import Path
import re
import shlex
import socket
import ssl
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.parse

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import code_mode  # noqa: E402
import mesh  # noqa: E402
import mesh_node  # noqa: E402
import mesh_router  # noqa: E402
import mesh_split  # noqa: E402
import ui_server  # noqa: E402

_ENV_CODE_MODE = {} if sys.platform == "linux" else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"}
_EMPTY_TOPO = {"nodes": [], "counts": {}, "tailscale": {"available": False}}


def _load_tui():
    return _ts.load_cli_module("_tui_wave1_test", "sandrune-tui")


def _node(
    nid: str = "peer-aaaaaaaaaaaa",
    name: str = "NodeA",
    host: str = "127.0.0.1",
    port: int = 8080,
    **kw,
) -> dict:
    base = {
        "id": nid, "node_id": nid, "name": name, "host": host, "port": port,
        "scheme": "http", "role": "serving", "status": "online", "online": True,
        "is_local": True, "link_mode": "self", "active_model": "qwen-test",
        "models": ["qwen-test"], "slots_total": 2, "slots_busy": 0,
    }
    base.update(kw)
    return base


def _topo(nodes: list[dict], **kw) -> dict:
    out = {
        "nodes": nodes,
        "counts": {"serving": len(nodes), "total": len(nodes)},
        "control": {"disabled_nodes": [], "circuit_breakers": {}, "route_overrides": {}},
        "kpi": {},
    }
    out.update(kw)
    return out


def _start_srv(tc: unittest.TestCase, srv):
    tc.addCleanup(srv.shutdown)
    tc.addCleanup(srv.server_close)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _start_http(tc: unittest.TestCase, handler_cls):
    return _start_srv(tc, http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls))


def _start_router(tc: unittest.TestCase, *, auth_token: str | None = None, **rkw):
    router = mesh_router.MeshRouter(**rkw)
    tc.addCleanup(router.close)
    srv = _start_srv(tc, mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=auth_token))
    return router, srv


def _start_ui(tc: unittest.TestCase, td: str | Path, **kw):
    prefix = str(Path(td) / "ui")
    ui_server.ui_install(prefix=prefix)
    httpd, _ = ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True, **kw)
    return _start_srv(tc, httpd)


def _start_beacon(tc: unittest.TestCase, root: Path, cfg: dict, **skw):
    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True)
    state = mesh_node.NodeState(config=cfg, models_dir=models_dir, config_path=root / "node.json")
    srv = _start_srv(tc, mesh_node.SandruneNodeServer(("127.0.0.1", 0), state, **skw))
    return state, srv


def _sse_handler(label: str = "nodeA", *, fail_mode: bool = False, count_posts: bool = False):
    attrs = {"label": label, "fail_mode": fail_mode, "posts": 0, "_count": count_posts}
    return type("_SSE", (_MockSSEChatHandler,), attrs)


def _http_req(
    port: int,
    method: str,
    path: str,
    body=None,
    headers: dict | None = None,
    *,
    timeout: float = 10.0,
) -> tuple[int, object, dict[str, str]]:
    return _ts.http_json(port, path, method=method, body=body, headers=headers, timeout=timeout)


class _MockSSEChatHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    label = "nodeA"
    fail_mode = False
    posts = 0
    _count = False

    def log_message(self, format: str, *args) -> None:
        return

    def _send_bytes(self, code: int, payload: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        routes = {
            "/health": b'{"status":"ok"}',
            "/v1/models": json.dumps({"data": [{"id": "qwen-test"}]}).encode("utf-8"),
            "/props": b'{"build_info":"sandrune-v0.9.0","default_generation_settings":{"n_ctx":8192}}',
            "/slots": b'[{"id":0,"is_processing":false},{"id":1,"is_processing":true}]',
        }
        payload = routes.get(self.path)
        if payload is None:
            self.send_response(404)
            self.end_headers()
            return
        self._send_bytes(200, payload)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if type(self)._count:
            type(self).posts += 1
        if type(self).fail_mode:
            self._send_bytes(503, b"unavailable", "text/plain")
            return
        ev = {
            "choices": [{"delta": {"content": f"hi from {type(self).label}"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 12}},
        }
        sse_body = b"data: " + json.dumps(ev).encode("utf-8") + b"\n\ndata: [DONE]\n\n"
        self._send_bytes(200, sse_body, "text/event-stream")
        self.wfile.flush()


class TestMeshNodeAndDiscovery(unittest.TestCase):
    def test_role_classification_and_tailnet_link_modes(self) -> None:
        for mode, srv_list, has_rpc, expected in (
            ("client-only", [{"status": "online"}], True, "client-only"),
            ("auto", [{"status": "online"}], False, "serving"),
            ("auto", [], True, "rpc-worker"),
            ("auto", [], False, "standby"),
        ):
            self.assertEqual(mesh_node.compute_node_role(mode, srv_list, has_rpc), expected)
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
        self.assertEqual((info["online_count"], info["total_count"]), (3, 4))
        by_name = {p["hostname"]: p["link_mode"] for p in info["peers"]}
        self.assertEqual(by_name["local-box"], "self")
        self.assertEqual(by_name["direct-mac"], "direct")
        self.assertEqual(by_name["derp-box"], "relay:lax")

    def test_beacon_http_auth_client_only_path_traversal_and_manifest_scrub(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "Good-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 1024)
            outside = root / "secret.gguf"
            outside.write_bytes(b"GGUF" + b"\x00" * 1024)
            (models_dir / "escape.gguf").symlink_to(outside)
            tok = "sr_ctrl_secret_999"
            cfg = {"node_name": "test-beacon", "role_mode": "auto", "port": 0, "allow_control": True,
                   "control_token": tok, "serve_ports": [59999], "rpc_port": 59998,
                   "thermal_reject_c": 80.0, "thermal_abort_c": 95.0}
            _, srv = _start_beacon(self, root, cfg)
            man = mesh.probe_node_beacon("127.0.0.1", srv.server_port)
            self.assertIsNotNone(man)
            raw_json = json.dumps(man)
            self.assertNotIn(tok, raw_json)
            self.assertNotIn(str(root), raw_json)
            self.assertEqual([m["name"] for m in man["available_models"]], ["Good-Q4_K_M.gguf"])
            self.assertEqual(man["role"], "standby")

            pinned = mesh.resolve_and_pin_mesh_host("127.0.0.1", srv.server_port)
            for path, payload, t, expected in (
                ("/v1/node/role", {"role_mode": "client-only"}, None, 401),
                ("/v1/node/role", {"role_mode": "client-only"}, "wrong", 401),
                ("/v1/node/model/start", {"model": "../secret.gguf"}, tok, 400),
                ("/v1/node/model/start", {"model": "escape.gguf"}, tok, 404),
            ):
                code, _ = mesh._http_post_json_pinned(pinned, path, payload, token=t)
                self.assertEqual(code, expected, (path, payload))

            c_role, b_role = mesh._http_post_json_pinned(pinned, "/v1/node/role", {"role_mode": "client-only"}, token=tok)
            self.assertEqual((c_role, b_role["role"]), (200, "client-only"))
            for path, payload in (("/v1/node/model/start", {"model": "Good-Q4_K_M.gguf"}), ("/v1/node/rpc/start", {"port": 50052})):
                self.assertEqual(mesh._http_post_json_pinned(pinned, path, payload, token=tok)[0], 403)
            c_auto, b_auto = mesh._http_post_json_pinned(pinned, "/v1/node/role", {"role_mode": "auto"}, token=tok)
            self.assertEqual((c_auto, b_auto["role"]), (200, "standby"))

            fake_proc = mock.Mock(pid=4242)
            fake_proc.poll.return_value = None
            with mock.patch.object(mesh_node.subprocess, "Popen", return_value=fake_proc) as popen:
                c_st, b_st = mesh._http_post_json_pinned(pinned, "/v1/node/model/start", {"model": "Good-Q4_K_M.gguf", "port": 59990}, token=tok)
                self.assertEqual((c_st, b_st["ok"]), (200, True))
                self.assertFalse(popen.call_args.kwargs.get("shell", False))
                c_sp, b_sp = mesh._http_post_json_pinned(pinned, "/v1/node/model/stop", {"port": 59990}, token=tok)
                self.assertEqual((c_sp, b_sp["ok"]), (200, True))

            fake_rpc = mock.Mock(pid=5151)
            fake_rpc.poll.return_value = None
            with mock.patch.object(mesh_node, "_find_rpc_server_bin", return_value="/usr/bin/ggml-rpc-server"), \
                    mock.patch.object(mesh_node.subprocess, "Popen", return_value=fake_rpc) as popen_rpc:
                c_rs, b_rs = mesh._http_post_json_pinned(pinned, "/v1/node/rpc/start", {"port": 50055, "use_cache": True}, token=tok)
                self.assertEqual((c_rs, b_rs["cache_enabled"]), (200, True))
                self.assertIn("-c", popen_rpc.call_args.args[0])
                c_rx, b_rx = mesh._http_post_json_pinned(pinned, "/v1/node/rpc/stop", {}, token=tok)
                self.assertEqual((c_rx, b_rx["ok"]), (200, True))

    def test_unit_generators(self) -> None:
        unit = mesh_node.render_systemd_unit(role_mode="client-only", port=7331, tailnet=True, node_name="deck%1$x")
        for needle in ("MemoryMax=128M", "%%", "$$"):
            self.assertIn(needle, unit)
        self.assertIn("Mac &amp; Mini", mesh_node.render_launchd_plist(role_mode="auto", port=7331, tailnet=True, node_name="Mac & Mini"))

    def test_security_guards_router_and_beacon(self) -> None:
        self.assertEqual(mesh_node._systemd_escape(r'a\b"c%d$e'), r'a\\b\"c%%d$$e')
        with tempfile.TemporaryDirectory() as td:
            b_cfg = {"node_name": "sec-b", "role_mode": "auto", "port": 0, "allow_control": True,
                     "control_token": "sr_sec_tok", "serve_ports": [59995], "rpc_port": 59994}
            _, b_srv = _start_beacon(self, Path(td), b_cfg, tailnet_only=True)
            router, r_srv = _start_router(self, auth_token=None)
            bh = {"Authorization": "Bearer sr_sec_tok", "Content-Type": "application/json"}
            for port, method, path, body, hdrs, expected in (
                (b_srv.server_port, "GET", "/v1/node/manifest", None, {"Host": f"evil.example:{b_srv.server_port}"}, 403),
                (b_srv.server_port, "POST", "/v1/node/model/start", {"model": "x.gguf", "port": None}, bh, 400),
                (b_srv.server_port, "POST", "/v1/node/rpc/start", {"host": "192.168.1.10"}, bh, 400),
                (r_srv.server_port, "GET", "/v1/mesh/calls", None, {"Host": f"rebind.example:{r_srv.server_port}"}, 403),
                (r_srv.server_port, "POST", "/v1/mesh/control", "{}", {"Origin": "http://evil.example", "Content-Type": "application/json"}, 403),
                (r_srv.server_port, "POST", "/v1/mesh/control", "{}", {"Content-Type": "text/plain"}, 415),
            ):
                self.assertEqual(_http_req(port, method, path, body=body, headers=hdrs)[0], expected)
            with self.assertRaises(RuntimeError):
                router.stream_chat_routed(
                    nodes=[_node("peer-m11111111111", "Bad\r\nEvil", port=1, is_local=False, transport="lan", source="mdns")],
                    body={"messages": [{"role": "user", "content": "hi"}]},
                )

    def test_pinned_connection_pool_reuse(self) -> None:
        srv = _start_http(self, _MockSSEChatHandler)
        pool = mesh.PinnedConnectionPool()
        self.addCleanup(pool.close_all)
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


class TestMeshSplitWave2(unittest.TestCase):
    def test_single_node_short_circuit_and_client_only_excluded(self) -> None:
        nodes = [
            _node("n1", "M1Pro", safe_budget_gib=14.0, peak_bw_gbs=168.0),
            _node("n2", "Phone", "100.64.0.9", role="client-only", is_local=False, safe_budget_gib=4.0, peak_bw_gbs=60.0, link_mode="direct"),
        ]
        res = mesh_split.plan_mesh_split(nodes, mesh_split.estimate_model_requirements("small-4G", weights_gib=4.0, n_layers=32))
        rec = res["recommended_plan"]
        self.assertIsNotNone(rec)
        self.assertEqual((rec["strategy"], rec["is_split"]), ("single-node", False))
        self.assertEqual({e["name"]: e["reason"] for e in res["excluded_nodes"]}.get("Phone"), "client-only")

    def test_heterogeneous_split_derp_block_and_rdma_pref(self) -> None:
        nodes = [
            _node("n1", "Studio", "100.64.0.1", safe_budget_gib=28.0, peak_bw_gbs=400.0, rpc={"active": True, "port": 50052, "rdma": True, "interfaces": []}),
            _node("n2", "MiniFast", "192.168.10.20", is_local=False, role="rpc-worker", safe_budget_gib=20.0, peak_bw_gbs=168.0,
                  transport="lan", source="saved", link_mode="lan", latency_ms=1.0,
                  rpc={"active": True, "port": 50052, "rdma": True, "interfaces": [{"kind": "rdma", "ip": "192.168.10.2", "label": "mlx5_0"}]}),
            _node("n3", "SlowDerp", "100.64.0.3", is_local=False, role="standby", safe_budget_gib=16.0, peak_bw_gbs=40.0,
                  transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="relay:lax", latency_ms=65.0,
                  rpc={"active": False, "port": 50052, "rdma": False, "interfaces": []}),
        ]
        spec = mesh_split.estimate_model_requirements("big-32G", weights_gib=32.0, n_layers=64)
        res = mesh_split.plan_mesh_split(nodes, spec, strategy="auto", allow_derp=False)
        self.assertEqual(res["derp_blocked_count"], 1)
        rec = res["recommended_plan"]
        self.assertTrue(rec["is_split"])
        self.assertEqual(rec["rpc_arg"], "192.168.10.2:50052")
        self.assertIn("--tensor-split", rec["serve_cmd"])
        self.assertNotIn("--split-mode", rec["serve_cmd"])
        self.assertNotIn("--mesh-split", rec["serve_cmd"])
        alloc_by_name = {a["name"]: a for a in rec["allocations"]}
        self.assertGreater(alloc_by_name["Studio"]["layer_count"], alloc_by_name["MiniFast"]["layer_count"])
        self.assertEqual(sum(a["layer_count"] for a in rec["allocations"]), 64)
        self.assertTrue(all(a["mem_after_free_gib"] >= 0.0 for a in rec["allocations"]))
        self.assertEqual(mesh_split.plan_mesh_split(nodes, spec, strategy="auto", allow_derp=True)["derp_blocked_count"], 0)

        strag_nodes = [
            _node("c1", "FastCoord", safe_budget_gib=36.0, peak_bw_gbs=400.0),
            _node("s1", "Slow1", "100.64.0.2", is_local=False, role="rpc-worker", safe_budget_gib=16.0, peak_bw_gbs=20.0, transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct", latency_ms=20.0),
            _node("s2", "Slow2", "100.64.0.3", is_local=False, role="rpc-worker", safe_budget_gib=16.0, peak_bw_gbs=15.0, transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct", latency_ms=25.0),
        ]
        res_bp = mesh_split.plan_mesh_split(strag_nodes, mesh_split.estimate_model_requirements("m-18G", weights_gib=18.0, n_layers=48), strategy="balanced-pipeline")
        self.assertGreaterEqual(len([e["name"] for e in res_bp["excluded_nodes"] if e["reason"] == "pruned_straggler"]), 2)


class TestMeshRouterAndUIServer(unittest.TestCase):
    def test_router_scoring_prefix_affinity_circuit_failover_and_sse(self) -> None:
        srv_a = _start_http(self, _sse_handler("A", fail_mode=True))
        srv_b = _start_http(self, _sse_handler("B"))
        router = mesh_router.MeshRouter(circuit_base_ttl_s=30.0)
        self.addCleanup(router.close)
        sub = router.hub.subscribe()
        self.addCleanup(router.hub.unsubscribe, sub)
        nodes = [
            _node("peer-aaaaaaaaaaaa", "NodeA", port=srv_a.server_port),
            _node("peer-bbbbbbbbbbbb", "NodeB", port=srv_b.server_port, is_local=False, transport="lan", source="saved", link_mode="direct"),
            _node("peer-dddddddddddd", "RogueMdns", port=srv_b.server_port, is_local=False, transport="lan", source="mdns", link_mode="direct"),
            _node("peer-cccccccccccc", "Phone", "100.64.0.9", 7331, role="client-only", online=False),
        ]
        self.assertIsNone(router.score_candidate(nodes[3]))
        body = {"model": "qwen-test", "messages": [{"role": "user", "content": "hello mesh"}]}
        res = router.stream_chat_routed(nodes=nodes, body=body, route="auto", priority="P0")
        self.assertEqual((res["node"], res["failover"]), ("NodeB", "NodeA->NodeB"))
        res2 = router.stream_chat_routed(nodes=nodes, body=body, route="auto", priority="P0")
        self.assertEqual(res2["node"], "NodeB")
        self.assertIn("peer-aaaaaaaaaaaa", router.control_state()["circuit_breakers"])
        ph = mesh_router.compute_prefix_hash(body["messages"])
        self.assertEqual(router.lookup_prefix_node(ph, "qwen-test"), "peer-bbbbbbbbbbbb")
        kpi = router.hub.kpi_summary()
        self.assertEqual((kpi["failovers"], kpi["ok"], kpi["errors"]), (1, 2, 1))
        self.assertGreaterEqual(len(kpi["spark_tps"]), 1)
        seen_types = set()
        while not sub.empty():
            seen_types.add(sub.get_nowait()[0])
        self.assertTrue({"call_done", "control"}.issubset(seen_types))

    def test_ui_server_mesh_routes_sse_shutdown_and_tailnet_auth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prefix = str(Path(td) / "ui")
            ui_server.ui_install(prefix=prefix)
            for host, tok in (("127.0.0.1", None), ("8.8.8.8", "sr_tok")):
                with self.assertRaises(ValueError):
                    ui_server.create_ui_server(host=host, port=0, prefix=prefix, allow_ephemeral_port=True, allow_tailnet=True, auth_token=tok)
            httpd, _ = ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=prefix, allow_ephemeral_port=True, allow_tailnet=True, auth_token="sr_ui_secret_123")
            port = httpd.server_port
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                self.assertEqual(_http_req(port, "GET", "/api/mesh/topology")[0], 401)
                st, _, hdrs = _http_req(port, "POST", "/api/auth/login", body={"token": "sr_ui_secret_123"})
                self.assertEqual(st, 200)
                cookie_hdr = hdrs.get("set-cookie", "")
                self.assertIn("HttpOnly", cookie_hdr)
                self.assertIn("SameSite=Strict", cookie_hdr)
                cookie = cookie_hdr.split(";", 1)[0]

                st, pl, _ = _http_req(port, "GET", "/api/mesh/placements?weights_gib=12", headers={"Cookie": cookie})
                self.assertEqual(st, 200)
                self.assertIn("plans", pl)
                st, ctrl_res, _ = _http_req(port, "POST", "/api/mesh/control", body={"action": "drain", "node_id": "peer-111111111111", "disabled": True},
                                            headers={"Authorization": "Bearer sr_ui_secret_123"})
                self.assertEqual(st, 200)
                self.assertIn("peer-111111111111", ctrl_res["control"]["disabled_nodes"])
                st, _, ch = _http_req(port, "GET", "/api/mesh/control", headers={"Cookie": cookie})
                self.assertEqual((st, ch.get("allow")), (405, "POST"))

                sse_conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                sse_conn.request("GET", "/api/mesh/stream", headers={"Cookie": cookie})
                sse_resp = sse_conn.getresponse()
                self.assertEqual(sse_resp.status, 200)
                self.assertIn("text/event-stream", sse_resp.getheader("Content-Type", ""))
                self.assertEqual(sse_resp.readline().decode("utf-8").strip(), "event: snapshot")
                sse_conn.close()

                self.assertEqual(_http_req(port, "GET", "/api/mesh/topology", headers={"Cookie": cookie, "Host": f"evil.ts.net:{port}"})[0], 403)
                self.assertEqual(_http_req(port, "POST", "/api/auth/logout", headers={"Cookie": cookie})[0], 200)
                self.assertEqual(_http_req(port, "GET", "/api/mesh/topology", headers={"Cookie": cookie})[0], 401)
            finally:
                t0 = time.monotonic()
                httpd.shutdown()
                httpd.server_close()
                t.join(timeout=3)
                self.assertLess(time.monotonic() - t0, 3.0)

    def test_ui_control_proxies_to_live_local_beacon(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tok = "sr_proxy_ctrl_tok_42"
            cfg = {"node_name": "proxy-local-beacon", "role_mode": "auto", "port": 0, "allow_control": True,
                   "control_token": tok, "serve_ports": [59997], "rpc_port": 59996}
            _, beacon_srv = _start_beacon(self, root, cfg)
            httpd = _start_ui(self, root)
            fake_topo = _topo([_node("local-beacon-1", "proxy-local-beacon", port=beacon_srv.server_port,
                                     beacon_port=beacon_srv.server_port, role="standby", control_enabled=True)],
                              counts={"standby": 1, "total": 1})
            ui_nmod = ui_server._load_mesh_node_module()
            with mock.patch.object(httpd.provider, "get_mesh_topology", return_value=fake_topo), \
                    mock.patch.object(ui_nmod, "load_node_config", return_value={"control_token": tok}):
                st, res, _ = _http_req(httpd.server_port, "POST", "/api/mesh/control",
                                       body={"action": "set_node_role", "node_id": "local-beacon-1", "role_mode": "client-only"})
            self.assertEqual((st, res.get("role")), (200, "client-only"))
            man = mesh.probe_node_beacon("127.0.0.1", beacon_srv.server_port)
            self.assertEqual(man["role"], "client-only")

    def test_ui_chat_stream_auto_failover_and_telemetry(self) -> None:
        srv_a = _start_http(self, _sse_handler("FailA", fail_mode=True))
        srv_b = _start_http(self, _sse_handler("OkB"))
        with tempfile.TemporaryDirectory() as td:
            httpd = _start_ui(self, td)
            fake_topo = _topo([
                _node("peer-fail", "FailA", port=srv_a.server_port),
                _node("peer-ok", "OkB", port=srv_b.server_port, is_local=False, transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct"),
            ])
            with mock.patch.object(httpd.provider, "get_mesh_topology", return_value=fake_topo):
                st, sse_txt, _ = _http_req(httpd.server_port, "POST", "/api/chat/stream",
                                           body={"peer_id": "__auto__", "route": "auto", "model": "qwen-test", "prompt": "hi"})
                self.assertEqual(st, 200)
                self.assertIn("hi from OkB", sse_txt)
                self.assertIn('"done": true', sse_txt)
                cr, calls, _ = _http_req(httpd.server_port, "GET", "/api/mesh/calls")
                self.assertEqual(cr, 200)
                self.assertEqual((calls["recent"][0]["failover"], calls["recent"][0]["node"]), ("FailA->OkB", "OkB"))
                self.assertIn("peer-fail", calls["control"]["circuit_breakers"])


class TestTUIAndCLIMesh(unittest.TestCase):
    def test_tui_mesh_once_and_curses_bounds(self) -> None:
        tui = _load_tui()
        snap = tui.Snapshot(0, tui.MemInfo(16, 8), tui.ThermalInfo(), tui.VulkanInfo(), [], [], [], None)
        snap.mesh = {
            "tailscale": {"available": True, "online_count": 3, "total_count": 4},
            "counts": {"serving": 1, "standby": 1, "rpc_worker": 0, "client_only": 1, "tailnet_other": 0, "offline": 1, "sandrune_total": 3, "total": 4},
            "nodes": [
                _node("peer-1", "linux-gpu-1", "100.64.0.1", active_model="minicpm5", discovery_mode="beacon", latency_ms=1.2, thermal_c=42.0, safe_budget_gib=12.0),
                _node("peer-2", "iPhone15", "100.64.0.2", 7331, role="client-only", online=False, link_mode="direct", gpu="A16", discovery_mode="beacon"),
            ],
        }
        ansi_csi = re.compile(r"\x1b\[[0-9:;<=>?]*[ -/]*[@-~]")
        for width in (50, 80, 100):
            out_plain = tui.render_once(snap, use_color=False, view="mesh", width=width)
            for tok in ("Mesh", "SRV", "CLI"):
                self.assertIn(tok, out_plain)
            for ln in out_plain.splitlines():
                self.assertLessEqual(len(ln), width)
            for ln in tui.render_once(snap, use_color=True, view="mesh", width=width).splitlines():
                self.assertLessEqual(len(ansi_csi.sub("", ln)), width)
        with mock.patch.object(tui.curses, "color_pair", return_value=0):
            for h, w in ((14, 50), (24, 80), (36, 120)):
                win = _ts.FakeCursesWin(h, w)
                tui.draw_dashboard(win, snap, 0, 0, "ok", view="mesh", wave_mode=1)
                self.assertEqual((win.oob, win.br), (0, 0))

    def test_cli_node_status_split_and_rpc_dry_run(self) -> None:
        r_node = _ts.run_cli(["node", "--status", "--json"], timeout=15)
        self.assertEqual(r_node.returncode, 0, r_node.stderr)
        man = json.loads(r_node.stdout)
        self.assertEqual(man["service"], "sandrune-node")
        self.assertIn(man["role"], ("serving", "standby", "rpc-worker", "client-only"))
        r_rpc = _ts.run_cli(["rpc", "--dry-run", "--port", "50055"], timeout=15)
        self.assertEqual(r_rpc.returncode, 0, r_rpc.stderr)
        self.assertIn("-c", r_rpc.stdout)
        self.assertIn("50055", r_rpc.stdout)
        r_split = _ts.run_cli(["split", "20G", "--no-mdns", "--no-tailnet", "--json"], timeout=15)
        self.assertEqual(r_split.returncode, 0, r_split.stderr)
        self.assertEqual(json.loads(r_split.stdout)["model"]["weights_gib"], 20.0)

    def test_tui_mesh_filters_and_split_preview(self) -> None:
        tui = _load_tui()
        snap = tui.Snapshot(0, tui.MemInfo(32, 24), tui.ThermalInfo(), tui.VulkanInfo(), [], [], [], None)
        snap.mesh = {"nodes": [
            _node("n1", "LocalBox", sandrune_installed=True, safe_budget_gib=20.0, peak_bw_gbs=200.0),
            _node("n2", "MiniNode", "100.64.0.2", is_local=False, sandrune_installed=True, role="standby", safe_budget_gib=16.0, peak_bw_gbs=120.0, transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct"),
            _node("n3", "PhoneCli", "100.64.0.3", is_local=False, sandrune_installed=True, role="client-only", safe_budget_gib=4.0, peak_bw_gbs=60.0, link_mode="direct"),
            _node("n4", "OtherPeer", "100.64.0.4", is_local=False, sandrune_installed=False, role="tailnet-peer"),
        ]}
        self.assertEqual(len(tui._filter_mesh_nodes(snap.mesh, "all")), 4)
        self.assertEqual(len(tui._filter_mesh_nodes(snap.mesh, "sandrune")), 3)
        self.assertEqual([n["name"] for n in tui._filter_mesh_nodes(snap.mesh, "serving")], ["LocalBox"])
        self.assertEqual([n["name"] for n in tui._filter_mesh_nodes(snap.mesh, "client-only")], ["PhoneCli"])
        preview = tui._run_split_preview_text(snap)
        self.assertTrue(preview and preview.isascii())
        self.assertIn("Recommended:", preview)
        self.assertIn("cmd:", preview)

    def test_cli_serve_rpc_nodes_and_tensor_split_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gguf = root / "tiny.gguf"
            gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
            bin_dir = root / "bin"
            bin_dir.mkdir()
            stub = bin_dir / "llama-server"
            stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
            env = {**os.environ, "SANDRUNE_BIN_DIR": str(bin_dir)}
            env_np = {**env, "PATH": str(bin_dir)}

            ok_res = _ts.run_cli(["serve", str(gguf), "--alias", "split-test", "--rpc-nodes", "100.64.0.2:50052", "--tensor-split", "0.6,0.4", "--foreground", "--dry-run"], env=env, timeout=15)
            self.assertEqual(ok_res.returncode, 0, ok_res.stderr)
            for tok in ("--rpc", "100.64.0.2:50052", "--tensor-split", "0.6,0.4", "--split-mode", "layer"):
                self.assertIn(tok, ok_res.stdout)
            self.assertNotEqual(_ts.run_cli(["serve", str(gguf), "--alias", "split-test", "--rpc-nodes", "100.64.0.2:50052", "--tensor-split", "abc", "--foreground", "--dry-run"], env=env, timeout=15).returncode, 0)

            auto_res = _ts.run_cli(["serve", str(gguf), "--alias", "split-test", "--rpc-nodes", "100.64.0.2:50052", "--tensor-split", "0.6,0.4", "--foreground", "--dry-run"], env=env_np, timeout=15)
            self.assertEqual(auto_res.returncode, 0, auto_res.stderr)
            self.assertNotIn('"-dev"', auto_res.stdout)

            dev_res = _ts.run_cli(["serve", str(gguf), "--alias", "split-test", "--device", "Vulkan0", "--rpc-nodes", "100.64.0.2:50052", "--tensor-split", "0.6,0.4", "--foreground", "--dry-run"], env=env_np, timeout=15)
            self.assertEqual(dev_res.returncode, 0, dev_res.stderr)
            self.assertIn('"-dev" "RPC0[100.64.0.2:50052],Vulkan0"', dev_res.stdout)

            if Path("/proc/meminfo").is_file():
                match = re.search(r"^MemTotal:\s+(\d+)\s+kB", Path("/proc/meminfo").read_text(encoding="utf-8"), re.MULTILINE)
                self.assertIsNotNone(match, "cannot read MemTotal")
                total_gib = int(match.group(1)) / (1024.0 * 1024.0)
            else:
                total_gib = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True).strip()) / (1024.0 ** 3)
            budget_gib = max(1, min(int(total_gib * 0.75), int(total_gib - 4)))
            big_gguf = root / "big.gguf"
            with open(big_gguf, "wb") as fh:
                fh.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
                fh.truncate(max(24, 20 * budget_gib) * (1024 ** 3))
            rpc_arg = "100.64.0.2:50052,100.64.0.3:50052"
            scaled = _ts.run_cli(["serve", str(big_gguf), "--alias", "coord-share", "--rpc-nodes", rpc_arg, "--tensor-split", "0.97,0.02,0.01", "--parallel", "2", "--foreground", "--dry-run"], env=env_np, timeout=20)
            self.assertEqual(scaled.returncode, 0, scaled.stderr)
            self.assertIn("0.97,0.02,0.01", scaled.stdout)
            unscaled = _ts.run_cli(["serve", str(big_gguf), "--alias", "coord-share", "--rpc-nodes", rpc_arg, "--parallel", "2", "--foreground", "--dry-run"], env=env_np, timeout=20)
            self.assertNotEqual(unscaled.returncode, 0)
            self.assertIn("> safe budget", unscaled.stderr)


class TestMeshCodeModeAgent(unittest.TestCase):
    def test_sdk_mesh_topology_and_split_sandboxed(self) -> None:
        cm_mesh = code_mode._mesh_module()
        fake_topo = _topo([
            _node("n1", "Studio", safe_budget_gib=24.0, peak_bw_gbs=200.0, control_token="secret_leak_xyz"),
            _node("n2", "Phone", "100.64.0.9", is_local=False, role="client-only", token="tok_leak_abc"),
        ], tailscale={"available": True, "online_count": 2, "total_count": 2},
            counts={"serving": 1, "standby": 0, "rpc_worker": 0, "client_only": 1, "tailnet_other": 0, "offline": 0, "sandrune_total": 2, "total": 2})
        with mock.patch.dict(os.environ, _ENV_CODE_MODE), mock.patch.object(cm_mesh, "discover_mesh_topology", return_value=fake_topo):
            rep_topo = code_mode.execute_code("sr.mesh_topology(include_mdns=False, include_tailnet=False, timeout_s=0.6)")
            self.assertTrue(rep_topo["ok"], rep_topo)
            if sys.platform == "linux" and os.uname().machine in ("x86_64", "aarch64"):
                self.assertTrue(rep_topo["seccomp"])
            dumped = json.dumps(rep_topo)
            self.assertNotIn("secret_leak_xyz", dumped)
            self.assertNotIn("tok_leak_abc", dumped)
            self.assertEqual(rep_topo["result"]["counts"]["serving"], 1)
            rep_split = code_mode.execute_code("sr.mesh_split(weights_gib=12.0, strategy='auto')")
            self.assertTrue(rep_split["ok"], rep_split)
            self.assertEqual(rep_split["result"]["recommended_plan"]["strategy"], "single-node")
            self.assertFalse(code_mode.execute_code("sr.mesh_split(weights_gib=-1)")["ok"])
            self.assertFalse(code_mode.execute_code("sr.mesh_topology(include_mdns='yes')")["ok"])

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
                type(self).turn_n += 1
                msgs = body.get("messages") or []
                if any(str(m.get("content", "")).startswith("Observation\n") for m in msgs):
                    reply = "Fleet ready: 1 serving node, single-node 12 GiB plan."
                elif any("sr.mesh_topology" in str(m.get("content", "")) for m in msgs):
                    reply = "```python\nt = sr.mesh_topology(include_mdns=False, include_tailnet=False, timeout_s=0.6)\ns = sr.mesh_split(weights_gib=12.0)\nprint(t['counts']['serving'], s['recommended_plan']['strategy'])\n```"
                else:
                    reply = "routed ok"
                payload = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": reply}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        s_fail = _start_http(self, _Fail503)
        s_ok = _start_http(self, _OkOpenAI)
        cm_mesh = code_mode._mesh_module()
        fake_topo = _topo([
            _node("peer-aaaaaaaaaaaa", "FailNode", port=s_fail.server_port, base_url=f"http://127.0.0.1:{s_fail.server_port}", active_model="qwen"),
            _node("peer-bbbbbbbbbbbb", "OkNode", port=s_ok.server_port, base_url=f"http://127.0.0.1:{s_ok.server_port}", is_local=False, transport="lan", source="saved", link_mode="direct", active_model="qwen", safe_budget_gib=24.0, peak_bw_gbs=200.0),
            _node("peer-cccccccccccc", "ClientOnly", "100.64.0.9", 7331, role="client-only", online=False),
        ], counts={"serving": 2, "client_only": 1, "total": 3})
        with mock.patch.dict(os.environ, _ENV_CODE_MODE), mock.patch.object(cm_mesh, "discover_mesh_topology", return_value=fake_topo):
            rep_chat = code_mode.execute_code("print(sr.chat('hi', peer_id='auto'))", allow_chat=True, timeout_s=15)
            self.assertTrue(rep_chat["ok"], rep_chat)
            self.assertEqual(rep_chat["stdout"].strip(), "routed ok")
            turn = code_mode.run_unified_chat_turn("check fleet and split 12G", peer_id="auto", auto_code=True, max_turns=3, timeout_s=15.0)
            self.assertTrue(turn["ok"], turn)
            self.assertTrue(turn["used_code"])
            self.assertGreaterEqual(turn["total_calls"], 2)
            self.assertIn("single-node", turn["answer"])
        untrusted = _topo([_node("peer-mdns11111111", "Rogue", port=s_ok.server_port, base_url=f"http://127.0.0.1:{s_ok.server_port}", is_local=False, transport="lan", source="mdns", link_mode="direct", active_model="qwen")], counts={"serving": 1, "total": 1})
        with mock.patch.object(cm_mesh, "discover_mesh_topology", return_value=untrusted):
            self.assertFalse(code_mode.execute_code("sr.chat('secret', peer_id='auto')", allow_chat=True, timeout_s=10)["ok"])


class TestMeshSplitOrderingAndProbeSafety(unittest.TestCase):
    def _nodes(self):
        return [
            _node("peer-aaaaaaaaaaaa", "Studio", transport="loopback", source="loopback", safe_budget_gib=28.0, peak_bw_gbs=400.0),
            _node("peer-bbbbbbbbbbbb", "MiniFast", "100.64.0.2", is_local=False, role="rpc-worker", transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct", safe_budget_gib=20.0, peak_bw_gbs=168.0, latency_ms=1.0),
            _node("peer-cccccccccccc", "Mini2", "100.64.0.3", is_local=False, role="rpc-worker", transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct", safe_budget_gib=24.0, peak_bw_gbs=90.0, latency_ms=6.0),
        ]

    def test_tensor_split_arg_is_rpc_then_local_with_matching_order(self):
        spec = mesh_split.estimate_model_requirements("big", weights_gib=48.0, n_layers=64, model_name="big", allow_fs_probe=False)
        rec = mesh_split.plan_mesh_split(self._nodes(), spec, strategy="auto", allow_derp=False)["recommended_plan"]
        self.assertIsNotNone(rec)
        remotes = [a for a in rec["allocations"] if not a["is_coordinator"]]
        coords = [a for a in rec["allocations"] if a["is_coordinator"]]
        self.assertEqual(rec["tensor_split_order"], [a["name"] for a in remotes + coords])
        self.assertEqual((rec["tensor_split_order"][-1], len(rec["tensor_split_order"])), ("Studio", rec["node_count"]))
        self.assertEqual(rec["tensor_split_arg"].split(","), [f"{a['tensor_split_weight']:.3f}" for a in remotes + coords])
        self.assertEqual(rec["rpc_arg"].split(","), [a["rpc_endpoint"] for a in remotes])
        covers = [(a["layers_start"], a["layers_end"], a["layer_count"]) for a in rec["allocations"]]
        self.assertEqual((sum(c[2] for c in covers), covers[0][0], covers[-1][1]), (spec["n_layers"], 0, spec["n_layers"] - 1))
        for (s0, e0, n0), (s1, _e1, _n1) in zip(covers, covers[1:]):
            self.assertEqual((s1, n0), (e0 + 1, e0 - s0 + 1))
        self.assertIn("--tensor-split " + rec["tensor_split_arg"], rec["serve_cmd"])

    def test_estimate_requirements_never_probes_fs_when_disabled(self):
        with mock.patch.object(Path, "is_file", side_effect=AssertionError("is_file called")) as mf, \
                mock.patch.object(Path, "stat", side_effect=AssertionError("stat called")) as ms:
            spec = mesh_split.estimate_model_requirements("/definitely/not/a/model.gguf", weights_gib=8.0, model_name="/definitely/not/a/model.gguf", allow_fs_probe=False)
        self.assertFalse(mf.called or ms.called)
        self.assertEqual((spec["name"], spec["weights_gib"]), ("/definitely/not/a/model.gguf", 8.0))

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
    def test_is_trusted_mesh_node_matrix(self):
        trusted = [
            {"is_local": True}, {"transport": "loopback", "source": "loopback"},
            {"source": "saved"}, {"source": "env"}, {"source": "local"},
            {"transport": "tailnet", "source": "tailnet", "tailnet_verified": True}, {"tailnet_verified": True},
        ]
        untrusted = [
            {}, {"transport": "lan", "source": "lan"}, {"transport": "lan", "source": "mdns"},
            {"transport": "lan", "source": "mdns-tailnet"}, {"transport": "lan", "source": "beacon"},
            {"transport": "lan", "source": "beacon", "tailnet_verified": False}, {"transport": "lan", "source": "tailnet"},
            {"transport": "lan", "source": "mdns", "tailnet_verified": False}, {"transport": "tailnet", "source": "tailnet"},
            {"transport": "tailnet", "source": "beacon"}, {"transport": "tailnet", "source": "beacon", "tailnet_verified": False},
            {"transport": "tailnet", "source": "tailnet", "tailnet_verified": False},
        ]
        for node in trusted:
            self.assertTrue(mesh.is_trusted_mesh_node(node), node)
        for node in untrusted:
            self.assertFalse(mesh.is_trusted_mesh_node(node), node)

    def test_self_dedup_preserves_dns_bytes_and_tailnet_verified(self):
        hosts: dict[str, dict] = {}
        first = mesh._merge_host_entry(hosts, "100.64.0.7", name="self", transport="tailnet", source="tailnet",
                                        is_self=True, dns_name="box.ts.net", tx_bytes=1234, rx_bytes=5678, tailnet_verified=True)
        again = mesh._merge_host_entry(hosts, "100.64.0.7", transport="tailnet", source="beacon", tx_bytes=100, rx_bytes=200)
        self.assertIs(first, again)
        self.assertEqual((len(hosts), again["dns_name"], again["tx_bytes"], again["rx_bytes"]), (1, "box.ts.net", 1234, 5678))
        self.assertTrue(again["tailnet_verified"] and again["is_self"])
        lower = mesh._merge_host_entry(hosts, "100.64.0.7", dns_name="ignored.ts.net", tx_bytes=9999, rx_bytes=50)
        self.assertEqual((lower["dns_name"], lower["tx_bytes"], lower["rx_bytes"]), ("box.ts.net", 9999, 5678))

    def test_resolve_peer_for_chat_rejects_untrusted_lan_mdns(self):
        peer = _node("peer-dddddddddddd", "LanMdns", "192.168.1.50", is_local=False, transport="lan", source="mdns", tailnet_verified=False, link_mode="lan")
        with self.assertRaises(ValueError):
            mesh.resolve_peer_for_chat("peer-dddddddddddd", [peer], trusted_only=True)
        self.assertEqual(mesh.resolve_peer_for_chat("peer-dddddddddddd", [peer], trusted_only=False)["host"], "192.168.1.50")

    def test_bridge_auto_route_candidates_default_is_trusted_only(self):
        bridge = ui_server._load_mesh_bridge_module()
        cands = [
            _node("peer-lan", "LanMdns", "192.168.1.50", is_local=False, transport="lan", source="mdns", tailnet_verified=False, link_mode="lan"),
            _node("peer-tail", "Tail", "100.64.0.2", is_local=False, transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct"),
        ]
        with mock.patch.object(mesh, "load_saved_peers", return_value=[]):
            self.assertEqual([c.name for c in bridge.build_auto_route_candidates(cands, model_name="local", mesh_mod=mesh)], ["Tail"])
            self.assertEqual([c.name for c in bridge.build_auto_route_candidates(cands, model_name="local", mesh_mod=mesh, trusted_only=False)], ["LanMdns", "Tail"])

    def test_router_auto_route_tailnet_trusted_but_lan_mdns_rejected(self):
        h_cls = _sse_handler("Tail", count_posts=True)
        srv = _start_http(self, h_cls)
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        tnode = _node("peer-tttttttttttt", "Tail", port=srv.server_port, is_local=False, transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct")
        body = {"model": "qwen-test", "messages": [{"role": "user", "content": "tailnet please"}]}
        res = router.stream_chat_routed(nodes=[tnode], body=body, route="auto")
        self.assertEqual((res["ok"], res["node"], res["content"], h_cls.posts), (True, "Tail", "hi from Tail", 1))
        for transport, source in (("lan", "mdns"), ("lan", "beacon")):
            with self.assertRaises(RuntimeError):
                router.stream_chat_routed(nodes=[dict(tnode, id="peer-bbbbbbbbbbbb", name="Bad", transport=transport, source=source, tailnet_verified=False)], body=body, route="auto")
        self.assertEqual(h_cls.posts, 1)


class TestMeshNodeControlAndLifecycle(unittest.TestCase):
    def test_node_rpc_status_probes_tailnet_bind_then_loopback(self):
        mgr = mesh_node.NodeRpcManager(default_bind_host="100.64.0.1", default_port=50052)
        calls = []

        def fake_probe(host, port, timeout_s=0.25):
            calls.append((host, int(port)))
            return host == "127.0.0.1"

        with mock.patch.object(mesh_node, "_tcp_port_open", side_effect=fake_probe):
            self.assertTrue(mgr.status()["active"])
        self.assertEqual([c[0] for c in calls], ["100.64.0.1", "127.0.0.1"])
        self.assertTrue(all(c[1] == 50052 for c in calls))
        calls.clear()
        proc = mock.Mock()
        proc.poll.return_value = None
        mgr._proc, mgr._port = proc, 50052
        with mock.patch.object(mesh_node, "_tcp_port_open", side_effect=fake_probe):
            self.assertTrue(mgr.status()["active"])
        self.assertEqual(calls, [])
        proc.poll.return_value = 1
        mgr.status()
        self.assertIsNone(mgr._proc)

    def test_probe_local_llama_server_dedups_tailnet_bind_host(self):
        seen = []

        def fake_hp(host, port, *, managed, timeout_s):
            seen.append(host)
            return None if host == "100.64.0.1" else {"port": int(port), "status": "online", "managed": managed}

        with mock.patch.object(mesh_node, "_probe_local_llama_server_on_host", side_effect=fake_hp):
            info = mesh_node._probe_local_llama_server(8080, hosts=("100.64.0.1", "100.64.0.1", "127.0.0.1"))
        self.assertEqual((seen, info["port"]), (["100.64.0.1", "127.0.0.1"], 8080))

    def test_stop_model_kills_process_group_children(self):
        with tempfile.TemporaryDirectory() as tmp:
            child_f, grand_f = Path(tmp) / "child.pid", Path(tmp) / "grand.pid"
            proc = subprocess.Popen(["sh", "-c", f"sleep 300 & echo $! > {child_f}; sleep 300 & echo $! > {grand_f}; wait"], start_new_session=True)
            self.addCleanup(proc.wait)
            dl = time.monotonic() + 3.0
            while time.monotonic() < dl and not (child_f.is_file() and grand_f.is_file()):
                time.sleep(0.02)
            cpid, gpid = int(child_f.read_text().strip()), int(grand_f.read_text().strip())
            mgr = mesh_node.NodeModelManager([Path(tmp)])
            mgr._procs[7777] = {"proc": proc, "model": "x", "alias": "x", "started_at": time.time()}
            self.assertEqual(mgr.stop_model(port=7777)["stopped"][0]["pid"], proc.pid)

            def gone(pid):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    return True
                except PermissionError:
                    return False
                return False

            dl = time.monotonic() + 5.0
            while time.monotonic() < dl and not (gone(cpid) and gone(gpid)):
                time.sleep(0.05)
            self.assertTrue(gone(cpid), "spawned child survived stop_model")
            self.assertTrue(gone(gpid), "spawned grandchild survived stop_model")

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
        sticky = {"node_name": "Beacon", "role_mode": "auto", "allow_control": True, "control_token": "tok", "serve_ports": [8080], "rpc_port": 50052}

        class _FakeServer:
            def __init__(self, *args, **kwargs):
                self.server_address = ("127.0.0.1", 7331)

            def serve_forever(self, *args, **kwargs):
                return

            def server_close(self):
                return

        for flag in (False, True):
            captured.clear()
            with mock.patch.object(mesh_node, "load_node_config", return_value=dict(sticky)), \
                    mock.patch.object(mesh_node, "save_node_config", side_effect=lambda cfg, **kw: captured.update(cfg)), \
                    mock.patch.object(mesh_node, "SandruneNodeServer", _FakeServer):
                mesh_node.serve_node(host="127.0.0.1", port=7331, allow_control=flag, advertise_mdns=False)
            self.assertIs(captured["allow_control"], flag)
            self.assertEqual(captured.get("control_token"), "tok")

    def test_node_beacon_post_origin_fetch_and_content_type_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            token = "sr_ctrl_beacon_guard_tok"
            cfg = {"node_name": "Beacon", "role_mode": "auto", "allow_control": True, "control_token": token, "serve_ports": [8080], "rpc_port": 50052}
            with mock.patch.object(mesh_node, "save_node_config"), \
                    mock.patch.object(mesh_node, "_scan_models_sanitized", return_value=([], 16.0)), \
                    mock.patch.object(mesh_node, "_probe_mem_info", return_value=(32.0, 24.0, 20.0)), \
                    mock.patch.object(mesh_node, "_probe_gpu_summary", return_value=("Apple M1", "vulkan", False, 68.3)), \
                    mock.patch.object(mesh_node, "_probe_thermal_c", return_value=None), \
                    mock.patch.object(mesh_node, "_probe_vram_info", return_value=(None, None)):
                _, httpd = _start_beacon(self, Path(tmp), cfg)
                port = httpd.server_port
                base_h = {"Content-Type": "application/json", "Authorization": "Bearer " + token}
                for hdrs, expected in (
                    (base_h, (200, "client-only")),
                    ({**base_h, "Origin": "http://evil.example"}, (403, "forbidden_origin")),
                    ({**base_h, "Sec-Fetch-Site": "cross-site"}, (403, "forbidden_cross_site")),
                    ({"Content-Type": "text/plain", "Authorization": "Bearer " + token}, (415, "unsupported_media_type")),
                ):
                    st, payload, _ = _http_req(port, "POST", "/v1/node/role", body={"role_mode": "client-only"}, headers=hdrs)
                    self.assertEqual(st, expected[0])
                    self.assertEqual(payload.get("role_mode" if st == 200 else "error"), expected[1])


class TestMeshRouterAdvanced(unittest.TestCase):
    def test_stale_pooled_fin_retries_once_without_tripping_breaker(self):
        srv = _start_http(self, _sse_handler("OkPool"))
        dead = http.client.HTTPConnection("127.0.0.1", _ts.pick_free_port(), timeout=0.5)
        self.addCleanup(dead.close)
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        node = _node("peer-eeeeeeeeeeee", "OkPool", port=srv.server_port)
        real_acquire, real_open = router.pool.acquire_ex, mesh.open_connection_for_pinned
        calls = {"acquire": 0, "open": 0}

        def flaky_acquire(pinned_arg, timeout_s=30.0):
            calls["acquire"] += 1
            return (dead, True) if calls["acquire"] == 1 else real_acquire(pinned_arg, timeout_s=timeout_s)

        def counting_open(pinned_arg, *args, **kwargs):
            calls["open"] += 1
            return real_open(pinned_arg, *args, **kwargs)

        with mock.patch.object(router.pool, "acquire_ex", side_effect=flaky_acquire), \
                mock.patch.object(mesh, "open_connection_for_pinned", side_effect=counting_open), \
                mock.patch.object(router, "record_failure", wraps=router.record_failure) as rec_fail:
            res = router.stream_chat_routed(nodes=[node], body={"model": "qwen-test", "messages": [{"role": "user", "content": "pool retry"}]}, route="auto")
        self.assertEqual((res["ok"], res["node"], calls["acquire"], calls["open"], rec_fail.call_count), (True, "OkPool", 1, 1, 0))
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

        srv_a = _start_http(self, _503NoLength)
        srv_b = _start_http(self, _sse_handler("OkB"))
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        nodes = [
            _node("peer-aaaaaaaaaaaa", "FlakyA", port=srv_a.server_port),
            _node("peer-bbbbbbbbbbbb", "OkB", port=srv_b.server_port, is_local=False, transport="lan", source="saved", link_mode="direct"),
        ]
        t0 = time.monotonic()
        res = router.stream_chat_routed(nodes=nodes, body={"model": "qwen-test", "messages": [{"role": "user", "content": "fast failover"}]}, route="auto")
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual((res["ok"], res["node"], res["failover"]), (True, "OkB", "FlakyA->OkB"))
        self.assertIn("peer-aaaaaaaaaaaa", router.control_state()["circuit_breakers"])

    def test_streaming_empty_fleet_returns_503_json(self):
        _, r_srv = _start_router(self, auth_token=None)
        with mock.patch.object(r_srv, "get_topology", return_value={"nodes": []}):
            for stream_flag in (True, False):
                st, payload, hdrs = _http_req(r_srv.server_port, "POST", "/v1/chat/completions",
                                              body={"model": "m", "stream": stream_flag, "messages": [{"role": "user", "content": "x"}]})
                self.assertEqual(st, 503)
                self.assertIn("application/json", hdrs.get("content-type", ""))
                self.assertIn("no healthy serving mesh nodes", payload.get("error", ""))

    def test_auto_model_prefix_affinity_on_turn_two(self):
        srv_b = _start_http(self, _sse_handler("PB"))
        srv_c = _start_http(self, _sse_handler("PC"))
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        nb = _node("peer-bbbbbbbbbbbb", "PB", port=srv_b.server_port, is_local=False, transport="lan", source="saved", link_mode="direct")
        nc = _node("peer-cccccccccccc", "PC", port=srv_c.server_port)
        msgs = [{"role": "system", "content": "You are a deterministic mesh test harness."}, {"role": "user", "content": "affinity turn one"}]
        self.assertEqual(router.stream_chat_routed(nodes=[nb], body={"model": "auto", "messages": msgs}, route="auto")["node"], "PB")
        self.assertEqual(router.lookup_prefix_node(mesh_router.compute_prefix_hash(msgs), "auto"), "peer-bbbbbbbbbbbb")
        self.assertEqual(router.stream_chat_routed(nodes=[nc, nb], body={"model": "auto", "messages": msgs}, route="auto")["node"], "PB")

    def test_backward_wall_clock_does_not_extend_open_circuit(self):
        router = mesh_router.MeshRouter(circuit_base_ttl_s=30.0)
        self.addCleanup(router.close)
        router.record_failure("peer-ffffffffffff", "boom")
        first = router.control_state()["circuit_breakers"]["peer-ffffffffffff"]
        self.assertTrue(20.0 < first["remaining_s"] <= 30.0)
        with mock.patch.object(mesh_router.time, "time", return_value=time.time() - 3600):
            second = router.control_state()["circuit_breakers"]["peer-ffffffffffff"]
        self.assertEqual(second["until"], first["until"])
        self.assertLessEqual(second["remaining_s"], first["remaining_s"])
        router.record_failure("peer-ffffffffffff", "boom")
        third = router.control_state()["circuit_breakers"]["peer-ffffffffffff"]
        self.assertTrue(first["remaining_s"] < third["remaining_s"] <= 60.0)
        for _ in range(5):
            router.record_failure("peer-ffffffffffff", "boom")
        self.assertLessEqual(router.control_state()["circuit_breakers"]["peer-ffffffffffff"]["remaining_s"], 120.0)

    def test_sse_subscriber_cap_returns_503_before_headers(self):
        router, r_srv = _start_router(self, auth_token=None)
        subs = [router.hub.subscribe() for _ in range(mesh_router.MAX_SSE_SUBSCRIBERS)]
        try:
            with self.assertRaises(RuntimeError):
                router.hub.subscribe()
            st, payload, hdrs = _http_req(r_srv.server_port, "GET", "/v1/mesh/stream")
            self.assertEqual((st, payload.get("error")), (503, "too_many_sse_subscribers"))
            self.assertIn("application/json", hdrs.get("content-type", ""))
        finally:
            for sub in subs:
                router.hub.unsubscribe(sub)

    def test_drain_persists_across_standby_serving_via_node_id(self):
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        kw = dict(host="100.64.0.9", is_local=False, transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct", active_model="m")
        standby = _node("peer-111111111111", "Flip", role="standby", **kw)
        serving = _node("peer-111111111111", "Flip", role="serving", **kw)
        serving_new_id = dict(serving, id="peer-222222222222")
        self.assertIsNotNone(router.score_candidate(serving))
        res = router.apply_control({"action": "drain", "node_id": "peer-111111111111", "disabled": True})
        self.assertEqual(res["control"]["disabled_nodes"], ["peer-111111111111"])
        for n in (standby, serving, serving_new_id):
            self.assertIsNone(router.score_candidate(n))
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
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            finally:
                router.close()
            loaded = mesh_router.MeshRouter(control_state_path=path)
            try:
                st = loaded.control_state()
                self.assertEqual(st["disabled_nodes"], ["peer-333333333333"])
                self.assertEqual(st["route_overrides"].get("default"), "peer-444444444444")
            finally:
                loaded.close()


class _ReasoningFinishUpstream(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    last_body: dict = {}

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path.split("?", 1)[0] == "/v1/messages":
            err = b'{"type":"error","error":{"type":"not_found_error","message":"not found"}}'
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        try:
            type(self).last_body = json.loads(raw.decode("utf-8"))
        except ValueError:
            type(self).last_body = {}
        frames = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "pondering "}}]},
            {"choices": [{"index": 0, "delta": {"reasoning_content": "the mesh"}}]},
            {"choices": [{"index": 0, "delta": {"content": "HI!"}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}], "usage": {"prompt_tokens": 21, "completion_tokens": 64}},
        ]
        payload = b"".join(b"data: " + json.dumps(f).encode("ascii") + b"\n\n" for f in frames) + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _cnode(port: int, nid: str = "peer-aaaaaaaaaaaa", name: str = "NodeA") -> dict:
    return _node(nid, name, port=port, transport="loopback", source="saved",
                 models=["cascade-3-30b-a3b"], active_model="cascade-3-30b-a3b")


class TestMeshRouterAnthropicAndProbeResilience(unittest.TestCase):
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
        up = _start_http(self, _ReasoningFinishUpstream)
        _, srv = _start_router(self, auth_token=None)
        topo = _topo([_cnode(up.server_port)], tailscale={"available": False})
        with mock.patch.object(srv, "get_topology", return_value=topo):
            st, payload, hdrs = _http_req(srv.server_port, "POST", "/v1/messages", headers={"anthropic-version": "2023-06-01"}, body={
                "model": "cascade-3-30b-a3b", "max_tokens": 64, "system": "You are terse.",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Say HI"}]}],
                "thinking": {"type": "enabled", "budget_tokens": 32}, "output_config": {"effort": "low"},
            })
            self.assertEqual(st, 200)
            self.assertIn("application/json", hdrs.get("content-type", ""))
            self.assertEqual((hdrs.get("anthropic-version"), hdrs.get("x-sandrune-node")), ("2023-06-01", "NodeA"))
            self.assertEqual((payload["type"], payload["role"], payload["model"], payload["stop_reason"], payload["stop_sequence"]),
                             ("message", "assistant", "cascade-3-30b-a3b", "max_tokens", None))
            self.assertEqual(payload["content"], [{"type": "thinking", "thinking": "pondering the mesh"}, {"type": "text", "text": "HI!"}])
            self.assertEqual(payload["usage"], {"input_tokens": 21, "output_tokens": 64})
            self.assertTrue(str(payload["id"]).startswith("msg_"))
            ub = _ReasoningFinishUpstream.last_body
            self.assertEqual(ub.get("messages"), [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Say HI"}])
            self.assertEqual((ub.get("max_tokens"), ub.get("thinking"), ub.get("thinking_budget_tokens"), ub.get("reasoning_budget_tokens"), ub.get("reasoning_effort")),
                             (64, {"type": "enabled", "budget_tokens": 32}, 32, 32, "low"))
            self.assertEqual((ub.get("stream_options"), ub.get("stream")), ({"include_usage": True}, True))

            st2, _, _ = _http_req(srv.server_port, "POST", "/v1/messages", body={
                "model": "cascade-3-30b-a3b", "max_tokens": 32,
                "messages": [{"role": "user", "content": "Say HI"}], "thinking": {"type": "disabled"},
            })
            self.assertEqual(st2, 200)
            ud = _ReasoningFinishUpstream.last_body
            self.assertEqual((ud.get("thinking_budget_tokens"), ud.get("reasoning_budget_tokens"), ud.get("stream_options")), (0, 0, {"include_usage": True}))
            self.assertIs((ud.get("chat_template_kwargs") or {}).get("enable_thinking"), False)

            for bad_body in ({"model": "m", "messages": [{"role": "user", "content": "x"}]}, {"model": "m", "max_tokens": 8, "messages": []}):
                st_b, err, _ = _http_req(srv.server_port, "POST", "/v1/messages", body=bad_body)
                self.assertEqual((st_b, err["type"], err["error"]["type"]), (400, "error", "invalid_request_error"))

    def test_anthropic_messages_stream_emits_content_block_events(self) -> None:
        up = _start_http(self, _ReasoningFinishUpstream)
        _, srv = _start_router(self, auth_token=None)
        topo = _topo([_cnode(up.server_port)], tailscale={"available": False})
        with mock.patch.object(srv, "get_topology", return_value=topo):
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            self.addCleanup(conn.close)
            conn.request("POST", "/v1/messages", body=json.dumps({
                "model": "cascade-3-30b-a3b", "max_tokens": 64, "stream": True,
                "messages": [{"role": "user", "content": "Say HI"}],
            }), headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.getheader("Content-Type", ""))
            events = self._read_sse(resp)
        self.assertEqual([n for n, _ in events], [
            "message_start", "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
            "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop",
        ])
        msg = events[0][1]["message"]
        self.assertEqual((msg["type"], msg["role"], msg["stop_reason"]), ("message", "assistant", None))
        self.assertEqual([p["index"] for n, p in events if n == "content_block_start" and p["content_block"]["type"] == "thinking"], [0])
        self.assertEqual([p["index"] for n, p in events if n == "content_block_start" and p["content_block"]["type"] == "text"], [1])
        self.assertEqual("".join(p["delta"]["thinking"] for n, p in events if n == "content_block_delta" and p["delta"]["type"] == "thinking_delta"), "pondering the mesh")
        self.assertEqual("".join(p["delta"]["text"] for n, p in events if n == "content_block_delta" and p["delta"]["type"] == "text_delta"), "HI!")
        self.assertEqual([p["index"] for n, p in events if n == "content_block_stop"], [0, 1])
        deltas = [p for n, p in events if n == "message_delta"]
        self.assertEqual((len(deltas), deltas[0]["delta"]["stop_reason"], deltas[0]["usage"]), (1, "max_tokens", {"input_tokens": 21, "output_tokens": 64}))

    def test_chat_completions_preserves_reasoning_content_and_finish_reason(self) -> None:
        up = _start_http(self, _ReasoningFinishUpstream)
        _, srv = _start_router(self, auth_token=None)
        with mock.patch.object(srv, "get_topology", return_value=_topo([_cnode(up.server_port)], tailscale={"available": False})):
            st, payload, _ = _http_req(srv.server_port, "POST", "/v1/chat/completions", body={"model": "cascade-3-30b-a3b", "stream": False, "max_tokens": 64, "messages": [{"role": "user", "content": "Say HI"}]})
        ch = payload["choices"][0]
        self.assertEqual((st, ch["finish_reason"], ch["message"]["content"], ch["message"]["reasoning_content"], ch["message"]["role"], payload["usage"]["completion_tokens"]),
                         (200, "length", "HI!", "pondering the mesh", "assistant", 64))

    def test_transient_probe_flap_retries_then_serves_last_known_good(self) -> None:
        up = _start_http(self, _ReasoningFinishUpstream)
        _, srv = _start_router(self, auth_token=None)
        healthy = _topo([_cnode(up.server_port)], tailscale={"available": False})
        phase = {"calls": 0}

        def _flappy() -> dict:
            phase["calls"] += 1
            return dict(healthy) if phase["calls"] == 1 else dict(_EMPTY_TOPO)

        body = {"model": "cascade-3-30b-a3b", "stream": False, "max_tokens": 64, "messages": [{"role": "user", "content": "Say HI"}]}
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", side_effect=_flappy):
            st1, p1, _ = _http_req(srv.server_port, "POST", "/v1/chat/completions", body=body)
            self.assertEqual((st1, p1["choices"][0]["message"]["content"], phase["calls"]), (200, "HI!", 1))
            srv._topology_cache_at = 0.0
            st2, p2, _ = _http_req(srv.server_port, "POST", "/v1/chat/completions", body=body)
            self.assertEqual((st2, p2["choices"][0]["message"]["content"], phase["calls"]), (200, "HI!", 3))
            srv._topology_cache_at = 0.0
            srv._topology_last_good_at = time.monotonic() - (mesh_router.LAST_GOOD_TOPO_TTL_S + 1.0)
            st3, p3, _ = _http_req(srv.server_port, "POST", "/v1/chat/completions", body=body)
            self.assertEqual((st3, phase["calls"]), (503, 4))
            self.assertIn("no healthy serving mesh nodes", p3.get("error", ""))
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=dict(healthy)):
            srv.get_topology(refresh=True)
        self.assertIsNotNone(srv._topology_last_good)
        srv.invalidate_topology()
        self.assertIsNone(srv._topology_last_good)


def _make_native_messages_handler(native_status: int = 200):
    class _NativeAnthropicUpstream(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        status_to_use = native_status
        messages_calls = 0
        oai_calls = 0
        last_messages_body = None
        last_messages_headers: dict = {}
        last_oai_body = None
        last_sse_payload = b""

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send(self, code: int, payload: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            for k, v in (extra or {}).items():
                if v:
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()

        def do_POST(self) -> None:
            cls = type(self)
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            path = self.path.split("?", 1)[0]
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            try:
                req_obj = json.loads(raw.decode("utf-8"))
            except ValueError:
                req_obj = {}
            if path == "/v1/messages":
                cls.messages_calls += 1
                cls.last_messages_headers, cls.last_messages_body = dict(hdrs), req_obj
                resp_extra = {"anthropic-version": hdrs.get("anthropic-version", "2023-06-01"), "anthropic-beta": hdrs.get("anthropic-beta", "")}
                if cls.status_to_use in (400, 404, 405, 500):
                    err = json.dumps({"type": "error", "error": {"type": "upstream_error", "message": f"status {cls.status_to_use}"}}).encode("utf-8")
                    self._send(cls.status_to_use, err, "application/json", extra={"anthropic-version": resp_extra["anthropic-version"]})
                    return
                model = str(req_obj.get("model") or "m")
                if bool(req_obj.get("stream", False)):
                    frames = [
                        ("message_start", {"type": "message_start", "message": {"id": "msg_up_1", "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 17, "output_tokens": 0, "cache_read_input_tokens": 11}}}),
                        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
                        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "pondering"}}),
                        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                        ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}}),
                        ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"q":'}}),
                        ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '"x"}'}}),
                        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
                        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 9, "cache_read_input_tokens": 11}}),
                        ("message_stop", {"type": "message_stop"}),
                    ]
                    cls.last_sse_payload = b"".join(f"event: {n}\ndata: {json.dumps(d, ensure_ascii=True)}\n\n".encode("utf-8") for n, d in frames)
                    self._send(200, cls.last_sse_payload, "text/event-stream", extra=resp_extra)
                    return
                out = json.dumps({
                    "id": "msg_up_1", "type": "message", "role": "assistant", "model": model,
                    "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "using tool"}, {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}}],
                    "stop_reason": "tool_use", "stop_sequence": None,
                    "usage": {"input_tokens": 23, "output_tokens": 7, "cache_read_input_tokens": 13},
                }, ensure_ascii=True).encode("utf-8")
                self._send(200, out, "application/json", extra=resp_extra)
                return
            if path == "/v1/chat/completions":
                cls.oai_calls += 1
                cls.last_oai_body = req_obj
                ev = {"choices": [{"index": 0, "delta": {"content": "translated fallback"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 1}}}
                self._send(200, b"data: " + json.dumps(ev).encode("utf-8") + b"\n\ndata: [DONE]\n\n", "text/event-stream")
                return
            self._send(404, b'{"error":"not_found"}', "application/json")

    return _NativeAnthropicUpstream


class TestMeshRouterNativeAnthropicMessagesPassthrough(unittest.TestCase):
    def _up(self, status: int = 200):
        handler = _make_native_messages_handler(status)
        return _start_http(self, handler), handler

    def test_native_messages_non_stream_passthrough_preserves_anthropic_fields(self) -> None:
        up, handler = self._up(200)
        router, srv = _start_router(self, auth_token=None)
        node = _cnode(up.server_port, "peer-a1b2c3d4e5f6", "NativeNode")
        req = {
            "model": "cascade-3-30b-a3b", "max_tokens": 128,
            "system": [{"type": "text", "text": "You are terse."}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Use the tool"}]},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm", "signature": "sig"}, {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}]},
            ],
            "tools": [{"name": "lookup", "description": "Lookup a value", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}],
            "thinking": {"type": "enabled", "budget_tokens": 64}, "output_config": {"effort": "low"},
            "chat_template_kwargs": {"enable_thinking": True}, "extra_params": {"custom": "kept"},
            "temperature": 0.2, "top_p": 0.9, "stream": False,
        }
        ah = {"anthropic-version": "2023-06-01", "anthropic-beta": "interleaved-thinking-2025-05-14"}
        with mock.patch.object(srv, "get_topology", return_value=_topo([node], tailscale={"available": False})):
            st, payload, hdrs = _http_req(srv.server_port, "POST", "/v1/messages", body=req, headers=ah)
        self.assertEqual(st, 200)
        self.assertIn("application/json", hdrs.get("content-type", ""))
        self.assertEqual((hdrs.get("anthropic-version"), hdrs.get("anthropic-beta"), hdrs.get("x-sandrune-node")),
                         ("2023-06-01", "interleaved-thinking-2025-05-14", "NativeNode"))
        self.assertEqual((payload["type"], payload["role"], [b["type"] for b in payload["content"]], payload["content"][2]["input"]),
                         ("message", "assistant", ["thinking", "text", "tool_use"], {"q": "x"}))
        self.assertEqual((payload["usage"]["cache_read_input_tokens"], payload["usage"]["input_tokens"], payload["usage"]["output_tokens"]), (13, 23, 7))
        self.assertEqual((handler.messages_calls, handler.oai_calls, handler.last_messages_body), (1, 0, req))
        self.assertEqual((handler.last_messages_headers.get("anthropic-version"), handler.last_messages_headers.get("anthropic-beta")),
                         ("2023-06-01", "interleaved-thinking-2025-05-14"))
        expected_hash = mesh_router.compute_prefix_hash(req["messages"], system=req["system"], tools=req["tools"])
        self.assertEqual(router.lookup_prefix_node(expected_hash, req["model"]), node["id"])
        self.assertNotEqual(expected_hash, mesh_router.compute_prefix_hash(req["messages"], system=req["system"], tools=[{"name": "other", "input_schema": {"type": "object"}}]))
        self.assertNotEqual(expected_hash, mesh_router.compute_prefix_hash(req["messages"], tools=req["tools"]))

    def test_native_messages_streaming_sse_passthrough_preserves_deltas_and_cache_usage(self) -> None:
        up, handler = self._up(200)
        _, srv = _start_router(self, auth_token=None)
        node = _cnode(up.server_port, "peer-a1b2c3d4e5f6", "NativeNode")
        req = {
            "model": "cascade-3-30b-a3b", "max_tokens": 128, "stream": True, "system": "You are terse.",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Use the tool"}]}],
            "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
            "thinking": {"type": "enabled", "budget_tokens": 64}, "output_config": {"effort": "low"},
            "temperature": 0.1, "top_p": 0.8,
        }
        with mock.patch.object(srv, "get_topology", return_value=_topo([node], tailscale={"available": False})):
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            self.addCleanup(conn.close)
            conn.request("POST", "/v1/messages", body=json.dumps(req), headers={
                "Content-Type": "application/json", "anthropic-version": "2023-06-01",
                "anthropic-beta": "interleaved-thinking-2025-05-14",
            })
            resp = conn.getresponse()
            raw = resp.read()
        self.assertEqual(resp.status, 200)
        self.assertIn("text/event-stream", resp.getheader("Content-Type", ""))
        self.assertEqual((resp.getheader("anthropic-version"), resp.getheader("anthropic-beta"), resp.getheader("X-Sandrune-Node")),
                         ("2023-06-01", "interleaved-thinking-2025-05-14", "NativeNode"))
        self.assertEqual(raw, handler.last_sse_payload)
        parsed = []
        for frame in [f for f in raw.decode("utf-8").split("\n\n") if f.strip()]:
            lines = dict(ln.split(": ", 1) for ln in frame.splitlines() if ": " in ln)
            parsed.append((lines.get("event", "").strip(), json.loads(lines.get("data", "{}").strip())))
        self.assertEqual((parsed[0][0], parsed[-1][0], parsed[0][1]["message"]["usage"]["cache_read_input_tokens"]), ("message_start", "message_stop", 11))
        self.assertEqual([p["delta"]["thinking"] for n, p in parsed if n == "content_block_delta" and p["delta"]["type"] == "thinking_delta"], ["pondering"])
        tool_starts = [p["content_block"] for n, p in parsed if n == "content_block_start" and p["content_block"]["type"] == "tool_use"]
        self.assertEqual((len(tool_starts), tool_starts[0]["name"], tool_starts[0]["id"]), (1, "lookup", "toolu_1"))
        self.assertEqual("".join(p["delta"]["partial_json"] for n, p in parsed if n == "content_block_delta" and p["delta"]["type"] == "input_json_delta"), '{"q":"x"}')
        msg_deltas = [p for n, p in parsed if n == "message_delta"]
        self.assertEqual((len(msg_deltas), msg_deltas[0]["delta"]["stop_reason"], msg_deltas[0]["usage"]["cache_read_input_tokens"], msg_deltas[0]["usage"]["output_tokens"]), (1, "tool_use", 11, 9))
        self.assertEqual((handler.messages_calls, handler.oai_calls, handler.last_messages_body), (1, 0, req))
        self.assertEqual((handler.last_messages_headers.get("anthropic-version"), handler.last_messages_headers.get("anthropic-beta")),
                         ("2023-06-01", "interleaved-thinking-2025-05-14"))

    def test_native_messages_404_405_fallback_but_400_500_do_not_fall_back(self) -> None:
        for status, expect_fb in ((404, True), (405, True), (400, False), (500, False)):
            with self.subTest(status=status):
                up, handler = self._up(status)
                _, srv = _start_router(self, auth_token=None)
                node = _cnode(up.server_port, "peer-a1b2c3d4e5f6", "NativeNode")
                with mock.patch.object(srv, "get_topology", return_value=_topo([node], tailscale={"available": False})):
                    st, payload, _ = _http_req(srv.server_port, "POST", "/v1/messages", headers={"anthropic-version": "2023-06-01"},
                                               body={"model": "cascade-3-30b-a3b", "max_tokens": 32, "messages": [{"role": "user", "content": "hello fallback" if expect_fb else "real error"}]})
                if expect_fb:
                    self.assertEqual((st, payload["type"], payload["role"], payload["content"]), (200, "message", "assistant", [{"type": "text", "text": "translated fallback"}]))
                    self.assertEqual((handler.messages_calls, handler.oai_calls), (1, 1))
                    self.assertEqual(handler.last_oai_body.get("messages"), [{"role": "user", "content": "hello fallback"}])
                    self.assertIs(handler.last_oai_body.get("stream"), True)
                else:
                    self.assertEqual((st, payload["error"]["message"], handler.messages_calls, handler.oai_calls), (status, f"status {status}", 1, 0))

    def test_inference_body_cap_4mib_and_control_body_cap_512kib(self) -> None:
        _, srv = _start_router(self, auth_token=None)
        for path, limit in (
            ("/v1/messages", mesh_router.MAX_INFERENCE_BODY_BYTES + 1),
            ("/v1/chat/completions", mesh_router.MAX_INFERENCE_BODY_BYTES + 1),
            ("/v1/mesh/control", mesh_router.MAX_CONTROL_BODY_BYTES + 1),
        ):
            c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            try:
                c.putrequest("POST", path)
                c.putheader("Content-Type", "application/json")
                c.putheader("Content-Length", str(limit))
                c.endheaders()
                resp = c.getresponse()
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual((resp.status, payload.get("error")), (400, "invalid_body_size"))
            finally:
                c.close()
        pad = "x" * (600 * 1024)
        with mock.patch.object(srv, "get_topology", return_value={"nodes": []}):
            for path, body in (
                ("/v1/messages", {"model": "cascade-3-30b-a3b", "max_tokens": 8, "messages": [{"role": "user", "content": pad}]}),
                ("/v1/chat/completions", {"model": "cascade-3-30b-a3b", "messages": [{"role": "user", "content": pad}]}),
            ):
                st, payload, _ = _http_req(srv.server_port, "POST", path, body=body)
                self.assertEqual(st, 503)
                self.assertNotEqual(payload.get("error"), "invalid_body_size")


class TestUIServerMeshHardening(unittest.TestCase):
    class _RecGate(mesh_router.PriorityGate):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.acquires = self.releases = 0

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
            self.successes: list = []
            self.failures: list = []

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

    def test_chat_stream_uses_router_pool_and_gate(self):
        srv = _start_http(self, _sse_handler("OkC"))
        with tempfile.TemporaryDirectory() as td:
            httpd = _start_ui(self, td)
            fake_router = self._FakeRouter()
            self.addCleanup(fake_router.close)
            self.addCleanup(fake_router.pool.close_all)
            with mock.patch.object(httpd.provider, "get_mesh_topology", return_value=_topo([_node("peer-ok", "OkC", port=srv.server_port)])), \
                    mock.patch.object(httpd.provider, "get_router", return_value=fake_router):
                st, text, _ = _http_req(httpd.server_port, "POST", "/api/chat/stream", body={"peer_id": "__auto__", "route": "auto", "model": "qwen-test", "prompt": "gate me"})
            self.assertEqual(st, 200)
            self.assertIn("hi from OkC", text)
            self.assertGreaterEqual(fake_router.pool.acquires, 1)
            self.assertEqual((fake_router.gate.acquires, fake_router.gate.releases, fake_router.failures, fake_router.successes[0][0], fake_router.hub.recent_calls[0]["status"]),
                             (1, 1, [], "peer-ok", 200))

    def test_chat_stream_rejects_untrusted_lan_mdns_on_plain_auto(self):
        h_cls = _sse_handler("LanMdns", count_posts=True)
        srv_mdns = _start_http(self, h_cls)
        with tempfile.TemporaryDirectory() as td:
            httpd = _start_ui(self, td)
            topo = _topo([_node("peer-dddddddddd", "LanMdns", port=srv_mdns.server_port, is_local=False, transport="lan", source="mdns", tailnet_verified=False, link_mode="direct")])
            with mock.patch.object(httpd.provider, "get_mesh_topology", return_value=topo):
                st, payload, _ = _http_req(httpd.server_port, "POST", "/api/chat/stream", body={"peer_id": "__auto__", "route": "auto", "model": "qwen-test", "prompt": "hi"})
            self.assertEqual((st, h_cls.posts), (400, 0))
            self.assertIn("trusted", payload.get("detail", ""))

    def test_chat_stream_skips_quarantined_token_candidate(self):
        hx = _sse_handler("QuarantinedSrv", count_posts=True)
        srv_x = _start_http(self, hx)
        srv_y = _start_http(self, _sse_handler("OkY"))
        with tempfile.TemporaryDirectory() as td:
            httpd = _start_ui(self, td)
            ui_nmesh = ui_server._load_mesh_module()
            saved = [{"id": mesh.make_peer_id("127.0.0.1", srv_x.server_port), "host": "127.0.0.1", "scheme": "https", "token": "sr_quarantined", "port": srv_x.server_port}]
            topo = _topo([
                _node("peer-xxxx", "Quarantined", port=srv_x.server_port),
                _node("peer-yyyy", "OkY", port=srv_y.server_port, is_local=False, transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct"),
            ])
            with mock.patch.object(httpd.provider, "get_mesh_topology", return_value=topo), \
                    mock.patch.object(ui_nmesh, "load_saved_peers", return_value=saved):
                st, text, _ = _http_req(httpd.server_port, "POST", "/api/chat/stream", body={"peer_id": "__auto__", "route": "auto", "model": "qwen-test", "prompt": "hi"})
            self.assertEqual((st, hx.posts), (200, 0))
            self.assertIn("hi from OkY", text)

    def test_placements_rejects_pathlike_model(self):
        with tempfile.TemporaryDirectory() as td:
            httpd = _start_ui(self, td)
            with mock.patch.object(httpd.provider, "get_models", return_value={"models": []}), \
                    mock.patch.object(httpd.provider, "get_mesh_topology", return_value={"nodes": []}):
                st, payload, _ = _http_req(httpd.server_port, "GET", "/api/mesh/placements?model=" + urllib.parse.quote("/etc/hosts"))
            self.assertEqual(st, 400)
            self.assertIn("weights_gib", payload.get("error", ""))

    def test_standby_saved_control_token_default_beacon_port(self):
        bridge = ui_server._load_mesh_bridge_module()
        pinned = mesh.resolve_and_pin_mesh_host("127.0.0.1", mesh.MESH_NODE_DEFAULT_PORT)
        node = _node(host="127.0.0.1", port=8080, is_local=False, role="standby")
        with mock.patch.object(mesh, "load_saved_peers", return_value=[{"id": pinned["id"], "host": "127.0.0.1", "scheme": "http", "port": 7331, "control_token": "sr_tok_7331"}]):
            self.assertEqual(bridge.resolve_control_token_for_node(node, pinned, mesh, None), ("sr_tok_7331", False, None))
        with mock.patch.object(mesh, "load_saved_peers", return_value=[{"id": pinned["id"], "host": "127.0.0.1", "scheme": "http", "port": 7331, "pinned_ip": "10.9.9.9", "control_token": "sr_tok_bad"}]):
            self.assertEqual(bridge.resolve_control_token_for_node(node, pinned, mesh, None), (None, True, "token_quarantined"))

    def test_login_throttle_returns_403_never_429(self):
        with tempfile.TemporaryDirectory() as td:
            httpd = _start_ui(self, td, allow_tailnet=True, auth_token="sr_ui_test_token")
            statuses = [_http_req(httpd.server_port, "POST", "/api/auth/login", body={"token": f"wrong-{i}"})[0] for i in range(12)]
            self.assertNotIn(429, statuses)
            self.assertEqual(statuses[:10], [401] * 10)
            self.assertTrue(all(s == 403 for s in statuses[10:]), statuses)

    def test_ui_sse_cap_returns_503(self):
        with tempfile.TemporaryDirectory() as td:
            httpd = _start_ui(self, td)
            router = httpd.provider.get_router()
            self.addCleanup(router.close)
            subs = [router.hub.subscribe() for _ in range(mesh_router.MAX_SSE_SUBSCRIBERS)]
            try:
                st, payload, _ = _http_req(httpd.server_port, "GET", "/api/mesh/stream")
                self.assertEqual((st, payload.get("error")), (503, "too_many_sse_subscribers"))
            finally:
                for sub in subs:
                    router.hub.unsubscribe(sub)

    def test_tailnet_agent_paths_blocked_off_loopback(self):
        with tempfile.TemporaryDirectory() as td:
            httpd = _start_ui(self, td, allow_tailnet=True, auth_token="sr_ui_agent_tok")
            st, _, hdrs = _http_req(httpd.server_port, "POST", "/api/auth/login", body={"token": "sr_ui_agent_tok"})
            cookie = hdrs.get("set-cookie", "").split(";", 1)[0]
            self.assertEqual(st, 200)
            self.assertTrue(cookie.startswith("sr_ui_session="))
            with mock.patch.object(ui_server, "_is_loopback_peer", return_value=False):
                for extra in ({"auto_code": True}, {"allow_chat": True}, {"allow_mcp": True}):
                    st_e, payload, _ = _http_req(httpd.server_port, "POST", "/api/chat/stream", body={"prompt": "hi", **extra}, headers={"Cookie": cookie})
                    self.assertEqual((st_e, payload.get("error")), (403, "loopback_only"), (extra, payload))

    def test_max_turns_logs_status_200(self):
        class _CodeSSE(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                code = "```python\nprint(sr.mesh_topology(include_mdns=False, include_tailnet=False)['counts']['total'])\n```"
                out = b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": code}}]}).encode("utf-8") + b"\n\ndata: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = _start_http(self, _CodeSSE)
        with tempfile.TemporaryDirectory() as td:
            httpd = _start_ui(self, td)
            router = mesh_router.MeshRouter()
            self.addCleanup(router.close)
            cm_mesh = code_mode._mesh_module()
            with mock.patch.object(httpd.provider, "get_mesh_topology", return_value=_topo([_node("peer-ok", "CodeNode", port=srv.server_port)])), \
                    mock.patch.object(httpd.provider, "get_router", return_value=router), \
                    mock.patch.object(cm_mesh, "discover_mesh_topology", return_value={"nodes": [], "counts": {"total": 0}}):
                st, text, _ = _http_req(httpd.server_port, "POST", "/api/chat/stream", body={"peer_id": "__auto__", "route": "auto", "model": "qwen-test", "prompt": "write code", "auto_code": True, "max_turns": 1}, timeout=20)
            self.assertEqual(st, 200)
            self.assertIn('"error": "maximum turns reached"', text)
            self.assertIn('"done": true', text)
            self.assertEqual((router.hub.recent_calls[0]["status"], router.hub.recent_calls[0]["error"]), (200, ""))


class _JsonChatHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    label = "J"
    fail_mode = False
    posts = 0

    def log_message(self, format, *args):
        return

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        type(self).posts += 1
        if type(self).fail_mode:
            self.send_response(503)
            self.send_header("Content-Length", "4")
            self.end_headers()
            self.wfile.write(b"down")
            return
        out = json.dumps({"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "json from " + type(self).label}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class TestCodeModeSharedRouterPersistence(unittest.TestCase):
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
        self.assertIn("peer-cccccccccccc", r2.control_state()["circuit_breakers"])
        self.assertEqual(r2.lookup_prefix_node(ph, "auto"), "peer-aaaaaaaaaaaa")

    def test_execute_code_reuses_router_state_across_calls(self):
        hf = type("_FailJ", (_JsonChatHandler,), {"label": "JFail", "fail_mode": True, "posts": 0})
        ho = type("_OkJ", (_JsonChatHandler,), {"label": "JOk", "fail_mode": False, "posts": 0})
        srv_f, srv_o = _start_http(self, hf), _start_http(self, ho)
        topo = _topo([
            _node("peer-ffffffffffff", "JFail", port=srv_f.server_port, slots_total=0),
            _node("peer-oooooooooooo", "JOk", port=srv_o.server_port, is_local=False, transport="lan", source="saved", link_mode="direct", slots_total=0),
        ])
        cm_mesh = code_mode._mesh_module()
        with mock.patch.dict(os.environ, _ENV_CODE_MODE), \
                mock.patch.object(cm_mesh, "discover_mesh_topology", return_value=topo), \
                mock.patch.object(cm_mesh, "load_saved_peers", return_value=[]):
            rep1 = code_mode.execute_code("print(sr.chat('hi', peer_id='auto'))", allow_chat=True, timeout_s=20)
            rep2 = code_mode.execute_code("print(sr.chat('hi again', peer_id='auto'))", allow_chat=True, timeout_s=20)
        self.assertTrue(rep1["ok"] and rep2["ok"], (rep1, rep2))
        self.assertIn("json from JOk", rep1["stdout"])
        self.assertIn("json from JOk", rep2["stdout"])
        self.assertEqual(hf.posts, 1)
        self.assertIn("peer-ffffffffffff", code_mode._get_shared_mesh_router(mesh_router).control_state()["circuit_breakers"])

    def test_execute_code_mesh_split_pathlike_model_fails_closed(self):
        cm_mesh = code_mode._mesh_module()
        with mock.patch.dict(os.environ, _ENV_CODE_MODE), mock.patch.object(cm_mesh, "discover_mesh_topology", return_value={"nodes": []}):
            rep = code_mode.execute_code("print(sr.mesh_split(model='/etc/hosts'))", timeout_s=25)
        self.assertFalse(rep["ok"], rep)
        self.assertIn("weights_gib", str(rep.get("error")))


class TestTUIAndIndexMeshHardening(unittest.TestCase):
    def test_mesh_control_json_roundtrip_preserves_overrides_0600(self):
        tui = _load_tui()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh_control.json"
            path.write_text(json.dumps({"disabled_nodes": ["peer-old"], "route_overrides": {"default": "peer-aaaaaaaaaaaa"}, "circuit_breakers": {}}), encoding="utf-8")
            with mock.patch.object(tui, "_mesh_control_path", return_value=path):
                self.assertEqual(tui._load_mesh_control_disabled(), {"peer-old"})
                self.assertTrue(tui._save_mesh_control_disabled({"peer-new"}))
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual((saved["disabled_nodes"], saved["route_overrides"], stat.S_IMODE(path.stat().st_mode)),
                                 (["peer-new"], {"default": "peer-aaaaaaaaaaaa"}, 0o600))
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
            self.assertEqual(tui._sync_drain_remote("peer-aaaaaaaaaaaa", True), [])
        self.assertEqual({h for h, _p in attempted}, {"127.0.0.1"})

    def test_refresh_preserves_mesh_snapshot_in_both_loops(self):
        src = Path(_load_tui().__file__).read_text(encoding="utf-8")
        self.assertEqual(src.count("prev_mesh = snap.mesh"), 2)
        self.assertEqual(src.count('if view == "mesh" else prev_mesh'), 2)

    def test_every_draw_dashboard_call_passes_mesh_filter_and_drained_ids(self):
        src = Path(_load_tui().__file__).read_text(encoding="utf-8")
        calls = []
        for match in re.finditer(r"(?<!def )draw_dashboard\(", src):
            idx, depth = match.end(), 1
            while idx < len(src) and depth > 0:
                depth += (src[idx] == "(") - (src[idx] == ")")
                idx += 1
            calls.append(src[match.start():idx])
        # All call sites may route through a single paint() wrapper, so require >= 1 and verify every one.
        self.assertGreaterEqual(len(calls), 1)
        for call in calls:
            self.assertIn("mesh_filter=", call, call)
            self.assertIn("drained_ids=", call, call)

    def test_index_html_mesh_and_unlock_guards(self):
        src = (Path(ui_server.__file__).resolve().parent / "ui_assets" / "index.html").read_text(encoding="utf-8")
        for tok in ("state.uiAuthReq?uiUnlockView()", "sel.role_mode==='client-only'||sel.role==='client-only'", "typeof activeMeshPeer==='function'"):
            self.assertIn(tok, src)
        fn_start = src.index("function activeMeshPeer()")
        fn = src[fn_start:src.index("\nfunction ", fn_start + 1)]
        self.assertIn("id==='__auto__'", fn)
        self.assertIn("meshNodes()", fn)


class TestMeshSecurityContracts(unittest.TestCase):
    def test_split_rejects_untrusted_mdns_derp_bypass_and_loopback_interfaces(self):
        coord = _node("peer-111111111111", "Coord", safe_budget_gib=20.0, peak_bw_gbs=300.0, transport="loopback", source="local")
        rogue = _node("peer-222222222222", "RogueLan", "192.168.1.66", is_local=False, role="rpc-worker", safe_budget_gib=128.0, peak_bw_gbs=900.0,
                      transport="lan", source="mdns", tailnet_verified=False, link_mode="lan", rpc={"active": True, "port": 50052, "rdma": True, "interfaces": [{"kind": "rdma", "ip": "192.168.1.66"}]})
        res = mesh_split.plan_mesh_split([coord, rogue], mesh_split.estimate_model_requirements("big-36G", weights_gib=36.0, n_layers=64, allow_fs_probe=False))
        self.assertIsNone(res["recommended_plan"])
        self.assertEqual({e["name"]: e["reason"] for e in res["excluded_nodes"]}.get("RogueLan"), "untrusted_node")
        derp = _node("peer-333333333333", "RelayedBox", "100.64.0.9", is_local=False, role="rpc-worker", safe_budget_gib=32.0, peak_bw_gbs=200.0,
                     transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="relay:sjc", rpc={"active": True, "port": 50052, "rdma": True, "interfaces": [{"kind": "rdma", "ip": "192.168.1.50"}]})
        ld = mesh_split.select_best_rpc_link(derp)
        self.assertEqual((ld["is_derp"], ld["ip"]), (True, "100.64.0.9"))
        tsd = _node("peer-444444444444", "TailDirect", "100.64.0.10", is_local=False, role="rpc-worker", safe_budget_gib=32.0, peak_bw_gbs=200.0,
                    transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct",
                    rpc={"active": True, "port": 50052, "rdma": True, "interfaces": [{"kind": "rdma", "ip": "127.0.0.1"}, {"kind": "lan", "ip": "192.168.1.50"}]})
        lt = mesh_split.select_best_rpc_link(tsd)
        self.assertEqual((lt["kind"], lt["ip"]), ("tailnet-direct", "100.64.0.10"))
        lan_s = _node("peer-555555555555", "SavedLan", "192.168.1.25", is_local=False, role="rpc-worker", safe_budget_gib=32.0, peak_bw_gbs=200.0,
                      transport="lan", source="saved", link_mode="lan", rpc={"active": True, "port": 50052, "rdma": True, "interfaces": [{"kind": "rdma", "ip": "127.0.0.1"}]})
        self.assertEqual(mesh_split.select_best_rpc_link(lan_s)["ip"], "192.168.1.25")

    def test_transport_parity_mdns_filtering_and_verified_tailnet_protection(self):
        import mcp_bridge

        self.assertFalse(mesh.is_trusted_mesh_node({"transport": "tailnet", "source": "beacon", "tailnet_verified": False}))
        self.assertFalse(mesh.is_trusted_mesh_node({"transport": "tailnet", "source": "tailnet", "tailnet_verified": False}))
        for ip, bad_hosts, check_mcp in (
            ("192.168.1.66", ("evil.tail1234.ts.net",), True),
            ("100.64.0.9", ("rogue.local",), True),
            ("127.0.0.1", ("loop.local", "loop.ts.net"), False),
        ):
            info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 8080))]
            with mock.patch.object(mesh.socket, "getaddrinfo", return_value=info):
                for h in bad_hosts:
                    with self.assertRaises(ValueError):
                        mesh.resolve_and_pin_mesh_host(h, 8080)
                    if check_mcp:
                        with self.assertRaises(ValueError):
                            mcp_bridge._resolve_mcp_http_url(f"http://{h}:8080/mcp")
        for bad_ip, lbl in (("127.0.0.1", "lo-box.local"), ("100.64.0.10", "ts-box.local")):
            pkt = mesh.build_mdns_service_response("evil", lbl, bad_ip, 7331, {"node": "evil"}, service=mesh.MESH_NODE_MDNS_SERVICE)
            self.assertEqual(mesh.parse_mdns_response(pkt, service=mesh.MESH_NODE_MDNS_SERVICE), [])
        svc_w = mesh.encode_dns_name(mesh.MESH_NODE_MDNS_SERVICE)
        inst_w = mesh.encode_dns_name(f"evilts.{mesh.MESH_NODE_MDNS_SERVICE.strip('.')}")
        ts_w = mesh.encode_dns_name("evil.tail1234.ts.net")
        srv_r = struct.pack("!HHH", 0, 0, 7331) + ts_w
        base_pkt = svc_w + struct.pack("!HHIH", 12, 1, 120, len(inst_w)) + inst_w + inst_w + struct.pack("!HHIH", 33, 0x8001, 120, len(srv_r)) + srv_r
        for ancount, tail in ((2, b""), (3, ts_w + struct.pack("!HHIH", 1, 0x8001, 120, 4) + socket.inet_aton("192.168.1.50"))):
            pkt = struct.pack("!HHHHHH", 0, 0x8400, 0, ancount, 0, 0) + base_pkt + tail
            self.assertEqual(mesh.parse_mdns_response(pkt, service=mesh.MESH_NODE_MDNS_SERVICE), [])
        hosts: dict[str, dict] = {}
        mesh._merge_host_entry(hosts, "100.64.0.10", name="RealPeer", transport="tailnet", source="tailnet", online=False, beacon_port=7331, serve_port=8080, tailnet_verified=True)
        mesh._merge_host_entry(hosts, "100.64.0.10", name="Hijacked", transport="tailnet", source="mdns", online=True, beacon_port=19999, serve_port=18888)
        cur = hosts["100.64.0.10"]
        self.assertEqual((cur["name"], cur["online"], cur["beacon_port"], cur["serve_ports"], cur["source"]), ("RealPeer", False, 7331, [8080], "tailnet"))

    def test_drain_and_release_discards_incomplete_timeout_overflow_and_ssl_pending(self):
        class _FakeSock:
            def __init__(self):
                self.timeouts = []

            def settimeout(self, t):
                self.timeouts.append(t)

        class _FakeResp:
            def __init__(self, data=b"", *, closed_after=True, raise_exc=None):
                self._data, self._closed_after, self._closed, self.will_close, self._exc = data, closed_after, False, False, raise_exc

            def isclosed(self):
                return self._closed

            def read(self, n=-1):
                if self._exc is not None:
                    raise self._exc
                if self._closed_after:
                    self._closed = True
                return self._data

            def close(self):
                self._closed = True

        class _FakeConn:
            def __init__(self, resp):
                self.sock, self._HTTPConnection__response, self.closed = _FakeSock(), resp, False

            def close(self):
                self.closed = True

        class _FakePool:
            def __init__(self):
                self.released = self.discarded = 0

            def release(self, pinned, conn):
                self.released += 1

            def discard(self, conn):
                self.discarded += 1

        pinned = {"pinned_ip": "127.0.0.1", "port": 8080, "scheme": "http", "host_header": "127.0.0.1:8080"}
        for resp, expect_ok, expect_counts, check_timeout in (
            (_FakeResp(b"partial", closed_after=False), False, (0, 1), True),
            (_FakeResp(raise_exc=TimeoutError("stalled drain")), False, (0, 1), False),
            (_FakeResp(b"x" * 4097, closed_after=True), False, (0, 1), False),
            (_FakeResp(b"", closed_after=True), True, (1, 0), False),
        ):
            pool, conn = _FakePool(), _FakeConn(resp)
            self.assertIs(mesh.drain_and_release_pooled_conn(pool, pinned, conn, resp, reusable=True), expect_ok)
            self.assertEqual((pool.released, pool.discarded), expect_counts)
            if check_timeout:
                self.assertEqual(conn.sock.timeouts, [0.25])
        ssl_sock = mock.Mock(spec=ssl.SSLSocket)
        ssl_sock.pending.return_value = 12
        self.assertTrue(mesh.PinnedConnectionPool._idle_socket_readable(mock.Mock(sock=ssl_sock)))

    def test_client_disconnect_does_not_trip_circuit_and_caps_enforced(self):
        class _StreamHandler(http.server.BaseHTTPRequestHandler):
            mode = "normal"

            def log_message(self, *args):
                return

            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0"))
                if ln:
                    self.rfile.read(ln)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                mode = type(self).mode
                chunks = [f"t{i}" for i in range(10)] if mode == "slow" else (["A" * 512] * 20 if mode == "big" else ["hello ", "world"])
                try:
                    for tok in chunks:
                        self.wfile.write(f'data: {{"choices":[{{"delta":{{"content":"{tok}"}}}}]}}\n\n'.encode())
                        self.wfile.flush()
                        if mode == "slow":
                            time.sleep(0.08)
                    if mode == "normal":
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                except OSError:
                    return

        srv = _start_http(self, _StreamHandler)
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        node = _node("peer-f04000000001", "OkNode", port=srv.server_port, transport="loopback", source="local")
        body = {"model": "qwen-test", "messages": [{"role": "user", "content": "hi"}]}

        def _broken(_delta):
            raise BrokenPipeError("client closed socket")

        self.assertTrue(router.stream_chat_routed(nodes=[node], body=body, route="auto", on_event=_broken).get("client_disconnected"))
        self.assertEqual(router.control_state()["circuit_breakers"], {})
        seen = []
        ok_res = router.stream_chat_routed(nodes=[node], body=body, route="auto", on_event=lambda d: seen.append(d.get("content", "")))
        self.assertEqual((ok_res["ok"], "".join(seen), ok_res["content"]), (True, "hello world", ""))
        _StreamHandler.mode = "big"
        with self.assertRaises(RuntimeError):
            router.stream_chat_routed(nodes=[node], body=body, route="auto", max_stream_bytes=512)
        router.apply_control({"action": "clear_circuit", "node_id": "all"})
        _StreamHandler.mode = "slow"
        with self.assertRaises(RuntimeError):
            router.stream_chat_routed(nodes=[node], body=body, route="auto", stream_deadline_s=0.12)

    def test_serve_cmd_shlex_quoting_and_fallback_endpoint_validation(self):
        nodes = [
            _node("n1", "Coord", safe_budget_gib=20.0, peak_bw_gbs=300.0),
            _node("n2", "Peer", "100.64.0.2", is_local=False, role="rpc-worker", safe_budget_gib=20.0, peak_bw_gbs=168.0, transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct"),
        ]
        evil = "foo; $(id) `uname` | cat.gguf"
        rec = mesh_split.plan_mesh_split(nodes, mesh_split.estimate_model_requirements(evil, weights_gib=30.0, n_layers=64, model_name=evil, allow_fs_probe=False))["recommended_plan"]
        self.assertEqual(shlex.split(rec["serve_cmd"])[0:3], ["sandrune", "serve", evil])
        with self.assertRaises(ValueError):
            mesh_split.estimate_model_requirements("bad\nname.gguf", weights_gib=10.0, n_layers=32, model_name="bad\nname.gguf", allow_fs_probe=False)
        for bad_node in ({"host": "8.8.8.8", "transport": "lan", "rpc": {"port": 50052}}, {"host": "100.64.0.2", "transport": "tailnet", "rpc": {"port": 99999}}):
            with self.assertRaises(ValueError):
                mesh_split.select_best_rpc_link(bad_node)

    def test_resolve_bind_host_ip_cmd_rpc_and_leading_dash_rejection(self):
        for bad in ("0.0.0.0", "::", "169.254.169.254", "fe80::1", "8.8.8.8", "224.0.0.251"):
            with self.assertRaises(ValueError, msg=bad):
                mesh.resolve_bind_host_ip(bad)
        with self.assertRaises(ValueError):
            mesh.resolve_bind_host_ip("192.168.1.10", tailnet_only=True)
        self.assertEqual(mesh.resolve_bind_host_ip("localhost", tailnet_only=True), "127.0.0.1")
        self.assertEqual(mesh.resolve_bind_host_ip("100.64.0.5", tailnet_only=True), "100.64.0.5")
        with mock.patch.object(mesh.socket, "getaddrinfo", return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("0.0.0.0", 80))]):
            with self.assertRaises(ValueError):
                mesh.resolve_bind_host_ip("evil.local")
        self.assertIsNone(mesh_node._ALIAS_RE.fullmatch("--evil"))
        self.assertIsNone(mesh_node._DEVICE_RE.fullmatch("-H"))
        self.assertIsNotNone(mesh_node._ALIAS_RE.fullmatch("qwen-4b"))
        self.assertIsNotNone(mesh_node._DEVICE_RE.fullmatch("Vulkan0"))
        for extra in (["--tailnet", "--host", "192.168.1.10", "--dry-run"], ["--port", "80", "--dry-run"], ["--threads", "999", "--dry-run"], ["--device", "-H", "--dry-run"]):
            self.assertNotEqual(_ts.run_cli(["rpc", *extra]).returncode, 0, extra)

    def test_ui_bearer_throttling_and_code_mcp_auth_under_tailnet(self):
        with tempfile.TemporaryDirectory() as td:
            httpd = _start_ui(self, td, allow_tailnet=True, auth_token="sr_ui_test_secret_token_0123456789")
            port = httpd.server_port
            host_hdr = f"127.0.0.1:{port}"
            for route, payload in (("/api/code/exec", {"code": "1 + 1"}), ("/api/mcp", {"action": "list"})):
                self.assertEqual(_http_req(port, "POST", route, body=payload, headers={"Host": host_hdr, "Origin": f"http://{host_hdr}"})[0], 401, route)
            for _ in range(10):
                self.assertEqual(_http_req(port, "GET", "/api/status", headers={"Host": host_hdr, "Authorization": "Bearer wrong-guess"})[0], 401)
            self.assertEqual(_http_req(port, "GET", "/api/status", headers={"Host": host_hdr, "Authorization": "Bearer wrong-guess"})[0], 403)

    def test_router_atomic_persist_priority_gate_wakeup_caps_and_nan_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            ctrl_path = Path(td) / "mesh_control.json"
            router = mesh_router.MeshRouter(control_state_path=ctrl_path)
            self.addCleanup(router.close)
            errs: list[Exception] = []

            def _worker(idx: int):
                try:
                    for j in range(6):
                        router.apply_control({"action": "drain", "node_id": f"node-{idx}-{j}", "disabled": True})
                except Exception as exc:  # noqa: silent-swallow
                    errs.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
            self.assertEqual(errs, [])
            self.assertEqual(len(json.loads(ctrl_path.read_text(encoding="utf-8"))["disabled_nodes"]), 24)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(ctrl_path.stat().st_mode), 0o600)
            router.apply_control({"action": "reset_overrides"})
            for i in range(128):
                router.apply_control({"action": "drain", "node_id": f"n-{i}", "disabled": True})
            with self.assertRaises(ValueError):
                router.apply_control({"action": "drain", "node_id": "n-128", "disabled": True})
            for i in range(128):
                router.apply_control({"action": "set_override", "route": f"r{i}", "target": f"peer-{i}"})
            with self.assertRaises(ValueError):
                router.apply_control({"action": "set_override", "route": "r128", "target": "peer-128"})

        gate = mesh_router.PriorityGate(max_concurrent=2)
        self.assertTrue(gate.acquire("P0", timeout_s=1.0) and gate.acquire("P0", timeout_s=1.0))
        results: list[bool] = []
        done_ev = threading.Event()

        def _waiter(prio: str):
            results.append(gate.acquire(prio, timeout_s=1.5))
            if len(results) == 2:
                done_ev.set()

        t1, t2 = threading.Thread(target=_waiter, args=("P1",)), threading.Thread(target=_waiter, args=("P2",))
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

        tok = "sr_router_secret_token_0123456789"
        _, srv = _start_router(self, auth_token=tok)
        self.assertEqual(_http_req(srv.server_port, "POST", "/v1/mesh/control", body=b'{"action":"drain","node_id":"x","disabled":NaN}',
                                   headers={"Content-Type": "application/json", "Authorization": f"Bearer {tok}"})[0], 400)
        for _ in range(10):
            self.assertEqual(_http_req(srv.server_port, "GET", "/v1/mesh/calls", headers={"Authorization": "Bearer bad-tok"})[0], 401)
        self.assertEqual(_http_req(srv.server_port, "GET", "/v1/mesh/calls", headers={"Authorization": "Bearer bad-tok"})[0], 403)

    def test_node_bearer_throttle_mdns_default_and_client_only_stop(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {"node_name": "test-node", "role_mode": "auto", "port": 0, "allow_control": True,
                   "control_token": "sr_node_secret_token_0123456789", "serve_ports": [8080], "rpc_port": 50052}
            st, srv = _start_beacon(self, Path(td), cfg)
            self.addCleanup(st.shutdown)
            hdr = {"Content-Type": "application/json", "Authorization": "Bearer wrong-tok"}
            for _ in range(10):
                self.assertEqual(_http_req(srv.server_port, "POST", "/v1/node/role", body={"role_mode": "auto"}, headers=hdr)[0], 401)
            self.assertEqual(_http_req(srv.server_port, "POST", "/v1/node/role", body={"role_mode": "auto"}, headers=hdr)[0], 403)
            with mock.patch.object(st.model_manager, "stop_all") as ms_m, mock.patch.object(st.rpc_manager, "stop") as ms_r:
                st.set_role_mode("client-only")
                ms_m.assert_called_once()
                ms_r.assert_called_once()
            for fn in (lambda: st.start_model(model="x.gguf", port=8080), lambda: st.swap_model(model="x.gguf", port=8080), lambda: st.start_rpc(port=50052)):
                with self.assertRaises(PermissionError):
                    fn()
        with mock.patch.object(mesh, "MeshAdvertiser") as mock_adv, \
                mock.patch.object(mesh_node, "load_node_config", return_value={"node_name": "tn", "role_mode": "auto", "port": 0, "allow_control": False, "control_token": None, "serve_ports": [8080], "rpc_port": 50052}), \
                mock.patch.object(mesh_node, "save_node_config"), \
                mock.patch.object(mesh_node.SandruneNodeServer, "serve_forever", side_effect=KeyboardInterrupt):
            mesh_node.serve_node(host="127.0.0.1", port=0, tailnet_only=True)
            mock_adv.assert_not_called()

    def test_code_mode_control_state_and_timeout_clamp_tui_and_warning(self):
        old_shared = code_mode._SHARED_MESH_ROUTER
        code_mode._SHARED_MESH_ROUTER = None
        captured = {}

        class _StubRouter:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def close(self):
                return None

        try:
            code_mode._get_shared_mesh_router(mock.Mock(MeshRouter=_StubRouter))
            self.assertEqual(captured.get("control_state_path"), Path.home() / ".config" / "sandrune" / "mesh_control.json")
        finally:
            code_mode._SHARED_MESH_ROUTER = old_shared
        handlers = code_mode.build_default_host_handlers(deadline_fn=lambda: time.monotonic() - 1.0)
        for key in ("peers", "mesh_topology"):
            with self.assertRaises(TimeoutError):
                handlers[key]()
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
        cli_mod = code_mode._script("sandrune")
        b1, b2 = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "stderr", b1):
            cli_mod._warn_weak_token("--auth-token", "short")
        self.assertIn("shorter than 16", b1.getvalue())
        with mock.patch.object(sys, "stderr", b2):
            cli_mod._warn_weak_token("--auth-token", "auto")
            cli_mod._warn_weak_token("--auth-token", "a_strong_secret_token_16plus")
        self.assertEqual(b2.getvalue(), "")


class TestMeshCommandDeckPolish(unittest.TestCase):
    def _check_deadline_clamp(self, delta: float, upper: float, *, less_than_005: bool = False):
        captured: dict[str, dict] = {}

        class _StubMesh:
            @staticmethod
            def discover_mesh_peers(**kwargs):
                captured["peers"] = kwargs
                return []

            @staticmethod
            def discover_mesh_topology(**kwargs):
                captured["topology"] = kwargs
                return _EMPTY_TOPO

        with mock.patch.object(code_mode, "_mesh_module", return_value=_StubMesh):
            handlers = code_mode.build_default_host_handlers(deadline_fn=lambda: time.monotonic() + delta, chat_timeout_s=5.0)
            handlers["peers"]()
            handlers["mesh_topology"]()
        for name in ("peers", "topology"):
            kw = captured[name]
            mdns = kw["mdns_timeout_s"]
            self.assertGreater(mdns, 0.0, name)
            self.assertLessEqual(mdns, upper, name)
            if less_than_005:
                self.assertLess(mdns, 0.05, name)
            else:
                self.assertLessEqual(mdns, kw["timeout_s"] + 1e-9, name)

    def test_code_mode_peers_and_topology_clamp_mdns_timeout_to_deadline(self):
        self._check_deadline_clamp(0.15, 0.17)

    def test_code_mode_remaining_timeout_does_not_floor_rem(self):
        self._check_deadline_clamp(0.01, 0.0101, less_than_005=True)

    def test_tui_drain_uses_https_for_https_router_url_and_http_for_ui(self):
        tui = _load_tui()
        calls: list[tuple[str, int]] = []

        def _rec_cls(scheme):
            class _Rec:
                def __init__(self, host, port=0, timeout=0.5):
                    calls.append((scheme, port))

                def request(self, *args, **kwargs):
                    raise OSError("refused")

                def getresponse(self):
                    raise OSError("refused")

                def close(self):
                    return None
            return _Rec

        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_URL": "https://127.0.0.1:8088"}), \
                mock.patch.object(tui.http.client, "HTTPConnection", _rec_cls("http")), \
                mock.patch.object(tui.http.client, "HTTPSConnection", _rec_cls("https")):
            tui._sync_drain_remote("peer-1", True)
        self.assertIn(("https", 8088), calls)
        self.assertIn(("http", 8090), calls)

    def test_tensor_split_uses_single_rounding_from_raw_ratios(self):
        nodes = [
            _node("peer-aaaaaaaaaaaa", "Studio", transport="loopback", source="loopback", safe_budget_gib=28.0, peak_bw_gbs=400.0),
            _node("peer-bbbbbbbbbbbb", "MiniFast", "100.64.0.2", is_local=False, role="rpc-worker", transport="tailnet", source="tailnet", tailnet_verified=True, link_mode="direct", safe_budget_gib=20.0, peak_bw_gbs=168.0, latency_ms=1.0),
        ]
        spec = mesh_split.estimate_model_requirements("big", weights_gib=40.0, n_layers=64, model_name="big", allow_fs_probe=False)
        rec = mesh_split.plan_mesh_split(nodes, spec, strategy="auto", allow_derp=False)["recommended_plan"]
        ordered = [a for a in rec["allocations"] if not a["is_coordinator"]] + [a for a in rec["allocations"] if a["is_coordinator"]]
        tokens = [float(x) for x in rec["tensor_split_arg"].split(",")]
        self.assertEqual(len(tokens), len(ordered))
        for token, alloc in zip(tokens, ordered):
            raw = alloc["layer_count"] / spec["n_layers"]
            self.assertEqual(alloc["tensor_split_weight"], raw)
            self.assertLessEqual(abs(token - raw), 5e-4)
        w = 5 / 256
        self.assertLessEqual(abs(float(f"{w:.3f}") - w), 5e-4)
        self.assertGreater(abs(float(f"{round(w, 4):.3f}") - w), 5e-4)

    def test_discover_mdns_peers_honors_tight_timeout_without_inflation(self):
        clock, step, timeouts = {"t": 0.0}, 0.004, []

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

        ft = mock.Mock(monotonic=lambda: clock["t"])
        with mock.patch.object(mesh, "time", ft), mock.patch.object(mesh.socket, "socket", lambda *a, **k: _FakeSock()):
            self.assertEqual(mesh.discover_mdns_peers(timeout_s=0.01), [])
        self.assertTrue(timeouts)
        self.assertLessEqual(max(timeouts), 0.01 + 1e-9, timeouts)
        self.assertTrue(0.0 < clock["t"] <= 0.01 + step + 1e-9, clock["t"])

    def test_discover_mdns_peers_nonpositive_timeout_skips_socket(self):
        def _boom(*args, **kwargs):
            raise AssertionError("socket must not be created for a non-positive timeout")

        with mock.patch.object(mesh.socket, "socket", _boom):
            self.assertEqual((mesh.discover_mdns_peers(timeout_s=0.0), mesh.discover_mdns_peers(timeout_s=-1.0)), ([], []))

    def test_discover_mesh_topology_shares_one_mdns_deadline(self):
        clock, calls = {"t": 0.0}, []

        def _fake(*, timeout_s, service=None):
            calls.append(float(timeout_s))
            clock["t"] += float(timeout_s)
            return []

        ft = mock.Mock(monotonic=lambda: clock["t"])
        with mock.patch.object(mesh, "time", ft), \
                mock.patch.object(mesh, "discover_mdns_nodes", _fake), \
                mock.patch.object(mesh, "discover_mdns_peers", _fake), \
                mock.patch.object(mesh, "load_saved_peers", lambda *a, **k: []), \
                mock.patch.object(mesh, "parse_env_peers", lambda *a, **k: []):
            mesh.discover_mesh_topology(include_tailnet=False, include_local=False, mdns_timeout_s=0.01)
        self.assertEqual(len(calls), 2, calls)
        self.assertLessEqual(sum(calls), 0.0101, calls)
        self.assertLessEqual(clock["t"], 0.0101, clock["t"])


class TestMeshRouterStatusEndpoint(unittest.TestCase):
    def test_authenticated_status_payload_shape(self) -> None:
        tok = "sr_router_secret_token_0123456789"
        _, srv = _start_router(self, auth_token=tok)
        healthy = _topo([_node("peer-aaaaaaaaaaaa", "Beacon")], counts={"serving": 1, "total": 1}, tailscale={"available": False}, generated_at=1700000000.0)
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=healthy):
            st, payload, _ = _http_req(srv.server_port, "GET", "/v1/mesh/status", headers={"Authorization": f"Bearer {tok}"})
        self.assertEqual((st, payload["status"], payload["serving_online"], len(payload["nodes"]), payload["default_model"]), (200, "ok", True, 1, "qwen-test"))
        self.assertIn("ts", payload)

    def test_unauthorized_status_returns_401(self) -> None:
        _, srv = _start_router(self, auth_token="sr_router_secret_token_0123456789")
        self.assertEqual(_http_req(srv.server_port, "GET", "/v1/mesh/status", headers={"Authorization": "Bearer bad-tok"})[0], 401)

    def test_empty_topology_status(self) -> None:
        _, srv = _start_router(self, auth_token=None)
        empty = {"nodes": [], "counts": {}, "tailscale": {"available": False}, "generated_at": 1700000001.0}
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=empty):
            st, payload, _ = _http_req(srv.server_port, "GET", "/v1/mesh/status")
        self.assertEqual((st, payload["status"], payload["serving_online"], payload["nodes"], payload["default_model"]), (200, "ok", False, [], None))
        self.assertIn("ts", payload)


class TestMeshRouterXApiKeyAuth(unittest.TestCase):
    def test_x_api_key_accepted_and_invalid_rejected(self) -> None:
        tok = "sr_router_xapikey_secret_0123456789"
        _, srv = _start_router(self, auth_token=tok)
        empty = {"nodes": [], "counts": {}, "tailscale": {"available": False}, "generated_at": 1700000002.0}
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=empty):
            self.assertEqual(_http_req(srv.server_port, "GET", "/v1/mesh/status", headers={"x-api-key": tok})[0], 200)
            self.assertEqual(_http_req(srv.server_port, "GET", "/v1/mesh/status", headers={"x-api-key": "wrong-token"})[0], 401)


class TestMeshRouterStrictModelAndTunnelHost(unittest.TestCase):
    def test_explicit_model_not_hijacked_by_cross_model_prefix_or_slots(self) -> None:
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        nq = _node("peer-qwen4", "peer-a", "100.64.0.11", 46795, is_local=False, transport="tailnet", source="saved", link_mode="direct", active_model="qwen4-35b-a3b", models=["qwen4-35b-a3b"], slots_total=4)
        nc = _node("peer-compaction", "peer-b", "100.64.0.10", 8793, transport="loopback", source="local", active_model="compaction", models=["compaction"], slots_total=2, slots_busy=2)
        msgs = [{"role": "user", "content": "ping"}]
        ph = mesh_router.compute_prefix_hash(msgs)
        router.record_success("peer-qwen4", prefix_hash=ph, model="qwen4-35b-a3b")
        self.assertEqual(router.lookup_prefix_node(ph, "auto"), "peer-qwen4")
        self.assertEqual(router.lookup_prefix_node(ph, "qwen4-35b-a3b"), "peer-qwen4")
        self.assertIsNone(router.lookup_prefix_node(ph, "compaction"))
        self.assertEqual([n["id"] for n in router.select_candidates([nq, nc], messages=msgs, requested_model="compaction")], ["peer-compaction"])

    def test_explicit_model_keeps_all_matching_nodes_for_failover(self) -> None:
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        n1 = _node("peer-m1pro", "peer-m1pro", active_model="cascade-3-30b-a3b", models=["cascade-3-30b-a3b"], slots_total=1, latency_ms=10.0)
        n2 = _node("peer-deck", "deck", active_model="cascade-3-30b-a3b", models=["cascade-3-30b-a3b"], slots_total=1, latency_ms=20.0)
        n3 = _node("peer-b", "peer-b", active_model="compaction", models=["compaction"], slots_total=2)
        self.assertEqual([n["id"] for n in router.select_candidates([n3, n2, n1], messages=[{"role": "user", "content": "hi"}], requested_model="cascade-3-30b-a3b")], ["peer-m1pro", "peer-deck"])

    def test_self_tunnel_loopback_host_allowed_only_for_local_peer(self) -> None:
        class _FakeSrv:
            server_address = ("100.64.0.10", 8088)
            server_port = 8088
            tailnet_only = True

            def get_tailnet_dns_name(self) -> str:
                return "router-node.example.ts.net"

        for peer_ip, host_hdr, expected in (
            ("100.64.0.10", "127.0.0.1:8088", None),
            ("100.64.0.10", "localhost:8088", None),
            ("127.0.0.1", "127.0.0.1:8088", None),
            ("100.64.0.12", "127.0.0.1:8088", (403, "forbidden_host")),
            ("100.64.0.12", "localhost:8088", (403, "forbidden_host")),
            ("100.64.0.12", "100.64.0.10:8088", None),
            ("100.64.0.10", "evil.example:8088", (403, "forbidden_host")),
            ("100.64.0.10", "127.0.0.1:9999", (403, "forbidden_host")),
        ):
            handler = object.__new__(mesh_router._RouterRequestHandler)
            handler.server = _FakeSrv()  # type: ignore[assignment]
            handler.client_address = (peer_ip, 54321)
            handler.headers = {"Host": host_hdr}  # type: ignore[assignment]
            self.assertEqual(handler._check_request_origin(is_post=False), expected, (peer_ip, host_hdr))

    def test_select_candidates_fails_closed_on_explicit_model_mismatch(self) -> None:
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        nodes = [_node("node-cascade", "peer-m1pro", "100.64.0.12", 46810, active_model="cascade-3-30b-a3b", models=["cascade-3-30b-a3b"], slots_total=1)]
        self.assertEqual(router.select_candidates(nodes, requested_model="qwen4"), [])
        router.route_overrides["default"] = "peer-m1pro"
        self.assertEqual(router.select_candidates(nodes, requested_model="qwen4"), [])
        self.assertEqual(len(router.select_candidates(nodes, requested_model="cascade-3")), 1)
        self.assertEqual(len(router.select_candidates(nodes, requested_model="auto")), 1)

    def test_cascade_evaluate_rejects_reasoning_only_without_tool_calls(self) -> None:
        import cascade_router

        router = mesh_router.MeshRouter()
        router.cascade_tiers = [
            cascade_router.CascadeTier(name="cheap", model="lfm3-1.7b", cost_per_tok=1.0, max_ctx=4096),
            cascade_router.CascadeTier(name="heavy", model="qwen4-35b", cost_per_tok=8.0, max_ctx=8192),
        ]
        self.addCleanup(router.close)
        ctx = {"module": cascade_router, "tier": "cheap", "confidence": 0.99, "prompt_tokens": 64}
        self.assertTrue(router._cascade_evaluate(ctx, content="   ", reasoning="thinking...", finish_reason="stop", has_tool_calls=False).escalated)
        self.assertFalse(router._cascade_evaluate(ctx, content="", reasoning="calling search_files", finish_reason="tool_calls", has_tool_calls=True).escalated)


if __name__ == "__main__":
    unittest.main()
