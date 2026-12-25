#!/usr/bin/env python3
"""Wave 1 Lane 1B runtime tests for MO-08, SV-03, and SV-02 in mesh_router.py."""

from __future__ import annotations

import http.client
import http.server
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest import mock

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mesh_router  # noqa: E402


class _MockPeerServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, name: str, *, fail_status: int = 0, fail_stage: str = "", slot_api: bool = False) -> None:
        self.peer_name = name
        self.fail_status = fail_status
        self.fail_stage = fail_stage
        self.slot_api = slot_api
        self.requests: list[dict[str, object]] = []
        self._req_lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), _MockPeerHandler)

    def record(self, entry: dict[str, object]) -> None:
        with self._req_lock:
            self.requests.append(entry)


class _MockPeerHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        srv: _MockPeerServer = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        body = json.loads(raw.decode("utf-8")) if raw else {}
        hdrs = {k.lower(): v for k, v in self.headers.items()}
        stage = hdrs.get("x-sandrune-disagg-stage", "")
        srv.record({
            "path": self.path,
            "headers": hdrs,
            "body": body,
            "stage": stage,
        })

        if self.path.startswith("/slots/"):
            code = 200 if srv.slot_api else 404
            payload = json.dumps({"ok": srv.slot_api}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            return

        if srv.fail_status >= 400 and (not srv.fail_stage or srv.fail_stage == stage):
            payload = json.dumps({"error": "injected_failure"}).encode("utf-8")
            self.send_response(srv.fail_status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            return

        want_stream = bool(body.get("stream", False))
        model = str(body.get("model") or "test-model")
        if self.path == "/v1/completions":
            if want_stream:
                chunks = [
                    {"id": "cmpl-1", "choices": [{"index": 0, "text": f"from-{srv.peer_name}", "finish_reason": "stop"}]},
                    {"id": "cmpl-1", "choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 4}},
                ]
                out = b"".join(f"data: {json.dumps(c)}\n\n".encode("utf-8") for c in chunks) + b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)
                return
            resp_obj = {
                "id": "cmpl-1",
                "object": "text_completion",
                "model": model,
                "choices": [{"index": 0, "text": f"ok-{srv.peer_name}", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 16}},
            }
            payload = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            return

        if want_stream:
            chunks = [
                {"id": "chat-1", "choices": [{"index": 0, "delta": {"content": f"hello-from-{srv.peer_name}"}, "finish_reason": "stop"}]},
                {"id": "chat-1", "choices": [], "usage": {"prompt_tokens": 150, "completion_tokens": 5}},
            ]
            out = b"".join(f"data: {json.dumps(c)}\n\n".encode("utf-8") for c in chunks) + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out)
            return

        resp_obj = {
            "id": "chat-1",
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": f"prefill-ok-{srv.peer_name}"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 150, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 32}},
        }
        payload = json.dumps(resp_obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)


def _peer_node(
    peer: _MockPeerServer,
    *,
    node_id: str,
    model: str = "qwen-wave1",
    prefill_tps: float = 400.0,
    decode_tps: float = 40.0,
    net_bw_gbps: float = 10.0,
    rtt_ms: float = 1.0,
    link_mode: str = "direct",
    slot_state_api: bool = False,
) -> dict[str, object]:
    return {
        "id": node_id,
        "node_id": node_id,
        "name": peer.peer_name,
        "host": "127.0.0.1",
        "port": peer.server_port,
        "scheme": "http",
        "role": "serving",
        "status": "online",
        "online": True,
        "is_local": True,
        "transport": "loopback",
        "link_mode": link_mode,
        "active_model": model,
        "models": [model],
        "slots_total": 4,
        "slots_busy": 0,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "free_vram_bytes": 32 * 1024 * 1024 * 1024,
        "net_bw_gbps": net_bw_gbps,
        "rtt_ms": rtt_ms,
        "slot_state_api": slot_state_api,
    }


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, object] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, object]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    req_hdrs = dict(headers or {})
    raw = b""
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        req_hdrs.setdefault("Content-Type", "application/json")
        req_hdrs["Content-Length"] = str(len(raw))
    conn.request(method, path, body=raw if body is not None else None, headers=req_hdrs)
    resp = conn.getresponse()
    data = resp.read().decode("utf-8")
    resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, resp_hdrs, json.loads(data)


class _Wave1RouterTestBase(unittest.TestCase):
    def _start_peer(self, name: str, **kwargs: object) -> _MockPeerServer:
        peer = _MockPeerServer(name, **kwargs)  # type: ignore[arg-type]
        self.addCleanup(peer.shutdown)
        self.addCleanup(peer.server_close)
        threading.Thread(target=peer.serve_forever, daemon=True).start()
        return peer

    def _start_router(self, *, auth_token: str | None = None) -> tuple[mesh_router.MeshRouter, mesh_router.SandruneRouterHTTPServer]:
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router, auth_token=auth_token)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return router, srv


class TestWave1DefaultsOff(_Wave1RouterTestBase):
    def test_default_off_sends_no_kloop_header_and_no_disagg_calls(self) -> None:
        p1 = self._start_peer("FastPrefill")
        p2 = self._start_peer("FastDecode")
        topo = {
            "nodes": [
                _peer_node(p1, node_id="peer-prefill", prefill_tps=4000.0, decode_tps=20.0),
                _peer_node(p2, node_id="peer-decode", prefill_tps=400.0, decode_tps=120.0),
            ],
            "counts": {"serving": 2, "total": 2},
            "generated_at": 1700000000.0,
        }
        _, srv = self._start_router()
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in ("SANDRUNE_ROUTER_KLOOP_ADAPTIVE", "SANDRUNE_ROUTER_DISAGG_PD", "SANDRUNE_ROUTER_DISAGG_MIN_CHARS")
        }
        long_prompt = "def solve(x):\n    return x * 2\n" + ("hello world " * 500)
        with mock.patch.dict(os.environ, clean_env, clear=True):
            with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
                code, hdrs, data = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "qwen-wave1", "messages": [{"role": "user", "content": long_prompt}], "max_tokens": 128},
                )
                self.assertEqual(code, 200)
                self.assertNotIn("x-sandrune-kloop-plan", hdrs)
                self.assertNotIn("x-sandrune-disagg-mode", hdrs)
                self.assertEqual(data["object"], "chat.completion")

                code_c, hdrs_c, data_c = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/completions",
                    body={"model": "qwen-wave1", "prompt": long_prompt, "max_tokens": 64},
                )
                self.assertEqual(code_c, 200)
                self.assertNotIn("x-sandrune-kloop-plan", hdrs_c)
                self.assertEqual(data_c["object"], "text_completion")

                code_t, _, topo_json = _http_json(srv.server_port, "GET", "/v1/sandrune/topology")
                self.assertEqual(code_t, 200)
                self.assertFalse(topo_json["kloop_adaptive"]["enabled"])
                self.assertEqual(topo_json["kloop_adaptive"]["calls"], 0)
                self.assertFalse(topo_json["disagg_pd"]["enabled"])
                self.assertEqual(topo_json["disagg_pd"]["evaluated"], 0)
                self.assertEqual(topo_json["disagg_pd"]["disaggregated"], 0)

        all_reqs = p1.requests + p2.requests
        self.assertEqual(len(all_reqs), 2)
        for req in all_reqs:
            self.assertNotIn("x-sandrune-kloop-plan", req["headers"])
            self.assertNotIn("x-sandrune-disagg-stage", req["headers"])


class TestWave1KloopAdaptive(_Wave1RouterTestBase):
    def test_easy_medium_hard_emit_distinct_headers_and_counters(self) -> None:
        peer = self._start_peer("Solo")
        topo = {
            "nodes": [_peer_node(peer, node_id="peer-solo")],
            "counts": {"serving": 1, "total": 1},
            "generated_at": 1700000010.0,
        }
        _, srv = self._start_router()
        env = {"SANDRUNE_ROUTER_KLOOP_ADAPTIVE": "1", "SANDRUNE_ROUTER_DISAGG_PD": "0"}
        with mock.patch.dict(os.environ, env, clear=False):
            with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
                # Easy short chat
                code_e, hdrs_e, _ = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "qwen-wave1", "messages": [{"role": "user", "content": "hi there"}]},
                )
                self.assertEqual(code_e, 200)
                self.assertEqual(hdrs_e.get("x-sandrune-kloop-plan"), "easy")

                # Medium summarization prompt
                code_m, hdrs_m, _ = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/chat/completions",
                    body={
                        "model": "qwen-wave1",
                        "messages": [{"role": "user", "content": "Please summarize the following notes: " + ("word " * 300)}],
                    },
                )
                self.assertEqual(code_m, 200)
                self.assertEqual(hdrs_m.get("x-sandrune-kloop-plan"), "medium")

                # Hard coding/math prompt on /v1/chat/completions
                code_h, hdrs_h, _ = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/chat/completions",
                    body={
                        "model": "qwen-wave1",
                        "messages": [{"role": "user", "content": "def fib(n): return n if n < 2 else fib(n-1)+fib(n-2)"}],
                    },
                )
                self.assertEqual(code_h, 200)
                self.assertEqual(hdrs_h.get("x-sandrune-kloop-plan"), "hard")

                # Hard math prompt on /v1/completions
                code_c, hdrs_c, _ = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/completions",
                    body={"model": "qwen-wave1", "prompt": "Prove the theorem using mathematical induction."},
                )
                self.assertEqual(code_c, 200)
                self.assertEqual(hdrs_c.get("x-sandrune-kloop-plan"), "hard")

                _, _, topo_json = _http_json(srv.server_port, "GET", "/v1/sandrune/topology")
                kloop = topo_json["kloop_adaptive"]
                self.assertTrue(kloop["enabled"])
                self.assertEqual(kloop["calls"], 4)
                self.assertEqual(kloop["tier_counts"], {"easy": 1, "medium": 1, "hard": 2})

                _, _, status_json = _http_json(srv.server_port, "GET", "/v1/sandrune/status")
                self.assertEqual(status_json["kloop_adaptive"]["calls"], 4)
                _, _, root_status = _http_json(srv.server_port, "GET", "/status")
                self.assertEqual(root_status["kloop_adaptive"]["tier_counts"]["hard"], 2)

                _, _, calls_json = _http_json(srv.server_port, "GET", "/v1/mesh/calls")
                for rec in calls_json["recent"]:
                    self.assertIn("kloop_plan", rec)
                    self.assertLess(rec["kloop_plan"]["latency_ms"], 50.0)

        upstream_plans = [req["headers"].get("x-sandrune-kloop-plan") for req in peer.requests]
        self.assertEqual(upstream_plans, ["easy", "medium", "hard", "hard"])

    def test_kloop_module_unavailable_fails_closed(self) -> None:
        peer = self._start_peer("Solo")
        topo = {
            "nodes": [_peer_node(peer, node_id="peer-solo")],
            "counts": {"serving": 1, "total": 1},
            "generated_at": 1700000011.0,
        }
        _, srv = self._start_router()
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_KLOOP_ADAPTIVE": "1"}, clear=False):
            with mock.patch.object(mesh_router, "_kloop_module", return_value=None):
                with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
                    code, hdrs, _ = _http_json(
                        srv.server_port,
                        "POST",
                        "/v1/chat/completions",
                        body={"model": "qwen-wave1", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(code, 200)
                    self.assertNotIn("x-sandrune-kloop-plan", hdrs)
                    _, _, status_json = _http_json(srv.server_port, "GET", "/v1/sandrune/status")
                    self.assertEqual(status_json["kloop_adaptive"]["errors"], 1)
                    self.assertEqual(status_json["kloop_adaptive"]["calls"], 0)


class TestWave1DisaggPD(_Wave1RouterTestBase):
    def test_long_prompt_executes_two_stage_disaggregated_flow(self) -> None:
        p_fast = self._start_peer("FastPrefill")
        d_fast = self._start_peer("FastDecode")
        topo = {
            "nodes": [
                _peer_node(p_fast, node_id="peer-prefill", prefill_tps=4000.0, decode_tps=20.0, net_bw_gbps=10.0, rtt_ms=1.0),
                _peer_node(d_fast, node_id="peer-decode", prefill_tps=400.0, decode_tps=120.0, net_bw_gbps=10.0, rtt_ms=1.0),
            ],
            "counts": {"serving": 2, "total": 2},
            "generated_at": 1700000020.0,
        }
        _, srv = self._start_router()
        long_prompt = "Context block. " * 400  # 6000 chars > 4096
        env = {"SANDRUNE_ROUTER_DISAGG_PD": "1", "SANDRUNE_ROUTER_KLOOP_ADAPTIVE": "0"}
        with mock.patch.dict(os.environ, env, clear=False):
            with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
                code, hdrs, data = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/chat/completions",
                    body={
                        "model": "qwen-wave1",
                        "messages": [{"role": "user", "content": long_prompt}],
                        "max_tokens": 128,
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(hdrs.get("x-sandrune-disagg-mode"), "disaggregated")
                self.assertEqual(hdrs.get("x-sandrune-prefill-node"), "FastPrefill")
                self.assertEqual(hdrs.get("x-sandrune-node"), "FastDecode")
                self.assertIn("FastDecode", data["choices"][0]["message"]["content"])

                _, _, status_json = _http_json(srv.server_port, "GET", "/v1/sandrune/status")
                dpd = status_json["disagg_pd"]
                self.assertTrue(dpd["enabled"])
                self.assertEqual(dpd["evaluated"], 1)
                self.assertEqual(dpd["disaggregated"], 1)
                self.assertEqual(dpd["colocated"], 0)
                self.assertEqual(dpd["fallbacks"], 0)

        self.assertEqual(len(p_fast.requests), 1)
        self.assertEqual(p_fast.requests[0]["stage"], "prefill")
        self.assertEqual(p_fast.requests[0]["body"]["max_tokens"], 1)
        self.assertIs(p_fast.requests[0]["body"]["cache_prompt"], True)

        self.assertEqual(len(d_fast.requests), 1)
        self.assertEqual(d_fast.requests[0]["stage"], "decode")
        self.assertIs(d_fast.requests[0]["body"]["cache_prompt"], True)
        self.assertEqual(d_fast.requests[0]["headers"].get("x-sandrune-prefill-node"), "FastPrefill")

    def test_slot_state_api_handoff_runs_save_and_restore(self) -> None:
        p_fast = self._start_peer("FastPrefill", slot_api=True)
        d_fast = self._start_peer("FastDecode", slot_api=True)
        topo = {
            "nodes": [
                _peer_node(p_fast, node_id="peer-prefill", prefill_tps=4000.0, decode_tps=20.0, slot_state_api=True),
                _peer_node(d_fast, node_id="peer-decode", prefill_tps=400.0, decode_tps=120.0, slot_state_api=True),
            ],
            "counts": {"serving": 2, "total": 2},
            "generated_at": 1700000021.0,
        }
        _, srv = self._start_router()
        long_prompt = "Slot transfer test payload. " * 200
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_DISAGG_PD": "1"}, clear=False):
            with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
                code, _, _ = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/completions",
                    body={"model": "qwen-wave1", "prompt": long_prompt, "max_tokens": 128},
                )
                self.assertEqual(code, 200)
                _, _, calls_json = _http_json(srv.server_port, "GET", "/v1/mesh/calls")
                self.assertTrue(calls_json["recent"][0]["disagg_pd"]["slot_transfer"])

        self.assertEqual([r["path"] for r in p_fast.requests], ["/v1/completions", "/slots/0?action=save"])
        self.assertEqual([r["path"] for r in d_fast.requests], ["/slots/0?action=restore", "/v1/completions"])

    def test_prefill_peer_error_fails_closed_to_colocated(self) -> None:
        p_bad = self._start_peer("BadPrefill", fail_status=500, fail_stage="prefill")
        d_good = self._start_peer("GoodDecode")
        topo = {
            "nodes": [
                _peer_node(p_bad, node_id="peer-prefill", prefill_tps=4000.0, decode_tps=20.0, net_bw_gbps=10.0, rtt_ms=1.0),
                _peer_node(d_good, node_id="peer-decode", prefill_tps=400.0, decode_tps=120.0, net_bw_gbps=10.0, rtt_ms=1.0),
            ],
            "counts": {"serving": 2, "total": 2},
            "generated_at": 1700000022.0,
        }
        _, srv = self._start_router()
        long_prompt = "Fallback test text. " * 300
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_DISAGG_PD": "1"}, clear=False):
            with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
                code, hdrs, data = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "qwen-wave1", "messages": [{"role": "user", "content": long_prompt}], "max_tokens": 128},
                )
                self.assertEqual(code, 200)
                self.assertNotIn("x-sandrune-disagg-mode", hdrs)
                self.assertEqual(hdrs.get("x-sandrune-node"), "GoodDecode")
                self.assertIn("GoodDecode", data["choices"][0]["message"]["content"])

                _, _, topo_json = _http_json(srv.server_port, "GET", "/v1/sandrune/topology")
                dpd = topo_json["disagg_pd"]
                self.assertEqual(dpd["evaluated"], 1)
                self.assertEqual(dpd["disaggregated"], 0)
                self.assertGreaterEqual(dpd["fallbacks"], 1)

        self.assertEqual(len(p_bad.requests), 1)
        self.assertEqual(p_bad.requests[0]["stage"], "prefill")
        self.assertEqual(len(d_good.requests), 1)
        self.assertEqual(d_good.requests[0]["stage"], "")

    def test_short_prompt_and_slow_link_stay_colocated(self) -> None:
        p_fast = self._start_peer("FastPrefill")
        d_fast = self._start_peer("FastDecode")
        slow_topo = {
            "nodes": [
                _peer_node(p_fast, node_id="peer-prefill", prefill_tps=4000.0, decode_tps=20.0, net_bw_gbps=0.05, rtt_ms=80.0, link_mode="relay:sea"),
                _peer_node(d_fast, node_id="peer-decode", prefill_tps=400.0, decode_tps=120.0, net_bw_gbps=0.05, rtt_ms=80.0, link_mode="relay:sea"),
            ],
            "counts": {"serving": 2, "total": 2},
            "generated_at": 1700000023.0,
        }
        _, srv = self._start_router()
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_DISAGG_PD": "1"}, clear=False):
            with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=slow_topo):
                # Short prompt skips disagg evaluation completely.
                code_s, _, _ = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "qwen-wave1", "messages": [{"role": "user", "content": "short prompt"}]},
                )
                self.assertEqual(code_s, 200)
                _, _, st1 = _http_json(srv.server_port, "GET", "/v1/sandrune/status")
                self.assertEqual(st1["disagg_pd"]["evaluated"], 0)

                # Long prompt on slow relay link chooses colocated.
                long_prompt = "Slow link test. " * 400
                code_l, hdrs_l, _ = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "qwen-wave1", "messages": [{"role": "user", "content": long_prompt}], "max_tokens": 128},
                )
                self.assertEqual(code_l, 200)
                self.assertNotIn("x-sandrune-disagg-mode", hdrs_l)
                _, _, st2 = _http_json(srv.server_port, "GET", "/v1/sandrune/status")
                self.assertEqual(st2["disagg_pd"]["evaluated"], 1)
                self.assertEqual(st2["disagg_pd"]["colocated"], 1)
                self.assertEqual(st2["disagg_pd"]["disaggregated"], 0)

    def test_invalid_min_chars_env_fails_closed(self) -> None:
        peer = self._start_peer("Solo")
        p2 = self._start_peer("Other")
        topo = {
            "nodes": [
                _peer_node(peer, node_id="peer-a"),
                _peer_node(p2, node_id="peer-b"),
            ],
            "counts": {"serving": 2, "total": 2},
            "generated_at": 1700000024.0,
        }
        _, srv = self._start_router()
        env = {"SANDRUNE_ROUTER_DISAGG_PD": "1", "SANDRUNE_ROUTER_DISAGG_MIN_CHARS": "not-an-int"}
        with mock.patch.dict(os.environ, env, clear=False):
            with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
                code, _, _ = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/chat/completions",
                    body={"model": "qwen-wave1", "messages": [{"role": "user", "content": "x" * 5000}]},
                )
                self.assertEqual(code, 200)
                _, _, st = _http_json(srv.server_port, "GET", "/v1/sandrune/status")
                self.assertEqual(st["disagg_pd"]["fallbacks"], 1)


class TestWave1TopologyEndpoint(_Wave1RouterTestBase):
    def test_topology_auth_and_prefix_hot_key_stats(self) -> None:
        tok = "sr_wave1_topology_secret_0123456789"
        peer = self._start_peer("WarmNode")
        topo = {
            "nodes": [_peer_node(peer, node_id="peer-warm", model="qwen-wave1")],
            "counts": {"serving": 1, "total": 1},
            "generated_at": 1700000030.0,
        }
        _, srv = self._start_router(auth_token=tok)
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
            # Missing / wrong auth rejected identically to /v1/models and /status
            code_u, _, _ = _http_json(srv.server_port, "GET", "/v1/sandrune/topology")
            self.assertEqual(code_u, 401)
            code_bad, _, _ = _http_json(
                srv.server_port,
                "GET",
                "/v1/sandrune/topology",
                headers={"Authorization": "Bearer wrong-token"},
            )
            self.assertEqual(code_bad, 401)

            # Repeat the same prefix >= HOT_PREFIX_MIN_HITS times to build hot-key stats
            for _ in range(mesh_router.HOT_PREFIX_MIN_HITS + 1):
                code_p, _, _ = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {tok}"},
                    body={
                        "model": "qwen-wave1",
                        "messages": [{"role": "user", "content": "steady prefix for affinity"}],
                    },
                )
                self.assertEqual(code_p, 200)

            code_ok, _, data = _http_json(
                srv.server_port,
                "GET",
                "/v1/sandrune/topology",
                headers={"x-api-key": tok},
            )
            self.assertEqual(code_ok, 200)
            self.assertEqual(len(data["nodes"]), 1)
            self.assertEqual(data["models"], ["qwen-wave1"])
            pc = data["prefix_cache"]
            self.assertGreaterEqual(pc["hot_entries"], 1)
            self.assertGreaterEqual(pc["hot_key_hits"], mesh_router.HOT_PREFIX_MIN_HITS)
            self.assertEqual(pc["per_node"]["peer-warm"]["routes"], mesh_router.HOT_PREFIX_MIN_HITS + 1)
            self.assertEqual(pc["per_node"]["peer-warm"]["hits"], mesh_router.HOT_PREFIX_MIN_HITS)
            self.assertIn("kloop_adaptive", data)
            self.assertIn("disagg_pd", data)


if __name__ == "__main__":
    unittest.main()
