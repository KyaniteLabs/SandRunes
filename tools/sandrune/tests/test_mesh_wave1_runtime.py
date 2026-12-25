#!/usr/bin/env python3
"""Wave 1 Lane 1B runtime tests for MO-08, SV-03, and SV-02 in mesh_router.py."""

from __future__ import annotations

import http.server
import json
import os
import threading
import unittest
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import mesh_router  # noqa: E402


class _MockPeerServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, name: str, *, fail_status: int = 0, fail_stage: str = "", slot_api: bool = False) -> None:
        self.peer_name, self.fail_status, self.fail_stage, self.slot_api = name, fail_status, fail_stage, slot_api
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

    def _send(self, code: int, payload: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        srv: _MockPeerServer = self.server  # type: ignore[assignment]
        raw = self.rfile.read(int(self.headers.get("Content-Length") or "0"))
        body = json.loads(raw.decode("utf-8")) if raw else {}
        hdrs = {k.lower(): v for k, v in self.headers.items()}
        stage = hdrs.get("x-sandrune-disagg-stage", "")
        srv.record({"path": self.path, "headers": hdrs, "body": body, "stage": stage})
        if self.path.startswith("/slots/"):
            return self._send(200 if srv.slot_api else 404, json.dumps({"ok": srv.slot_api}).encode())
        if srv.fail_status >= 400 and (not srv.fail_stage or srv.fail_stage == stage):
            return self._send(srv.fail_status, json.dumps({"error": "injected_failure"}).encode())
        stream, model = bool(body.get("stream", False)), str(body.get("model") or "test-model")
        if self.path == "/v1/completions":
            if stream:
                chunks = [{"id": "cmpl-1", "choices": [{"index": 0, "text": f"from-{srv.peer_name}", "finish_reason": "stop"}]}, {"id": "cmpl-1", "choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 4}}]
                return self._send(200, b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n", "text/event-stream")
            return self._send(200, json.dumps({"id": "cmpl-1", "object": "text_completion", "model": model, "choices": [{"index": 0, "text": f"ok-{srv.peer_name}", "finish_reason": "stop"}], "usage": {"prompt_tokens": 120, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 16}}}).encode())
        if stream:
            chunks = [{"id": "chat-1", "choices": [{"index": 0, "delta": {"content": f"hello-from-{srv.peer_name}"}, "finish_reason": "stop"}]}, {"id": "chat-1", "choices": [], "usage": {"prompt_tokens": 150, "completion_tokens": 5}}]
            return self._send(200, b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n", "text/event-stream")
        self._send(200, json.dumps({"id": "chat-1", "object": "chat.completion", "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": f"prefill-ok-{srv.peer_name}"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 150, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 32}}}).encode())


def _peer_node(peer: _MockPeerServer, *, node_id: str, model: str = "qwen-wave1", prefill_tps: float = 400.0,
               decode_tps: float = 40.0, net_bw_gbps: float = 10.0, rtt_ms: float = 1.0,
               link_mode: str = "direct", slot_state_api: bool = False) -> dict[str, object]:
    return {"id": node_id, "node_id": node_id, "name": peer.peer_name, "host": "127.0.0.1", "port": peer.server_port,
            "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": True,
            "transport": "loopback", "link_mode": link_mode, "active_model": model, "models": [model],
            "slots_total": 4, "slots_busy": 0, "prefill_tps": prefill_tps, "decode_tps": decode_tps,
            "free_vram_bytes": 32 * 1024 ** 3, "net_bw_gbps": net_bw_gbps, "rtt_ms": rtt_ms, "slot_state_api": slot_state_api}


def _req(port: int, method: str, path: str, body: dict | None = None, headers: dict | None = None):
    st, data, hdrs = _ts.http_json(port, path, method=method, body=body, headers=headers, timeout=5.0)
    return st, hdrs, data


class _Wave1Base(unittest.TestCase):
    def _peer(self, name: str, **kw) -> _MockPeerServer:
        p = _MockPeerServer(name, **kw)
        self.addCleanup(p.shutdown)
        self.addCleanup(p.server_close)
        threading.Thread(target=p.serve_forever, daemon=True).start()
        return p

    def _router(self, *, auth_token: str | None = None):
        r = mesh_router.MeshRouter()
        self.addCleanup(r.close)
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), r, auth_token=auth_token)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return r, srv


class TestWave1DefaultsAndKloop(_Wave1Base):
    def test_default_off_sends_no_kloop_header_and_no_disagg_calls(self) -> None:
        p1, p2 = self._peer("FastPrefill"), self._peer("FastDecode")
        topo = {"nodes": [_peer_node(p1, node_id="peer-prefill", prefill_tps=4000.0, decode_tps=20.0),
                          _peer_node(p2, node_id="peer-decode", prefill_tps=400.0, decode_tps=120.0)],
                "counts": {"serving": 2, "total": 2}, "generated_at": 1700000000.0}
        _, srv = self._router()
        clean = {k: v for k, v in os.environ.items() if k not in ("SANDRUNE_ROUTER_KLOOP_ADAPTIVE", "SANDRUNE_ROUTER_DISAGG_PD", "SANDRUNE_ROUTER_DISAGG_MIN_CHARS")}
        lp = "def solve(x):\n    return x * 2\n" + ("hello world " * 500)
        with mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
            c1, h1, d1 = _req(srv.server_port, "POST", "/v1/chat/completions", {"model": "qwen-wave1", "messages": [{"role": "user", "content": lp}], "max_tokens": 128})
            c2, h2, d2 = _req(srv.server_port, "POST", "/v1/completions", {"model": "qwen-wave1", "prompt": lp, "max_tokens": 64})
            ct, _, tj = _req(srv.server_port, "GET", "/v1/sandrune/topology")
        self.assertEqual((c1, c2, ct, d1["object"], d2["object"]), (200, 200, 200, "chat.completion", "text_completion"))
        self.assertTrue("x-sandrune-kloop-plan" not in h1 and "x-sandrune-disagg-mode" not in h1 and "x-sandrune-kloop-plan" not in h2)
        self.assertEqual((tj["kloop_adaptive"]["enabled"], tj["kloop_adaptive"]["calls"], tj["disagg_pd"]["enabled"], tj["disagg_pd"]["evaluated"], tj["disagg_pd"]["disaggregated"]), (False, 0, False, 0, 0))
        all_reqs = p1.requests + p2.requests
        self.assertTrue(len(all_reqs) == 2 and all("x-sandrune-kloop-plan" not in r["headers"] and "x-sandrune-disagg-stage" not in r["headers"] for r in all_reqs))

    def test_kloop_tiers_and_unavailable_fail_closed(self) -> None:
        peer = self._peer("Solo")
        topo = {"nodes": [_peer_node(peer, node_id="peer-solo")], "counts": {"serving": 1, "total": 1}, "generated_at": 1700000010.0}
        _, srv = self._router()
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_KLOOP_ADAPTIVE": "1", "SANDRUNE_ROUTER_DISAGG_PD": "0"}, clear=False), mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
            cases = [
                ("/v1/chat/completions", {"model": "qwen-wave1", "messages": [{"role": "user", "content": "hi there"}]}, "easy"),
                ("/v1/chat/completions", {"model": "qwen-wave1", "messages": [{"role": "user", "content": "Please summarize the following notes: " + ("word " * 300)}]}, "medium"),
                ("/v1/chat/completions", {"model": "qwen-wave1", "messages": [{"role": "user", "content": "def fib(n): return n if n < 2 else fib(n-1)+fib(n-2)"}]}, "hard"),
                ("/v1/completions", {"model": "qwen-wave1", "prompt": "Prove the theorem using mathematical induction."}, "hard"),
            ]
            for path, body, expected in cases:
                c, h, _ = _req(srv.server_port, "POST", path, body)
                self.assertEqual((c, h.get("x-sandrune-kloop-plan")), (200, expected))
            _, _, tj = _req(srv.server_port, "GET", "/v1/sandrune/topology")
            _, _, sj = _req(srv.server_port, "GET", "/v1/sandrune/status")
            _, _, rj = _req(srv.server_port, "GET", "/status")
            _, _, cj = _req(srv.server_port, "GET", "/v1/mesh/calls")
        self.assertEqual((tj["kloop_adaptive"]["enabled"], tj["kloop_adaptive"]["calls"], tj["kloop_adaptive"]["tier_counts"], sj["kloop_adaptive"]["calls"], rj["kloop_adaptive"]["tier_counts"]["hard"]), (True, 4, {"easy": 1, "medium": 1, "hard": 2}, 4, 2))
        self.assertTrue(all("kloop_plan" in r and r["kloop_plan"]["latency_ms"] < 50.0 for r in cj["recent"]))
        self.assertEqual([r["headers"].get("x-sandrune-kloop-plan") for r in peer.requests], ["easy", "medium", "hard", "hard"])

        _, srv2 = self._router()
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_KLOOP_ADAPTIVE": "1"}, clear=False), mock.patch.object(mesh_router, "_kloop_module", return_value=None), mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
            c, h, _ = _req(srv2.server_port, "POST", "/v1/chat/completions", {"model": "qwen-wave1", "messages": [{"role": "user", "content": "hi"}]})
            _, _, sj2 = _req(srv2.server_port, "GET", "/v1/sandrune/status")
        self.assertTrue(c == 200 and "x-sandrune-kloop-plan" not in h and sj2["kloop_adaptive"]["errors"] == 1 and sj2["kloop_adaptive"]["calls"] == 0)


class TestWave1DisaggAndTopology(_Wave1Base):
    def test_disagg_two_stage_slot_handoff_and_error_fallback(self) -> None:
        pf, df = self._peer("FastPrefill"), self._peer("FastDecode")
        topo = {"nodes": [_peer_node(pf, node_id="peer-prefill", prefill_tps=4000.0, decode_tps=20.0),
                          _peer_node(df, node_id="peer-decode", prefill_tps=400.0, decode_tps=120.0)],
                "counts": {"serving": 2, "total": 2}, "generated_at": 1700000020.0}
        _, srv = self._router()
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_DISAGG_PD": "1", "SANDRUNE_ROUTER_KLOOP_ADAPTIVE": "0"}, clear=False), mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
            c, h, d = _req(srv.server_port, "POST", "/v1/chat/completions", {"model": "qwen-wave1", "messages": [{"role": "user", "content": "Context block. " * 400}], "max_tokens": 128})
            _, _, sj = _req(srv.server_port, "GET", "/v1/sandrune/status")
        self.assertEqual((c, h.get("x-sandrune-disagg-mode"), h.get("x-sandrune-prefill-node"), h.get("x-sandrune-node")), (200, "disaggregated", "FastPrefill", "FastDecode"))
        self.assertTrue("FastDecode" in d["choices"][0]["message"]["content"] and sj["disagg_pd"]["enabled"] and (sj["disagg_pd"]["evaluated"], sj["disagg_pd"]["disaggregated"], sj["disagg_pd"]["colocated"], sj["disagg_pd"]["fallbacks"]) == (1, 1, 0, 0))
        self.assertTrue(len(pf.requests) == 1 and pf.requests[0]["stage"] == "prefill" and pf.requests[0]["body"]["max_tokens"] == 1 and pf.requests[0]["body"]["cache_prompt"] is True)
        self.assertTrue(len(df.requests) == 1 and df.requests[0]["stage"] == "decode" and df.requests[0]["body"]["cache_prompt"] is True and df.requests[0]["headers"].get("x-sandrune-prefill-node") == "FastPrefill")

        ps, ds = self._peer("FastPrefill", slot_api=True), self._peer("FastDecode", slot_api=True)
        topo_s = {"nodes": [_peer_node(ps, node_id="peer-prefill", prefill_tps=4000.0, decode_tps=20.0, slot_state_api=True),
                            _peer_node(ds, node_id="peer-decode", prefill_tps=400.0, decode_tps=120.0, slot_state_api=True)],
                  "counts": {"serving": 2, "total": 2}, "generated_at": 1700000021.0}
        _, srv_s = self._router()
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_DISAGG_PD": "1"}, clear=False), mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo_s):
            c_s, _, _ = _req(srv_s.server_port, "POST", "/v1/completions", {"model": "qwen-wave1", "prompt": "Slot transfer test payload. " * 200, "max_tokens": 128})
            _, _, cj = _req(srv_s.server_port, "GET", "/v1/mesh/calls")
        self.assertTrue(c_s == 200 and cj["recent"][0]["disagg_pd"]["slot_transfer"])
        self.assertEqual(([r["path"] for r in ps.requests], [r["path"] for r in ds.requests]), (["/v1/completions", "/slots/0?action=save"], ["/slots/0?action=restore", "/v1/completions"]))

        pb, dg = self._peer("BadPrefill", fail_status=500, fail_stage="prefill"), self._peer("GoodDecode")
        topo_b = {"nodes": [_peer_node(pb, node_id="peer-prefill", prefill_tps=4000.0, decode_tps=20.0),
                            _peer_node(dg, node_id="peer-decode", prefill_tps=400.0, decode_tps=120.0)],
                  "counts": {"serving": 2, "total": 2}, "generated_at": 1700000022.0}
        _, srv_b = self._router()
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_DISAGG_PD": "1"}, clear=False), mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo_b):
            c_b, h_b, d_b = _req(srv_b.server_port, "POST", "/v1/chat/completions", {"model": "qwen-wave1", "messages": [{"role": "user", "content": "Fallback test text. " * 300}], "max_tokens": 128})
            _, _, tj_b = _req(srv_b.server_port, "GET", "/v1/sandrune/topology")
        self.assertTrue(c_b == 200 and "x-sandrune-disagg-mode" not in h_b and h_b.get("x-sandrune-node") == "GoodDecode" and "GoodDecode" in d_b["choices"][0]["message"]["content"])
        self.assertTrue(tj_b["disagg_pd"]["evaluated"] == 1 and tj_b["disagg_pd"]["disaggregated"] == 0 and tj_b["disagg_pd"]["fallbacks"] >= 1)
        self.assertEqual((len(pb.requests), pb.requests[0]["stage"], len(dg.requests), dg.requests[0]["stage"]), (1, "prefill", 1, ""))

    def test_short_prompt_slow_link_invalid_min_chars_and_topology_auth(self) -> None:
        pf, df = self._peer("FastPrefill"), self._peer("FastDecode")
        slow = {"nodes": [_peer_node(pf, node_id="peer-prefill", prefill_tps=4000.0, decode_tps=20.0, net_bw_gbps=0.05, rtt_ms=80.0, link_mode="relay:sea"),
                          _peer_node(df, node_id="peer-decode", prefill_tps=400.0, decode_tps=120.0, net_bw_gbps=0.05, rtt_ms=80.0, link_mode="relay:sea")],
                "counts": {"serving": 2, "total": 2}, "generated_at": 1700000023.0}
        _, srv = self._router()
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_DISAGG_PD": "1"}, clear=False), mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=slow):
            self.assertEqual(_req(srv.server_port, "POST", "/v1/chat/completions", {"model": "qwen-wave1", "messages": [{"role": "user", "content": "short prompt"}]})[0], 200)
            self.assertEqual(_req(srv.server_port, "GET", "/v1/sandrune/status")[2]["disagg_pd"]["evaluated"], 0)
            _, hl, _ = _req(srv.server_port, "POST", "/v1/chat/completions", {"model": "qwen-wave1", "messages": [{"role": "user", "content": "Slow link test. " * 400}], "max_tokens": 128})
            st2 = _req(srv.server_port, "GET", "/v1/sandrune/status")[2]["disagg_pd"]
        self.assertTrue("x-sandrune-disagg-mode" not in hl and (st2["evaluated"], st2["colocated"], st2["disaggregated"]) == (1, 1, 0))

        _, srv_e = self._router()
        topo_e = {"nodes": [_peer_node(pf, node_id="peer-a"), _peer_node(df, node_id="peer-b")], "counts": {"serving": 2, "total": 2}, "generated_at": 1700000024.0}
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_DISAGG_PD": "1", "SANDRUNE_ROUTER_DISAGG_MIN_CHARS": "not-an-int"}, clear=False), mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo_e):
            self.assertEqual(_req(srv_e.server_port, "POST", "/v1/chat/completions", {"model": "qwen-wave1", "messages": [{"role": "user", "content": "x" * 5000}]})[0], 200)
            self.assertEqual(_req(srv_e.server_port, "GET", "/v1/sandrune/status")[2]["disagg_pd"]["fallbacks"], 1)

        tok = "sr_wave1_topology_secret_0123456789"
        warm = self._peer("WarmNode")
        topo_w = {"nodes": [_peer_node(warm, node_id="peer-warm", model="qwen-wave1")], "counts": {"serving": 1, "total": 1}, "generated_at": 1700000030.0}
        _, srv_t = self._router(auth_token=tok)
        with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo_w):
            self.assertEqual(_req(srv_t.server_port, "GET", "/v1/sandrune/topology")[0], 401)
            self.assertEqual(_req(srv_t.server_port, "GET", "/v1/sandrune/topology", headers={"Authorization": "Bearer wrong-token"})[0], 401)
            for _ in range(mesh_router.HOT_PREFIX_MIN_HITS + 1):
                self.assertEqual(_req(srv_t.server_port, "POST", "/v1/chat/completions", {"model": "qwen-wave1", "messages": [{"role": "user", "content": "steady prefix for affinity"}]}, headers={"Authorization": f"Bearer {tok}"})[0], 200)
            code_ok, _, data = _req(srv_t.server_port, "GET", "/v1/sandrune/topology", headers={"x-api-key": tok})
        pc = data["prefix_cache"]
        self.assertTrue(code_ok == 200 and len(data["nodes"]) == 1 and data["models"] == ["qwen-wave1"] and pc["hot_entries"] >= 1 and pc["hot_key_hits"] >= mesh_router.HOT_PREFIX_MIN_HITS)
        self.assertEqual((pc["per_node"]["peer-warm"]["routes"], pc["per_node"]["peer-warm"]["hits"]), (mesh_router.HOT_PREFIX_MIN_HITS + 1, mesh_router.HOT_PREFIX_MIN_HITS))
        self.assertTrue("kloop_adaptive" in data and "disagg_pd" in data)


if __name__ == "__main__":
    unittest.main()
