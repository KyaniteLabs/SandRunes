#!/usr/bin/env python3
"""Unit tests for canonical PolicyAutoRouter in mesh_router.py."""

from __future__ import annotations

import http.server
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

sys.path.insert(0, str(_ts.SANDRUNE_DIR))
import mesh_router as mr  # noqa: E402


class _MockSystemOneHandler(http.server.BaseHTTPRequestHandler):
    mode = "ok"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        _ = self.rfile.read(int(self.headers.get("Content-Length") or "0"))
        if self.__class__.mode != "ok":
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b'{"error":"down"}')
            return
        body = json.dumps({"answers": {"job_class": {"choice": "code_polyglot"}, "complexity": {"choice": "deep_s2"}}}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _MockBackendHandler(http.server.BaseHTTPRequestHandler):
    last_bodies: list[dict] = []
    max_concurrent = 0
    _active = 0
    _lock = threading.Lock()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or "0"))
        obj = json.loads(raw.decode("utf-8"))
        with self._lock:
            self.__class__.last_bodies.append(obj)
            self.__class__._active += 1
            self.__class__.max_concurrent = max(self.__class__.max_concurrent, self.__class__._active)
        released = False

        def _rel() -> None:
            nonlocal released
            if not released:
                released = True
                with self._lock:
                    self.__class__._active -= 1

        try:
            time.sleep(0.08)
            if obj.get("stream"):
                c1 = json.dumps({"id": "chatcmpl-test", "object": "chat.completion.chunk", "model": obj.get("model", "mock"), "choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": None}]})
                c2 = json.dumps({"id": "chatcmpl-test", "object": "chat.completion.chunk", "model": obj.get("model", "mock"), "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}})
                out = f"data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n".encode("utf-8")
                ctype = "text/event-stream"
            else:
                out = json.dumps({"id": "chatcmpl-test", "object": "chat.completion", "model": obj.get("model", "mock"), "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}}).encode("utf-8")
                ctype = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            _rel()
            self.wfile.write(out)
        finally:
            _rel()


class TestPolicyRouter(unittest.TestCase):
    def setUp(self) -> None:
        _MockBackendHandler.last_bodies, _MockBackendHandler.max_concurrent, _MockBackendHandler._active, _MockSystemOneHandler.mode = [], 0, 0, "ok"
        self.s1_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSystemOneHandler)
        self.be_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        for s in (self.s1_srv, self.be_srv):
            threading.Thread(target=s.serve_forever, daemon=True).start()
        self.td = tempfile.TemporaryDirectory()
        self.policy_path = Path(self.td.name) / "routing_policy.json"
        self.policy_path.write_text(json.dumps({
            "systemone_endpoints": [{"url": f"http://127.0.0.1:{self.s1_srv.server_address[1]}/v1/systemone", "source": "mock_s1", "timeout_s": 1.0}],
            "auto_aliases": ["custom-auto"],
            "routes": {"code_polyglot": ["coder-32b", "fast-4b"], "fast_interactive": ["fast-4b", "coder-32b"]},
            "single_slot_models": ["coder-32b", "fast-4b"],
            "require_system_turn_models": ["fast-4b"],
        }), encoding="utf-8")
        self.router = mr.MeshRouter()
        self.srv = mr.SandruneRouterHTTPServer(("127.0.0.1", 0), self.router, auth_token="test-token-12345", routing_policy_path=self.policy_path)
        self.port = self.srv.server_address[1]
        be_port = self.be_srv.server_address[1]
        self.fake_topo = {"generated_at": 1.0, "nodes": [
            {"id": "peer-000000000001", "node_id": "peer-000000000001", "name": "utility-node", "host": "127.0.0.1", "port": be_port, "transport": "loopback", "scheme": "http", "link_mode": "direct", "role": "serving", "status": "online", "is_local": True, "is_utility": True, "chat_eligible": False, "role_tag": "compaction", "online": True, "slots_total": 4, "slots_busy": 0, "latency_ms": 1.0, "active_model": "compaction-4b", "models": ["compaction-4b", "router-s1"]},
            {"id": "peer-000000000002", "node_id": "peer-000000000002", "name": "code-box", "host": "127.0.0.1", "port": be_port, "transport": "loopback", "scheme": "http", "link_mode": "direct", "role": "serving", "status": "online", "is_local": True, "online": True, "slots_total": 4, "slots_busy": 0, "latency_ms": 1.0, "active_model": "coder-32b", "models": ["coder-32b", "fast-4b"]},
        ]}
        self.srv.get_topology = lambda refresh=False: self.fake_topo  # type: ignore[method-assign]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        for s in (self.srv, self.be_srv, self.s1_srv):
            s.shutdown()
            s.server_close()
        self.router.close()
        self.td.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict[str, str], dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = {"Authorization": "Bearer test-token-12345", **({"Content-Type": "application/json"} if data is not None else {})}
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=hdrs, method=method), timeout=10) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))

    def test_models_status_explain_fallback_and_semaphore(self) -> None:
        st, _, models = self._req("GET", "/v1/models")
        mids = [m["id"] for m in models["data"]]
        self.assertTrue(st == 200 and all(x in mids for x in ("auto", "sandrunes-auto", "custom-auto")))
        st_f, _, fstat = self._req("GET", "/v1/fleet/status")
        self.assertTrue(st_f == 200 and fstat["policy_router_enabled"] and "coder-32b" in fstat["single_slot_queues"])
        st_e, _, exp = self._req("POST", "/v1/route/explain", {"model": "auto", "messages": [{"role": "user", "content": "Fix Python segfault"}]})
        self.assertEqual((st_e, exp["job_class"], exp["routed_model"], exp["routed_host"], exp["router_source"]), (200, "code_polyglot", "coder-32b", "code-box", "mock_s1"))
        self.assertTrue("compaction-4b" not in exp["eligible_live_models"] and "router-s1" not in exp["eligible_live_models"])

        _MockSystemOneHandler.mode = "down"
        st2, _, exp2 = self._req("POST", "/v1/route/explain", {"model": "auto", "messages": [{"role": "user", "content": "Reply with one greeting word please"}]})
        self.assertEqual((st2, exp2["router_source"], exp2["routed_model"]), (200, "heuristic_fb", "fast-4b"))

        _MockSystemOneHandler.mode = "ok"
        st_c, hc, rc = self._req("POST", "/v1/chat/completions", {"model": "fast-4b", "messages": [{"role": "user", "content": "Say OK"}]})
        self.assertEqual((st_c, hc.get("X-Sandrune-System-Normalized"), _MockBackendHandler.last_bodies[-1]["messages"][0]["role"], rc["choices"][0]["message"]["content"]), (200, "1", "system", "OK"))

        results: list[tuple[int, dict[str, str]]] = []
        lock = threading.Lock()

        def _worker() -> None:
            s, h, _ = self._req("POST", "/v1/chat/completions", {"model": "custom-auto", "messages": [{"role": "user", "content": "Refactor python function"}]})
            with lock:
                results.append((s, h))

        t1, t2 = threading.Thread(target=_worker), threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(len(results), 2)
        for s, h in results:
            self.assertEqual((s, h.get("X-Sandrune-Routed-Model"), h.get("X-Sandrune-Routed-Host"), h.get("X-Sandrune-Task-Class")), (200, "coder-32b", "code-box", "code_polyglot"))
            self.assertTrue(h.get("X-Sandrune-Router-Source") in ("mock_s1", "mock_s1_cache") and h.get("X-Sandrune-SystemOne-Ms") is not None)
        self.assertEqual(_MockBackendHandler.max_concurrent, 1)


if __name__ == "__main__":
    unittest.main()
