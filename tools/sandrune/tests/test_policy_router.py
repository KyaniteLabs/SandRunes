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

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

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
        body = json.dumps({
            "answers": {
                "job_class": {"choice": "code_polyglot"},
                "complexity": {"choice": "deep_s2"},
            }
        }).encode("utf-8")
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
            if self.__class__._active > self.__class__.max_concurrent:
                self.__class__.max_concurrent = self.__class__._active
        released = False

        def _release_active() -> None:
            nonlocal released
            if not released:
                released = True
                with self._lock:
                    self.__class__._active -= 1

        try:
            time.sleep(0.08)
            if obj.get("stream"):
                chunk1 = json.dumps({
                    "id": "chatcmpl-test",
                    "object": "chat.completion.chunk",
                    "model": obj.get("model", "mock"),
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": None}],
                })
                chunk2 = json.dumps({
                    "id": "chatcmpl-test",
                    "object": "chat.completion.chunk",
                    "model": obj.get("model", "mock"),
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                })
                body_out = f"data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body_out)))
                self.end_headers()
                _release_active()
                self.wfile.write(body_out)
                return
            resp = json.dumps({
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": obj.get("model", "mock"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "OK"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            _release_active()
            self.wfile.write(resp)
        finally:
            _release_active()


class TestPolicyRouter(unittest.TestCase):
    def setUp(self) -> None:
        _MockBackendHandler.last_bodies = []
        _MockBackendHandler.max_concurrent = 0
        _MockBackendHandler._active = 0
        _MockSystemOneHandler.mode = "ok"

        self.s1_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSystemOneHandler)
        self.s1_port = self.s1_srv.server_address[1]
        threading.Thread(target=self.s1_srv.serve_forever, daemon=True).start()

        self.be_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockBackendHandler)
        self.be_port = self.be_srv.server_address[1]
        threading.Thread(target=self.be_srv.serve_forever, daemon=True).start()

        self.td = tempfile.TemporaryDirectory()
        self.policy_path = Path(self.td.name) / "routing_policy.json"
        policy = {
            "systemone_endpoints": [
                {"url": f"http://127.0.0.1:{self.s1_port}/v1/systemone", "source": "mock_s1", "timeout_s": 1.0}
            ],
            "auto_aliases": ["custom-auto"],
            "routes": {
                "code_polyglot": ["coder-32b", "fast-4b"],
                "fast_interactive": ["fast-4b", "coder-32b"],
            },
            "single_slot_models": ["coder-32b", "fast-4b"],
            "require_system_turn_models": ["fast-4b"],
        }
        self.policy_path.write_text(json.dumps(policy), encoding="utf-8")

        self.router = mr.MeshRouter()
        self.srv = mr.SandruneRouterHTTPServer(
            ("127.0.0.1", 0),
            self.router,
            auth_token="test-token-12345",
            routing_policy_path=self.policy_path,
        )
        self.port = self.srv.server_address[1]
        self.fake_topo = {
            "generated_at": 1.0,
            "nodes": [
                {
                    "id": "peer-000000000001",
                    "node_id": "peer-000000000001",
                    "name": "utility-node",
                    "host": "127.0.0.1",
                    "port": self.be_port,
                    "transport": "loopback",
                    "scheme": "http",
                    "link_mode": "direct",
                    "role": "serving",
                    "status": "online",
                    "is_local": True,
                    "is_utility": True,
                    "chat_eligible": False,
                    "role_tag": "compaction",
                    "online": True,
                    "slots_total": 4,
                    "slots_busy": 0,
                    "latency_ms": 1.0,
                    "active_model": "compaction-4b",
                    "models": ["compaction-4b", "router-s1"],
                },
                {
                    "id": "peer-000000000002",
                    "node_id": "peer-000000000002",
                    "name": "code-box",
                    "host": "127.0.0.1",
                    "port": self.be_port,
                    "transport": "loopback",
                    "scheme": "http",
                    "link_mode": "direct",
                    "role": "serving",
                    "status": "online",
                    "is_local": True,
                    "online": True,
                    "slots_total": 4,
                    "slots_busy": 0,
                    "latency_ms": 1.0,
                    "active_model": "coder-32b",
                    "models": ["coder-32b", "fast-4b"],
                },
            ],
        }
        self.srv.get_topology = lambda refresh=False: self.fake_topo  # type: ignore[method-assign]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.router.close()
        self.be_srv.shutdown()
        self.be_srv.server_close()
        self.s1_srv.shutdown()
        self.s1_srv.server_close()
        self.td.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict[str, str], dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = {"Authorization": "Bearer test-token-12345"}
        if data is not None:
            hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=hdrs, method=method)
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))

    def test_models_status_explain_and_fallback(self) -> None:
        st, _, models = self._req("GET", "/v1/models")
        self.assertEqual(st, 200)
        mids = [m["id"] for m in models["data"]]
        self.assertIn("auto", mids)
        self.assertIn("sandrunes-auto", mids)
        self.assertIn("custom-auto", mids)

        st, _, fstat = self._req("GET", "/v1/fleet/status")
        self.assertEqual(st, 200)
        self.assertTrue(fstat["policy_router_enabled"])
        self.assertIn("coder-32b", fstat["single_slot_queues"])

        st, _, exp = self._req("POST", "/v1/route/explain", {
            "model": "auto",
            "messages": [{"role": "user", "content": "Fix Python segfault"}],
        })
        self.assertEqual(st, 200)
        self.assertEqual(exp["job_class"], "code_polyglot")
        self.assertEqual(exp["routed_model"], "coder-32b")
        self.assertEqual(exp["routed_host"], "code-box")
        self.assertEqual(exp["router_source"], "mock_s1")
        self.assertNotIn("compaction-4b", exp["eligible_live_models"])
        self.assertNotIn("router-s1", exp["eligible_live_models"])

        # Fallback to heuristic when System-1 endpoint returns 503.
        _MockSystemOneHandler.mode = "down"
        st, _, exp2 = self._req("POST", "/v1/route/explain", {
            "model": "auto",
            "messages": [{"role": "user", "content": "Reply with one greeting word please"}],
        })
        self.assertEqual(st, 200)
        self.assertEqual(exp2["router_source"], "heuristic_fb")
        self.assertEqual(exp2["routed_model"], "fast-4b")

    def test_auto_attribution_system_normalization_and_semaphore(self) -> None:
        st, hdrs, resp = self._req("POST", "/v1/chat/completions", {
            "model": "fast-4b",
            "messages": [{"role": "user", "content": "Say OK"}],
        })
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("X-Sandrune-System-Normalized"), "1")
        self.assertEqual(_MockBackendHandler.last_bodies[-1]["messages"][0]["role"], "system")
        self.assertEqual(resp["choices"][0]["message"]["content"], "OK")

        # Concurrent custom-auto calls to single-slot coder-32b must serialize via Semaphore(1).
        results: list[tuple[int, dict[str, str]]] = []
        lock = threading.Lock()

        def _worker() -> None:
            s, h, _ = self._req("POST", "/v1/chat/completions", {
                "model": "custom-auto",
                "messages": [{"role": "user", "content": "Refactor python function"}],
            })
            with lock:
                results.append((s, h))

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(len(results), 2)
        for s, h in results:
            self.assertEqual(s, 200)
            self.assertEqual(h.get("X-Sandrune-Routed-Model"), "coder-32b")
            self.assertEqual(h.get("X-Sandrune-Routed-Host"), "code-box")
            self.assertEqual(h.get("X-Sandrune-Task-Class"), "code_polyglot")
            self.assertIn(h.get("X-Sandrune-Router-Source"), ("mock_s1", "mock_s1_cache"))
            self.assertIsNotNone(h.get("X-Sandrune-SystemOne-Ms"))
        self.assertEqual(_MockBackendHandler.max_concurrent, 1)


if __name__ == "__main__":
    unittest.main()
