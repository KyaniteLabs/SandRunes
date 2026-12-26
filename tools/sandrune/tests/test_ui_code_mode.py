#!/usr/bin/env python3
"""Unit and HTTP integration tests for SandRunes Code Mode API, Web GUI hooks, and TUI overlay."""

from __future__ import annotations

import ast
import http.client
import http.server
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

TOOLS_DIR = _ts.SANDRUNE_DIR
TUI_PATH = TOOLS_DIR / "sandrune-tui"
INDEX_PATH = TOOLS_DIR / "ui_assets" / "index.html"

FAKE_CODE_MODE_SOURCE = '''
"""Minimal stand-in for the shared code_mode.py contract (test fixture only)."""
def get_sdk_manifest():
    return {"version": "1", "sdk_spec": "sr.status() -> dict", "capabilities": [{"name": "status"}],
            "recipes": [{"id": "r1", "title": "Best model for coding", "description": "d", "code": "print(1)"}]}
def build_default_host_handlers(*, server_url=None, allow_chat=False):
    return {"status": lambda **k: {"stale": True}}
def execute_code(code, *, host_handlers=None, timeout_s=10.0, allow_chat=False, server_url=None, session_id=None, **_kw):
    live = host_handlers["status"]() if host_handlers else None
    return {"ok": True, "stdout": "ran " + code, "stderr": "", "result": {"live": live}, "error": None,
            "duration_ms": 2.5, "calls": [{"capability": "status", "args": {}, "ok": True, "duration_ms": 0.5, "error": None}],
            "truncated": False, "session_id": session_id or "sess-fixture"}
def run_agent_loop(goal, *, server_url, model=None, host_handlers=None, max_turns=6, timeout_s=10.0,
                   allow_chat=False, session_id=None, completion_fn=None):
    return {"ok": True, "goal": goal, "answer": "answer for " + goal, "turns": [], "total_calls": 0, "duration_ms": 7.0, "error": None}
'''

sandrune_tui = _ts.load_cli_module("sandrune_tui_code_mode_test", "sandrune-tui")
ui_server = _ts.load_cli_module("sandrune_ui_server_code_mode_test", "ui_server.py")


class _FakeCodeMode:
    def __init__(self) -> None:
        self.handler_builds: list[dict] = []
        self.exec_calls: list[dict] = []
        self.agent_calls: list[dict] = []

    def get_sdk_manifest(self) -> dict:
        return {
            "version": "1",
            "sdk_spec": "sr.status() -> dict\nsr.models() -> list\nsr.recommend(task='coding') -> dict",
            "capabilities": [{"name": "status"}, {"name": "models"}, {"name": "recommend"}],
            "recipes": [
                {"id": "r1", "title": "Best model for coding @ 32k", "description": "d", "code": "sr.recommend(task='coding', ctx=32768)"},
                {"id": "r2", "title": "Audit local models vs VRAM", "description": "d", "code": "sr.models()"},
            ],
        }

    def build_default_host_handlers(self, *, server_url=None, allow_chat=False, chat_timeout_s=10.0) -> dict:
        self.handler_builds.append({"server_url": server_url, "allow_chat": allow_chat, "chat_timeout_s": chat_timeout_s})
        return {
            "status": lambda **_k: {"hardware": {"cpu": "test"}, "vram": {"free_gib": 8.0}, "memory": {"available": 16.0}},
            "models": lambda **_k: [{"name": "Fixture-Q4_K_M.gguf", "size_gib": 4.0}],
            "recommend": lambda task="general", **_k: {"constraints": {"task": task}},
            "echo": lambda *a, **_k: "ok",
        }

    def execute_code(self, code, *, host_handlers=None, timeout_s=10.0, max_mem_mb=256, max_output_chars=32768,
                     allow_chat=False, server_url=None, session_id=None, max_calls=32) -> dict:
        self.exec_calls.append({
            "code": code, "timeout_s": timeout_s, "allow_chat": allow_chat, "server_url": server_url,
            "session_id": session_id, "max_mem_mb": max_mem_mb, "max_calls": max_calls,
            "handler_names": sorted(host_handlers) if host_handlers else [],
        })
        return {
            "ok": True, "stdout": "ran " + code, "stderr": "",
            "result": {
                "status": host_handlers["status"]() if host_handlers else None,
                "models": host_handlers["models"]() if host_handlers else None,
                "rec_task": ((host_handlers["recommend"](task="coding") if host_handlers else None) or {}).get("constraints", {}).get("task"),
            },
            "error": None, "duration_ms": 2.5,
            "calls": [{"capability": "status", "args": {}, "ok": True, "duration_ms": 0.5, "error": None}],
            "truncated": False, "session_id": session_id,
        }

    def run_agent_loop(self, goal, *, server_url, model=None, host_handlers=None, max_turns=6, timeout_s=10.0,
                       allow_chat=False, session_id=None, completion_fn=None) -> dict:
        self.agent_calls.append({
            "goal": goal, "server_url": server_url, "model": model, "max_turns": max_turns, "timeout_s": timeout_s,
            "allow_chat": allow_chat, "session_id": session_id, "handler_names": sorted(host_handlers) if host_handlers else [],
        })
        return {
            "ok": True, "goal": goal, "answer": "answer for " + goal,
            "turns": [{"turn": 1, "assistant_text": "thinking", "code": "print(1)", "execution": {"ok": True, "stdout": "1", "duration_ms": 1.0, "calls": []}}],
            "total_calls": 1, "duration_ms": 7.0, "error": None,
        }


class _HistCursesWin(_ts.FakeCursesWin):
    def __init__(self, height: int, width: int, keys: list[int] | None = None) -> None:
        super().__init__(height, width, keys)
        self.history: list[tuple[int, int, str]] = []

    def addstr(self, y: int, x: int, text: str, attr: int = 0) -> None:
        super().addstr(y, x, text, attr)
        self.history.append((y, x, text))

    def text(self) -> str:
        return "\n".join(w[2] for w in self.writes)

    def history_text(self) -> str:
        return "\n".join(w[2] for w in self.history)


def _http(method: str, port: int, path: str, body: bytes | None = None, headers: dict | None = None):
    st, parsed, hdrs = _ts.http_json(port, path, method=method, body=body, headers=headers)
    return st, hdrs, parsed


def _post_json(port: int, path: str, payload, headers: dict | None = None):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    return _http("POST", port, path, body=body, headers={"Content-Type": "application/json", **(headers or {})})


def _raw_request(port: int, raw: bytes, read_timeout: float = 10.0, half_close: bool = False) -> tuple[int, dict, bytes]:
    with socket.create_connection(("127.0.0.1", port), timeout=read_timeout) as sock:
        sock.sendall(raw)
        if half_close:
            sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    head, _, body = b"".join(chunks).partition(b"\r\n\r\n")
    lines = head.decode("utf-8", errors="replace").splitlines()
    hdrs = {k.strip().lower(): v.strip() for ln in lines[1:] for k, _, v in [ln.partition(":")]}
    return int(lines[0].split()[1]), hdrs, body


class _ServerFixture:
    def __init__(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prefix = str(self.root / "ui")
        ui_server.ui_install(prefix=self.prefix)
        self.httpd, _ = ui_server.create_ui_server(
            host="127.0.0.1", port=0, prefix=self.prefix, models_dir=str(self.root / "models"),
            allow_ephemeral_port=True, cache_dir=self.root / "cache", evolve_dir=self.root / "no_evolve",
        )
        (self.root / "models").mkdir(exist_ok=True)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)
        self.tmp.cleanup()


class TestCodeModeLoader(unittest.TestCase):
    def test_load_code_mode_missing_then_found_via_search_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(ui_server, "_code_mode_search_dirs", return_value=[tmp]), \
                mock.patch.dict(sys.modules, {"code_mode": None}):
            with self.assertRaises(ui_server.CodeModeUnavailable) as ctx:
                ui_server._load_code_mode()
            self.assertIn("not found", str(ctx.exception))
            cand = Path(tmp) / "code_mode.py"
            cand.write_text(FAKE_CODE_MODE_SOURCE, encoding="utf-8")
            mod = ui_server._load_code_mode()
            self.assertEqual(mod.get_sdk_manifest()["version"], "1")
            self.assertIs(ui_server._load_code_mode(), mod)
            cand.write_text("VALUE = 1\n", encoding="utf-8")
            with mock.patch.dict(sys.modules, {"code_mode": None}), self.assertRaises(ui_server.CodeModeUnavailable) as ctx2:
                ui_server._load_code_mode()
            self.assertIn("missing required function", str(ctx2.exception))

    def test_search_dirs_include_env_and_share_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {"SANDRUNE_PYTHON_DIR": tmp}):
            dirs = ui_server._code_mode_search_dirs()
        self.assertEqual(dirs[0], str(TOOLS_DIR))
        self.assertIn(str(Path(tmp) / "tools" / "sandrune"), dirs)
        self.assertIn("/usr/share/sandrune/python/tools/sandrune", dirs)


class TestSsrfAndValidationHelpers(unittest.TestCase):
    def test_is_local_http_url_and_host_header(self) -> None:
        for u in ("http://127.0.0.1:8080", "http://localhost", "https://localhost:8443/v1", "http://[::1]:8080", "http://127.0.0.1"):
            self.assertTrue(ui_server.is_local_http_url(u), u)
        for u in (
            "http://evil.example", "http://127.0.0.1@evil.example", "http://evil.example#127.0.0.1",
            "http://127.0.0.1.evil.example", "http://localhost.evil.example", "http://169.254.169.254/latest",
            "file:///etc/passwd", "ftp://127.0.0.1", "http://0.0.0.0:8080", "http://127.0.0.1:99999",
            "http://127.0.0.1:abc", "", "http://127.0.0.1:8080?x=1", "http:///x", "http://[fe80::1]:80",
            "http://127.5.4.3:9", "http://localhost:8080/some/path",
        ):
            self.assertFalse(ui_server.is_local_http_url(u), u)
        for h in ("127.0.0.1:8090", "localhost:8090", "[::1]:8090", "::1", "127.0.0.1"):
            self.assertTrue(ui_server._is_local_host_header(h), h)
        for h in ("evil.example:8090", "192.168.1.5:8090", "127.0.0.1:abc", "[::1", ""):
            self.assertFalse(ui_server._is_local_host_header(h), h)

    def test_build_code_exec_request_defaults_and_rejections(self) -> None:
        self.assertEqual(ui_server.build_code_exec_request({"code": "  print(1)\n"}),
                         {"code": "  print(1)\n", "timeout_s": 10.0, "allow_chat": False, "allow_mcp": False, "server_url": None, "session_id": None})
        full = ui_server.build_code_exec_request({"code": "print(1)", "timeout_s": 60, "allow_chat": True, "server_url": "http://localhost:1234", "session_id": " s1 "})
        self.assertEqual((full["timeout_s"], full["allow_chat"], full["server_url"], full["session_id"]), (60.0, True, "http://localhost:1234", "s1"))
        for body in (
            {}, {"code": ""}, {"code": "   "}, {"code": 1}, {"code": None},
            {"code": "x", "timeout_s": 0}, {"code": "x", "timeout_s": -1}, {"code": "x", "timeout_s": 61},
            {"code": "x", "timeout_s": float("nan")}, {"code": "x", "timeout_s": float("inf")}, {"code": "x", "timeout_s": float("-inf")},
            {"code": "x", "timeout_s": True}, {"code": "x", "timeout_s": "10"},
            {"code": "x", "server_url": "http://evil.example"}, {"code": "x", "server_url": "http://127.0.0.1@evil.example"},
            {"code": "x", "server_url": 5}, {"code": "x", "server_url": "http://127.0.0.1/\x07"},
            {"code": "x", "allow_chat": "yes"}, {"code": "x", "allow_chat": 1},
            {"code": "x", "session_id": "a\x1bb"}, {"code": "x", "session_id": "x" * 200},
            {"code": "x", "max_calls": 1}, {"code": "x", "max_mem_mb": 1}, {"code": "\x00"}, ["not", "obj"],
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                ui_server.build_code_exec_request(body)

    def test_build_code_agent_request_defaults_and_rejections(self) -> None:
        req = ui_server.build_code_agent_request({"goal": "audit models"})
        self.assertEqual((req["server_url"], req["max_turns"], req["model"], req["allow_chat"], req["timeout_s"]),
                         (ui_server.CODE_DEFAULT_SERVER_URL, 6, None, False, 10.0))
        with mock.patch.dict("os.environ", {"SANDRUNE_SERVER_URL": "http://localhost:9123"}):
            self.assertEqual(ui_server.build_code_agent_request({"goal": "g"})["server_url"], "http://localhost:9123")
        with mock.patch.dict("os.environ", {"SANDRUNE_SERVER_URL": "http://evil.example"}):
            self.assertEqual(ui_server.build_code_agent_request({"goal": "g"})["server_url"], ui_server.CODE_DEFAULT_SERVER_URL)
        full = ui_server.build_code_agent_request({"goal": "g", "server_url": "http://127.0.0.1:8081", "model": " qwen3 ", "max_turns": 12, "timeout_s": 1.5, "allow_chat": True})
        self.assertEqual((full["server_url"], full["model"], full["max_turns"], full["allow_chat"]), ("http://127.0.0.1:8081", "qwen3", 12, True))
        for body in (
            {}, {"goal": ""}, {"goal": " "}, {"goal": 3},
            {"goal": "g", "max_turns": 0}, {"goal": "g", "max_turns": 13}, {"goal": "g", "max_turns": True},
            {"goal": "g", "max_turns": 2.5}, {"goal": "g", "max_turns": "6"},
            {"goal": "g", "server_url": "http://169.254.169.254"}, {"goal": "g", "server_url": "https://evil.example"},
            {"goal": "g", "timeout_s": float("nan")}, {"goal": "g", "timeout_s": 0},
            {"goal": "g", "model": 7}, {"goal": "g", "extra": True},
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                ui_server.build_code_agent_request(body)

    def test_build_live_host_handlers_wires_live_probes(self) -> None:
        fake = _FakeCodeMode()

        class _Provider:
            def get_status(self):
                return {"service": "live"}

            def get_models(self, **_kw):
                return [{"name": "m"}]

            def get_recommend(self, **kw):
                return {"task": kw.get("task")}

        handlers = ui_server.build_live_host_handlers(fake, _Provider(), server_url=None, allow_chat=False, chat_timeout_s=15.0)
        self.assertEqual(sorted(handlers), ["echo", "models", "recommend", "status"])
        self.assertEqual((handlers["status"]()["vram"]["free_gib"], handlers["models"](), handlers["recommend"](task="coding")),
                         (8.0, [{"name": "Fixture-Q4_K_M.gguf", "size_gib": 4.0}], {"constraints": {"task": "coding"}}))
        self.assertEqual(fake.handler_builds, [{"server_url": None, "allow_chat": False, "chat_timeout_s": 15.0}])


class TestCodeModeHttpRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fx = _ServerFixture()
        cls.fx.httpd.provider.get_status = lambda **_kw: {"service": "sandrune-ui-fixture", "memory": {"total_gib": 24.0, "available_gib": 16.0}}
        cls.fx.httpd.provider.get_models = lambda **_kw: {"models": [{"display_name": "Fixture-Q4_K_M.gguf"}]}
        cls._cli_patcher = mock.patch.object(ui_server, "_load_cli_probe_module", return_value=None)
        cls._cli_patcher.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._cli_patcher.stop()
        cls.fx.close()

    def test_chat_stream_isolated_from_code_and_tools(self) -> None:
        requests, release = [], threading.Event()

        class LocalModel(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"reasoning_content":"sr.chat()","tool_calls":[{}]}}]}\n\n')
                self.wfile.flush()
                release.wait(3)
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"answer"}}]}\n\ndata: {"choices":[],"usage":{"completion_tokens":2}}\n\ndata: [DONE]\n\n')

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), LocalModel) as model:
            worker = threading.Thread(target=model.serve_forever, daemon=True)
            worker.start()
            conn = http.client.HTTPConnection("127.0.0.1", self.fx.port, timeout=2)
            try:
                with mock.patch.object(ui_server, "_load_code_mode") as sdk:
                    conn.request("POST", "/api/chat/stream", json.dumps({"prompt": "local test", "server_url": f"http://127.0.0.1:{model.server_port}/v1"}), {"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    self.assertEqual((resp.status, resp.getheader("Cache-Control"), resp.getheader("Content-Type").split(";")[0]), (200, "no-store", "text/event-stream"))
                    self.assertEqual(json.loads(resp.readline()[6:]), {"reasoning_content": "sr.chat()"})
                    release.set()
                    self.assertEqual([json.loads(ln[6:]) for ln in resp if ln.startswith(b"data: ")], [{"content": "answer"}, {"completion_tokens": 2}, {"done": True}])
                    sdk.assert_not_called()
                    self.assertEqual((requests[0][0], requests[0][1]["stream"]), ("/v1/chat/completions", True))
            finally:
                release.set()
                conn.close()
                model.shutdown()
                worker.join(timeout=3)

    def test_chat_rejects_redirects_and_surfaces_upstream_status(self) -> None:
        class FailingModel(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(self.server.upstream_status)
                self.send_header("Location", "https://example.org/")
                self.end_headers()

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), FailingModel) as model:
            worker = threading.Thread(target=model.serve_forever, daemon=True)
            worker.start()
            try:
                for code in (307, 429, 503):
                    model.upstream_status = code
                    st, _, err = _post_json(self.fx.port, "/api/chat/stream", {"prompt": "private", "server_url": f"http://127.0.0.1:{model.server_port}"})
                    self.assertEqual(st, 502)
                    self.assertIn(str(code), err["detail"])
                    self.assertNotIn("private", err["detail"])
            finally:
                model.shutdown()
                worker.join(timeout=3)

    def test_chat_uses_local_json_post_guards(self) -> None:
        for hdrs, payload, expected in (
            ({"Origin": "https://example.org"}, {}, 403), ({"Host": "example.org"}, {}, 403),
            ({"Sec-Fetch-Site": "cross-site"}, {}, 403), ({"Content-Type": "text/plain"}, {}, 415),
            ({}, {"server_url": "https://example.org"}, 400), ({}, {"code": "print(1)"}, 400), ({}, {"prompt": ""}, 400),
        ):
            with self.subTest(headers=hdrs, payload=payload):
                self.assertEqual(_post_json(self.fx.port, "/api/chat/stream", {"prompt": "hello", **payload}, hdrs)[0], expected)

    def test_sdk_manifest_and_read_only_enforcement(self) -> None:
        with mock.patch.object(ui_server, "_load_code_mode", return_value=_FakeCodeMode()):
            st, hdrs, body = _http("GET", self.fx.port, "/api/code/sdk")
        self.assertEqual((st, body["version"], [r["id"] for r in body["recipes"]]), (200, "1", ["r1", "r2"]))
        self.assertIn("application/json", hdrs["content-type"])
        self.assertIn("default-src 'none'", hdrs["content-security-policy"])
        for route in ("/api/code/exec", "/api/chat/stream"):
            st, hdrs, _ = _http("GET", self.fx.port, route)
            self.assertEqual((st, hdrs["allow"]), (405, "POST"))
        st, hdrs, body = _post_json(self.fx.port, "/api/status", {"x": 1})
        self.assertEqual((st, hdrs["allow"], body["error"]), (405, "GET, HEAD", "method_not_allowed"))
        self.assertEqual(_http("HEAD", self.fx.port, "/api/code/agent")[0], 405)

    def test_exec_and_agent_happy_paths(self) -> None:
        fake = _FakeCodeMode()
        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            st, _, body = _post_json(self.fx.port, "/api/code/exec", {"code": "sr.recommend(task='coding')", "timeout_s": 20, "allow_chat": True, "server_url": "http://127.0.0.1:8080", "session_id": "sess-7"})
            self.assertEqual((st, body["ok"], body["stdout"], body["result"]["status"]["hardware"]["cpu"], body["result"]["models"], body["result"]["rec_task"]),
                             (200, True, "ran sr.recommend(task='coding')", "test", [{"name": "Fixture-Q4_K_M.gguf", "size_gib": 4.0}], "coding"))
            c = fake.exec_calls[0]
            self.assertEqual((c["timeout_s"], c["allow_chat"], c["server_url"], c["session_id"], c["max_mem_mb"], c["max_calls"]), (20.0, True, "http://127.0.0.1:8080", "sess-7", 256, 32))
            self.assertIn("recommend", c["handler_names"])
            self.assertEqual(fake.handler_builds[-1], {"server_url": "http://127.0.0.1:8080", "allow_chat": True, "chat_timeout_s": 20.0})
            st2, _, b2 = _post_json(self.fx.port, "/api/code/exec", {"code": "print(1)"})
            self.assertEqual((st2, b2["session_id"], fake.exec_calls[-1]["timeout_s"], fake.exec_calls[-1]["allow_chat"], fake.exec_calls[-1]["server_url"]), (200, None, 10.0, False, None))
            st3, _, b3 = _post_json(self.fx.port, "/api/code/agent", {"goal": "Which local model is best?", "server_url": "http://localhost:8081", "model": "qwen3", "max_turns": 4, "timeout_s": 5, "allow_chat": True, "session_id": "agent-sess"})
            self.assertEqual((st3, b3["answer"]), (200, "answer for Which local model is best?"))
            ac = fake.agent_calls[0]
            self.assertEqual((ac["server_url"], ac["model"], ac["max_turns"], ac["timeout_s"], ac["allow_chat"], ac["session_id"]), ("http://localhost:8081", "qwen3", 4, 5.0, True, "agent-sess"))
            self.assertIn("status", ac["handler_names"])
            self.assertEqual(_post_json(self.fx.port, "/api/code/agent", {"goal": "g"})[0], 200)
            self.assertEqual((fake.agent_calls[-1]["server_url"], fake.agent_calls[-1]["max_turns"]), (ui_server.CODE_DEFAULT_SERVER_URL, 6))

    def test_real_all_manifest_recipes_via_web_exec_and_get_host_guard(self) -> None:
        env_patch = {} if sys.platform == "linux" else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"}
        st, _, manifest = _http("GET", self.fx.port, "/api/code/sdk")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(len(manifest["recipes"]), 4)
        with mock.patch.dict(os.environ, env_patch):
            for rec in manifest["recipes"]:
                with self.subTest(recipe=rec["id"]):
                    payload = {"code": rec["code"], "timeout_s": 10.0, **({"allow_mcp": True} if rec["id"] == "mcp" else {})}
                    st_r, _, body = _post_json(self.fx.port, "/api/code/exec", payload)
                    self.assertEqual(st_r, 200, body)
                    self.assertTrue(body["ok"], f"recipe {rec['id']} failed: {body}")
        st_g, _, body_g = _raw_request(self.fx.port, b"GET /api/models HTTP/1.1\r\nHost: evil.example\r\n\r\n")
        self.assertEqual((st_g, json.loads(body_g)["error"]), (403, "forbidden_host"))

    def test_exec_and_agent_validation_400_and_415(self) -> None:
        fake = _FakeCodeMode()
        exec_cases = [
            ({"code": ""}, "invalid_request", "non-empty"), ({"code": "   "}, "invalid_request", "non-empty"),
            ({"code": 42}, "invalid_request", "must be a string"), ({}, "invalid_request", "must be a string"),
            ({"code": "x", "timeout_s": 0}, "invalid_request", "timeout_s"), ({"code": "x", "timeout_s": 61}, "invalid_request", "timeout_s"),
            ({"code": "x", "timeout_s": "10"}, "invalid_request", "timeout_s"), ({"code": "x", "timeout_s": True}, "invalid_request", "timeout_s"),
            (b'{"code": "x", "timeout_s": NaN}', "invalid_json", "non-finite"),
            (b'{"code": "x", "timeout_s": Infinity}', "invalid_json", "non-finite"),
            (b'{"code": "x", "timeout_s": -Infinity}', "invalid_json", "non-finite"),
            (b'{"code": "x", "timeout_s": 1e999}', "invalid_request", "timeout_s"),
            ({"code": "x", "server_url": "http://evil.example:8080"}, "invalid_request", "localhost"),
            ({"code": "x", "server_url": "http://169.254.169.254/latest/meta-data"}, "invalid_request", "localhost"),
            ({"code": "x", "server_url": "http://127.0.0.1@evil.example"}, "invalid_request", "localhost"),
            ({"code": "x", "server_url": "file:///etc/passwd"}, "invalid_request", "localhost"),
            ({"code": "x", "server_url": "http://127.0.0.1:8080?x=1"}, "invalid_request", "localhost"),
            ({"code": "x", "server_url": ""}, None, None),
            ({"code": "x", "max_calls": 1}, "invalid_request", "unknown field"), ({"code": "x", "max_mem_mb": 1}, "invalid_request", "unknown field"),
            ({"code": "x", "allow_chat": "true"}, "invalid_request", "boolean"), ({"code": "x", "session_id": "bad\x1b[31m"}, "invalid_request", "control"),
            (b"{not json", "invalid_json", "valid JSON"), (b"[1, 2, 3]", "invalid_body", "must be an object"),
            (b"null", "invalid_body", "must be an object"), (b"\xff\xfe\x00", "invalid_json", "valid JSON"),
        ]
        agent_cases = [
            ({}, "invalid_request", "goal must be a string"), ({"goal": ""}, "invalid_request", "non-empty"),
            ({"goal": "g", "max_turns": 0}, "invalid_request", "max_turns"), ({"goal": "g", "max_turns": 13}, "invalid_request", "max_turns"),
            ({"goal": "g", "max_turns": True}, "invalid_request", "max_turns"), ({"goal": "g", "max_turns": 2.5}, "invalid_request", "max_turns"),
            ({"goal": "g", "server_url": "http://evil.example"}, "invalid_request", "localhost"),
            ({"goal": "g", "server_url": "http://127.0.0.1:99999"}, "invalid_request", "localhost"),
            ({"goal": "g", "timeout_s": float("inf")}, "invalid_json", "non-finite"),
            (b'{"goal": "g", "timeout_s": NaN}', "invalid_json", "non-finite"),
            (b'{"goal": "g", "timeout_s": 1e999}', "invalid_request", "timeout_s"),
            ({"goal": "g", "timeout_s": 61}, "invalid_request", "timeout_s"),
            ({"goal": "g", "unknown": 1}, "invalid_request", "unknown field"), ({"goal": "g", "model": ""}, None, None),
        ]
        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            for route, cases in (("/api/code/exec", exec_cases), ("/api/code/agent", agent_cases)):
                for payload, error, needle in cases:
                    with self.subTest(route=route, payload=payload):
                        st, _, body = _post_json(self.fx.port, route, payload)
                        if error is None:
                            self.assertEqual(st, 200, body)
                        else:
                            self.assertEqual((st, body["error"]), (400, error), body)
                            self.assertIn(needle, body["detail"])
            self.assertEqual((len(fake.exec_calls), fake.exec_calls[0]["server_url"], len(fake.agent_calls), fake.agent_calls[0]["model"]), (1, None, 1, None))
            with self.assertRaises(ValueError):
                ui_server.build_code_agent_request("goal")
            self.assertEqual(_post_json(self.fx.port, "/api/code/exec", ("x" * (ui_server.CODE_MAX_BODY_BYTES + 1)).encode())[2]["error"], "body_too_large")
            prefix = "print(1)  #"
            env_len = len(json.dumps({"code": ""}).encode("utf-8"))
            code = prefix + "y" * (ui_server.CODE_MAX_BODY_BYTES - env_len - len(prefix) + 1)
            self.assertEqual(_post_json(self.fx.port, "/api/code/exec", {"code": code})[2]["error"], "body_too_large")
            self.assertEqual(_post_json(self.fx.port, "/api/code/exec", json.dumps({"code": "print(1)  #" + "y" * 40}).encode())[0], 200)
            st, _, body = _http("POST", self.fx.port, "/api/code/exec", body=b'{"code": "x"}', headers={"Content-Type": "text/plain"})
            self.assertEqual((st, body["error"]), (415, "unsupported_media_type"))

    def test_csrf_dns_rebinding_framing_503_500(self) -> None:
        fake, port = _FakeCodeMode(), self.fx.port
        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            self.assertEqual(_post_json(port, "/api/code/exec", {"code": "x"}, {"Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"})[0], 200)
            self.assertEqual(_post_json(port, "/api/code/exec", {"code": "x"}, {"Sec-Fetch-Site": "none"})[0], 200)
            fake.exec_calls.clear()
            for hdrs, error in (
                ({"Origin": "http://evil.example"}, "forbidden_origin"), ({"Origin": "http://127.0.0.1:9999"}, "forbidden_origin"),
                ({"Origin": "null"}, "forbidden_origin"), ({"Sec-Fetch-Site": "cross-site"}, "forbidden_cross_site"),
                ({"Sec-Fetch-Site": "same-site"}, "forbidden_cross_site"),
            ):
                with self.subTest(headers=hdrs):
                    self.assertEqual(_post_json(port, "/api/code/exec", {"code": "x"}, hdrs)[2]["error"], error)
                    self.assertEqual(_post_json(port, "/api/code/agent", {"goal": "g"}, hdrs)[0], 403)
            self.assertEqual((fake.exec_calls, fake.agent_calls), ([], []))
        for raw, half, err in (
            (b'POST /api/code/exec HTTP/1.1\r\nHost: evil.example\r\nContent-Type: application/json\r\nContent-Length: 12\r\n\r\n{"code":"x"}', False, (403, "forbidden_host")),
            (f'POST /api/code/exec HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n\r\n{{"code":"x"}}'.encode(), True, (400, "invalid_content_length")),
            (f'POST /api/code/exec HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{{"code":"x"}}'.encode(), True, (400, "truncated_body")),
            (f"POST /api/code/exec HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: 0\r\n\r\n".encode(), False, (400, "empty_body")),
        ):
            st, _, body = _raw_request(port, raw, half_close=half)
            self.assertEqual((st, json.loads(body)["error"]), err)
        with mock.patch.object(ui_server, "_load_code_mode", side_effect=ui_server.CodeModeUnavailable("code_mode.py not found; install it")):
            self.assertEqual(_http("GET", port, "/api/code/sdk")[0], 503)
            self.assertEqual(_post_json(port, "/api/code/exec", {"code": "x"})[2]["error"], "code_mode_unavailable")
            self.assertEqual(_post_json(port, "/api/code/agent", {"goal": "g"})[0], 503)
            self.assertEqual(_post_json(port, "/api/code/exec", {"code": ""})[0], 400)
        fake_err = _FakeCodeMode()
        fake_err.execute_code = mock.Mock(side_effect=TypeError("bad contract /home/secret-user/x"))  # type: ignore[method-assign]
        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake_err):
            st, _, body = _post_json(port, "/api/code/exec", {"code": "x"})
        self.assertEqual((st, body["error"], body["detail"]), (500, "internal_error", "TypeError"))
        self.assertNotIn("secret-user", json.dumps(body))

    def test_recommend_kv_param_and_local_best(self) -> None:
        class _FakeCli:
            @staticmethod
            def get_live_vram_guard_gib(preferred_device=""):
                return {"backend": "uma", "total_gib": None, "free_gib": None, "gtt_free_gib": None}

            @staticmethod
            def _discover_local_model_entries():
                return [{"path": "/tmp/Fixture-Q4_K_M.gguf", "name": "Fixture-Q4_K_M.gguf", "size_gib": 2.0, "n_layers": 32, "n_kv_heads": 4, "head_dim": 128, "n_experts": 0, "k_used": 0}]

        with mock.patch.object(ui_server, "_load_cli_probe_module", return_value=_FakeCli):
            st, _, body = _http("GET", self.fx.port, "/api/recommend?task=coding&ctx=16384&min_tps=25&kv=q8_0&top=2")
        self.assertEqual((st, body["constraints"]["kv_type"], body["constraints"]["ctx"], body["constraints"]["min_tps"], body["local_best"]["name"]),
                         (200, "q8_0", 16384, 25.0, "Fixture-Q4_K_M.gguf"))
        self.assertLessEqual(len(body["recommendations"]), 2)
        self.assertIn("hardware", body)
        for q, needle in (("kv=bogus", "kv_type"), ("min_tps=nan", "invalid_query_params"), ("ctx=abc", "invalid_query_params")):
            st_b, _, b_b = _http("GET", self.fx.port, f"/api/recommend?{q}")
            self.assertEqual(st_b, 400)
            self.assertIn(needle, b_b["error"])


class TestSpeechComposer(unittest.TestCase):
    def setUp(self):
        self.server = _ServerFixture()
        self.addCleanup(self.server.close)
        self.origin = f"http://127.0.0.1:{self.server.port}"
        self.headers = {"Origin": self.origin, "X-Sandrune-STT": "1", "Content-Type": "application/octet-stream"}

    def post(self, action, body=b"", **extra):
        return _http("POST", self.server.port, "/api/stt/" + action, body, {**self.headers, **extra})

    def test_origin_host_csrf_size_and_private_errors(self):
        with mock.patch.object(ui_server, "_new_recognizer") as create:
            for headers in ({"Origin": ""}, {"Origin": "http://localhost"}, {"Host": "localhost"},
                            {"Sec-Fetch-Site": "cross-site"}, {"X-Sandrune-STT": ""}, {"Content-Type": "text/plain"}):
                self.assertEqual(self.post("start", **headers)[0], 403)
            for bad in (b"", b"x", bytes(32002)):
                self.assertEqual(self.post("chunk", bad)[0], 400)
            create.assert_not_called()
            logs = io.StringIO()
            with redirect_stdout(logs), redirect_stderr(logs):
                token = self.post("start")[2]["session"]
                headers = {"X-STT-Session": token}
                create.return_value.feed.return_value = {"final": False, "text": "private phrase"}
                status, response_headers, data = self.post("chunk", b"12", **headers)
                self.assertEqual((status, response_headers["cache-control"], data["text"]), (200, "no-store", "private phrase"))
                create.return_value.feed.side_effect = ValueError("private phrase")
                self.assertEqual(self.post("chunk", b"12", **headers)[2], {"error": "local_unavailable"})
                self.assertFalse(self.server.httpd.stt_sessions)
                create.side_effect = ImportError("missing")
                self.assertEqual(self.post("start")[0], 503)
            self.assertNotIn("private phrase", logs.getvalue())

    def test_invalid_framing_and_expired_sessions(self):
        for action in ("start", "close"):
            self.assertEqual(self.post(action, b"12")[0], 400)
        headers = "".join(f"{key}: {value}\r\n" for key, value in self.headers.items())
        for framing, error in (("Transfer-Encoding: chunked\r\nContent-Length: 2", "invalid_length"),
                               ("Content-Length: 2\r\nContent-Length: 2", "invalid_length"),
                               ("Content-Length: 4", "truncated_body")):
            raw = f"POST /api/stt/chunk HTTP/1.1\r\nHost: 127.0.0.1:{self.server.port}\r\n{headers}{framing}\r\nConnection: close\r\n\r\n12".encode()
            status, _, body = _raw_request(self.server.port, raw, half_close=True)
            self.assertEqual((status, json.loads(body)["error"]), (400, error))
        with mock.patch.object(ui_server, "_new_recognizer") as create:
            create.return_value.feed.return_value = {"text": "", "final": False}
            first, second, third = [self.post("start")[2]["session"] for _ in range(3)]
            for token in ("unknown", first):
                st, _, resp = self.post("chunk", b"12", **{"X-STT-Session": token})
                self.assertEqual((st, resp["error"]), (404, "stt_expired"))
            for token in (second, third):
                self.assertEqual(self.post("chunk", b"12", **{"X-STT-Session": token})[0], 200)

    def test_permission_wait_and_idle_expiry(self):
        with mock.patch.object(ui_server, "_new_recognizer"):
            token = self.post("start")[2]["session"]
            server = self.server.httpd
            with server.stt_lock:
                _, last, _ = server.stt_sessions[token]
            with mock.patch.object(ui_server.time, "monotonic", return_value=last + 119):
                server.service_actions()
                self.assertIn(token, server.stt_sessions)
            with mock.patch.object(ui_server.time, "monotonic", return_value=last + 121):
                server.service_actions()
                self.assertNotIn(token, server.stt_sessions)

    def test_close_during_decode_does_not_resurrect_session(self):
        entered, release = threading.Event(), threading.Event()

        def feed(pcm):
            entered.set()
            release.wait(3)
            return {"text": "late", "final": False}

        with mock.patch.object(ui_server, "_new_recognizer") as create:
            create.return_value.feed.side_effect = feed
            token = self.post("start")[2]["session"]
            headers, replies = {"X-STT-Session": token}, []
            worker = threading.Thread(target=lambda: replies.append(self.post("chunk", b"12", **headers)))
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(self.post("close", **headers)[0], 200)
            finally:
                release.set()
                worker.join(4)
            self.assertEqual(replies[0][2], {"error": "stt_expired"})
            self.assertFalse(self.server.httpd.stt_sessions)

    @unittest.skipUnless(shutil.which("node"), "Node required for browser state-machine execution")
    def test_real_composer_pcm_to_local_model_only_after_manual_send(self):
        requests = []

        class Model(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')

        model = http.server.HTTPServer(("127.0.0.1", 0), Model)
        self.addCleanup(model.server_close)
        self.addCleanup(model.shutdown)
        threading.Thread(target=model.serve_forever, daemon=True).start()
        source = INDEX_PATH.read_text()
        self.assertNotIn("webkitSpeechRecognition", source)
        self.assertNotIn("new SpeechRecognition", source)
        self.assertIn("esc(speechStatus)", source)
        functions = source[source.index("function plateMode"):source.index("function updatePlateMode")]
        functions += source[source.index("let speechGeneration"):source.index("function execPane")]
        functions += source[source.index("async function sendPrompt"):source.index("studio.addEventListener('change'")]
        functions += source[source.index("studio.addEventListener('keydown'"):source.index("\nmotion.addEventListener")]
        script = r"""
const assert=require('node:assert/strict')
const origin=process.argv[1], location=new URL(origin)
const state={cmMode:'prompt',runnerPrompt:'draft  ',runnerUrl:process.argv[2],attachments:[],chatMessages:[],runnerTemp:0.2,runnerTopP:0.95,runnerMaxTok:2048}
const events={}, listeners={addEventListener:(k,f)=>events[k]=f}, document=listeners, window=listeners
const field={value:state.runnerPrompt,selectionStart:2,selectionEnd:3,dataset:{runner:'prompt'},
 matches:()=>true,setSelectionRange(a,b){this.selectionStart=a;this.selectionEnd=b}}
const $=s=>s==='#studio'?listeners:s==='[data-speech]'?null:field
const paint=()=>{},esc=x=>x,F=id=>`data-focus-id="${id}"`,renderMarkdown=x=>x,saveThreads=()=>{},motion={matches:false},paused=false
let burstEnergy=0,elapsed=6,wakes=0
const wakePlate=()=>wakes++, updatePlateMode=()=>false
class HTMLTextAreaElement {}
Object.setPrototypeOf(field,HTMLTextAreaElement.prototype)
let taps=0, stopped=0, processor, track, release, hold=false
const navigator={mediaDevices:{getUserMedia:async opts=>{
 assert.deepEqual(opts,{audio:true}); taps++; track={stop(){stopped++}}; return {getTracks:()=>[track]}
}}}
class AudioContext{
 sampleRate=16000; async resume(){}; async close(){}
 createScriptProcessor(){return processor={connect(){},disconnect(){}}}
 createMediaStreamSource(){return {connect(){}}}
}
const fetch=async(url,opts)=>{
 if(!url.startsWith('/'))return globalThis.fetch(url,opts)
 opts.headers.Origin=origin
 const response=await globalThis.fetch(origin+url,opts)
 if(url.endsWith('/chunk')&&hold)await new Promise(resolve=>{release=resolve})
 return response
}
const wait=async done=>{for(let i=0;i<300;i++){if(done())return;await new Promise(r=>setTimeout(r,5))}throw Error('timeout')}
const audio=()=>processor.onaudioprocess({inputBuffer:{getChannelData:()=>new Float32Array([0.5,-1])}})
const click=action=>events.click({target:{closest:()=>({hasAttribute:()=>false,dataset:{action}})}})
""" + functions + r"""
;(async()=>{
 assert.deepEqual(plateMode(),[2,3])
 state.runnerOnline=true;state.runnerModel='loaded';assert.deepEqual(plateMode(),[3,5])
 state.runnerOnline=false;state.runnerBusy=true;state.runnerTrace='reason';assert.deepEqual(plateMode(),[4,5])
 state.runnerOutput='answer';assert.deepEqual(plateMode(),[3,5])
 state.runnerBusy=false;state.online=true;state.candidate=100
 state.evolveData={best_roof_pct:98.99};assert.deepEqual(plateMode(),[2,3])
 state.evolveData.best_roof_pct=99;assert.deepEqual(plateMode(),[4,5])
 state.evolveData.best_roof_pct=99.9;assert.deepEqual(plateMode(),[3,7])
 state.evolveData=null;state.status={vulkan:{coopmat_live:true,driver:'Honeykrisp'}};assert.deepEqual(plateMode(),[3,7])
 state.online=false;assert.deepEqual(plateMode(),[2,3])
 assert.equal(taps,0)
 assert.match(speechError(Error('local_unavailable'),'offline'),/SANDRUNE_VOSK_MODEL/)
 assert.equal(speechError(Error('network'),'offline'),'offline')
 await startSpeech();assert.equal(taps,1);assert.match(speechTools(),/aria-pressed="true"/)
 let prevented=false
 events.keydown({target:field,key:'Enter',ctrlKey:true,preventDefault(){prevented=true}})
 assert.ok(prevented);click('send-prompt');assert.ok(!state.runnerBusy)
 for(const text of ['draft  one','draft  one two','draft  one two three']){
   audio();await wait(()=>!speech.busy);assert.equal(field.value,text)
 }
 click('mic-cancel');assert.equal(field.value,'draft  ');assert.equal(field.selectionStart,2)
 await startSpeech();hold=true;audio();await wait(()=>release)
 field.value='manual';events.input({target:field});assert.equal(speech,null)
 await startSpeech();release();await new Promise(r=>setTimeout(r,20));assert.equal(field.value,'manual')
 track.onmute();assert.equal(speech,null)
 await startSpeech();document.hidden=true;events.visibilitychange();assert.equal(speech,null)
 assert.equal(speechStatus,'Stopped (tab hidden)');document.hidden=false
 await startSpeech();hold=false;audio();await wait(()=>!speech.busy)
 assert.equal(burstEnergy,1);assert.ok(wakes>0)
 click('mic');assert.equal(speech,null);assert.equal(stopped,5);assert.equal(burstEnergy,0)
 assert.equal(field.value,'manual spoken')
 field.value+=' edited';events.input({target:field})
 click('send-prompt');await wait(()=>!state.runnerBusy);assert.equal(state.runnerOutput,'ok')
 let grant
 navigator.mediaDevices.getUserMedia=()=>new Promise(resolve=>{grant=resolve})
 const pending=startSpeech();await wait(()=>grant)
 assert.equal(speechStatus,'Waiting for microphone permission...')
 events.pagehide();grant({getTracks:()=>[{stop(){stopped++}}]})
 await pending;assert.equal(stopped,6);assert.equal(speech,null);assert.equal(field.value,'manual spoken edited')
 console.log('DONE')
})().catch(e => { console.error(e); process.exitCode = 1; })
"""
        vosk = mock.Mock()
        decoder = vosk.KaldiRecognizer.return_value
        decoder.AcceptWaveform.side_effect = [False, True, False, False, False]
        decoder.PartialResult.side_effect = [json.dumps({"partial": t}) for t in ("one", "three", "late", "spoken")]
        decoder.Result.return_value = '{"text":"one two"}'
        with tempfile.TemporaryDirectory() as model_dir, mock.patch.dict(sys.modules, vosk=vosk), \
                mock.patch.dict(os.environ, SANDRUNE_VOSK_MODEL=model_dir):
            result = subprocess.run(["node", "-e", script, self.origin, f"http://127.0.0.1:{model.server_port}"], capture_output=True, timeout=15)
            self.assertEqual((result.returncode, result.stdout.strip()), (0, b"DONE"), result.stderr[:300])
            vosk.Model.assert_called_once_with(model_path=model_dir)
            self.assertEqual(decoder.AcceptWaveform.call_args_list, [mock.call(b"\x00@\x00\x80")] * 5)
        self.assertEqual((len(requests), requests[0][0], requests[0][1]["messages"][-1]["content"]), (1, "/v1/chat/completions", "manual spoken edited"))


class TestWebGuiBundle(unittest.TestCase):
    def test_bundle_size_ascii_hooks_and_no_cdn(self) -> None:
        raw = INDEX_PATH.read_bytes()
        self.assertTrue(4096 < len(raw) < 150 * 1024 and len(raw) < ui_server.UI_MAX_BUNDLE_BYTES and raw.isascii())
        text = raw.decode("utf-8")
        for pat in (r"<script[^>]+src=", r"<link[^>]+href=[\"']https?://", r"url\(\s*['\"]?https?://", r"@import\s+url\(\s*['\"]?https?://"):
            self.assertIsNone(re.search(pat, text, re.IGNORECASE))
        for bad in ("googleapis.com", "jsdelivr.net", "unpkg.com", "cdn.jsdelivr", "cdnjs", "esm.sh", "skypack", "/home/"):
            self.assertNotIn(bad, text)
        for token in (
            "/api/chat/stream", "data-thinking",
            "recommendPanel", "/api/recommend?", "recCtl('Task','recTask'", "recCtl('Context','recCtx'",
            "recCtl('Min speed','recMinTps'", "recCtl('KV cache','recKv'", "data-rec=\"${key}\"", "recommend-refresh",
            "BEST PICK", "ALREADY ON DISK", "No model fits these constraints", "speed_pick", "quality_alt", "local_best",
            "Copy launch", "'sph3_kv'", "'iq4_nl'",
            "codeModeView", "Code Mode", "/api/code/sdk", "/api/code/exec", "/api/mcp",
            "Sandbox Python", "Auto Code Mode", "MCP Bridge", "data-cm-mode=\"${m[0]}\"",
            "['prompt','Chat','Unified + Auto Code Mode']", "['exec','Sandbox Python','POST /api/code/exec']",
            "data-recipe=", "data-cm=\"code\"", "data-cm=\"timeout\"", "data-cm=\"turns\"", "cm-reset", "cm-run",
            "sr + mcp SDK quick reference", "codeReceiptHtml", "chatStepCardsHtml", "Capability audit", "Reset session", "Run code",
            "e.key==='Tab'", "ctrlKey||e.metaKey", "textContent", "JSON.stringify",
            "esc(String(r.stdout||'').trim()", "esc(out.answer||'(empty answer)')", "esc(r.title||r.id||",
            "Silicon & Mesh", "Fleet", "Evolve", "/api/status", "data-theme", "data-silicon", "98\\u2013100%",
        ):
            self.assertIn(token, text, f"Missing hook: {token}")
        self.assertNotRegex(text, r"innerHTML=\$\{[^}]*r\.(stdout|error|result)")
        self.assertNotRegex(text, r"innerHTML=\$\{[^}]*out\.answer")

    def test_no_bare_asserts_and_ascii_in_production_python(self) -> None:
        self.assertTrue((TOOLS_DIR / "local_stt.py").read_bytes().isascii())
        for path in (TOOLS_DIR / "ui_server.py", TUI_PATH, TOOLS_DIR / "local_stt.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            self.assertEqual([n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)], [], path.name)
        self.assertTrue((TOOLS_DIR / "ui_server.py").read_bytes().isascii())
        self.assertTrue(Path(__file__).read_bytes().isascii(), "test file must be ASCII")


class TestTuiRecommendAndCodeMode(unittest.TestCase):
    def _sample_snapshot(self) -> object:
        mem = sandrune_tui.MemInfo(total_gib=24.0, available_gib=16.5)
        vk = sandrune_tui.VulkanInfo(device="Apple M1 Pro (Honeykrisp)", driver="Mesa 27.0 Honeykrisp", api="1.4.303",
                                     subgroup_size=32, coopmat_live=True, push_descriptor=True, coopmat_status="ACTIVE", peak_bw_gbs=168.6)
        return sandrune_tui.Snapshot(
            timestamp=1734367000.0, mem=mem, thermal=sandrune_tui.ThermalInfo(ac_online=True), vulkan=vk,
            units=[sandrune_tui.ServiceUnit("llama-x", "loaded", "active", "running", "desc")],
            models=[sandrune_tui.ModelEntry(Path("/tmp/Qwen3-4B-Q4_K_M.gguf"), "Qwen3-4B-Q4_K_M.gguf", 2 << 30, "FITS_CLEAN")],
            model_dirs=[Path("/tmp")], sandrune_cli=None,
        )

    def test_recommend_line_live_degrades_and_memoized(self) -> None:
        snap = self._sample_snapshot()
        line = sandrune_tui._recommend_line_for(snap)
        self.assertTrue(line.startswith("Rec: ") and " t/s" in line and "KV=" in line, line)
        self.assertEqual(snap.recommend, line)
        self.assertIs(sandrune_tui._recommend_line_for(snap), line)
        for view in ("overview", "models", "fleet", "evolve"):
            for width in (50, 80, 100):
                for ln in sandrune_tui.render_once(self._sample_snapshot(), use_color=False, view=view, width=width).splitlines():
                    self.assertLessEqual(len(ln), width, f"{view}/{width}: {ln!r}")
        out = sandrune_tui.render_once(self._sample_snapshot(), use_color=False, view="overview", width=80)
        self.assertIn("Rec: ", out)
        self.assertIn("[c] code", out)
        with mock.patch.dict(sys.modules, {"model_recommender": None}):
            degraded = sandrune_tui.recommend_summary_line(self._sample_snapshot())
        self.assertTrue(degraded.startswith("Rec: unavailable (") and "Traceback" not in degraded, degraded)

    def test_tui_once_headless_runs(self) -> None:
        res = _ts.run_cli(["--once", "--view", "overview", "--width", "80", "--no-color"], script="sandrune-tui", timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr)
        for tok in ("SANDRUNES", "Rec: ", "[c] code"):
            self.assertIn(tok, res.stdout)
        for ln in res.stdout.splitlines():
            self.assertLessEqual(len(ln), 80, ln)
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(sandrune_tui, "collect_snapshot", return_value=self._sample_snapshot()):
            self.assertEqual(sandrune_tui.main(["--once", "--no-color"]), 0)
        self.assertIn("Rec: ", out.getvalue())

    def test_code_mode_manifest_from_search_dir_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "tools" / "sandrune"
            pkg.mkdir(parents=True)
            (pkg / "code_mode.py").write_text(FAKE_CODE_MODE_SOURCE, encoding="utf-8")
            with mock.patch.dict("os.environ", {"SANDRUNE_PYTHON_DIR": tmp}), \
                    mock.patch.object(sandrune_tui, "_code_mode_search_dirs", return_value=[pkg]), \
                    mock.patch.dict(sys.modules, {"code_mode": None}):
                manifest, err = sandrune_tui.load_code_mode_manifest()
                self.assertEqual((err, manifest["version"]), ("", "1"))
                recipes = sandrune_tui.code_mode_recipes(manifest)
                self.assertEqual(len(recipes), 1)
                lines = sandrune_tui.run_code_recipe(recipes[0])
            self.assertEqual(lines[:2], ["[OK] Best model for coding | 2 ms | 1 call(s)", "  sr.status: ok (0 ms)"])
            self.assertIn("  ran print(1)", lines)
            (pkg / "code_mode.py").write_text("X = 1\n", encoding="utf-8")
            with mock.patch.dict("os.environ", {"SANDRUNE_PYTHON_DIR": tmp}), \
                    mock.patch.object(sandrune_tui, "_code_mode_search_dirs", return_value=[pkg]), \
                    mock.patch.dict(sys.modules, {"code_mode": None}):
                manifest, err = sandrune_tui.load_code_mode_manifest()
            self.assertIsNone(manifest)
            self.assertIn("Code Mode unavailable (RuntimeError: code_mode.py is missing required function", err)
            self.assertLessEqual(len(err), 80 + len("Code Mode unavailable (RuntimeError: "))

    def test_format_code_receipt(self) -> None:
        lines = sandrune_tui.format_code_receipt({
            "ok": False, "stdout": "line1\nline2\n\n", "stderr": "boom", "result": None, "error": " kaput ", "duration_ms": 1234.4,
            "calls": [{"capability": "status", "args": {}, "ok": True, "duration_ms": 1.0, "error": None},
                      {"capability": "models", "args": {}, "ok": False, "duration_ms": None, "error": "x"}],
            "truncated": True, "session_id": None,
        }, "Audit local <models>")
        self.assertEqual(lines, ["[ERR] Audit local <models> | 1234 ms | 2 call(s) | 1 failed | truncated",
                                 "  sr.status: ok (1 ms)", "  sr.models: ERR (0 ms)", "  line1", "  line2", "  stderr: boom", "  error: kaput"])
        for ln in sandrune_tui.format_code_receipt({"ok": True, "stdout": "\x1b[2Jhello\x9b31m\u202eworld", "calls": []}, "t\x1b[0m"):
            for bad in ("\x1b", "\x9b", "\u202e"):
                self.assertNotIn(bad, ln)
        self.assertEqual(sandrune_tui.format_code_receipt({"ok": True}, "t"), ["[OK] t | 0 ms | 0 call(s)"])
        self.assertEqual(sandrune_tui.code_mode_recipes({"recipes": "nope"}), [])
        self.assertEqual(sandrune_tui.code_mode_recipes({"recipes": [{"title": "x"}, {"title": "y", "code": "1"}]}), [{"title": "y", "code": "1"}])

    def test_code_mode_overlay_and_dashboard_render(self) -> None:
        if not sandrune_tui.HAS_CURSES:
            self.skipTest("curses not available")
        cm = sandrune_tui.CodeModeState(open=True)
        cm.manifest = {"version": "1", "sdk_spec": "sr.status()", "capabilities": [{"name": "status"}, {"name": "models"}, {"name": "recommend"}],
                       "recipes": [{"id": f"r{i}", "title": f"Recipe number {i} with a rather long title", "code": "print(1)"} for i in range(1, 6)]}
        cm.selected = 1
        cm.result_lines = ["[OK] Best model for coding @ 32k | 43 ms | 2 call(s)", "  sr.status: ok (3 ms)", "  Gemma4-26B-A4B IQ4_XS ~40 t/s"]
        snap = self._sample_snapshot()
        with mock.patch.object(sandrune_tui.curses, "color_pair", return_value=0):
            for h, w in ((12, 40), (18, 60), (24, 80), (40, 120)):
                win = _HistCursesWin(h, w)
                sandrune_tui.draw_code_mode_overlay(win, cm)
                self.assertEqual((win.oob, win.br), (0, 0))
                txt = win.text()
                for tok in ("Code Mode", "SDK v1 | 3 capabilities", "> 2 Recipe number 2", "[OK] Best model for coding"):
                    self.assertIn(tok, txt)
                if w >= 80:
                    self.assertIn("sr.status: ok (3 ms)", txt)
                    self.assertIn("Read-only recipes (1-9 or Enter runs)", txt)
            for h, w, state in ((12, 40, sandrune_tui.CodeModeState(open=True, error="Code Mode unavailable (RuntimeError: nope)")), (6, 20, cm)):
                win = _HistCursesWin(h, w)
                sandrune_tui.draw_code_mode_overlay(win, state)
                self.assertEqual(win.oob + win.br, 0)
                if state.error:
                    self.assertIn("Code Mode unavailable", win.text())
            for h, w in ((14, 50), (18, 60), (24, 80), (28, 96), (40, 120)):
                win = _HistCursesWin(h, w)
                sandrune_tui.draw_dashboard(win, snap, 0, 0, "ok", view="overview")
                self.assertEqual((win.oob, win.br), (0, 0))
                self.assertIn("Rec: ", win.text())
                self.assertIn("[c] code", win.text())

    def test_code_mode_interactive_keybindings(self) -> None:
        if not sandrune_tui.HAS_CURSES:
            self.skipTest("curses not available")
        fake, snap = _FakeCodeMode(), self._sample_snapshot()
        keys = [ord("c"), ord("j"), sandrune_tui.curses.KEY_DOWN, 10, ord("k"), sandrune_tui.curses.KEY_UP, ord("1"), ord("2"), 27, ord("c"), ord("q"), ord("c"), ord("Q")]
        win = _HistCursesWin(24, 80, keys=keys)
        with mock.patch.dict(sys.modules, {"code_mode": fake}), mock.patch.object(sandrune_tui, "init_colors"), \
                mock.patch.object(sandrune_tui, "collect_snapshot", return_value=snap), \
                mock.patch.object(sandrune_tui.curses, "curs_set"), mock.patch.object(sandrune_tui.curses, "color_pair", return_value=0):
            sandrune_tui.run_tui(win, models_dir=None, interval=60.0)
        self.assertEqual((win.oob, win.br), (0, 0))
        self.assertEqual([c["code"] for c in fake.exec_calls], ["sr.models()", "sr.recommend(task='coding', ctx=32768)", "sr.models()"])
        self.assertTrue(all(c["timeout_s"] == 10.0 for c in fake.exec_calls))
        history = win.history_text()
        for tok in ("[OK] Audit local models vs VRAM", "[OK] Best model for coding @ 32k", "SDK v1 | 3 capabilities | 2 recipe(s)", "  ran sr.models()"):
            self.assertIn(tok, history)
        with mock.patch.dict(sys.modules, {"code_mode": None}), mock.patch.object(sandrune_tui, "_code_mode_search_dirs", return_value=[]), \
                mock.patch.object(sandrune_tui, "init_colors"), mock.patch.object(sandrune_tui, "collect_snapshot", return_value=snap), \
                mock.patch.object(sandrune_tui.curses, "curs_set"), mock.patch.object(sandrune_tui.curses, "color_pair", return_value=0):
            win2 = _HistCursesWin(24, 80, keys=[ord("c"), ord("1"), ord("q"), ord("q")])
            sandrune_tui.run_tui(win2, models_dir=None, interval=60.0)
        self.assertEqual(win2.oob + win2.br, 0)
        self.assertIn("Code Mode unavailable", win2.history_text())

    def test_v081_security_hardening_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prefix = str(Path(td) / "ui")
            ui_server.ui_install(prefix=prefix)
            for bad_host in ("0.0.0.0", "::", "192.168.1.5", "example.com"):
                with self.assertRaises(ValueError):
                    ui_server.create_ui_server(host=bad_host, port=0, prefix=prefix, allow_ephemeral_port=True)
            big = Path(td) / "big.bin"
            big.write_bytes(b"A" * 4096)
            self.assertEqual(len(ui_server._read_regular_file_nofollow(big, max_bytes=128)), 128)
        for inp, exp in (("~/models/my model.gguf", "~/'models/my model.gguf'"), ("~/models/a.gguf", "~/models/a.gguf"), ("~", "~")):
            self.assertEqual(ui_server._quote_display_path(inp), exp)
        for ip, ok in (("127.0.0.1", True), ("::1", True), ("::ffff:127.0.0.1", True), ("192.168.1.50", False), ("10.0.0.5", False)):
            self.assertIs(ui_server._is_loopback_peer(ip), ok)
        m = re.search(r"function shq\(s\)\{[^}]+\}", INDEX_PATH.read_text(encoding="utf-8"))
        self.assertIsNotNone(m)
        if shutil.which("node"):
            probe = m.group(0) + "; console.log(JSON.stringify([shq('/tmp/x;id.gguf'), shq('a|b'), shq('a&b'), shq('a!b'), shq(''), shq('/safe/model_1.gguf')]));"
            self.assertEqual(json.loads(subprocess.check_output(["node", "-e", probe], text=True)),
                             ["'/tmp/x;id.gguf'", "'a|b'", "'a&b'", "'a!b'", "''", "/safe/model_1.gguf"])
        for line, side_fx, needle in ((b'data: {"x": NaN}\n', None, "non-finite"), (b'data: {"x": 1}\n', RecursionError("maximum recursion depth exceeded"), "recursion")):
            cs = sandrune_tui.ChatStream()
            resp = mock.Mock(status=200, readline=mock.Mock(side_effect=[line, b"data: [DONE]\n"]))
            resp.__enter__, resp.__exit__ = mock.Mock(return_value=resp), mock.Mock(return_value=False)
            conn = mock.Mock(getresponse=mock.Mock(return_value=resp))
            with mock.patch.object(sandrune_tui.http.client, "HTTPConnection", return_value=conn), \
                    (mock.patch.object(sandrune_tui.json, "loads", side_effect=side_fx) if side_fx else mock.patch.object(sandrune_tui, "HAS_CURSES", sandrune_tui.HAS_CURSES)):
                cs.request("hello")
            self.assertFalse(cs.busy)
            self.assertIn(needle, cs.error)
        for bad_url in ("http://127.0.0.1:99999", "http://127.0.0.1:abc", "http://[::1", "http://192.168.1.5:8080"):
            cs = sandrune_tui.ChatStream(busy=True)
            with mock.patch.dict(os.environ, {"SANDRUNE_SERVER_URL": bad_url}):
                cs.request("hello")
            self.assertTrue((not cs.busy) and bool(cs.error), bad_url)

    def test_open_local_upstream_conn_tls_and_ipv6_fallback(self) -> None:
        https_conn = mock.Mock()
        with mock.patch.object(ui_server, "_load_mesh_module", return_value=None), \
                mock.patch.object(ui_server.http.client, "HTTPSConnection", return_value=https_conn) as mk_https:
            got = ui_server._open_local_upstream_conn("https", "localhost", 8443, timeout_s=5.0)
        self.assertIs(got, https_conn)
        mk_https.assert_called_once_with("localhost", 8443, timeout=5.0)

        c_v4 = mock.Mock()
        c_v4.connect.side_effect = OSError("refused")
        c_v6 = mock.Mock()
        with mock.patch.object(ui_server, "_load_mesh_module", return_value=None), \
                mock.patch.object(ui_server.http.client, "HTTPConnection", side_effect=[c_v4, c_v6]) as mk_http:
            got_fb = ui_server._open_local_upstream_conn("http", "localhost", 8080, timeout_s=5.0)
        self.assertIs(got_fb, c_v6)
        c_v4.close.assert_called_once()
        self.assertEqual([c.args for c in mk_http.call_args_list], [("127.0.0.1", 8080), ("localhost", 8080)])


if __name__ == "__main__":
    unittest.main()
