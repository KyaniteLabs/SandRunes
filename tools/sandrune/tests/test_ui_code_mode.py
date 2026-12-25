#!/usr/bin/env python3
"""Unit and HTTP integration tests for the SandRunes Code Mode API, Web GUI hooks, and TUI overlay."""

from __future__ import annotations

import ast
import http.client
import http.server
import importlib.machinery
import importlib.util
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

TOOLS_DIR = Path(__file__).resolve().parents[1]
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


def _load_script_module(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    if spec is None:
        raise RuntimeError(f"Failed to load spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    loader.exec_module(mod)
    return mod


sandrune_tui = _load_script_module("sandrune_tui_code_mode_test", TUI_PATH)
ui_server = _load_script_module("sandrune_ui_server_code_mode_test", TOOLS_DIR / "ui_server.py")


class _FakeCodeMode:
    """Records every call the server makes against the shared code_mode contract."""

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
        live_status = host_handlers["status"]() if host_handlers else None
        live_models = host_handlers["models"]() if host_handlers else None
        live_rec = host_handlers["recommend"](task="coding") if host_handlers else None
        return {
            "ok": True, "stdout": "ran " + code, "stderr": "",
            "result": {"status": live_status, "models": live_models, "rec_task": (live_rec or {}).get("constraints", {}).get("task")},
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


class _FakeCursesWindow:
    """Minimal curses window stub enforcing strict bounds & bottom-right guard."""

    def __init__(self, height: int, width: int, keys: list[int] | None = None) -> None:
        self.height = height
        self.width = width
        self.keys = list(keys or [])
        self.writes: list[tuple[int, int, str]] = []
        self.history: list[tuple[int, int, str]] = []
        self.bottom_right_violations = 0
        self.oob_violations = 0

    def getmaxyx(self) -> tuple[int, int]:
        return (self.height, self.width)

    def erase(self) -> None:
        self.writes.clear()

    def refresh(self) -> None:
        return

    def keypad(self, flag: bool) -> None:
        return

    def timeout(self, ms: int) -> None:
        return

    def getch(self) -> int:
        if self.keys:
            return self.keys.pop(0)
        return ord("q")

    def addstr(self, y: int, x: int, text: str, attr: int = 0) -> None:
        if y < 0 or y >= self.height or x < 0 or x >= self.width:
            self.oob_violations += 1
            raise sandrune_tui.curses.error("out of bounds")
        if x + len(text) > self.width:
            self.oob_violations += 1
            raise sandrune_tui.curses.error("wrapped past right edge")
        if y == self.height - 1 and (x + len(text)) >= self.width:
            self.bottom_right_violations += 1
            raise sandrune_tui.curses.error("bottom-right cell write")
        self.writes.append((y, x, text))
        self.history.append((y, x, text))

    def text(self) -> str:
        return "\n".join(w[2] for w in self.writes)

    def history_text(self) -> str:
        return "\n".join(w[2] for w in self.history)


def _http(method: str, port: int, path: str, body: bytes | None = None, headers: dict | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, json.loads(data.decode("utf-8")) if data else None
    finally:
        conn.close()


def _post_json(port: int, path: str, payload, headers: dict | None = None):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    return _http("POST", port, path, body=body, headers=hdrs)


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
    head_lines = head.decode("utf-8", errors="replace").splitlines()
    status = int(head_lines[0].split()[1])
    headers = {}
    for line in head_lines[1:]:
        k, _, v = line.partition(":")
        headers[k.strip().lower()] = v.strip()
    return status, headers, body


class _ServerFixture:
    """Installs the opt-in UI into a temp dir and serves it on an ephemeral localhost port."""

    def __init__(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prefix = str(self.root / "ui")
        ui_server.ui_install(prefix=self.prefix)
        self.httpd, _ = ui_server.create_ui_server(
            host="127.0.0.1", port=0, prefix=self.prefix, models_dir=str(self.root / "models"), allow_ephemeral_port=True,
            cache_dir=self.root / "cache", evolve_dir=self.root / "no_evolve",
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
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(ui_server, "_code_mode_search_dirs", return_value=[tmp]),
                mock.patch.dict(sys.modules, {"code_mode": None}),
            ):
                with self.assertRaises(ui_server.CodeModeUnavailable) as ctx:
                    ui_server._load_code_mode()
                self.assertIn("not found", str(ctx.exception))

                cand = Path(tmp) / "code_mode.py"
                cand.write_text(FAKE_CODE_MODE_SOURCE, encoding="utf-8")
                mod = ui_server._load_code_mode()
                self.assertEqual(mod.get_sdk_manifest()["version"], "1")
                self.assertIs(ui_server._load_code_mode(), mod, "second load must reuse sys.modules")

                cand.write_text("VALUE = 1\n", encoding="utf-8")
                with mock.patch.dict(sys.modules, {"code_mode": None}):
                    with self.assertRaises(ui_server.CodeModeUnavailable) as ctx2:
                        ui_server._load_code_mode()
                self.assertIn("missing required function", str(ctx2.exception))

    def test_search_dirs_include_env_and_share_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {"SANDRUNE_PYTHON_DIR": tmp}):
            dirs = ui_server._code_mode_search_dirs()
        self.assertEqual(dirs[0], str(TOOLS_DIR))
        self.assertIn(str(Path(tmp) / "tools" / "sandrune"), dirs)
        self.assertIn("/usr/share/sandrune/python/tools/sandrune", dirs)


class TestSsrfAndValidationHelpers(unittest.TestCase):
    def test_is_local_http_url(self) -> None:
        for ok_url in (
            "http://127.0.0.1:8080", "http://localhost", "https://localhost:8443/v1", "http://[::1]:8080",
            "http://127.0.0.1",
        ):
            self.assertTrue(ui_server.is_local_http_url(ok_url), ok_url)
        for bad_url in (
            "http://evil.example", "http://127.0.0.1@evil.example", "http://evil.example#127.0.0.1",
            "http://127.0.0.1.evil.example", "http://localhost.evil.example", "http://169.254.169.254/latest",
            "file:///etc/passwd", "ftp://127.0.0.1", "http://0.0.0.0:8080", "http://127.0.0.1:99999",
            "http://127.0.0.1:abc", "", "http://127.0.0.1:8080?x=1", "http:///x", "http://[fe80::1]:80",
            "http://127.5.4.3:9", "http://localhost:8080/some/path",
        ):
            self.assertFalse(ui_server.is_local_http_url(bad_url), bad_url)

    def test_host_header_guard(self) -> None:
        for ok_host in ("127.0.0.1:8090", "localhost:8090", "[::1]:8090", "::1", "127.0.0.1"):
            self.assertTrue(ui_server._is_local_host_header(ok_host), ok_host)
        for bad_host in ("evil.example:8090", "192.168.1.5:8090", "127.0.0.1:abc", "[::1", ""):
            self.assertFalse(ui_server._is_local_host_header(bad_host), bad_host)

    def test_build_code_exec_request_defaults_and_rejections(self) -> None:
        req = ui_server.build_code_exec_request({"code": "  print(1)\n"})
        self.assertEqual(req, {"code": "  print(1)\n", "timeout_s": 10.0, "allow_chat": False, "allow_mcp": False, "server_url": None, "session_id": None})
        full = ui_server.build_code_exec_request({
            "code": "print(1)", "timeout_s": 60, "allow_chat": True, "server_url": "http://localhost:1234", "session_id": " s1 ",
        })
        self.assertEqual(full["timeout_s"], 60.0)
        self.assertTrue(full["allow_chat"])
        self.assertEqual(full["server_url"], "http://localhost:1234")
        self.assertEqual(full["session_id"], "s1")
        bad_bodies = [
            {}, {"code": ""}, {"code": "   "}, {"code": 1}, {"code": None},
            {"code": "x", "timeout_s": 0}, {"code": "x", "timeout_s": -1}, {"code": "x", "timeout_s": 61},
            {"code": "x", "timeout_s": float("nan")}, {"code": "x", "timeout_s": float("inf")}, {"code": "x", "timeout_s": float("-inf")},
            {"code": "x", "timeout_s": True}, {"code": "x", "timeout_s": "10"},
            {"code": "x", "server_url": "http://evil.example"}, {"code": "x", "server_url": "http://127.0.0.1@evil.example"},
            {"code": "x", "server_url": 5}, {"code": "x", "server_url": "http://127.0.0.1/\x07"},
            {"code": "x", "allow_chat": "yes"}, {"code": "x", "allow_chat": 1},
            {"code": "x", "session_id": "a\x1bb"}, {"code": "x", "session_id": "x" * 200},
            {"code": "x", "max_calls": 1}, {"code": "x", "max_mem_mb": 1}, {"code": "\x00", },
        ]
        for body in bad_bodies:
            with self.subTest(body=body), self.assertRaises(ValueError):
                ui_server.build_code_exec_request(body)
        with self.assertRaises(ValueError):
            ui_server.build_code_exec_request(["not", "an", "object"])

    def test_build_code_agent_request_defaults_and_rejections(self) -> None:
        req = ui_server.build_code_agent_request({"goal": "audit models"})
        self.assertEqual(req["server_url"], ui_server.CODE_DEFAULT_SERVER_URL)
        self.assertEqual(req["max_turns"], 6)
        self.assertIsNone(req["model"])
        self.assertFalse(req["allow_chat"])
        self.assertEqual(req["timeout_s"], 10.0)
        with mock.patch.dict("os.environ", {"SANDRUNE_SERVER_URL": "http://localhost:9123"}):
            self.assertEqual(ui_server.build_code_agent_request({"goal": "g"})["server_url"], "http://localhost:9123")
        with mock.patch.dict("os.environ", {"SANDRUNE_SERVER_URL": "http://evil.example"}):
            self.assertEqual(ui_server.build_code_agent_request({"goal": "g"})["server_url"], ui_server.CODE_DEFAULT_SERVER_URL)
        full = ui_server.build_code_agent_request({
            "goal": "g", "server_url": "http://127.0.0.1:8081", "model": " qwen3 ", "max_turns": 12, "timeout_s": 1.5, "allow_chat": True,
        })
        self.assertEqual(full["server_url"], "http://127.0.0.1:8081")
        self.assertEqual(full["model"], "qwen3")
        self.assertEqual(full["max_turns"], 12)
        self.assertTrue(full["allow_chat"])
        bad_bodies = [
            {}, {"goal": ""}, {"goal": " "}, {"goal": 3},
            {"goal": "g", "max_turns": 0}, {"goal": "g", "max_turns": 13}, {"goal": "g", "max_turns": True},
            {"goal": "g", "max_turns": 2.5}, {"goal": "g", "max_turns": "6"},
            {"goal": "g", "server_url": "http://169.254.169.254"}, {"goal": "g", "server_url": "https://evil.example"},
            {"goal": "g", "timeout_s": float("nan")}, {"goal": "g", "timeout_s": 0},
            {"goal": "g", "model": 7}, {"goal": "g", "extra": True},
        ]
        for body in bad_bodies:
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

        handlers = ui_server.build_live_host_handlers(
            fake, _Provider(), server_url=None, allow_chat=False, chat_timeout_s=15.0
        )
        self.assertEqual(sorted(handlers), ["echo", "models", "recommend", "status"])
        self.assertEqual(handlers["status"]()["vram"]["free_gib"], 8.0)
        self.assertEqual(handlers["models"](), [{"name": "Fixture-Q4_K_M.gguf", "size_gib": 4.0}])
        self.assertEqual(handlers["recommend"](task="coding"), {"constraints": {"task": "coding"}})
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
        requests = []
        release_answer = threading.Event()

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
                release_answer.wait(3)
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"answer"}}]}\n\n'
                                 b'data: {"choices":[],"usage":{"completion_tokens":2}}\n\ndata: [DONE]\n\n')

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), LocalModel) as model:
            worker = threading.Thread(target=model.serve_forever, daemon=True)
            worker.start()
            conn = http.client.HTTPConnection("127.0.0.1", self.fx.port, timeout=2)
            try:
                with mock.patch.object(ui_server, "_load_code_mode") as sdk:
                    body = {"prompt": "local test", "server_url": f"http://127.0.0.1:{model.server_port}/v1"}
                    conn.request("POST", "/api/chat/stream", json.dumps(body), {"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.getheader("Cache-Control"), "no-store")
                    self.assertEqual(resp.getheader("Content-Type").split(";")[0], "text/event-stream")
                    self.assertEqual(json.loads(resp.readline()[6:]), {"reasoning_content": "sr.chat()"})
                    release_answer.set()
                    events = [json.loads(line[6:]) for line in resp if line.startswith(b"data: ")]
                    self.assertEqual(events, [{"content": "answer"}, {"completion_tokens": 2}, {"done": True}])
                    sdk.assert_not_called()
                    self.assertEqual(requests[0][0], "/v1/chat/completions")
                    self.assertTrue(requests[0][1]["stream"])
            finally:
                release_answer.set()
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
                for upstream_status in (307, 429, 503):
                    model.upstream_status = upstream_status
                    body = {"prompt": "private", "server_url": f"http://127.0.0.1:{model.server_port}"}
                    status, _, error = _post_json(self.fx.port, "/api/chat/stream", body)
                    self.assertEqual(status, 502)
                    self.assertIn(str(upstream_status), error["detail"])
                    self.assertNotIn("private", error["detail"])
            finally:
                model.shutdown()
                worker.join(timeout=3)

    def test_chat_uses_local_json_post_guards(self) -> None:
        for headers, payload, expected in [
            ({"Origin": "https://example.org"}, {}, 403),
            ({"Host": "example.org"}, {}, 403),
            ({"Sec-Fetch-Site": "cross-site"}, {}, 403),
            ({"Content-Type": "text/plain"}, {}, 415),
            ({}, {"server_url": "https://example.org"}, 400),
            ({}, {"code": "print(1)"}, 400),
            ({}, {"prompt": ""}, 400),
        ]:
            with self.subTest(headers=headers, payload=payload):
                status, _, _ = _post_json(self.fx.port, "/api/chat/stream", {"prompt": "hello", **payload}, headers)
                self.assertEqual(status, expected)

    def test_sdk_manifest_and_read_only_enforcement(self) -> None:
        fake = _FakeCodeMode()
        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            status, headers, body = _http("GET", self.fx.port, "/api/code/sdk")
        self.assertEqual(status, 200)
        self.assertEqual(body["version"], "1")
        self.assertEqual([r["id"] for r in body["recipes"]], ["r1", "r2"])
        self.assertIn("application/json", headers["content-type"])
        self.assertIn("default-src 'none'", headers["content-security-policy"])

        # GET on POST-only routes -> 405 with Allow: POST; other POST routes stay read-only
        for route in ("/api/code/exec", "/api/chat/stream"):
            status, headers, body = _http("GET", self.fx.port, route)
            self.assertEqual(status, 405)
            self.assertEqual(headers["allow"], "POST")
        status, headers, body = _post_json(self.fx.port, "/api/status", {"x": 1})
        self.assertEqual(status, 405)
        self.assertEqual(headers["allow"], "GET, HEAD")
        self.assertEqual(body["error"], "method_not_allowed")
        status, _h, body = _http("HEAD", self.fx.port, "/api/code/agent")
        self.assertEqual(status, 405)

    def test_exec_happy_path_with_live_wiring(self) -> None:
        fake = _FakeCodeMode()
        payload = {"code": "sr.recommend(task='coding')", "timeout_s": 20, "allow_chat": True,
                   "server_url": "http://127.0.0.1:8080", "session_id": "sess-7"}
        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            status, _h, body = _post_json(self.fx.port, "/api/code/exec", payload)
        self.assertEqual(status, 200, body)
        self.assertTrue(body["ok"])
        self.assertEqual(body["stdout"], "ran sr.recommend(task='coding')")
        self.assertEqual(body["result"]["status"]["hardware"]["cpu"], "test")
        self.assertEqual(body["result"]["models"], [{"name": "Fixture-Q4_K_M.gguf", "size_gib": 4.0}])
        self.assertEqual(body["result"]["rec_task"], "coding")
        call = fake.exec_calls[0]
        self.assertEqual(call["timeout_s"], 20.0)
        self.assertTrue(call["allow_chat"])
        self.assertEqual(call["server_url"], "http://127.0.0.1:8080")
        self.assertEqual(call["session_id"], "sess-7")
        self.assertEqual(call["max_mem_mb"], 256, "server must keep the SDK resource limits at their defaults")
        self.assertEqual(call["max_calls"], 32)
        self.assertIn("recommend", call["handler_names"])
        self.assertEqual(fake.handler_builds[-1], {"server_url": "http://127.0.0.1:8080", "allow_chat": True, "chat_timeout_s": 20.0})

        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            status, _h, body = _post_json(self.fx.port, "/api/code/exec", {"code": "print(1)"})
        self.assertEqual(status, 200)
        self.assertIsNone(body["session_id"])
        self.assertEqual(fake.exec_calls[-1]["timeout_s"], 10.0)
        self.assertFalse(fake.exec_calls[-1]["allow_chat"])
        self.assertIsNone(fake.exec_calls[-1]["server_url"])

    def test_real_all_manifest_recipes_via_web_exec_and_get_host_guard(self) -> None:
        # Cross-surface contract test: every real starter recipe must execute cleanly via HTTP /api/code/exec.
        env_patch = {} if sys.platform == "linux" else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"}
        status, _h, manifest = _http("GET", self.fx.port, "/api/code/sdk")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(len(manifest["recipes"]), 4)
        with mock.patch.dict(os.environ, env_patch):
            for rec in manifest["recipes"]:
                with self.subTest(recipe=rec["id"]):
                    payload = {"code": rec["code"], "timeout_s": 10.0}
                    if rec["id"] == "mcp":
                        payload["allow_mcp"] = True
                    st, _h, body = _post_json(self.fx.port, "/api/code/exec", payload)
                    self.assertEqual(st, 200, body)
                    self.assertTrue(body["ok"], f"recipe {rec['id']} failed: {body}")
        # DNS-rebinding Host guard must apply to GET routes too (GLM M4)
        raw_get = b"GET /api/models HTTP/1.1\r\nHost: evil.example\r\n\r\n"
        st, _h, body = _raw_request(self.fx.port, raw_get)
        self.assertEqual(st, 403)
        self.assertEqual(json.loads(body)["error"], "forbidden_host")

    def test_agent_happy_path(self) -> None:
        fake = _FakeCodeMode()
        payload = {"goal": "Which local model is best?", "server_url": "http://localhost:8081", "model": "qwen3",
                   "max_turns": 4, "timeout_s": 5, "allow_chat": True, "session_id": "agent-sess"}
        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            status, _h, body = _post_json(self.fx.port, "/api/code/agent", payload)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["answer"], "answer for Which local model is best?")
        call = fake.agent_calls[0]
        self.assertEqual(call["server_url"], "http://localhost:8081")
        self.assertEqual(call["model"], "qwen3")
        self.assertEqual(call["max_turns"], 4)
        self.assertEqual(call["timeout_s"], 5.0)
        self.assertTrue(call["allow_chat"])
        self.assertEqual(call["session_id"], "agent-sess")
        self.assertIn("status", call["handler_names"])

        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            status, _h, _body = _post_json(self.fx.port, "/api/code/agent", {"goal": "g"})
        self.assertEqual(status, 200)
        self.assertEqual(fake.agent_calls[-1]["server_url"], ui_server.CODE_DEFAULT_SERVER_URL)
        self.assertEqual(fake.agent_calls[-1]["max_turns"], 6)

    def test_exec_validation_400_and_415(self) -> None:
        fake = _FakeCodeMode()
        cases = [
            ({"code": ""}, "invalid_request", "non-empty"),
            ({"code": "   "}, "invalid_request", "non-empty"),
            ({"code": 42}, "invalid_request", "must be a string"),
            ({}, "invalid_request", "must be a string"),
            ({"code": "x", "timeout_s": 0}, "invalid_request", "timeout_s"),
            ({"code": "x", "timeout_s": 61}, "invalid_request", "timeout_s"),
            ({"code": "x", "timeout_s": "10"}, "invalid_request", "timeout_s"),
            ({"code": "x", "timeout_s": True}, "invalid_request", "timeout_s"),
            (b'{"code": "x", "timeout_s": NaN}', "invalid_json", "non-finite"),
            (b'{"code": "x", "timeout_s": Infinity}', "invalid_json", "non-finite"),
            (b'{"code": "x", "timeout_s": -Infinity}', "invalid_json", "non-finite"),
            (b'{"code": "x", "timeout_s": 1e999}', "invalid_request", "timeout_s"),
            ({"code": "x", "server_url": "http://evil.example:8080"}, "invalid_request", "localhost"),
            ({"code": "x", "server_url": "http://169.254.169.254/latest/meta-data"}, "invalid_request", "localhost"),
            ({"code": "x", "server_url": "http://127.0.0.1@evil.example"}, "invalid_request", "localhost"),
            ({"code": "x", "server_url": "file:///etc/passwd"}, "invalid_request", "localhost"),
            ({"code": "x", "server_url": "http://127.0.0.1:8080?x=1"}, "invalid_request", "localhost"),
            ({"code": "x", "server_url": ""}, None, None),  # empty -> default (200), checked separately below
            ({"code": "x", "max_calls": 1}, "invalid_request", "unknown field"),
            ({"code": "x", "max_mem_mb": 1}, "invalid_request", "unknown field"),
            ({"code": "x", "allow_chat": "true"}, "invalid_request", "boolean"),
            ({"code": "x", "session_id": "bad\x1b[31m"}, "invalid_request", "control"),
            (b"{not json", "invalid_json", "valid JSON"),
            (b"[1, 2, 3]", "invalid_body", "must be an object"),
            (b"null", "invalid_body", "must be an object"),
            (b"\xff\xfe\x00", "invalid_json", "valid JSON"),
        ]
        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            for payload, error, needle in cases:
                with self.subTest(payload=payload):
                    status, _h, body = _post_json(self.fx.port, "/api/code/exec", payload)
                    if error is None:
                        self.assertEqual(status, 200, body)
                        continue
                    self.assertEqual(status, 400, body)
                    self.assertEqual(body["error"], error)
                    self.assertIn(needle, body["detail"])
            self.assertEqual(len(fake.exec_calls), 1, "only the server_url='' default case may reach the sandbox")
            self.assertIsNone(fake.exec_calls[0]["server_url"])

            # Oversized body (> 64 KiB) -> 400 body_too_large; a code string just under the raw
            # limit still exceeds it once wrapped in the JSON envelope
            padding = "x" * (ui_server.CODE_MAX_BODY_BYTES + 1)
            status, _h, body = _post_json(self.fx.port, "/api/code/exec", padding.encode("utf-8"))
            self.assertEqual(status, 400)
            self.assertEqual(body["error"], "body_too_large")
            prefix = "print(1)  #"
            envelope = len(json.dumps({"code": ""}).encode("utf-8"))
            code = prefix + "y" * (ui_server.CODE_MAX_BODY_BYTES - envelope - len(prefix) + 1)
            self.assertEqual(len(json.dumps({"code": code}).encode("utf-8")), ui_server.CODE_MAX_BODY_BYTES + 1)
            status, _h, body = _post_json(self.fx.port, "/api/code/exec", {"code": code})
            self.assertEqual(status, 400, "one byte over the limit after JSON wrapping must be refused")
            self.assertEqual(body["error"], "body_too_large")
            exact = json.dumps({"code": "print(1)  #" + "y" * 40}).encode("utf-8")
            self.assertLessEqual(len(exact), ui_server.CODE_MAX_BODY_BYTES)
            status, _h, body = _post_json(self.fx.port, "/api/code/exec", exact)
            self.assertEqual(status, 200, body)

            # Wrong content type -> 415
            status, _h, body = _http("POST", self.fx.port, "/api/code/exec", body=b'{"code": "x"}',
                                     headers={"Content-Type": "text/plain"})
            self.assertEqual(status, 415)
            self.assertEqual(body["error"], "unsupported_media_type")

    def test_agent_validation_400(self) -> None:
        fake = _FakeCodeMode()
        cases = [
            ({}, "invalid_request", "goal must be a string"),
            ({"goal": ""}, "invalid_request", "non-empty"),
            ({"goal": "g", "max_turns": 0}, "invalid_request", "max_turns"),
            ({"goal": "g", "max_turns": 13}, "invalid_request", "max_turns"),
            ({"goal": "g", "max_turns": True}, "invalid_request", "max_turns"),
            ({"goal": "g", "max_turns": 2.5}, "invalid_request", "max_turns"),
            ({"goal": "g", "server_url": "http://evil.example"}, "invalid_request", "localhost"),
            ({"goal": "g", "server_url": "http://127.0.0.1:99999"}, "invalid_request", "localhost"),
            ({"goal": "g", "timeout_s": float("inf")}, "invalid_json", "non-finite"),
            (b'{"goal": "g", "timeout_s": NaN}', "invalid_json", "non-finite"),
            (b'{"goal": "g", "timeout_s": 1e999}', "invalid_request", "timeout_s"),
            ({"goal": "g", "timeout_s": 61}, "invalid_request", "timeout_s"),
            ({"goal": "g", "unknown": 1}, "invalid_request", "unknown field"),
            ({"goal": "g", "model": ""}, None, None),
        ]
        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            for payload, error, needle in cases:
                with self.subTest(payload=payload):
                    status, _h, body = _post_json(self.fx.port, "/api/code/agent", payload)
                    if error is None:
                        self.assertEqual(status, 200, body)
                        continue
                    self.assertEqual(status, 400, body)
                    self.assertEqual(body["error"], error)
                    self.assertIn(needle, body["detail"])
            self.assertEqual(len(fake.agent_calls), 1)
            self.assertIsNone(fake.agent_calls[0]["model"])
            with self.assertRaises(ValueError):
                ui_server.build_code_agent_request("goal")

    def test_csrf_and_dns_rebinding_guards(self) -> None:
        fake = _FakeCodeMode()
        port = self.fx.port
        good_origin = f"http://127.0.0.1:{port}"
        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            status, _h, _body = _post_json(port, "/api/code/exec", {"code": "x"}, headers={"Origin": good_origin, "Sec-Fetch-Site": "same-origin"})
            self.assertEqual(status, 200)
            status, _h, _body = _post_json(port, "/api/code/exec", {"code": "x"}, headers={"Sec-Fetch-Site": "none"})
            self.assertEqual(status, 200)
            self.assertEqual(len(fake.exec_calls), 2)
            fake.exec_calls.clear()
            for headers, error in (
                ({"Origin": "http://evil.example"}, "forbidden_origin"),
                ({"Origin": "http://127.0.0.1:9999"}, "forbidden_origin"),
                ({"Origin": "null"}, "forbidden_origin"),
                ({"Sec-Fetch-Site": "cross-site"}, "forbidden_cross_site"),
                ({"Sec-Fetch-Site": "same-site"}, "forbidden_cross_site"),
            ):
                with self.subTest(headers=headers):
                    status, _h, body = _post_json(port, "/api/code/exec", {"code": "x"}, headers=headers)
                    self.assertEqual(status, 403, body)
                    self.assertEqual(body["error"], error)
                    status, _h, body = _post_json(port, "/api/code/agent", {"goal": "g"}, headers=headers)
                    self.assertEqual(status, 403, body)
            self.assertEqual(fake.exec_calls, [])
            self.assertEqual(fake.agent_calls, [])

        raw = (
            "POST /api/code/exec HTTP/1.1\r\nHost: evil.example\r\nContent-Type: application/json\r\nContent-Length: 12\r\n\r\n{\"code\":\"x\"}"
        ).encode("ascii")
        status, _h, body = _raw_request(port, raw)
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(body)["error"], "forbidden_host")

    def test_malformed_framing_rejected(self) -> None:
        port = self.fx.port
        raw = (
            f"POST /api/code/exec HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n\r\n"
            '{"code":"x"}'
        ).encode("ascii")
        status, _h, body = _raw_request(port, raw, half_close=True)
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"], "invalid_content_length")

        raw = (
            f"POST /api/code/exec HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n"
            '{"code":"x"}'
        ).encode("ascii")
        status, _h, body = _raw_request(port, raw, half_close=True)
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"], "truncated_body")

        raw = (
            f"POST /api/code/exec HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: 0\r\n\r\n"
        ).encode("ascii")
        status, _h, body = _raw_request(port, raw)
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"], "empty_body")

    def test_missing_module_503(self) -> None:
        port = self.fx.port
        with mock.patch.object(
            ui_server, "_load_code_mode", side_effect=ui_server.CodeModeUnavailable("code_mode.py not found; install it")
        ):
            status, _h, body = _http("GET", port, "/api/code/sdk")
            self.assertEqual(status, 503)
            self.assertEqual(body["error"], "code_mode_unavailable")
            self.assertIn("not found", body["detail"])
            status, _h, body = _post_json(port, "/api/code/exec", {"code": "x"})
            self.assertEqual(status, 503)
            self.assertEqual(body["error"], "code_mode_unavailable")
            status, _h, body = _post_json(port, "/api/code/agent", {"goal": "g"})
            self.assertEqual(status, 503)
            # Validation still wins over module availability
            status, _h, body = _post_json(port, "/api/code/exec", {"code": ""})
            self.assertEqual(status, 400)

    def test_sandbox_internal_error_maps_to_500_without_leaking(self) -> None:
        fake = _FakeCodeMode()
        fake.execute_code = mock.Mock(side_effect=TypeError("bad contract /home/secret-user/x"))  # type: ignore[method-assign]
        with mock.patch.object(ui_server, "_load_code_mode", return_value=fake):
            status, _h, body = _post_json(self.fx.port, "/api/code/exec", {"code": "x"})
        self.assertEqual(status, 500)
        self.assertEqual(body["error"], "internal_error")
        self.assertEqual(body["detail"], "TypeError")
        self.assertNotIn("secret-user", json.dumps(body))

    def test_recommend_kv_param_and_local_best(self) -> None:
        port = self.fx.port

        class _FakeCli:
            @staticmethod
            def get_live_vram_guard_gib(preferred_device=""):
                return {"backend": "uma", "total_gib": None, "free_gib": None, "gtt_free_gib": None}

            @staticmethod
            def _discover_local_model_entries():
                return [{"path": "/tmp/Fixture-Q4_K_M.gguf", "name": "Fixture-Q4_K_M.gguf", "size_gib": 2.0, "n_layers": 32,
                         "n_kv_heads": 4, "head_dim": 128, "n_experts": 0, "k_used": 0}]

        with mock.patch.object(ui_server, "_load_cli_probe_module", return_value=_FakeCli):
            status, _h, body = _http("GET", port, "/api/recommend?task=coding&ctx=16384&min_tps=25&kv=q8_0&top=2")
        self.assertEqual(status, 200, body)
        self.assertEqual(body["constraints"]["kv_type"], "q8_0")
        self.assertEqual(body["constraints"]["ctx"], 16384)
        self.assertEqual(body["constraints"]["min_tps"], 25.0)
        self.assertLessEqual(len(body["recommendations"]), 2)
        self.assertIn("hardware", body)
        self.assertIn("local_best", body)
        self.assertEqual(body["local_best"]["name"], "Fixture-Q4_K_M.gguf")

        status, _h, body = _http("GET", port, "/api/recommend?kv=bogus")
        self.assertEqual(status, 400)
        self.assertIn("kv_type", body["error"])
        status, _h, body = _http("GET", port, "/api/recommend?min_tps=nan")
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "invalid_query_params")
        status, _h, body = _http("GET", port, "/api/recommend?ctx=abc")
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "invalid_query_params")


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
                self.assertEqual(status, 200)
                self.assertEqual(response_headers["cache-control"], "no-store")
                self.assertEqual(data["text"], "private phrase")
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
            raw = (f"POST /api/stt/chunk HTTP/1.1\r\nHost: 127.0.0.1:{self.server.port}\r\n"
                   f"{headers}{framing}\r\nConnection: close\r\n\r\n12").encode()
            status, _, body = _raw_request(self.server.port, raw, half_close=True)
            self.assertEqual((status, json.loads(body)["error"]), (400, error))
        with mock.patch.object(ui_server, "_new_recognizer") as create:
            create.return_value.feed.return_value = {"text": "", "final": False}
            first, second, third = [self.post("start")[2]["session"] for _ in range(3)]
            for token in ("unknown", first):
                status, _, response = self.post("chunk", b"12", **{"X-STT-Session": token})
                self.assertEqual((status, response["error"]), (404, "stt_expired"))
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
            headers = {"X-STT-Session": token}
            replies = []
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
let taps=0, stopped=0, processor, track
const navigator={mediaDevices:{getUserMedia:async opts=>{
 assert.deepEqual(opts,{audio:true})
 taps++;track={stop(){stopped++}}
 return {getTracks:()=>[track]}
}}}
class AudioContext{
 sampleRate=16000
 async resume(){}
 async close(){}
 createScriptProcessor(){return processor={connect(){},disconnect(){}}}
 createMediaStreamSource(){return {connect(){}}}
}
let release
const fetch=async(url,opts)=>{
 if(!url.startsWith('/'))return globalThis.fetch(url,opts)
 opts.headers.Origin=origin
 const response=await globalThis.fetch(origin+url,opts)
 if(url.endsWith('/chunk')&&hold)await new Promise(resolve=>{release=resolve})
 return response
}
let hold=false
const wait=async done=>{for(let i=0;i<300;i++){if(done())return;await new Promise(r=>setTimeout(r,5))}throw Error('timeout')}
const audio=()=>processor.onaudioprocess({inputBuffer:{getChannelData:()=>new Float32Array([0.5,-1])}})
const click=action=>events.click({target:{closest:()=>({hasAttribute:()=>false,dataset:{action}})}})
""" + functions + r"""
;(async()=>{
 assert.deepEqual(plateMode(),[2,3])
 state.runnerOnline=true;state.runnerModel='loaded'
 assert.deepEqual(plateMode(),[3,5])
 state.runnerOnline=false;state.runnerBusy=true;state.runnerTrace='reason'
 assert.deepEqual(plateMode(),[4,5])
 state.runnerOutput='answer'
 assert.deepEqual(plateMode(),[3,5])
 state.runnerBusy=false;state.online=true;state.candidate=100
 state.evolveData={best_roof_pct:98.99}
 assert.deepEqual(plateMode(),[2,3])
 state.evolveData.best_roof_pct=99
 assert.deepEqual(plateMode(),[4,5])
 state.evolveData.best_roof_pct=99.9
 assert.deepEqual(plateMode(),[3,7])
 state.evolveData=null
 state.status={vulkan:{coopmat_live:true,driver:'Honeykrisp'}}
 assert.deepEqual(plateMode(),[3,7])
 state.online=false
 assert.deepEqual(plateMode(),[2,3])
 assert.equal(taps,0)
 assert.match(speechError(Error('local_unavailable'),'offline'),/SANDRUNE_VOSK_MODEL/)
 assert.equal(speechError(Error('network'),'offline'),'offline')
 await startSpeech()
 assert.equal(taps,1)
 assert.match(speechTools(),/aria-pressed="true"/)
 let prevented=false
 events.keydown({target:field,key:'Enter',ctrlKey:true,preventDefault(){prevented=true}})
 assert.ok(prevented)
 click('send-prompt')
 assert.ok(!state.runnerBusy)
 for(const text of ['draft  one','draft  one two','draft  one two three']){
   audio();await wait(()=>!speech.busy);assert.equal(field.value,text)
 }
 click('mic-cancel')
 assert.equal(field.value,'draft  ');assert.equal(field.selectionStart,2)
 await startSpeech()
 hold=true;audio();await wait(()=>release)
 field.value='manual';events.input({target:field})
 assert.equal(speech,null)
 await startSpeech()
 release();await new Promise(r=>setTimeout(r,20))
 assert.equal(field.value,'manual')
 track.onmute();assert.equal(speech,null)
 await startSpeech();document.hidden=true;events.visibilitychange();assert.equal(speech,null)
 assert.equal(speechStatus,'Stopped (tab hidden)')
 document.hidden=false
 await startSpeech();hold=false;audio();await wait(()=>!speech.busy)
 assert.equal(burstEnergy,1);assert.ok(wakes>0)
 click('mic');assert.equal(speech,null);assert.equal(stopped,5)
 assert.equal(burstEnergy,0)
 assert.equal(field.value,'manual spoken')
 field.value+=' edited';events.input({target:field})
 click('send-prompt');await wait(()=>!state.runnerBusy)
 assert.equal(state.runnerOutput,'ok')
 let grant
 navigator.mediaDevices.getUserMedia=()=>new Promise(resolve=>{grant=resolve})
 const pending=startSpeech()
 await wait(()=>grant)
 assert.equal(speechStatus,'Waiting for microphone permission...')
 events.pagehide()
 grant({getTracks:()=>[{stop(){stopped++}}]})
 await pending
 assert.equal(stopped,6)
 assert.equal(speech,null)
 assert.equal(field.value,'manual spoken edited')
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
            result = subprocess.run(["node", "-e", script, self.origin, f"http://127.0.0.1:{model.server_port}"],
                                    capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr[:300])
            self.assertEqual(result.stdout.strip(), b"DONE")
            vosk.Model.assert_called_once_with(model_path=model_dir)
            self.assertEqual(decoder.AcceptWaveform.call_args_list, [mock.call(b"\x00@\x00\x80")] * 5)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][0], "/v1/chat/completions")
        self.assertEqual(requests[0][1]["messages"][-1]["content"], "manual spoken edited")


class TestWebGuiBundle(unittest.TestCase):
    def test_bundle_size_ascii_hooks_and_no_cdn(self) -> None:
        raw = INDEX_PATH.read_bytes()
        self.assertGreater(len(raw), 4096)
        self.assertLess(len(raw), 150 * 1024, "index.html must stay < 150 KB")
        self.assertLess(len(raw), ui_server.UI_MAX_BUNDLE_BYTES, "index.html must be < 280 KB")
        text = raw.decode("utf-8")
        self.assertTrue(raw.isascii())
        self.assertIn("/api/chat/stream", text)
        self.assertIn("data-thinking", text)
        # Zero external CDNs / scripts
        self.assertIsNone(re.search(r"<script[^>]+src=", text, re.IGNORECASE))
        self.assertIsNone(re.search(r"<link[^>]+href=[\"']https?://", text, re.IGNORECASE))
        self.assertIsNone(re.search(r"url\(\s*['\"]?https?://", text, re.IGNORECASE))
        self.assertIsNone(re.search(r"@import\s+url\(\s*['\"]?https?://", text, re.IGNORECASE))
        for cdn in ("googleapis.com", "jsdelivr.net", "unpkg.com", "cdn.jsdelivr", "cdnjs", "esm.sh", "skypack"):
            self.assertNotIn(cdn, text)
        self.assertNotIn("/home/", text)
        # Recommend panel on the Models tab (wired to GET /api/recommend)
        for token in (
            "recommendPanel", "/api/recommend?", "recCtl('Task','recTask'", "recCtl('Context','recCtx'",
            "recCtl('Min speed','recMinTps'", "recCtl('KV cache','recKv'", "data-rec=\"${key}\"", "recommend-refresh",
            "BEST PICK", "ALREADY ON DISK", "No model fits these constraints", "speed_pick", "quality_alt", "local_best",
            "Copy launch", "'sph3_kv'", "'iq4_nl'",
        ):
            self.assertIn(token, text, f"Missing Recommend panel hook: {token}")
        # Unified Chat + Sandbox Python workspace + MCP Bridge hooks
        for token in (
            "codeModeView", "Code Mode", "/api/code/sdk", "/api/code/exec", "/api/mcp",
            "Sandbox Python", "Auto Code Mode", "MCP Bridge", "data-cm-mode=\"${m[0]}\"",
            "['prompt','Chat','Unified + Auto Code Mode']", "['exec','Sandbox Python','POST /api/code/exec']",
            "data-recipe=", "data-cm=\"code\"", "data-cm=\"timeout\"", "data-cm=\"turns\"", "cm-reset", "cm-run",
            "sr + mcp SDK quick reference", "codeReceiptHtml", "chatStepCardsHtml", "Capability audit", "Reset session", "Run code",
            "e.key==='Tab'", "ctrlKey||e.metaKey", "textContent", "JSON.stringify",
        ):
            self.assertIn(token, text, f"Missing Code Mode hook: {token}")
        # Untrusted text flows through esc()/textContent, never raw innerHTML interpolation of receipt fields
        self.assertIn("esc(String(r.stdout||'').trim()", text)
        self.assertIn("esc(out.answer||'(empty answer)')", text)
        self.assertIn("esc(r.title||r.id||", text)
        self.assertNotRegex(text, r"innerHTML=\$\{[^}]*r\.(stdout|error|result)")
        self.assertNotRegex(text, r"innerHTML=\$\{[^}]*out\.answer")
        # Existing v4.1 features remain
        for token in ("Silicon & Mesh", "Fleet", "Evolve", "/api/status", "data-theme", "data-silicon", "98\\u2013100%"):
            self.assertIn(token, text)

    def test_no_bare_asserts_and_ascii_in_production_python(self) -> None:
        self.assertTrue((TOOLS_DIR / "local_stt.py").read_bytes().isascii())
        for path in (TOOLS_DIR / "ui_server.py", TUI_PATH, TOOLS_DIR / "local_stt.py"):
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
            self.assertEqual(asserts, [], f"bare assert in {path.name}: {asserts}")
        ui_non_ascii = {ch for ch in (TOOLS_DIR / "ui_server.py").read_text(encoding="utf-8") if ord(ch) > 127}
        self.assertTrue(not ui_non_ascii, f"unexpected non-ASCII in ui_server.py: {ui_non_ascii}")
        self.assertEqual(
            {ch for ch in Path(__file__).read_text(encoding="utf-8") if ord(ch) > 127}, set(), "test file must be ASCII"
        )


class TestTuiRecommendAndCodeMode(unittest.TestCase):
    def _sample_snapshot(self) -> object:
        mem = sandrune_tui.MemInfo(total_gib=24.0, available_gib=16.5)
        vk = sandrune_tui.VulkanInfo(
            device="Apple M1 Pro (Honeykrisp)", driver="Mesa 27.0 Honeykrisp", api="1.4.303", subgroup_size=32,
            coopmat_live=True, push_descriptor=True, coopmat_status="ACTIVE", peak_bw_gbs=168.6,
        )
        return sandrune_tui.Snapshot(
            timestamp=1734367000.0, mem=mem, thermal=sandrune_tui.ThermalInfo(ac_online=True), vulkan=vk,
            units=[sandrune_tui.ServiceUnit("llama-x", "loaded", "active", "running", "desc")],
            models=[sandrune_tui.ModelEntry(Path("/tmp/Qwen3-4B-Q4_K_M.gguf"), "Qwen3-4B-Q4_K_M.gguf", 2 << 30, "FITS_CLEAN")],
            model_dirs=[Path("/tmp")], sandrune_cli=None,
        )

    def test_recommend_line_live_degrades_and_memoized(self) -> None:
        snap = self._sample_snapshot()
        line = sandrune_tui._recommend_line_for(snap)
        self.assertTrue(line.startswith("Rec: "), line)
        self.assertIn(" t/s", line)
        self.assertIn("KV=", line)
        self.assertEqual(snap.recommend, line)
        self.assertIs(sandrune_tui._recommend_line_for(snap), line)
        for view in ("overview", "models", "fleet", "evolve"):
            for width in (50, 80, 100):
                out = sandrune_tui.render_once(self._sample_snapshot(), use_color=False, view=view, width=width)
                for ln in out.splitlines():
                    self.assertLessEqual(len(ln), width, f"overflow view={view} width={width}: {ln!r}")
        out = sandrune_tui.render_once(self._sample_snapshot(), use_color=False, view="overview", width=80)
        self.assertIn("Rec: ", out)
        self.assertIn("[c] code", out)

        with mock.patch.dict(sys.modules, {"model_recommender": None}):
            degraded = sandrune_tui.recommend_summary_line(self._sample_snapshot())
        self.assertTrue(degraded.startswith("Rec: unavailable ("), degraded)
        self.assertNotIn("Traceback", degraded)

    def test_tui_once_headless_runs(self) -> None:
        res = subprocess.run(
            [sys.executable, str(TUI_PATH), "--once", "--view", "overview", "--width", "80", "--no-color"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("SANDRUNES", res.stdout)
        self.assertIn("Rec: ", res.stdout)
        self.assertIn("[c] code", res.stdout)
        for ln in res.stdout.splitlines():
            self.assertLessEqual(len(ln), 80, ln)

        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(sandrune_tui, "collect_snapshot", return_value=self._sample_snapshot()):
            rc = sandrune_tui.main(["--once", "--no-color"])
        self.assertEqual(rc, 0)
        self.assertIn("Rec: ", out.getvalue())

    def test_code_mode_manifest_from_search_dir_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "tools" / "sandrune"
            pkg.mkdir(parents=True)
            (pkg / "code_mode.py").write_text(FAKE_CODE_MODE_SOURCE, encoding="utf-8")
            with (
                mock.patch.dict("os.environ", {"SANDRUNE_PYTHON_DIR": tmp}),
                mock.patch.object(sandrune_tui, "_code_mode_search_dirs", return_value=[pkg]),
                mock.patch.dict(sys.modules, {"code_mode": None}),
            ):
                manifest, err = sandrune_tui.load_code_mode_manifest()
                self.assertEqual(err, "")
                self.assertEqual(manifest["version"], "1")
                recipes = sandrune_tui.code_mode_recipes(manifest)
                self.assertEqual(len(recipes), 1)
                lines = sandrune_tui.run_code_recipe(recipes[0])
            self.assertEqual(lines[0], "[OK] Best model for coding | 2 ms | 1 call(s)")
            self.assertEqual(lines[1], "  sr.status: ok (0 ms)")
            self.assertIn("  ran print(1)", lines)
            (pkg / "code_mode.py").write_text("X = 1\n", encoding="utf-8")
            with (
                mock.patch.dict("os.environ", {"SANDRUNE_PYTHON_DIR": tmp}),
                mock.patch.object(sandrune_tui, "_code_mode_search_dirs", return_value=[pkg]),
                mock.patch.dict(sys.modules, {"code_mode": None}),
            ):
                manifest, err = sandrune_tui.load_code_mode_manifest()
            self.assertIsNone(manifest)
            self.assertIn("Code Mode unavailable (RuntimeError: code_mode.py is missing required function", err)
            self.assertLessEqual(len(err), 80 + len("Code Mode unavailable (RuntimeError: "))

    def test_format_code_receipt(self) -> None:
        receipt = {
            "ok": False, "stdout": "line1\nline2\n\n", "stderr": "boom", "result": None, "error": " kaput ", "duration_ms": 1234.4,
            "calls": [{"capability": "status", "args": {}, "ok": True, "duration_ms": 1.0, "error": None},
                      {"capability": "models", "args": {}, "ok": False, "duration_ms": None, "error": "x"}],
            "truncated": True, "session_id": None,
        }
        lines = sandrune_tui.format_code_receipt(receipt, "Audit local <models>")
        self.assertEqual(lines[0], "[ERR] Audit local <models> | 1234 ms | 2 call(s) | 1 failed | truncated")
        self.assertEqual(lines[1], "  sr.status: ok (1 ms)")
        self.assertEqual(lines[2], "  sr.models: ERR (0 ms)")
        self.assertEqual(lines[3], "  line1")
        self.assertEqual(lines[4], "  line2")
        self.assertEqual(lines[5], "  stderr: boom")
        self.assertEqual(lines[6], "  error: kaput")
        # Verify ANSI/C1/bidi escape sanitization (DeepSeek M4)
        hostile = sandrune_tui.format_code_receipt(
            {"ok": True, "stdout": "\x1b[2Jhello\x9b31m\u202eworld", "calls": []},
            "t\x1b[0m",
        )
        for ln in hostile:
            self.assertNotIn("\x1b", ln)
            self.assertNotIn("\x9b", ln)
            self.assertNotIn("\u202e", ln)
        self.assertEqual(sandrune_tui.format_code_receipt({"ok": True}, "t"), ["[OK] t | 0 ms | 0 call(s)"])
        self.assertEqual(sandrune_tui.code_mode_recipes({"recipes": "nope"}), [])
        self.assertEqual(sandrune_tui.code_mode_recipes({"recipes": [{"title": "x"}, {"title": "y", "code": "1"}]}), [{"title": "y", "code": "1"}])

    def test_code_mode_overlay_renders_at_every_size(self) -> None:
        if not sandrune_tui.HAS_CURSES:
            self.skipTest("curses not available")
        cm = sandrune_tui.CodeModeState(open=True)
        cm.manifest = {
            "version": "1", "sdk_spec": "sr.status()", "capabilities": [{"name": "status"}, {"name": "models"}, {"name": "recommend"}],
            "recipes": [{"id": f"r{i}", "title": f"Recipe number {i} with a rather long title", "code": "print(1)"} for i in range(1, 6)],
        }
        cm.selected = 1
        cm.result_lines = ["[OK] Best model for coding @ 32k | 43 ms | 2 call(s)", "  sr.status: ok (3 ms)", "  Gemma4-26B-A4B IQ4_XS ~40 t/s"]
        with mock.patch.object(sandrune_tui.curses, "color_pair", return_value=0):
            for h, w in ((12, 40), (18, 60), (24, 80), (40, 120)):
                with self.subTest(size=f"{w}x{h}"):
                    win = _FakeCursesWindow(h, w)
                    sandrune_tui.draw_code_mode_overlay(win, cm)
                    self.assertEqual(win.oob_violations, 0)
                    self.assertEqual(win.bottom_right_violations, 0)
                    text = win.text()
                    self.assertIn("Code Mode", text)
                    self.assertIn("SDK v1 | 3 capabilities", text)
                    self.assertIn("> 2 Recipe number 2", text, "selected recipe must be highlighted")
                    self.assertIn("[OK] Best model for coding", text)
                    if w >= 80:
                        self.assertIn("sr.status: ok (3 ms)", text)
                        self.assertIn("Read-only recipes (1-9 or Enter runs)", text)
            missing = sandrune_tui.CodeModeState(open=True, error="Code Mode unavailable (RuntimeError: nope)")
            win = _FakeCursesWindow(12, 40)
            sandrune_tui.draw_code_mode_overlay(win, missing)
            self.assertEqual(win.oob_violations + win.bottom_right_violations, 0)
            self.assertIn("Code Mode unavailable", win.text())
            tiny = _FakeCursesWindow(6, 20)
            sandrune_tui.draw_code_mode_overlay(tiny, cm)
            self.assertEqual(tiny.oob_violations + tiny.bottom_right_violations, 0)

    def test_code_mode_dashboard_renders_with_recommend_line(self) -> None:
        if not sandrune_tui.HAS_CURSES:
            self.skipTest("curses not available")
        snap = self._sample_snapshot()
        with mock.patch.object(sandrune_tui.curses, "color_pair", return_value=0):
            for h, w in ((14, 50), (18, 60), (24, 80), (28, 96), (40, 120)):
                with self.subTest(size=f"{w}x{h}"):
                    win = _FakeCursesWindow(h, w)
                    sandrune_tui.draw_dashboard(win, snap, 0, 0, "ok", view="overview")
                    self.assertEqual(win.oob_violations, 0)
                    self.assertEqual(win.bottom_right_violations, 0)
                    self.assertIn("Rec: ", win.text())
                    self.assertIn("[c] code", win.text())

    def test_code_mode_interactive_keybindings(self) -> None:
        if not sandrune_tui.HAS_CURSES:
            self.skipTest("curses not available")
        fake = _FakeCodeMode()
        snap = self._sample_snapshot()
        keys = [
            ord("c"), ord("j"), sandrune_tui.curses.KEY_DOWN, 10, ord("k"), sandrune_tui.curses.KEY_UP, ord("1"), ord("2"),
            27, ord("c"), ord("q"), ord("c"), ord("Q"),
        ]
        win = _FakeCursesWindow(24, 80, keys=keys)
        with (
            mock.patch.dict(sys.modules, {"code_mode": fake}),
            mock.patch.object(sandrune_tui, "init_colors"),
            mock.patch.object(sandrune_tui, "collect_snapshot", return_value=snap),
            mock.patch.object(sandrune_tui.curses, "curs_set"),
            mock.patch.object(sandrune_tui.curses, "color_pair", return_value=0),
        ):
            sandrune_tui.run_tui(win, models_dir=None, interval=60.0)
        self.assertEqual(win.oob_violations, 0)
        self.assertEqual(win.bottom_right_violations, 0)
        # j/Dn select recipe 2 (Enter runs it), k/Up return to the top, digits run by index;
        # Esc, q and Q (and c) only close the overlay instead of quitting the TUI.
        self.assertEqual([c["code"] for c in fake.exec_calls], ["sr.models()", "sr.recommend(task='coding', ctx=32768)", "sr.models()"])
        self.assertTrue(all(c["timeout_s"] == 10.0 for c in fake.exec_calls))
        history = win.history_text()
        self.assertTrue(any("[OK] Audit local models vs VRAM" in w[2] for w in win.history))
        self.assertTrue(any("[OK] Best model for coding @ 32k" in w[2] for w in win.history))
        self.assertIn("SDK v1 | 3 capabilities | 2 recipe(s)", history)
        self.assertIn("  ran sr.models()", history)

        with (
            mock.patch.dict(sys.modules, {"code_mode": None}),
            mock.patch.object(sandrune_tui, "_code_mode_search_dirs", return_value=[]),
            mock.patch.object(sandrune_tui, "init_colors"),
            mock.patch.object(sandrune_tui, "collect_snapshot", return_value=snap),
            mock.patch.object(sandrune_tui.curses, "curs_set"),
            mock.patch.object(sandrune_tui.curses, "color_pair", return_value=0),
        ):
            win = _FakeCursesWindow(24, 80, keys=[ord("c"), ord("1"), ord("q"), ord("q")])
            sandrune_tui.run_tui(win, models_dir=None, interval=60.0)
        self.assertEqual(win.oob_violations + win.bottom_right_violations, 0)
        self.assertTrue(any("Code Mode unavailable" in w[2] for w in win.history))

    def test_v081_security_hardening_regressions(self) -> None:
        # 1. create_ui_server refuses non-loopback bind hosts
        with tempfile.TemporaryDirectory() as td:
            prefix = str(Path(td) / "ui")
            ui_server.ui_install(prefix=prefix)
            for bad_host in ("0.0.0.0", "::", "192.168.1.5", "example.com"):
                with self.assertRaises(ValueError):
                    ui_server.create_ui_server(host=bad_host, port=0, prefix=prefix, allow_ephemeral_port=True)

            # 2. _read_regular_file_nofollow honors max_bytes cap
            big = Path(td) / "big.bin"
            big.write_bytes(b"A" * 4096)
            self.assertEqual(len(ui_server._read_regular_file_nofollow(big, max_bytes=128)), 128)

        # 3. _quote_display_path preserves ~/ expansion while quoting special chars
        self.assertEqual(ui_server._quote_display_path("~/models/my model.gguf"), "~/'models/my model.gguf'")
        self.assertEqual(ui_server._quote_display_path("~/models/a.gguf"), "~/models/a.gguf")
        self.assertEqual(ui_server._quote_display_path("~"), "~")

        # 4. _is_loopback_peer accepts loopback (IPv4/IPv6/mapped) and rejects LAN IPs
        self.assertTrue(ui_server._is_loopback_peer("127.0.0.1"))
        self.assertTrue(ui_server._is_loopback_peer("::1"))
        self.assertTrue(ui_server._is_loopback_peer("::ffff:127.0.0.1"))
        self.assertFalse(ui_server._is_loopback_peer("192.168.1.50"))
        self.assertFalse(ui_server._is_loopback_peer("10.0.0.5"))

        # 5. index.html shq() quotes shell metacharacters (;, |, &, (), !, etc.)
        html = INDEX_PATH.read_text(encoding="utf-8")
        m = re.search(r"function shq\(s\)\{[^}]+\}", html)
        self.assertIsNotNone(m)
        if shutil.which("node"):
            probe = (
                m.group(0)
                + "; console.log(JSON.stringify(["
                + "shq('/tmp/x;id.gguf'), shq('a|b'), shq('a&b'), shq('a!b'), shq(''), shq('/safe/model_1.gguf')"
                + "]));"
            )
            out = subprocess.check_output(["node", "-e", probe], text=True).strip()
            vals = json.loads(out)
            self.assertEqual(vals[0], "'/tmp/x;id.gguf'")
            self.assertEqual(vals[1], "'a|b'")
            self.assertEqual(vals[2], "'a&b'")
            self.assertEqual(vals[3], "'a!b'")
            self.assertEqual(vals[4], "''")
            self.assertEqual(vals[5], "/safe/model_1.gguf")

        # 6. TUI ChatStream rejects NaN JSON constants and catches RecursionError cleanly
        cs_nan = sandrune_tui.ChatStream()
        fake_resp = mock.Mock()
        fake_resp.status = 200
        fake_resp.readline = mock.Mock(side_effect=[b'data: {"x": NaN}\n', b"data: [DONE]\n"])
        fake_resp.__enter__ = mock.Mock(return_value=fake_resp)
        fake_resp.__exit__ = mock.Mock(return_value=False)
        fake_conn = mock.Mock()
        fake_conn.getresponse.return_value = fake_resp
        with mock.patch.object(sandrune_tui.http.client, "HTTPConnection", return_value=fake_conn):
            cs_nan.request("hello")
        self.assertFalse(cs_nan.busy)
        self.assertIn("non-finite", cs_nan.error)

        cs_rec = sandrune_tui.ChatStream()
        fake_resp2 = mock.Mock()
        fake_resp2.status = 200
        fake_resp2.readline = mock.Mock(side_effect=[b'data: {"x": 1}\n', b"data: [DONE]\n"])
        fake_resp2.__enter__ = mock.Mock(return_value=fake_resp2)
        fake_resp2.__exit__ = mock.Mock(return_value=False)
        fake_conn2 = mock.Mock()
        fake_conn2.getresponse.return_value = fake_resp2
        with (
            mock.patch.object(sandrune_tui.http.client, "HTTPConnection", return_value=fake_conn2),
            mock.patch.object(sandrune_tui.json, "loads", side_effect=RecursionError("maximum recursion depth exceeded")),
        ):
            cs_rec.request("hello")
        self.assertFalse(cs_rec.busy)
        self.assertIn("recursion", cs_rec.error)

        # 7. TUI ChatStream malformed or non-loopback SANDRUNE_SERVER_URL never wedges busy=True
        for bad_url in ("http://127.0.0.1:99999", "http://127.0.0.1:abc", "http://[::1", "http://192.168.1.5:8080"):
            cs_bad = sandrune_tui.ChatStream(busy=True)
            with mock.patch.dict(os.environ, {"SANDRUNE_SERVER_URL": bad_url}):
                cs_bad.request("hello")
            self.assertFalse(cs_bad.busy, f"busy wedged for {bad_url!r}")
            self.assertTrue(cs_bad.error, f"missing error for {bad_url!r}")


if __name__ == "__main__":
    unittest.main()
