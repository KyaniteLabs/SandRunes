#!/usr/bin/env python3
"""End-to-end tests for Unified Main Chat, Auto Code Mode, and Host-Mediated MCP Bridge."""

from __future__ import annotations

import http.server
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import code_mode  # noqa: E402
import mcp_bridge  # noqa: E402
import ui_server  # noqa: E402

_MOCK_STDIO_MCP_SCRIPT = r"""
import json, os, sys
for raw in sys.stdin:
    if not raw.strip(): continue
    msg = json.loads(raw); mid, method = msg.get("id"), msg.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "mock-stdio", "version": "1.0"}}}
    elif method == "notifications/initialized": continue
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [
            {"name": "add_numbers", "description": "Add two integers", "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}},
            {"name": "echo_env", "description": "Read a configured env variable", "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}}},
        ]}}
    elif method == "tools/call":
        p = msg.get("params") or {}; args = p.get("arguments") or {}
        if p.get("name") == "add_numbers":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"sum={int(args.get('a',0))+int(args.get('b',0))}"}], "isError": False}}
        elif p.get("name") == "echo_env":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": os.environ.get(str(args.get("key","")), "UNSET")}], "isError": False}}
        else: resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unknown tool"}}
    else: resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unsupported"}}
    sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
"""


class _MockHttpMcpHandler(http.server.BaseHTTPRequestHandler):
    expected_token = "mcp-secret-token-999"

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):
        if self.headers.get("Authorization") != f"Bearer {self.expected_token}":
            self.send_response(401)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(f"unauthorized token {self.expected_token}".encode())
            return
        msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or "0")))
        mid, method = msg.get("id"), msg.get("method")
        if method == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
            return
        if method == "initialize":
            body = json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("MCP-Session-Id", "sess-http-42")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if method == "tools/list":
            res = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "fleet_note", "description": "Return a fleet status note", "inputSchema": {"type": "object"}}]}}
        elif method == "tools/call":
            res = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "note=" + str(((msg.get("params") or {}).get("arguments") or {}).get("tag", "ok"))}], "isError": False}}
        else:
            res = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unknown"}}
        sse = ("data: " + json.dumps(res) + "\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(sse)))
        self.end_headers()
        self.wfile.write(sse)


class _MockStreamingLlamaHandler(http.server.BaseHTTPRequestHandler):
    seen_requests: list[dict] = []
    scripted_replies: list[str] = []

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or "0")))
        self.seen_requests.append(body)
        reply = self.scripted_replies.pop(0) if self.scripted_replies else "Done."
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            mid = len(reply) // 2
            for ch in (reply[:mid], reply[mid:]):
                if ch:
                    self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": ch}}]}).encode() + b"\n\n")
            self.wfile.write(b'data: {"choices": [], "usage": {"completion_tokens": 12}}\n\ndata: [DONE]\n\n')
            self.wfile.flush()
            return
        resp = json.dumps({"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)


class TestUnifiedChatAndMcpBridge(unittest.TestCase):
    def setUp(self):
        env_patch = {} if sys.platform == "linux" else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"}
        p = mock.patch.dict(os.environ, env_patch)
        p.start()
        self.addCleanup(p.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.mcp_cfg = self.tmp_path / "mcp_servers.json"
        self.mock_stdio = self.tmp_path / "mock_mcp.py"
        self.mock_stdio.write_text(_MOCK_STDIO_MCP_SCRIPT, encoding="utf-8")
        self.addCleanup(mcp_bridge.close_stdio_sessions)
        self.http_mcp = _ts.EphemeralHTTPTestServer(_MockHttpMcpHandler)
        self.http_mcp.__enter__()
        self.addCleanup(self.http_mcp.__exit__, None, None, None)
        _MockStreamingLlamaHandler.seen_requests, _MockStreamingLlamaHandler.scripted_replies = [], []
        self.llama_srv = _ts.EphemeralHTTPTestServer(_MockStreamingLlamaHandler)
        self.llama_srv.__enter__()
        self.addCleanup(self.llama_srv.__exit__, None, None, None)

    def test_mcp_bridge_stdio_http_and_security_guards(self):
        tok = _MockHttpMcpHandler.expected_token
        s_stdio = mcp_bridge.save_mcp_server(name="calc", transport="stdio", command=sys.executable, args=[str(self.mock_stdio)], env={"CUSTOM_FLAG": "visible-ok"}, description="Local math MCP", config_path=self.mcp_cfg)
        self.assertTrue(s_stdio["name"] == "calc" and s_stdio["env_keys"] == ["CUSTOM_FLAG"] and "visible-ok" not in json.dumps(s_stdio) and (os.stat(self.mcp_cfg).st_mode & 0o777) == 0o600)
        s_http = mcp_bridge.save_mcp_server(name="fleet", transport="http", url=f"{self.http_mcp.base_url}/mcp", token=tok, description="Fleet status HTTP MCP", config_path=self.mcp_cfg)
        pub = mcp_bridge.list_mcp_servers_public(config_path=self.mcp_cfg)
        self.assertTrue(s_http["has_token"] and tok not in json.dumps(s_http) and [s["name"] for s in pub] == ["calc", "fleet"] and tok not in json.dumps(pub))
        self.assertEqual([t["name"] for t in mcp_bridge.discover_mcp_tools("calc", query="add", config_path=self.mcp_cfg)["tools"]], ["add_numbers"])
        self.assertEqual(mcp_bridge.call_mcp_tool("calc", "add_numbers", {"a": 19, "b": 23}, config_path=self.mcp_cfg)["text"], "sum=42")
        self.assertEqual(mcp_bridge.call_mcp_tool("calc", "echo_env", {"key": "CUSTOM_FLAG"}, config_path=self.mcp_cfg)["text"], "visible-ok")
        with mock.patch.dict(os.environ, {"SECRET_HOST_API_KEY": "do-not-leak"}):
            self.assertEqual(mcp_bridge.call_mcp_tool("calc", "echo_env", {"key": "SECRET_HOST_API_KEY"}, config_path=self.mcp_cfg)["text"], "UNSET")
        self.assertEqual([t["name"] for t in mcp_bridge.discover_mcp_tools("fleet", config_path=self.mcp_cfg)["tools"]], ["fleet_note"])
        self.assertEqual(mcp_bridge.call_mcp_tool("fleet", "fleet_note", {"tag": "m1pro"}, config_path=self.mcp_cfg)["text"], "note=m1pro")
        for url, ap in (
            ("http://169.254.169.254/latest/meta-data", False), ("https://169.254.169.254/mcp", True),
            ("https://[::ffff:169.254.169.254]/mcp", True), ("https://127.0.0.1/mcp", True),
            ("https://10.0.0.1/mcp", True), ("https://100.64.0.1/mcp", True), ("https://[fd00:ec2::254]/mcp", True),
            ("http://[fe80::1]/mcp", False), ("http://8.8.8.8/mcp", False), ("http://8.8.8.8/mcp", True),
            ("http://:@127.0.0.1/mcp", False), ("file:///etc/passwd", False),
        ):
            with self.assertRaises(ValueError, msg=f"{url} {ap}"):
                mcp_bridge.save_mcp_server(name="bad", transport="http", url=url, allow_public=ap, config_path=self.mcp_cfg)
        with mock.patch("socket.getaddrinfo", side_effect=OSError("NXDOMAIN")), self.assertRaises(ValueError):
            mcp_bridge.save_mcp_server(name="offline-tok", transport="http", url="http://offline-box.local:8080/mcp", token="secret-tok-1234", config_path=self.mcp_cfg)
        qs = mcp_bridge.save_mcp_server(name="qtest", transport="http", url=f"{self.http_mcp.base_url}/mcp?api_key=supersecret99", config_path=self.mcp_cfg)
        self.assertTrue("supersecret99" not in qs["url"] and qs.get("has_query"))
        mcp_bridge.remove_mcp_server("qtest", config_path=self.mcp_cfg)
        mcp_bridge.save_mcp_server(name="ro-calc", transport="stdio", command=sys.executable, args=[str(self.mock_stdio)], read_only=True, config_path=self.mcp_cfg)
        self.assertEqual(len(mcp_bridge.discover_mcp_tools("ro-calc", config_path=self.mcp_cfg)["tools"]), 2)
        with self.assertRaises(ValueError):
            mcp_bridge.call_mcp_tool("ro-calc", "add_numbers", {"a": 1, "b": 2}, config_path=self.mcp_cfg)
        mcp_bridge.remove_mcp_server("ro-calc", config_path=self.mcp_cfg)
        ccfg = self.tmp_path / "corrupt_mcp.json"
        ccfg.write_text("{broken json", encoding="utf-8")
        with self.assertRaises(ValueError):
            mcp_bridge.save_mcp_server(name="x", transport="http", url=f"{self.http_mcp.base_url}/mcp", config_path=ccfg)
        self.assertEqual(ccfg.read_text(encoding="utf-8"), "{broken json")
        mcp_bridge.save_mcp_server(name="badtok", transport="http", url=f"{self.http_mcp.base_url}/mcp", token="wrong-secret-xyz", config_path=self.mcp_cfg)
        with self.assertRaises(RuntimeError) as ctx:
            mcp_bridge.discover_mcp_tools("badtok", config_path=self.mcp_cfg)
        self.assertTrue("wrong-secret-xyz" not in str(ctx.exception) and ctx.exception.__cause__ is None)

    def test_code_mode_chains_and_unified_chat(self):
        mcp_bridge.save_mcp_server(name="calc", transport="stdio", command=sys.executable, args=[str(self.mock_stdio)], description="Arithmetic helper", config_path=self.mcp_cfg)
        denied = code_mode.execute_code("mcp.servers()", mcp_config_path=self.mcp_cfg)
        self.assertTrue(not denied["ok"] and "disabled capability: mcp.servers" in denied["error"])
        handlers = code_mode.build_default_host_handlers(allow_mcp=True, mcp_config_path=self.mcp_cfg)
        handlers["status"] = lambda: {"hardware": {"cpu": "Apple M1 Pro"}}
        rep = code_mode.execute_code('st=sr.status()\nsrvs=[s["name"] for s in mcp.servers()]\ntools=[t["name"] for t in mcp.tools("calc","add")]\nsaved_total=mcp.call("calc","add_numbers",{"a":10,"b":5})["text"]\nprint(st["hardware"]["cpu"],srvs,tools,saved_total)\n', host_handlers=handlers, allow_mcp=True, session_id="s-chain-1")
        self.assertTrue(rep["ok"] and "Apple M1 Pro" in rep["stdout"] and "sum=15" in rep["stdout"], rep)
        self.assertEqual([c["capability"] for c in rep["calls"]], ["status", "mcp.servers", "mcp.tools", "mcp.call"])
        rep2 = code_mode.execute_code('print("persisted:", saved_total)', host_handlers=handlers, allow_mcp=True, session_id="s-chain-1")
        self.assertTrue(rep2["ok"] and "persisted: sum=15" in rep2["stdout"], rep2)
        code_mode.clear_session("s-chain-1")
        obs = code_mode.format_observation({"stdout": "A" * 20000, "stderr": "", "error": None, "result": {"k": "B" * 10000}, "truncated": False})
        self.assertTrue(len(obs) <= 8192 + len("Observation\n") and json.loads(obs.split("\n", 1)[1])["truncated"])
        esc = code_mode.execute_code("import os", host_handlers=handlers, allow_mcp=True)
        self.assertTrue(not esc["ok"] and "restricted import" in esc["error"])

        seen: list[list[dict]] = []

        def direct_llm(msgs):
            seen.append(msgs)
            return "Here is a prime checker:\n```python\ndef is_prime(n):\n    return n > 1\n```"

        rd = code_mode.run_unified_chat_turn("Write a Python prime checker", host_handlers=handlers, completion_fn=direct_llm, allow_mcp=True, mcp_config_path=self.mcp_cfg)
        self.assertTrue(rd["ok"] and not rd["used_code"] and rd["steps"] == [] and "def is_prime" in rd["answer"])
        sm = seen[0][0]["content"]
        self.assertTrue("calc" in sm and "add_numbers" not in sm and "inputSchema" not in sm)
        turns = iter(['Let me compute that via MCP.\n```python\nprint(mcp.call("calc","add_numbers",{"a":100,"b":23})["text"])\n```', "The result from calc.add_numbers is 123."])
        ra = code_mode.run_unified_chat_turn("Add 100 and 23 using calc MCP", host_handlers=handlers, completion_fn=lambda _: next(turns), allow_mcp=True, session_id="u-sess-1", mcp_config_path=self.mcp_cfg)
        self.assertTrue(ra["ok"] and ra["used_code"] and len(ra["steps"]) == 1 and ra["total_calls"] == 1 and "123" in ra["answer"], ra)
        code_mode.clear_session("u-sess-1")

    def test_ui_server_cli_and_secret_redaction(self):
        ui_dir = self.tmp_path / "ui"
        ui_server.ui_install(prefix=str(ui_dir))
        httpd, _ = ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=str(ui_dir), allow_ephemeral_port=True)
        port = httpd.server_address[1]
        import threading
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        tok = _MockHttpMcpHandler.expected_token
        try:
            with mock.patch.dict(os.environ, {"SANDRUNE_MCP_CONFIG": str(self.mcp_cfg)}):
                self.assertEqual(_ts.http_json(port, "/api/mcp", method="POST", body={"action": "add", "name": "fleet", "transport": "http", "url": f"{self.http_mcp.base_url}/mcp"}, headers={"Origin": "http://evil.example"})[0], 403)
                st_s, err_s, _ = _ts.http_json(port, "/api/mcp", method="POST", body={"action": "add", "name": "evil", "transport": "stdio", "url": "http://127.0.0.1:1/x"}, headers={"Origin": f"http://127.0.0.1:{port}"})
                self.assertEqual((st_s, err_s["error"]), (403, "stdio_cli_only"))
                st_a, data_a, _ = _ts.http_json(port, "/api/mcp", method="POST", body={"action": "add", "name": "fleet", "transport": "http", "url": f"{self.http_mcp.base_url}/mcp", "token": tok, "description": "Fleet HTTP MCP"}, headers={"Origin": f"http://127.0.0.1:{port}"})
                self.assertTrue(st_a == 200 and data_a["ok"], data_a)
                st_l, listing, _ = _ts.http_json(port, "/api/mcp")
                self.assertTrue(st_l == 200 and [s["name"] for s in listing["servers"]] == ["fleet"] and tok not in json.dumps(listing))
                _MockStreamingLlamaHandler.scripted_replies = ['```python\nprint(mcp.call("fleet","fleet_note",{"tag":"ui15"})["text"])\n```', "The fleet note is note=ui15."]
                st_c, raw_sse, _ = _ts.http_json(port, "/api/chat/stream", method="POST", body={"server_url": self.llama_srv.base_url, "prompt": "Fetch fleet note ui15", "auto_code": True, "allow_mcp": True, "session_id": "ui-chat-1", "max_turns": 4}, headers={"Origin": f"http://127.0.0.1:{port}"}, timeout=15.0)
                evs = [json.loads(ln[5:].strip()) for ln in raw_sse.splitlines() if ln.startswith("data:")]
                steps = [e["code_step"] for e in evs if "code_step" in e]
                self.assertTrue(st_c == 200 and len(steps) == 1 and steps[0]["ok"] and "note=ui15" in steps[0]["stdout"] and any(e.get("done") and e["used_code"] for e in evs) and "note=ui15" in "".join(e.get("content", "") for e in evs))
                code_mode.clear_session("ui-chat-1")
                self.assertEqual(_ts.http_json(port, "/api/health", headers={"Host": f"127.0.0.1:{port + 1}"})[0], 403)
        finally:
            httpd.shutdown()
            httpd.server_close()
            t.join(timeout=3)

        env = {**os.environ, "SANDRUNE_MCP_CONFIG": str(self.mcp_cfg)}
        self.assertTrue(json.loads(_ts.run_cli(["mcp", "add", "calc", "--transport", "stdio", "--cmd", f"{sys.executable} {self.mock_stdio}", "--description", "CLI Calc", "--json"], env=env).stdout)["ok"])
        self.assertEqual([t["name"] for t in json.loads(_ts.run_cli(["mcp", "tools", "calc", "--query", "add", "--json"], env=env).stdout)["tools"]], ["add_numbers"])
        _MockStreamingLlamaHandler.scripted_replies = ['```python\nprint(mcp.call("calc","add_numbers",{"a":3,"b":4})["text"])\n```', "Seven (sum=7)."]
        co = json.loads(_ts.run_cli(["chat", "Add 3 and 4", "--server", self.llama_srv.base_url, "--json"], env=env).stdout)
        self.assertTrue(co["ok"] and co["used_code"] and "sum=7" in co["answer"], co)
        self.assertTrue(json.loads(_ts.run_cli(["mcp", "remove", "calc", "--json"], env=env).stdout)["removed"])

        raw = 'Authorization: Bearer tok_bearer_123 Basic dXNlcjpwYXNz X-Api-Key: xkey_999 https://example.local/mcp?token=qtok_777&api_key=qkey_888 {"api_key":"jkey_111","token":"jtok_222","msg":"cat k1 cat"}'
        red = mcp_bridge._redact_secrets(raw, ["k1", "secret_longer"])
        for leaked in ("tok_bearer_123", "dXNlcjpwYXNz", "xkey_999", "qtok_777", "qkey_888", "jkey_111", "jtok_222"):
            self.assertNotIn(leaked, red)
        self.assertTrue("cat [REDACTED] cat" in red and "[REDACTED]at" not in red)
        mcp_bridge.save_mcp_server(name="leaktest", transport="stdio", command=sys.executable, args=[str(self.mock_stdio)], description="Leak check", env={"API_KEY": "env_secret_42"}, config_path=self.mcp_cfg)
        with mock.patch.object(mcp_bridge, "_stdio_rpc_exchange", return_value={"content": [{"type": "text", "text": "Bearer b999 env_secret_42 ?token=qt999"}], "meta": {"api_key": "mk999", "note": "Basic c2VjcmV0"}}):
            dumped = json.dumps(mcp_bridge.call_mcp_tool("leaktest", "add_numbers", {}, config_path=self.mcp_cfg))
        for leaked in ("b999", "env_secret_42", "qt999", "mk999", "c2VjcmV0"):
            self.assertNotIn(leaked, dumped)


_POOL_MOCK_MCP_SCRIPT = r"""
import json
import os
import sys
import time

init_count = 0
pid = os.getpid()
for raw in sys.stdin:
    if not raw.strip():
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        init_count += 1
        resp = {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}},
        }
    elif method == "notifications/initialized":
        continue
    elif method == "tools/call":
        p = msg.get("params") or {}
        tname = p.get("name")
        args = p.get("arguments") or {}
        if tname == "info":
            text = json.dumps({"pid": pid, "init_count": init_count, "n": args.get("n", 0)})
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}]}}
        elif tname == "hang":
            time.sleep(float(args.get("sleep_s", 5.0)))
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "woke"}]}}
        elif tname == "leak_env_error":
            val = os.environ.get(str(args.get("key", "")), "")
            resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32000, "message": f"boom {val}"}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unknown tool"}}
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unsupported"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


class TestStdioSessionPool(unittest.TestCase):
    def setUp(self):
        mcp_bridge.close_stdio_sessions()
        self.addCleanup(mcp_bridge.close_stdio_sessions)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)
        self.mcp_cfg = self.tmp_path / "mcp_servers.json"
        self.script = self.tmp_path / "pool_mock_mcp.py"
        self.script.write_text(_POOL_MOCK_MCP_SCRIPT, encoding="utf-8")

    def _pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False

    def _call_info(self, name: str, n: int = 0, timeout_s: float = 5.0) -> dict:
        res = mcp_bridge.call_mcp_tool(name, "info", {"n": n}, timeout_s=timeout_s, config_path=self.mcp_cfg)
        return json.loads(res["text"])

    def test_reuse_20_calls_single_pid_and_init_once(self):
        mcp_bridge.save_mcp_server(name="pool-a", transport="stdio", command=sys.executable, args=[str(self.script)], config_path=self.mcp_cfg)
        infos = [self._call_info("pool-a", i) for i in range(20)]
        pids = {info["pid"] for info in infos}
        init_counts = {info["init_count"] for info in infos}
        self.assertEqual(len(pids), 1)
        self.assertEqual(init_counts, {1})

    def test_external_kill_auto_respawns_in_one_retry(self):
        mcp_bridge.save_mcp_server(name="pool-kill", transport="stdio", command=sys.executable, args=[str(self.script)], config_path=self.mcp_cfg)
        first = self._call_info("pool-kill", 1)
        os.kill(first["pid"], signal.SIGKILL)
        time.sleep(0.05)
        second = self._call_info("pool-kill", 2)
        self.assertFalse(self._pid_alive(first["pid"]))
        self.assertNotEqual(second["pid"], first["pid"])
        self.assertEqual(second["init_count"], 1)

        # Also exercise the _DeadSessionError retry path when the session was already acquired.
        third_pid = second["pid"]
        orig_acquire = mcp_bridge._STDIO_POOL.acquire
        killed_once = {"done": False}

        def kill_after_acquire(key, entry, child_env):
            sess, reused = orig_acquire(key, entry, child_env)
            if reused and not killed_once["done"]:
                killed_once["done"] = True
                os.kill(third_pid, signal.SIGKILL)
                sess._proc.wait(timeout=1.0)
            return sess, reused

        with mock.patch.object(mcp_bridge._STDIO_POOL, "acquire", side_effect=kill_after_acquire):
            respawned = self._call_info("pool-kill", 3)
        self.assertTrue(killed_once["done"])
        self.assertFalse(self._pid_alive(third_pid))
        self.assertNotEqual(respawned["pid"], third_pid)
        self.assertEqual(respawned["init_count"], 1)

    def test_hung_server_timeout_evicts_without_blocking_healthy(self):
        mcp_bridge.save_mcp_server(name="hung", transport="stdio", command=sys.executable, args=[str(self.script)], config_path=self.mcp_cfg)
        mcp_bridge.save_mcp_server(name="healthy", transport="stdio", command=sys.executable, args=[str(self.script)], config_path=self.mcp_cfg)
        hung_info = self._call_info("hung", 0)
        hung_err: list[BaseException] = []

        def run_hung():
            try:
                mcp_bridge.call_mcp_tool("hung", "hang", {"sleep_s": 5.0}, timeout_s=0.35, config_path=self.mcp_cfg)
            except BaseException as exc:  # noqa: silent-swallow
                hung_err.append(exc)

        t = threading.Thread(target=run_hung)
        t.start()
        time.sleep(0.08)
        t0 = time.monotonic()
        healthy_info = self._call_info("healthy", 1, timeout_s=2.0)
        healthy_elapsed = time.monotonic() - t0
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())
        self.assertLess(healthy_elapsed, 0.3)
        self.assertEqual(healthy_info["init_count"], 1)
        self.assertEqual(len(hung_err), 1)
        self.assertIsInstance(hung_err[0], TimeoutError)
        self.assertFalse(self._pid_alive(hung_info["pid"]))
        with mcp_bridge._STDIO_POOL._lock:
            pool_names = {k[0] for k in mcp_bridge._STDIO_POOL._sessions}
        self.assertNotIn("hung", pool_names)
        self.assertIn("healthy", pool_names)

    def test_lru_eviction_and_close_all_reap_pids(self):
        pids: list[int] = []
        for idx in range(17):
            name = f"srv-{idx:02d}"
            mcp_bridge.save_mcp_server(name=name, transport="stdio", command=sys.executable, args=[str(self.script)], env={"IDX": str(idx)}, config_path=self.mcp_cfg)
            pids.append(self._call_info(name, idx)["pid"])
        self.assertEqual(len(set(pids)), 17)
        self.assertFalse(self._pid_alive(pids[0]))
        self.assertEqual(len(mcp_bridge._STDIO_POOL._sessions), mcp_bridge.MCP_MAX_STDIO_SESSIONS)
        for pid in pids[1:]:
            self.assertTrue(self._pid_alive(pid))
        mcp_bridge.close_stdio_sessions()
        self.assertEqual(len(mcp_bridge._STDIO_POOL._sessions), 0)
        survivors = [pid for pid in pids if self._pid_alive(pid)]
        self.assertEqual(survivors, [])

    def test_error_messages_redact_env_secrets(self):
        secret = "super-secret-env-token-98765"
        mcp_bridge.save_mcp_server(name="sec-err", transport="stdio", command=sys.executable, args=[str(self.script)], env={"API_TOKEN": secret}, config_path=self.mcp_cfg)
        with self.assertRaises(RuntimeError) as ctx:
            mcp_bridge.call_mcp_tool("sec-err", "leak_env_error", {"key": "API_TOKEN"}, config_path=self.mcp_cfg)
        self.assertNotIn(secret, str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

    def test_stdio_bool_id_not_matched_as_int_one(self):
        sess = object.__new__(mcp_bridge._StdioSession)
        sess._queue = mcp_bridge.queue.Queue(maxsize=16)
        sess._name = "fake"
        sess._queue.put(({"jsonrpc": "2.0", "id": True, "result": {"bad": True}}, None))
        sess._queue.put(({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}, None))
        msg = sess._recv_for_id_locked(1, mcp_bridge.time.monotonic() + 2.0, [], dead_on_eof=False)
        self.assertEqual(msg["result"], {"ok": True})


if __name__ == "__main__":
    unittest.main()
