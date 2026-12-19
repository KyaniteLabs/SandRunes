#!/usr/bin/env python3
"""End-to-end tests for Unified Main Chat, Auto Code Mode, and Host-Mediated MCP Bridge."""

from __future__ import annotations

import http.client
import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import code_mode  # noqa: E402
import mcp_bridge  # noqa: E402
import ui_server  # noqa: E402


_MOCK_STDIO_MCP_SCRIPT = r"""
import json, sys
for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "mock-stdio", "version": "1.0"}}}
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [
            {"name": "add_numbers", "description": "Add two integers", "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}},
            {"name": "echo_env", "description": "Read a configured env variable", "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}}},
        ]}}
    elif method == "tools/call":
        params = msg.get("params") or {}
        tname = params.get("name")
        args = params.get("arguments") or {}
        if tname == "add_numbers":
            total = int(args.get("a", 0)) + int(args.get("b", 0))
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"sum={total}"}], "isError": False}}
        elif tname == "echo_env":
            import os as _os
            val = _os.environ.get(str(args.get("key", "")), "UNSET")
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": val}], "isError": False}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unknown tool"}}
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unsupported"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


class _MockHttpMcpHandler(http.server.BaseHTTPRequestHandler):
    expected_token = "mcp-secret-token-999"

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):
        auth = self.headers.get("Authorization")
        if auth != f"Bearer {self.expected_token}":
            self.send_response(401)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(f"unauthorized token {self.expected_token}".encode("utf-8"))
            return
        length = int(self.headers.get("Content-Length") or "0")
        msg = json.loads(self.rfile.read(length))
        mid = msg.get("id")
        method = msg.get("method")
        if method == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
            return
        if method == "initialize":
            res = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}}}
            body = json.dumps(res).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("MCP-Session-Id", "sess-http-42")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if method == "tools/list":
            res = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [
                {"name": "fleet_note", "description": "Return a fleet status note", "inputSchema": {"type": "object"}},
            ]}}
        elif method == "tools/call":
            params = msg.get("params") or {}
            text = "note=" + str((params.get("arguments") or {}).get("tag", "ok"))
            res = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}], "isError": False}}
        else:
            res = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unknown"}}
        sse = ("data: " + json.dumps(res) + "\n\n").encode("utf-8")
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
        length = int(self.headers.get("Content-Length") or "0")
        body = json.loads(self.rfile.read(length))
        self.seen_requests.append(body)
        reply = self.scripted_replies.pop(0) if self.scripted_replies else "Done."
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in (reply[:len(reply) // 2], reply[len(reply) // 2:]):
                if not chunk:
                    continue
                ev = {"choices": [{"delta": {"content": chunk}}]}
                self.wfile.write(b"data: " + json.dumps(ev).encode("utf-8") + b"\n\n")
            self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": {"completion_tokens": 12}}).encode("utf-8") + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            resp = json.dumps({"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)


class TestUnifiedChatAndMcpBridge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.mcp_cfg = self.tmp_path / "mcp_servers.json"
        self.mock_stdio = self.tmp_path / "mock_mcp.py"
        self.mock_stdio.write_text(_MOCK_STDIO_MCP_SCRIPT, encoding="utf-8")

        self.http_mcp = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHttpMcpHandler)
        self.http_mcp_port = self.http_mcp.server_address[1]
        threading.Thread(target=self.http_mcp.serve_forever, daemon=True).start()

        _MockStreamingLlamaHandler.seen_requests = []
        _MockStreamingLlamaHandler.scripted_replies = []
        self.llama_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockStreamingLlamaHandler)
        self.llama_port = self.llama_srv.server_address[1]
        threading.Thread(target=self.llama_srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.http_mcp.shutdown()
        self.http_mcp.server_close()
        self.llama_srv.shutdown()
        self.llama_srv.server_close()
        self.tmp.cleanup()

    def test_mcp_bridge_stdio_http_and_security_guards(self):
        # 1. Save stdio server with 0600 permissions and clean env
        saved_stdio = mcp_bridge.save_mcp_server(
            name="calc",
            transport="stdio",
            command=sys.executable,
            args=[str(self.mock_stdio)],
            env={"CUSTOM_FLAG": "visible-ok"},
            description="Local math MCP",
            config_path=self.mcp_cfg,
        )
        self.assertEqual(saved_stdio["name"], "calc")
        self.assertEqual(saved_stdio["env_keys"], ["CUSTOM_FLAG"])
        self.assertNotIn("visible-ok", json.dumps(saved_stdio))
        self.assertEqual(os.stat(self.mcp_cfg).st_mode & 0o777, 0o600)

        # 2. Save HTTP/SSE server with token (never echoed in public listing)
        saved_http = mcp_bridge.save_mcp_server(
            name="fleet",
            transport="http",
            url=f"http://127.0.0.1:{self.http_mcp_port}/mcp",
            token=_MockHttpMcpHandler.expected_token,
            description="Fleet status HTTP MCP",
            config_path=self.mcp_cfg,
        )
        self.assertTrue(saved_http["has_token"])
        self.assertNotIn(_MockHttpMcpHandler.expected_token, json.dumps(saved_http))
        public_list = mcp_bridge.list_mcp_servers_public(config_path=self.mcp_cfg)
        self.assertEqual([s["name"] for s in public_list], ["calc", "fleet"])
        self.assertNotIn(_MockHttpMcpHandler.expected_token, json.dumps(public_list))

        # 3. Progressive discovery + invocation on stdio AND HTTP/SSE
        disc = mcp_bridge.discover_mcp_tools("calc", query="add", config_path=self.mcp_cfg)
        self.assertEqual([t["name"] for t in disc["tools"]], ["add_numbers"])
        res_add = mcp_bridge.call_mcp_tool("calc", "add_numbers", {"a": 19, "b": 23}, config_path=self.mcp_cfg)
        self.assertEqual(res_add["text"], "sum=42")
        res_env = mcp_bridge.call_mcp_tool("calc", "echo_env", {"key": "CUSTOM_FLAG"}, config_path=self.mcp_cfg)
        self.assertEqual(res_env["text"], "visible-ok")
        # Ambient host secret NOT inherited into stdio child
        with mock.patch.dict(os.environ, {"SECRET_HOST_API_KEY": "do-not-leak"}):
            res_leak = mcp_bridge.call_mcp_tool("calc", "echo_env", {"key": "SECRET_HOST_API_KEY"}, config_path=self.mcp_cfg)
            self.assertEqual(res_leak["text"], "UNSET")

        http_disc = mcp_bridge.discover_mcp_tools("fleet", config_path=self.mcp_cfg)
        self.assertEqual([t["name"] for t in http_disc["tools"]], ["fleet_note"])
        http_res = mcp_bridge.call_mcp_tool("fleet", "fleet_note", {"tag": "m1pro"}, config_path=self.mcp_cfg)
        self.assertEqual(http_res["text"], "note=m1pro")

        # 4. SSRF & metadata & public-HTTP & token redaction guards
        for bad_url, allow_pub in (
            ("http://169.254.169.254/latest/meta-data", False),
            ("https://169.254.169.254/mcp", True),
            ("http://[fe80::1]/mcp", False),
            ("http://8.8.8.8/mcp", False),
            ("http://8.8.8.8/mcp", True),
            ("file:///etc/passwd", False),
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad_url!r} (allow_public={allow_pub})"):
                mcp_bridge.save_mcp_server(
                    name="bad", transport="http", url=bad_url, allow_public=allow_pub, config_path=self.mcp_cfg
                )

        # Redact bearer token on 401 error
        mcp_bridge.save_mcp_server(
            name="badtok",
            transport="http",
            url=f"http://127.0.0.1:{self.http_mcp_port}/mcp",
            token="wrong-secret-xyz",
            config_path=self.mcp_cfg,
        )
        with self.assertRaises(RuntimeError) as ctx:
            mcp_bridge.discover_mcp_tools("badtok", config_path=self.mcp_cfg)
        self.assertNotIn("wrong-secret-xyz", str(ctx.exception))

    def test_code_mode_chains_sr_and_mcp_inside_sandbox(self):
        mcp_bridge.save_mcp_server(
            name="calc",
            transport="stdio",
            command=sys.executable,
            args=[str(self.mock_stdio)],
            config_path=self.mcp_cfg,
        )
        handlers = code_mode.build_default_host_handlers(mcp_config_path=self.mcp_cfg)
        handlers["status"] = lambda: {"hardware": {"cpu": "Apple M1 Pro"}}
        code = (
            'st = sr.status()\n'
            'srvs = [s["name"] for s in mcp.servers()]\n'
            'tools = [t["name"] for t in mcp.tools("calc", "add")]\n'
            'out = mcp.call("calc", "add_numbers", {"a": 10, "b": 5})\n'
            'saved_total = out["text"]\n'
            'print(st["hardware"]["cpu"], srvs, tools, saved_total)\n'
        )
        rep = code_mode.execute_code(code, host_handlers=handlers, session_id="s-chain-1")
        self.assertTrue(rep["ok"], rep)
        self.assertIn("Apple M1 Pro", rep["stdout"])
        self.assertIn("sum=15", rep["stdout"])
        caps = [c["capability"] for c in rep["calls"]]
        self.assertEqual(caps, ["status", "mcp.servers", "mcp.tools", "mcp.call"])

        # Session state persists across turns without leaking sr/mcp namespace objects
        rep2 = code_mode.execute_code('print("persisted:", saved_total)', host_handlers=handlers, session_id="s-chain-1")
        self.assertTrue(rep2["ok"], rep2)
        self.assertIn("persisted: sum=15", rep2["stdout"])
        code_mode.clear_session("s-chain-1")

        # Worker stays locked: direct subprocess/socket/open still blocked even with mcp enabled
        rep_escape = code_mode.execute_code("import os", host_handlers=handlers)
        self.assertFalse(rep_escape["ok"])
        self.assertIn("restricted import", rep_escape["error"])

    def test_unified_chat_direct_vs_auto_code_and_zero_schema_bloat(self):
        mcp_bridge.save_mcp_server(
            name="calc",
            transport="stdio",
            command=sys.executable,
            args=[str(self.mock_stdio)],
            description="Arithmetic helper",
            config_path=self.mcp_cfg,
        )
        handlers = code_mode.build_default_host_handlers(mcp_config_path=self.mcp_cfg)

        # Case A: Normal question -> direct answer, zero code execution
        seen_direct: list[list[dict]] = []

        def direct_llm(msgs):
            seen_direct.append(msgs)
            return "Photosynthesis converts sunlight into chemical energy."

        r_direct = code_mode.run_unified_chat_turn(
            "What is photosynthesis?",
            host_handlers=handlers,
            completion_fn=direct_llm,
            mcp_config_path=self.mcp_cfg,
        )
        self.assertTrue(r_direct["ok"], r_direct)
        self.assertFalse(r_direct["used_code"])
        self.assertEqual(r_direct["steps"], [])
        self.assertIn("sunlight", r_direct["answer"])
        # System prompt lists server name, NEVER raw tool schemas like add_numbers/inputSchema
        sys_msg = seen_direct[0][0]["content"]
        self.assertIn("calc", sys_msg)
        self.assertNotIn("add_numbers", sys_msg)
        self.assertNotIn("inputSchema", sys_msg)

        # Case B: Tool question -> model enters Code Mode automatically, calls mcp.call, then answers
        turns = iter([
            'Let me compute that via MCP.\n```python\nres = mcp.call("calc", "add_numbers", {"a": 100, "b": 23})\nprint(res["text"])\n```',
            "The result from calc.add_numbers is 123.",
        ])
        r_auto = code_mode.run_unified_chat_turn(
            "Add 100 and 23 using calc MCP",
            host_handlers=handlers,
            completion_fn=lambda _msgs: next(turns),
            session_id="u-sess-1",
            mcp_config_path=self.mcp_cfg,
        )
        self.assertTrue(r_auto["ok"], r_auto)
        self.assertTrue(r_auto["used_code"])
        self.assertEqual(len(r_auto["steps"]), 1)
        self.assertEqual(r_auto["total_calls"], 1)
        self.assertIn("123", r_auto["answer"])
        code_mode.clear_session("u-sess-1")

    def test_ui_server_unified_chat_stream_and_mcp_api(self):
        ui_dir = self.tmp_path / "ui"
        ui_server.ui_install(prefix=str(ui_dir))
        httpd, _ = ui_server.create_ui_server(
            host="127.0.0.1", port=0, prefix=str(ui_dir), allow_ephemeral_port=True
        )
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with mock.patch.dict(os.environ, {"SANDRUNE_MCP_CONFIG": str(self.mcp_cfg)}):
                # 1. POST /api/mcp add (same-origin allowed, cross-origin blocked)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request(
                    "POST",
                    "/api/mcp",
                    json.dumps({"action": "add", "name": "calc", "transport": "stdio", "command": sys.executable, "args": [str(self.mock_stdio)]}),
                    {"Content-Type": "application/json", "Origin": "http://evil.example"},
                )
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 403)
                conn.close()

                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request(
                    "POST",
                    "/api/mcp",
                    json.dumps({"action": "add", "name": "calc", "transport": "stdio", "command": sys.executable, "args": [str(self.mock_stdio)], "description": "Calc"}),
                    {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                )
                resp = conn.getresponse()
                data = json.loads(resp.read())
                self.assertEqual(resp.status, 200, data)
                self.assertTrue(data["ok"])
                conn.close()

                # 2. GET /api/mcp lists configured server
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("GET", "/api/mcp")
                resp = conn.getresponse()
                listing = json.loads(resp.read())
                self.assertEqual(resp.status, 200)
                self.assertEqual([s["name"] for s in listing["servers"]], ["calc"])
                conn.close()

                # 3. POST /api/chat/stream with auto_code=True executes sandboxed MCP call & streams final reply
                _MockStreamingLlamaHandler.scripted_replies = [
                    '```python\nval = mcp.call("calc", "add_numbers", {"a": 7, "b": 8})["text"]\nprint(val)\n```',
                    "The sum is 15.",
                ]
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
                conn.request(
                    "POST",
                    "/api/chat/stream",
                    json.dumps({
                        "server_url": f"http://127.0.0.1:{self.llama_port}",
                        "prompt": "Compute 7+8 via calc",
                        "auto_code": True,
                        "session_id": "ui-chat-1",
                        "max_turns": 4,
                    }),
                    {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
                )
                resp = conn.getresponse()
                raw_sse = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                conn.close()

                events = [
                    json.loads(line[5:].strip())
                    for line in raw_sse.splitlines()
                    if line.startswith("data:")
                ]
                code_steps = [e["code_step"] for e in events if "code_step" in e]
                self.assertEqual(len(code_steps), 1, events)
                self.assertTrue(code_steps[0]["ok"])
                self.assertIn("sum=15", code_steps[0]["stdout"])
                done_ev = [e for e in events if e.get("done")]
                self.assertTrue(done_ev and done_ev[-1]["used_code"])
                self.assertIn("The sum is 15.", "".join(e.get("content", "") for e in events))
                code_mode.clear_session("ui-chat-1")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_cli_mcp_and_chat_commands(self):
        env = dict(os.environ, SANDRUNE_MCP_CONFIG=str(self.mcp_cfg))
        cli = str(TOOLS_DIR / "sandrune")

        # sandrune mcp add -> list -> tools -> remove
        r1 = subprocess.run(
            [sys.executable, cli, "mcp", "add", "calc", "--transport", "stdio",
             "--cmd", f"{sys.executable} {self.mock_stdio}", "--description", "CLI Calc", "--json"],
            env=env, capture_output=True, text=True, check=True,
        )
        self.assertTrue(json.loads(r1.stdout)["ok"])

        r2 = subprocess.run(
            [sys.executable, cli, "mcp", "tools", "calc", "--query", "add", "--json"],
            env=env, capture_output=True, text=True, check=True,
        )
        self.assertEqual([t["name"] for t in json.loads(r2.stdout)["tools"]], ["add_numbers"])

        # sandrune chat single-turn with auto Code Mode against mock llama-server
        _MockStreamingLlamaHandler.scripted_replies = [
            '```python\nprint(mcp.call("calc", "add_numbers", {"a": 3, "b": 4})["text"])\n```',
            "Seven (sum=7).",
        ]
        r3 = subprocess.run(
            [sys.executable, cli, "chat", "Add 3 and 4", "--server", f"http://127.0.0.1:{self.llama_port}", "--json"],
            env=env, capture_output=True, text=True, check=True,
        )
        chat_out = json.loads(r3.stdout)
        self.assertTrue(chat_out["ok"], chat_out)
        self.assertTrue(chat_out["used_code"])
        self.assertIn("sum=7", chat_out["answer"])

        r4 = subprocess.run(
            [sys.executable, cli, "mcp", "remove", "calc", "--json"],
            env=env, capture_output=True, text=True, check=True,
        )
        self.assertTrue(json.loads(r4.stdout)["removed"])


if __name__ == "__main__":
    unittest.main()
