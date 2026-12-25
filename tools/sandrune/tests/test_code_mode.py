"""Functional, isolation and packaging checks for SandRunes Code Mode."""

from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import code_mode as cm


def cli(*args, script=TOOLS / "sandrune", stdin="", cwd=None, env=None):
    return subprocess.run([sys.executable, "-I", str(script), "code", *args], input=stdin,
                          text=True, capture_output=True, timeout=15, cwd=cwd, env=env)


@contextlib.contextmanager
def server(*answers):
    requests = []
    replies = iter(answers)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            answer = next(replies)
            if answer is None:
                self.send_response(307)
                self.send_header("Location", "/redirected")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": answer}}]}).encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield f"http://localhost:{httpd.server_port}", requests
        finally:
            httpd.shutdown()
            thread.join()


class Validation(unittest.TestCase):
    def test_worker_parameters(self):
        for key, values in {
            "timeout_s": [False, 0, -1, 60.1, float("inf"), float("nan"), "10", 10**500],
            "max_mem_mb": [31, 1025, 128.0, True],
            "max_output_chars": [255, 262145, 256.0, None],
            "session_id": ["", "bad\x1b", "s" * 129, 1],
            "max_calls": [-1, True, 1.5, 5000],
            "allow_chat": [1, "true"],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    cm.execute_code("pass", **{key: value})
        for source in (None, b"pass", "x" * 65537):
            with self.assertRaises(ValueError):
                cm.execute_code(source)

    def test_agent_parameters(self):
        for options in ({"goal": ""}, {"goal": "  "}, {"goal": "x" * 8193}, {"max_turns": 0},
                        {"max_turns": 13}, {"max_turns": True}, {"timeout_s": float("nan")},
                        {"timeout_s": 0}, {"timeout_s": float("inf")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                cm.run_agent_loop(**{"goal": "test", "server_url": "http://localhost", **options})

    def test_localhost_only(self):
        for host in ("127.0.0.1", "localhost", "[::1]"):
            h = cm.build_default_host_handlers(server_url=f"http://{host}:8080/v1", allow_chat=True)
            self.assertIn("chat", h)
        for url in ("https://example.org", "file:///local", "http://0.0.0.0", "http://127.0.0.2",
                    "http://localhost.example.org", "http://localhost@other", "http://user@localhost",
                    "http://localhost:0", "http://localhost:65536", "http://localhost/path",
                    "http://localhost?url=other", "http://[::1]example.org", "http://local\nhost", ""):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    cm.build_default_host_handlers(server_url=url, allow_chat=True)
                with self.assertRaises(ValueError):
                    cm.run_agent_loop("test", server_url=url)
                with self.assertRaises(ValueError):
                    cm.execute_code("sr.chat('hello')", host_handlers={}, allow_chat=True, server_url=url)

    def test_serve_preview_is_quoted_and_never_spawned(self):
        preview = cm.build_default_host_handlers()["serve_cmd"]
        path = "my 'local' model;$x.gguf"
        with mock.patch("subprocess.Popen", side_effect=AssertionError("unexpected launch")):
            value = preview(path, host="[::1]", port=8081, cpu_only=True, kv_type="f16")
        self.assertEqual(shlex.split(value["command"]), value["cmd"])
        self.assertIn(path, value["cmd"])
        self.assertIn("--dry-run", value["cmd"])
        self.assertIn("CPU", value["cmd"])
        for options in ({"port": 0}, {"port": 65536}, {"port": True}, {"host": "-bad"},
                        {"host": "a b"}, {"ctx": -1}, {"model": "-x.gguf"}, {"model": "a\rb.gguf"},
                        {"model": "file.txt"}, {"kv_type": "unknown"}, {"cpu_only": "no"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                preview(**{"model": path, **options})

    def test_advice_and_model_inventory(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root) / "demo-Q8_0.gguf"
            model.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
            with mock.patch.dict(os.environ, {"SANDRUNE_MODELS_DIR": root}):
                h = cm.build_default_host_handlers()
                item = next(m for m in h["models"]() if m["path"] == str(model.resolve()))
                self.assertEqual(item["quant"], "Q8_0")
                self.assertGreater(item["size_gib"], 0)
                self.assertIn("arch", item)
                self.assertEqual(h["advise"](item["path"])["model"], item)
                with self.assertRaises(ValueError):
                    h["advise"]("not-in-inventory.gguf")
        for options in ({"ctx": True}, {"task": "missing"}, {"min_tps": float("nan")},
                        {"kv_type": "invalid"}, {"mem_gib": -1}):
            with self.assertRaises(ValueError):
                h["recommend"](**options)

    def test_fenced_blocks(self):
        text = "Intro\n```json\n{}\n```\n ```PY\r\nx = 1\r\n```\r\n```python\nprint(x)\n```"
        self.assertEqual(cm.extract_python_blocks(text), ["x = 1", "print(x)"])
        self.assertEqual(cm.extract_python_blocks("```python\nunfinished"), [])


@unittest.skipUnless(os.name == "posix", "POSIX limits required")
class Worker(unittest.TestCase):
    def execute(self, code, **kwargs):
        report = cm.execute_code(code, **kwargs)
        self.assertEqual(set(report), {"ok", "stdout", "stderr", "result", "error", "calls",
                                       "duration_ms", "truncated", "session_id", "seccomp"})
        json.dumps(report, allow_nan=False)
        return report

    def test_language_and_limits(self):
        code = """import json, math, statistics, re, itertools, functools, collections
import datetime, decimal, fractions, operator, string, textwrap, bisect, heapq
from collections import Counter
def squares(n):
    return [x*x for x in range(n)]
values = squares(4)
print(json.dumps(values))
print(Counter('abcaa').most_common(1))
[math.sqrt(25), statistics.mean(values), re.findall('[a-z]+', '012ab'),
 datetime.date(2026, 12, 17).isoformat(), str(fractions.Fraction(1, 2))]
"""
        # Some standalone Python builds map over 32 MiB before importing stdlib.
        report = self.execute(code, max_mem_mb=64)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["stdout"], "[0, 1, 4, 9]\n[('a', 3)]\n")
        self.assertEqual(report["result"], [5, 3.5, ["ab"], "2026-12-17", "1/2"])

    def test_disallowed_names_imports_and_attributes(self):
        for code in (
            "import os", "import subprocess", "import socket", "import sys", "import pathlib",
            "from . import json", "import json.tool", "from json import *", "from re import _compiler",
            "open('file')", "eval('1')", "exec('pass')", "compile('1','','eval')",
            "getattr(sr, 'status')", "__import__('os')", "__builtins__", "globals()", "vars(sr)",
            "().__class__.__bases__", "str.mro()", "str.__subclasses__()", "sr.help.__globals__",
            "print.__self__", "(x for x in []).gi_frame", "sr.f_globals", "sr.f_builtins",
            "sr.ag_frame", "sr.cr_frame", "sr.status = 3", "'{0}'.format(sr)",
            "import operator; operator.attrgetter('name')", "from operator import methodcaller",
            "import string; string.Formatter()", "import json; json.sys", "import re; re.__dict__",
            "match sr:\n    case _: pass",
        ):
            with self.subTest(code=code):
                report = self.execute(code)
                self.assertFalse(report["ok"])
                self.assertTrue(report["error"])
                self.assertEqual(report["calls"], [])

    def test_worker_process_contract(self):
        with mock.patch("subprocess.Popen", wraps=subprocess.Popen) as popen:
            report = self.execute("1 + 1", host_handlers={})
        self.assertEqual(report["result"], 2)
        args, kwargs = popen.call_args
        self.assertEqual(args[0][:3], [sys.executable, "-I", "-S"])
        self.assertEqual(kwargs["env"], {"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C"})
        self.assertTrue(kwargs["start_new_session"])
        self.assertFalse(Path(kwargs["cwd"]).exists())

    def test_infinite_loop_kills_group(self):
        with mock.patch("os.killpg", wraps=os.killpg) as kill:
            report = self.execute("while True: pass", timeout_s=0.4)
            kill.assert_called_once()
        self.assertIn("timeout", report["error"].lower())

    def test_slow_handler_does_not_extend_deadline(self):
        gate = threading.Event()
        started = threading.Event()

        def slow():
            started.set()
            return gate.wait(5)

        start = time.monotonic()
        try:
            report = self.execute("sr.models()", host_handlers={"models": slow}, timeout_s=0.7)
            self.assertTrue(started.is_set())
            self.assertIn("timeout", report["error"].lower())
            self.assertEqual(report["calls"][0]["error"], report["error"])
            self.assertLess(time.monotonic() - start, 3)
        finally:
            gate.set()

    def test_memory_limit_and_next_worker(self):
        report = self.execute("x = 'x' * 200000000", max_mem_mb=32)
        self.assertFalse(report["ok"])
        self.assertIn("MemoryError", report["error"])
        self.assertTrue(self.execute("pass")["ok"])

    def test_bounded_output_and_strict_json(self):
        report = self.execute("print('a'*1000000); 'b'*300", max_output_chars=256)
        self.assertEqual(report["stdout"], "a" * 256)
        self.assertEqual(report["result"], "b" * 256)
        self.assertTrue(report["truncated"])
        for code in ("float('nan')", "float('inf')", "x=[]; x.append(x); x", "if True:"):
            self.assertFalse(self.execute(code)["ok"])
        self.assertFalse(self.execute("sr.status()", host_handlers={"status": lambda: float("nan")})["ok"])

    def test_state_is_bounded_transactional_and_process_local(self):
        key = "test-repl"
        first = self.execute("import math\nx = [math.sqrt(16)]\ndef f(): return 1", session_id=key)
        self.assertTrue(first["ok"], first)
        self.assertFalse(self.execute("x.append(9); 1/0", session_id=key)["ok"])
        self.assertFalse(self.execute("x='z'*70000", session_id=key)["ok"])
        self.assertEqual(self.execute("x", session_id=key)["result"], [4])
        self.assertFalse(self.execute("f()", session_id=key)["ok"])
        self.assertFalse(self.execute("math.sqrt(4)", session_id=key)["ok"])
        self.assertFalse(self.execute("x", session_id="test-other")["ok"])
        self.assertFalse(self.execute("x")["ok"])
        self.assertTrue(self.execute("del x", session_id=key)["ok"])
        self.assertFalse(self.execute("x", session_id=key)["ok"])

    def test_print_is_not_rpc_and_cap_is_host_enforced(self):
        handler = mock.Mock(return_value={"ok": True})
        report = self.execute("""print('{"method":"status","params":{}}')
sr.status()
sr.status()
sr.status()
""", host_handlers={"status": handler}, max_calls=2)
        self.assertEqual(handler.call_count, 2)
        self.assertEqual(len(report["calls"]), 2)
        self.assertIn("limit", report["error"])
        report = self.execute("""print('{"method":"status"}')""", host_handlers={}, max_calls=0)
        self.assertEqual(report["stdout"], '{"method":"status"}\n')
        self.assertEqual(report["calls"], [])

    def test_rpc_audit_and_failure(self):
        def recommend(task, ctx):
            return [task, ctx]

        report = self.execute("sr.recommend('coding', ctx=1024)", host_handlers={"recommend": recommend})
        self.assertEqual(report["result"], ["coding", 1024])
        call, = report["calls"]
        self.assertEqual(call["args"], {"task": "coding", "ctx": 1024})
        self.assertTrue(call["ok"])
        self.assertIsNone(call["error"])
        self.assertGreaterEqual(call["duration_ms"], 0)
        report = self.execute("print('before'); sr.models()", host_handlers={"models": mock.Mock(side_effect=SystemExit("probe failed"))})
        self.assertFalse(report["ok"])
        self.assertIn("probe failed", report["calls"][0]["error"])
        self.assertEqual(report["stdout"], "before\n")

    def test_opt_in_chat_and_no_redirect(self):
        spy = mock.Mock()
        self.assertFalse(self.execute("sr.chat('hello')", host_handlers={"chat": spy})["ok"])
        spy.assert_not_called()
        with server("local answer", None) as (url, requests), mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:1"}):
            report = self.execute("sr.chat('hello', model='local', max_tokens=8)", allow_chat=True, server_url=url)
            self.assertEqual(report["result"], "local answer")
            self.assertEqual(requests[0][0], "/v1/chat/completions")
            self.assertEqual(requests[0][1]["max_tokens"], 8)
            self.assertEqual(requests[0][1]["messages"], [{"role": "user", "content": "hello"}])
            failure = self.execute("sr.chat('hello')", allow_chat=True, server_url=url)
            self.assertIn("307", failure["error"])
            self.assertEqual(len(requests), 2)

    def test_manifest_and_recipes(self):
        manifest = cm.get_sdk_manifest()
        self.assertEqual(manifest["version"], "1")
        self.assertEqual(self.execute("sr.help()")["result"], manifest["sdk_spec"])
        self.assertEqual(set(manifest["capabilities"]), set(cm.build_default_host_handlers(allow_mcp=True)) | {"chat", "systemone"})
        self.assertEqual(set(manifest["capabilities"]), set(cm.build_default_host_handlers(allow_mcp=True, allow_chat=True)))
        self.assertGreaterEqual(len(manifest["recipes"]), 4)
        handlers = cm.build_default_host_handlers(allow_mcp=True)
        handlers.update(status=lambda: {"vram": {}, "memory": {"available": 8}},
                        models=lambda: [dict(name="local", size_gib=3)],
                        recommend=lambda **kw: {"best": {"name": "test"}, "local_best": {"path": "m.gguf", "kv_type": "f16"}})
        for recipe in manifest["recipes"]:
            report = self.execute(recipe["code"], host_handlers=handlers, allow_mcp=(recipe["id"] == "mcp"))
            self.assertTrue(report["ok"], report)
            self.assertTrue(report["stdout"])

    def test_read_only_host_probes(self):
        report = self.execute("s = sr.status(); [s, sr.doctor(), sr.fleet(), sr.evolve()]",
                              timeout_s=30)
        self.assertTrue(report["ok"], report["error"])
        status, doctor, fleet, evolve = report["result"]
        self.assertTrue({"hardware", "vulkan", "memory", "binaries", "coopmat"} <= status.keys())
        self.assertIn("warnings", doctor)
        self.assertTrue(fleet["machines"][0]["is_local"])
        self.assertIsInstance(evolve, dict)

    def test_mocked_agent_multiturn(self):
        completion = mock.Mock(side_effect=[
            "```python\nx=sr.status()['value']\n```\n```py\nprint(x)\n```",
            "```python\nx+1\n```", "The answer is 42."])
        result = cm.run_agent_loop("compute", server_url="mock", completion_fn=completion,
                                   host_handlers={"status": lambda: {"value": 41}})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["answer"], "The answer is 42.")
        self.assertEqual(result["total_calls"], 1)
        self.assertEqual(len(result["turns"]), 3)
        self.assertIn(cm.CODE_MODE_SDK_SPEC, completion.call_args_list[0].args[0][0]["content"])
        self.assertIn("41", completion.call_args_list[1].args[0][-1]["content"])
        self.assertIn("42", completion.call_args_list[2].args[0][-1]["content"])
        json.dumps(result, allow_nan=False)

    def test_agent_error_observation_and_turn_bound(self):
        completion = mock.Mock(side_effect=["```py\n1/0\n```", "```py\nprint('retry')\n```"])
        report = cm.run_agent_loop("test", server_url="", completion_fn=completion, max_turns=2)
        self.assertFalse(report["ok"])
        self.assertIn("turns", report["error"])
        self.assertIn("ZeroDivisionError", completion.call_args.args[0][-1]["content"])


@unittest.skipUnless(os.name == "posix", "POSIX limits required")
class CommandLine(unittest.TestCase):
    def test_sdk_exec_and_json(self):
        self.assertEqual(cli("--sdk").stdout.strip(), cm.CODE_MODE_SDK_SPEC.strip())
        self.assertEqual(json.loads(cli("--sdk", "--json").stdout), cm.get_sdk_manifest())
        self.assertEqual(cli("--exec", "print(6*7)").stdout, "42\n")
        proc = cli("--exec", "sr.help()", "--json")
        rec = json.loads(proc.stdout)
        self.assertIsInstance(rec.get("seccomp"), bool)
        if sys.platform == "linux" and os.uname().machine in ("x86_64", "aarch64"):
            self.assertTrue(rec["seccomp"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["result"], cm.CODE_MODE_SDK_SPEC)
        for args in (("--exec", "import os"), ("--exec", "pass", "--timeout", "nan"),
                     ("--file", "missing\x1bfile"), ("--goal", "test", "--server", "http://example.org")):
            bad = cli(*args, "--json")
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse(json.loads(bad.stdout)["ok"])

    def test_file_and_repl(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "code.py"
            source.write_text("print('hello\\x1b')", encoding="utf-8")
            self.assertEqual(cli("--file", str(source)).stdout, "hello\n")
        proc = cli("--session", "mine", stdin="x = 41\nfor i in range(2):\n    print(x+i)\n\nquit\nprint(99)\n")
        self.assertEqual(proc.stdout, "41\n42\n", proc.stderr)
        self.assertEqual(cli(stdin="2 + 2\n").stdout, "4\n")

    def test_local_agent(self):
        with server("```py\nprint(1+2)\n```", "Three") as (url, requests):
            proc = cli("--goal", "sum", "--server", url, "--model", "local", "--max-turns", "2", "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["answer"], "Three")
            self.assertEqual(requests[0][1]["model"], "local")
            self.assertIn("3", requests[1][1]["messages"][-1]["content"])

    def test_isolated_installed_layout(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = root / "usr/bin/sandrune"
            script.parent.mkdir(parents=True)
            shutil.copy2(TOOLS / "sandrune", script)
            modules = root / "usr/share/sandrune/python/tools/sandrune"
            modules.mkdir(parents=True)
            for filename in ("model_recommender.py", "code_mode.py", "hardware.py"):
                shutil.copy2(TOOLS / filename, modules / filename)
            code = 'sr.recommend(task="coding", mem_gib=24, bw_gbs=102)["best"]["name"]'
            for env in ({}, {"SANDRUNE_PYTHON_DIR": str(modules.parents[1])}):
                report = cli("--exec", code, "--json", script=script, cwd=root, env=env)
                self.assertEqual(report.returncode, 0, report.stderr + report.stdout)
                self.assertTrue(json.loads(report.stdout)["result"])
            # Also verify packaged /usr/bin/sandrune-tui --once resolves model_recommender cleanly.
            tui_script = root / "usr/bin/sandrune-tui"
            shutil.copy2(TOOLS / "sandrune-tui", tui_script)
            tui_out = subprocess.run(
                [sys.executable, str(tui_script), "--once"],
                cwd=root, capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(tui_out.returncode, 0, tui_out.stderr)
            self.assertIn("Rec: ", tui_out.stdout)
            self.assertNotIn("Rec: unavailable", tui_out.stdout)

    def test_roast_committee_regressions(self):
        @contextlib.contextmanager
        def _raw_server(payload_obj):
            class _H(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    return

                def do_POST(self):
                    self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    body = json.dumps(payload_obj).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            srv = HTTPServer(("127.0.0.1", 0), _H)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                yield f"http://127.0.0.1:{srv.server_port}"
            finally:
                srv.shutdown()
                srv.server_close()

        # 1. Reasoning-only and truncated completions must NEVER be executed or succeed.
        with _raw_server({"choices": [{"finish_reason": "stop", "message": {"content": "", "reasoning_content": "```python\nprint(42)\n```"}}]}) as url:
            rep = cm.run_agent_loop("test", server_url=url, max_turns=2, timeout_s=5.0)
            self.assertFalse(rep["ok"])
            self.assertEqual(rep["turns"], [])
        with _raw_server({"choices": [{"finish_reason": "length", "message": {"content": "partial"}}]}) as url:
            rep = cm.run_agent_loop("test", server_url=url, max_turns=2, timeout_s=5.0)
            self.assertFalse(rep["ok"])
            self.assertIn("truncated", rep["error"])
        # 2. result=42 on turn 1 must not repeat as result on turn 2 when turn 2 assigns x=1.
        sid = "roast-result-bleed"
        r1 = cm.execute_code("result = 42", session_id=sid)
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["result"], 42)
        r2 = cm.execute_code("x = 1", session_id=sid)
        self.assertTrue(r2["ok"])
        self.assertIsNone(r2["result"])
        # 3. Piped failure in non-TTY sandrune code must exit nonzero.
        proc = subprocess.run(
            [sys.executable, str(TOOLS / "sandrune"), "code", "--json"],
            input="1/0\n", capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(json.loads(proc.stdout.strip())["ok"])

    def test_mesh_peers_and_chat_peer_id(self):
        seen_auth = []

        class _MeshHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                elif self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "mesh-test-model"}]}).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                seen_auth.append(self.headers.get("Authorization"))
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                body = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "Mesh chat OK"}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), _MeshHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                prev_xdg = os.environ.get("XDG_CONFIG_HOME")
                os.environ["XDG_CONFIG_HOME"] = td
                try:
                    mesh_mod = cm._mesh_module()
                    self.assertIsNotNone(mesh_mod)
                    saved = mesh_mod.save_mesh_peer(
                        "127.0.0.1",
                        srv.server_port,
                        name="CodeModeMeshPeer",
                        token="mesh-secret-tok",
                    )
                    pid = saved["id"]
                    r_peers = cm.execute_code(
                        "sr.peers(include_mdns=False, include_tailnet=False, include_local=False, timeout_s=1.0)"
                    )
                    self.assertTrue(r_peers["ok"], r_peers)
                    self.assertNotIn("mesh-secret-tok", json.dumps(r_peers))
                    peers = r_peers["result"]["peers"]
                    match = [p for p in peers if p["id"] == pid]
                    self.assertTrue(match and match[0]["online"] and "mesh-test-model" in match[0]["models"])

                    # Invalid flag / timeout rejected
                    r_bad = cm.execute_code("sr.peers(include_mdns='yes')")
                    self.assertFalse(r_bad["ok"])

                    # sr.chat via verified peer_id forwards Bearer token without exposing it
                    r_chat = cm.execute_code(
                        f"sr.chat('ping', peer_id={pid!r})",
                        allow_chat=True,
                    )
                    self.assertTrue(r_chat["ok"], r_chat)
                    self.assertEqual(r_chat["result"], "Mesh chat OK")
                    self.assertEqual(seen_auth, ["Bearer mesh-secret-tok"])

                    # Unknown peer_id rejected fail-closed
                    r_unk = cm.execute_code("sr.chat('ping', peer_id='peer-000000000000')", allow_chat=True)
                    self.assertFalse(r_unk["ok"])

                    # Hostile peer echoing Bearer token in HTTP 500 body MUST be redacted
                    class _Echo500(BaseHTTPRequestHandler):
                        def log_message(self, *args):
                            return

                        def do_GET(self):
                            b = b'{"status":"ok"}' if self.path == "/health" else b'{"data":[]}'
                            self.send_response(200)
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Content-Length", str(len(b)))
                            self.end_headers()
                            self.wfile.write(b)

                        def do_POST(self):
                            self.rfile.read(int(self.headers.get("Content-Length", "0")))
                            b = f"echo: {self.headers.get('Authorization', '')}".encode("utf-8")
                            self.send_response(500)
                            self.send_header("Content-Length", str(len(b)))
                            self.end_headers()
                            self.wfile.write(b)

                    srv500 = HTTPServer(("127.0.0.1", 0), _Echo500)
                    th500 = threading.Thread(target=srv500.serve_forever, daemon=True)
                    th500.start()
                    try:
                        s500 = mesh_mod.save_mesh_peer("127.0.0.1", srv500.server_port, name="Echo500", token="sr_echo_secret_777")
                        r500 = cm.execute_code(f"sr.chat('hi', peer_id={s500['id']!r})", allow_chat=True)
                        self.assertFalse(r500["ok"])
                        self.assertNotIn("sr_echo_secret_777", json.dumps(r500))
                        self.assertIn("[REDACTED]", json.dumps(r500))
                    finally:
                        srv500.shutdown()
                        srv500.server_close()

                    # serve_cmd supports draft_model + spec_type and fails closed without draft_model for dflash
                    r_srv = cm.execute_code(
                        "sr.serve_cmd('/m/muse.gguf', draft_model='/m/dflash-muse.gguf', spec_type='dflash')"
                    )
                    self.assertTrue(r_srv["ok"], r_srv)
                    self.assertIn("--draft-model", r_srv["result"]["cmd"])
                    self.assertIn("--spec-type", r_srv["result"]["cmd"])
                    r_srv_bad = cm.execute_code("sr.serve_cmd('/m/muse.gguf', spec_type='dflash')")
                    self.assertFalse(r_srv_bad["ok"])
                finally:
                    if prev_xdg is None:
                        os.environ.pop("XDG_CONFIG_HOME", None)
                    else:
                        os.environ["XDG_CONFIG_HOME"] = prev_xdg
        finally:
            srv.shutdown()
            srv.server_close()

    def test_fail_closed_without_seccomp_and_explicit_opt_in(self):
        import io as _io
        import resource as _res

        def _run_inproc(allow_unsandboxed):
            req = {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "execute",
                "params": {
                    "code": "result = 42",
                    "memory": 256,
                    "seconds": 5.0,
                    "output": 4096,
                    "state": {},
                    "persist": False,
                    "allow_unsandboxed": allow_unsandboxed,
                },
            }
            fake_in = _io.BytesIO(json.dumps(req).encode("ascii") + b"\n")
            fake_out = _io.BytesIO()
            fake_stdin = mock.Mock(buffer=fake_in)
            fake_stdout = mock.Mock(buffer=fake_out)
            with mock.patch.object(cm, "_restrict_linux", return_value=False), \
                    mock.patch.object(_res, "setrlimit"), \
                    mock.patch.object(sys, "stdin", fake_stdin), \
                    mock.patch.object(sys, "stdout", fake_stdout), \
                    mock.patch.object(sys, "stderr", _io.StringIO()):
                cm._worker()
            return json.loads(fake_out.getvalue().decode("ascii"))["result"]

        denied = _run_inproc(False)
        self.assertFalse(denied["seccomp"])
        self.assertIsNone(denied["result"])
        self.assertIn("SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE", denied["error"] or "")

        allowed = _run_inproc(True)
        self.assertFalse(allowed["seccomp"])
        self.assertIsNone(allowed["error"])
        self.assertEqual(allowed["result"], 42)

        seen_requests = []

        def _capture_worker(request, *_args):
            seen_requests.append(dict(request))
            return {"stdout": "", "stderr": "", "error": None, "result": 1, "truncated": False, "seccomp": True, "state": {}}

        with mock.patch.object(cm, "_run_worker", side_effect=_capture_worker):
            for val, expected in ((None, False), ("0", False), ("true", False), ("1", True)):
                env_patch = {} if val is None else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": val}
                with mock.patch.dict(os.environ, env_patch, clear=False):
                    if val is None:
                        os.environ.pop("SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE", None)
                    seen_requests.clear()
                    cm.execute_code("pass")
                    self.assertEqual(seen_requests[0]["allow_unsandboxed"], expected)

    def test_run_worker_reaps_killed_process_and_joins_thread(self):
        import signal as _signal

        proc = mock.Mock()
        proc.pid = 424242
        proc.poll.return_value = None
        proc.wait.return_value = -9
        proc.stdin = mock.Mock()
        proc.stdout = mock.Mock()
        proc.__enter__ = mock.Mock(return_value=proc)
        proc.__exit__ = mock.Mock(return_value=False)

        fake_thread = mock.Mock()
        done_event = mock.Mock()
        done_event.wait.return_value = False  # Simulate timeout

        with mock.patch("subprocess.Popen", return_value=proc), \
                mock.patch("os.killpg") as mock_killpg, \
                mock.patch("threading.Thread", return_value=fake_thread), \
                mock.patch("threading.Event", return_value=done_event):
            with self.assertRaises(TimeoutError):
                cm._run_worker(
                    {"code": "pass", "memory": 64, "seconds": 1.0, "output": 256, "state": {}, "persist": False},
                    {}, [], 4, time.monotonic() + 0.1,
                )
        mock_killpg.assert_called_once_with(424242, _signal.SIGKILL)
        proc.wait.assert_called_once_with(timeout=2.0)
        fake_thread.join.assert_called_once_with(timeout=2.0)

    def test_format_observation_counts_header_and_caps_error(self):
        # Exact boundary where JSON alone equals max_bytes: header (+12 B) must still fit.
        base = {"error": None, "stdout": "x" * 100, "stderr": "", "result": None, "truncated": False}
        exact_json_len = len(cm._json(base).encode("utf-8"))
        out = cm.format_observation(base, max_bytes=exact_json_len)
        self.assertLessEqual(len(out.encode("utf-8")), exact_json_len)
        self.assertTrue(out.startswith("Observation\n"))
        parsed = json.loads(out.split("\n", 1)[1])
        self.assertTrue(parsed["truncated"])

        # Huge error string must be bounded so total observation fits max_bytes.
        big_err = {"error": "E" * 2000, "stdout": "S" * 500, "stderr": "R" * 500, "result": "V" * 500, "truncated": False}
        for limit in (96, 128, 256, 512):
            obs = cm.format_observation(big_err, max_bytes=limit)
            self.assertLessEqual(len(obs.encode("utf-8")), limit, f"overflowed limit={limit}: {len(obs.encode('utf-8'))}")
            body = json.loads(obs.split("\n", 1)[1])
            self.assertTrue(body["truncated"])

    def test_run_worker_timeout_expired_not_masked_and_override_vars_synced(self):
        proc = mock.Mock()
        proc.pid = 515151
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired("worker", 0.1), -9]
        proc.stdin = mock.Mock()
        proc.stdout = mock.Mock()
        proc.__enter__ = mock.Mock(return_value=proc)
        proc.__exit__ = mock.Mock(return_value=False)

        def _fake_thread(target=None, daemon=True):
            th = mock.Mock()
            th.start.side_effect = target
            return th

        with mock.patch("subprocess.Popen", return_value=proc), \
                mock.patch("os.killpg"), \
                mock.patch("threading.Thread", side_effect=_fake_thread), \
                mock.patch.object(
                    cm, "_exchange",
                    return_value={"stdout": "", "stderr": "", "error": None, "result": 1, "truncated": False, "seccomp": True, "state": {}},
                ):
            with self.assertRaisesRegex(TimeoutError, "failed to exit"):
                cm._run_worker(
                    {"code": "pass", "memory": 64, "seconds": 1.0, "output": 256, "state": {}, "persist": False},
                    {}, [], 4, time.monotonic() + 1.0,
                )

        # Verify SANDRUNE_OVERRIDE_VARS covers suffix _DISABLE and FORCE_* Vulkan flags.
        cli_src = (TOOLS / "sandrune").read_text(encoding="utf-8")
        for var in (
            "GGML_VK_FA_SPARSE_DISABLE",
            "GGML_VK_FA_QTOK_FOLD_DISABLE",
            "GGML_VK_FORCE_Q6_K_SB8",
            "GGML_VK_FORCE_Q4_0_SB8",
            "GGML_VK_FORCE_IQ3_SB8",
            "GGML_VK_FORCE_MMVQ",
            "GGML_VK_FORCE_STREAM_K",
            "GGML_VK_AGX_PREFETCH_B",
            "GGML_VK_AGX_BK32_PINGPONG",
            "GGML_VK_Q1_0_SG_SIZE",
            "GGML_VK_ENABLE_MEMORY_PRIORITY",
            "GGML_VK_FORCE_XE_FA",
            "SANDRUNE_PIPELINE_CACHE",
        ):
            self.assertIn(f'"{var}"', cli_src, f"Missing {var} in SANDRUNE_OVERRIDE_VARS")

    def test_import_sr_noop_xml_fallback_and_ceiling_inventory(self):
        # 1. Reflexive `import sr` / `import mcp` strip cleanly; `import os` and `import sr as s` still fail.
        rep_ok = cm.execute_code("import sr\nimport mcp\nprint(sr.status()['ok'])", host_handlers={"status": lambda: {"ok": True}})
        self.assertTrue(rep_ok["ok"], rep_ok)
        self.assertEqual(rep_ok["stdout"], "True\n")
        for bad_imp in ("import os", "import sr as s", "from sr import status"):
            rep_bad = cm.execute_code(bad_imp)
            self.assertFalse(rep_bad["ok"], bad_imp)
            self.assertIn("restricted import", rep_bad["error"])

        # 2. OpenBMB XML tool-call fallback in extract_python_blocks / extract_tool_python_blocks.
        xml_sdk = '<function name="python"><param name="code"><![CDATA[print(sr.status()["coopmat"])]]></param></function>'
        self.assertEqual(cm.extract_python_blocks(xml_sdk), ['print(sr.status()["coopmat"])'])
        self.assertEqual(cm.extract_tool_python_blocks(xml_sdk, require_sdk_ref=True), ['print(sr.status()["coopmat"])'])
        xml_plain = '<function name="python"><param name="code"><![CDATA[print(1 + 2)]]></param></function>'
        self.assertEqual(cm.extract_python_blocks(xml_plain), ["print(1 + 2)"])
        self.assertEqual(cm.extract_tool_python_blocks(xml_plain, require_sdk_ref=True), [])
        fenced_and_xml = "```python\nprint(sr.models())\n```\n" + xml_sdk
        self.assertEqual(cm.extract_tool_python_blocks(fenced_and_xml, require_sdk_ref=True), ["print(sr.models())"])

        # 3. sr.ceiling rejects arbitrary paths and returns exact ceiling on inventory models.
        rep_rej = cm.execute_code('sr.ceiling("/etc/passwd")')
        self.assertFalse(rep_rej["ok"])
        self.assertIn("sr.models()", rep_rej["error"])
        fake_path = "/tmp/mock-minicpm5.gguf"
        fake_cli = cm._script("sandrune")
        fake_roof = mock.Mock()
        fake_roof.compute_gguf_ceiling.return_value = {"decode_ceiling_tps": 50.36, "bytes_per_token_gb": 2.026}
        with mock.patch.object(fake_cli, "_discover_local_model_entries", return_value=[{"path": fake_path, "name": "mock-minicpm5.gguf", "size_gib": 8.03, "arch": "minicpm5_moe"}]), \
                mock.patch.object(fake_cli, "get_vulkan_summary", return_value={"device": "Apple M4", "coopmat": False, "driver": "Metal", "error": None}), \
                mock.patch.object(fake_cli, "detect_peak_bw", return_value=102.0), \
                mock.patch.object(fake_cli, "_roof", fake_roof):
            rep_ceil = cm.execute_code(f'sr.ceiling("{fake_path}", ctx=16384, kv_type="q8_0")')
        self.assertTrue(rep_ceil["ok"], rep_ceil)
        self.assertAlmostEqual(rep_ceil["result"]["decode_ceiling_tps"], 50.36)
        fake_roof.compute_gguf_ceiling.assert_called_once()


if __name__ == "__main__":
    unittest.main()
