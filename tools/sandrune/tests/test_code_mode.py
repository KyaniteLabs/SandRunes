"""Functional, isolation and packaging checks for SandRunes Code Mode."""

from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler
import io
import json
import os
from pathlib import Path
import resource as _res
import shlex
import shutil
import signal as _signal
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
try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts
import code_mode as cm  # noqa: E402

_ENV_CODE_MODE = {} if sys.platform == "linux" else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": "1"}


def cli(*args, script=TOOLS / "sandrune", stdin="", cwd=None, env=None):
    run_env = env
    if _ENV_CODE_MODE:
        run_env = {**(os.environ if env is None else env), **_ENV_CODE_MODE}
    return subprocess.run([sys.executable, "-I", str(script), "code", *args], input=stdin, text=True, capture_output=True, timeout=15, cwd=cwd, env=run_env)


@contextlib.contextmanager
def server(*answers):
    requests, replies = [], iter(answers)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: object) -> None:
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

    with _ts.EphemeralHTTPTestServer(Handler) as httpd:
        yield f"http://localhost:{httpd.port}", requests


class Validation(unittest.TestCase):
    def test_parameters_localhost_serve_preview_advice_and_blocks(self):
        for key, values in {"timeout_s": [False, 0, -1, 60.1, float("inf"), float("nan"), "10", 10**500], "max_mem_mb": [31, 1025, 128.0, True], "max_output_chars": [255, 262145, 256.0, None], "session_id": ["", "bad\x1b", "s" * 129, 1], "max_calls": [-1, True, 1.5, 5000], "allow_chat": [1, "true"]}.items():
            for v in values:
                with self.subTest(key=key, value=v), self.assertRaises(ValueError):
                    cm.execute_code("pass", **{key: v})
        for src in (None, b"pass", "x" * 65537):
            with self.assertRaises(ValueError):
                cm.execute_code(src)
        for opts in ({"goal": ""}, {"goal": "  "}, {"goal": "x" * 8193}, {"max_turns": 0}, {"max_turns": 13}, {"max_turns": True}, {"timeout_s": float("nan")}, {"timeout_s": 0}, {"timeout_s": float("inf")}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                cm.run_agent_loop(**{"goal": "test", "server_url": "http://localhost", **opts})
        for host in ("127.0.0.1", "localhost", "[::1]"):
            self.assertIn("chat", cm.build_default_host_handlers(server_url=f"http://{host}:8080/v1", allow_chat=True))
        for url in ("https://example.org", "file:///local", "http://0.0.0.0", "http://127.0.0.2", "http://localhost.example.org", "http://localhost@other", "http://user@localhost", "http://localhost:0", "http://localhost:65536", "http://localhost/path", "http://localhost?url=other", "http://[::1]example.org", "http://local\nhost", ""):
            with self.subTest(url=url):
                for fn in (lambda u=url: cm.build_default_host_handlers(server_url=u, allow_chat=True), lambda u=url: cm.run_agent_loop("test", server_url=u), lambda u=url: cm.execute_code("sr.chat('hello')", host_handlers={}, allow_chat=True, server_url=u)):
                    with self.assertRaises(ValueError):
                        fn()
        preview = cm.build_default_host_handlers()["serve_cmd"]
        path = "my 'local' model;$x.gguf"
        with mock.patch("subprocess.Popen", side_effect=AssertionError("unexpected launch")):
            val = preview(path, host="[::1]", port=8081, cpu_only=True, kv_type="f16")
        self.assertTrue(shlex.split(val["command"]) == val["cmd"] and path in val["cmd"] and "--dry-run" in val["cmd"] and "CPU" in val["cmd"])
        for opts in ({"port": 0}, {"port": 65536}, {"port": True}, {"host": "-bad"}, {"host": "a b"}, {"ctx": -1}, {"model": "-x.gguf"}, {"model": "a\rb.gguf"}, {"model": "file.txt"}, {"kv_type": "unknown"}, {"cpu_only": "no"}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                preview(**{"model": path, **opts})
        with tempfile.TemporaryDirectory() as root:
            model = Path(root) / "demo-Q8_0.gguf"
            model.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
            with mock.patch.dict(os.environ, {"SANDRUNE_MODELS_DIR": root}):
                h = cm.build_default_host_handlers()
                item = next(m for m in h["models"]() if m["path"] == str(model.resolve()))
                self.assertTrue(item["quant"] == "Q8_0" and item["size_gib"] > 0 and "arch" in item and h["advise"](item["path"])["model"] == item)
                with self.assertRaises(ValueError):
                    h["advise"]("not-in-inventory.gguf")
        for opts in ({"ctx": True}, {"task": "missing"}, {"min_tps": float("nan")}, {"kv_type": "invalid"}, {"mem_gib": -1}):
            with self.assertRaises(ValueError):
                h["recommend"](**opts)
        self.assertEqual(cm.extract_python_blocks("Intro\n```json\n{}\n```\n ```PY\r\nx = 1\r\n```\r\n```python\nprint(x)\n```"), ["x = 1", "print(x)"])
        self.assertEqual(cm.extract_python_blocks("```python\nunfinished"), [])


@unittest.skipUnless(os.name == "posix", "POSIX limits required")
class Worker(unittest.TestCase):
    def setUp(self):
        if _ENV_CODE_MODE:
            patcher = mock.patch.dict(os.environ, _ENV_CODE_MODE, clear=False)
            patcher.start()
            self.addCleanup(patcher.stop)

    def execute(self, code, **kwargs):
        rep = cm.execute_code(code, **kwargs)
        self.assertEqual(set(rep), {"ok", "stdout", "stderr", "result", "error", "calls", "duration_ms", "truncated", "session_id", "seccomp"})
        json.dumps(rep, allow_nan=False)
        return rep

    def test_language_disallowed_and_process_contract(self):
        code = "import json,math,statistics,re,itertools,functools,collections,datetime,decimal,fractions,operator,string,textwrap,bisect,heapq\nfrom collections import Counter\ndef squares(n): return [x*x for x in range(n)]\nv=squares(4);print(json.dumps(v));print(Counter('abcaa').most_common(1))\n[math.sqrt(25),statistics.mean(v),re.findall('[a-z]+','012ab'),datetime.date(2026,12,17).isoformat(),str(fractions.Fraction(1,2))]\n"
        r = self.execute(code, max_mem_mb=64)
        self.assertEqual((r["ok"], r["stdout"], r["result"]), (True, "[0, 1, 4, 9]\n[('a', 3)]\n", [5, 3.5, ["ab"], "2026-12-17", "1/2"]), r)
        for bad in ("import os", "import subprocess", "import socket", "import sys", "import pathlib", "from . import json", "import json.tool", "from json import *", "from re import _compiler", "open('file')", "eval('1')", "exec('pass')", "compile('1','','eval')", "getattr(sr, 'status')", "__import__('os')", "__builtins__", "globals()", "vars(sr)", "().__class__.__bases__", "str.mro()", "str.__subclasses__()", "sr.help.__globals__", "print.__self__", "(x for x in []).gi_frame", "sr.f_globals", "sr.f_builtins", "sr.ag_frame", "sr.cr_frame", "sr.status = 3", "'{0}'.format(sr)", "import operator; operator.attrgetter('name')", "from operator import methodcaller", "import string; string.Formatter()", "import json; json.sys", "import re; re.__dict__", "match sr:\n    case _: pass"):
            with self.subTest(code=bad):
                rb = self.execute(bad)
                self.assertTrue(not rb["ok"] and rb["error"] and rb["calls"] == [])
        with mock.patch("subprocess.Popen", wraps=subprocess.Popen) as popen:
            rp = self.execute("1 + 1", host_handlers={})
        args, kw = popen.call_args
        self.assertTrue(rp["result"] == 2 and args[0][:3] == [sys.executable, "-I", "-S"] and kw["env"] == {"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C"} and kw["start_new_session"] and not Path(kw["cwd"]).exists())

    def test_limits_state_rpc_chat_and_recipes(self):
        with mock.patch("os.killpg", wraps=os.killpg) as kill:
            self.assertIn("timeout", self.execute("while True: pass", timeout_s=0.4)["error"].lower())
            kill.assert_called_once()
        gate, started, t0 = threading.Event(), threading.Event(), time.monotonic()
        try:
            rs = self.execute("sr.models()", host_handlers={"models": lambda: (started.set(), gate.wait(5))[1]}, timeout_s=0.7)
            self.assertTrue(started.is_set() and "timeout" in rs["error"].lower() and rs["calls"][0]["error"] == rs["error"] and time.monotonic() - t0 < 3)
        finally:
            gate.set()
        rm = self.execute("x = 'x' * 200000000", max_mem_mb=32)
        if sys.platform == "linux":
            self.assertTrue(not rm["ok"] and "MemoryError" in rm["error"] and self.execute("pass")["ok"])
        else:
            # macOS Darwin ignores RLIMIT_AS for malloc/mmap; verify the worker still runs cleanly.
            self.assertTrue(self.execute("pass")["ok"])
        ro = self.execute("print('a'*1000000); 'b'*300", max_output_chars=256)
        self.assertEqual((ro["stdout"], ro["result"], ro["truncated"]), ("a" * 256, "b" * 256, True))
        for bad in ("float('nan')", "float('inf')", "x=[]; x.append(x); x", "if True:"):
            self.assertFalse(self.execute(bad)["ok"])
        self.assertFalse(self.execute("sr.status()", host_handlers={"status": lambda: float("nan")})["ok"])

        key = "test-repl"
        self.assertTrue(self.execute("import math\nx = [math.sqrt(16)]\ndef f(): return 1", session_id=key)["ok"])
        for bad in ("x.append(9); 1/0", "x='z'*70000"):
            self.assertFalse(self.execute(bad, session_id=key)["ok"])
        self.assertEqual(self.execute("x", session_id=key)["result"], [4])
        for sn, sid in (("f()", key), ("math.sqrt(4)", key), ("x", "test-other"), ("x", None)):
            self.assertFalse(self.execute(sn, session_id=sid)["ok"])
        self.assertTrue(self.execute("del x", session_id=key)["ok"] and not self.execute("x", session_id=key)["ok"])

        hd = mock.Mock(return_value={"ok": True})
        rcp = self.execute("print('{\"method\":\"status\",\"params\":{}}')\nsr.status()\nsr.status()\nsr.status()\n", host_handlers={"status": hd}, max_calls=2)
        self.assertTrue(hd.call_count == 2 and len(rcp["calls"]) == 2 and "limit" in rcp["error"])
        rn = self.execute('print(\'{"method":"status"}\')', host_handlers={}, max_calls=0)
        self.assertEqual((rn["stdout"], rn["calls"]), ('{"method":"status"}\n', []))
        ra = self.execute("sr.recommend('coding', ctx=1024)", host_handlers={"recommend": lambda task, ctx: [task, ctx]})
        (call,) = ra["calls"]
        self.assertTrue(ra["result"] == ["coding", 1024] and call["args"] == {"task": "coding", "ctx": 1024} and call["ok"] and call["error"] is None and call["duration_ms"] >= 0)
        rf = self.execute("print('before'); sr.models()", host_handlers={"models": mock.Mock(side_effect=SystemExit("probe failed"))})
        self.assertTrue(not rf["ok"] and "probe failed" in rf["calls"][0]["error"] and rf["stdout"] == "before\n")

        spy = mock.Mock()
        self.assertFalse(self.execute("sr.chat('hello')", host_handlers={"chat": spy})["ok"])
        spy.assert_not_called()
        with server("local answer", None) as (url, reqs), mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:1"}):
            rc = self.execute("sr.chat('hello', model='local', max_tokens=8)", allow_chat=True, server_url=url)
            self.assertEqual((rc["result"], reqs[0][0], reqs[0][1]["max_tokens"], reqs[0][1]["messages"]), ("local answer", "/v1/chat/completions", 8, [{"role": "user", "content": "hello"}]))
            self.assertTrue("307" in self.execute("sr.chat('hello')", allow_chat=True, server_url=url)["error"] and len(reqs) == 2)

        man = cm.get_sdk_manifest()
        self.assertTrue(man["version"] == "1" and self.execute("sr.help()")["result"] == man["sdk_spec"] and len(man["recipes"]) >= 4)
        self.assertEqual(set(man["capabilities"]), set(cm.build_default_host_handlers(allow_mcp=True)) | {"chat", "systemone"})
        self.assertEqual(set(man["capabilities"]), set(cm.build_default_host_handlers(allow_mcp=True, allow_chat=True)))
        hs = cm.build_default_host_handlers(allow_mcp=True)
        hs.update(status=lambda: {"vram": {}, "memory": {"available": 8}}, models=lambda: [dict(name="local", size_gib=3)], recommend=lambda **kw: {"best": {"name": "test"}, "local_best": {"path": "m.gguf", "kv_type": "f16"}})
        for rec in man["recipes"]:
            rr = self.execute(rec["code"], host_handlers=hs, allow_mcp=(rec["id"] == "mcp"))
            self.assertTrue(rr["ok"] and rr["stdout"], rr)

        rp = self.execute("s = sr.status(); [s, sr.doctor(), sr.fleet(), sr.evolve()]", timeout_s=30)
        self.assertTrue(rp["ok"], rp["error"])
        st, doc, fl, ev = rp["result"]
        self.assertTrue({"hardware", "vulkan", "memory", "binaries", "coopmat"} <= st.keys() and "warnings" in doc and fl["machines"][0]["is_local"] and isinstance(ev, dict))

        comp = mock.Mock(side_effect=["```python\nx=sr.status()['value']\n```\n```py\nprint(x)\n```", "```python\nx+1\n```", "The answer is 42."])
        am = cm.run_agent_loop("compute", server_url="mock", completion_fn=comp, host_handlers={"status": lambda: {"value": 41}})
        self.assertTrue(am["ok"] and am["answer"] == "The answer is 42." and am["total_calls"] == 1 and len(am["turns"]) == 3 and cm.CODE_MODE_SDK_SPEC in comp.call_args_list[0].args[0][0]["content"] and "41" in comp.call_args_list[1].args[0][-1]["content"] and "42" in comp.call_args_list[2].args[0][-1]["content"])
        json.dumps(am, allow_nan=False)
        c2 = mock.Mock(side_effect=["```py\n1/0\n```", "```py\nprint('retry')\n```"])
        ae = cm.run_agent_loop("test", server_url="", completion_fn=c2, max_turns=2)
        self.assertTrue(not ae["ok"] and "turns" in ae["error"] and "ZeroDivisionError" in c2.call_args.args[0][-1]["content"])


@unittest.skipUnless(os.name == "posix", "POSIX limits required")
class CommandLine(unittest.TestCase):
    def setUp(self):
        if _ENV_CODE_MODE:
            patcher = mock.patch.dict(os.environ, _ENV_CODE_MODE, clear=False)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_cli_repl_agent_and_packaged_layout(self):
        self.assertEqual(cli("--sdk").stdout.strip(), cm.CODE_MODE_SDK_SPEC.strip())
        self.assertEqual(json.loads(cli("--sdk", "--json").stdout), cm.get_sdk_manifest())
        self.assertEqual(cli("--exec", "print(6*7)").stdout, "42\n")
        proc = cli("--exec", "sr.help()", "--json")
        rec = json.loads(proc.stdout)
        self.assertTrue(proc.returncode == 0 and isinstance(rec.get("seccomp"), bool) and rec["result"] == cm.CODE_MODE_SDK_SPEC)
        if sys.platform == "linux" and os.uname().machine in ("x86_64", "aarch64"):
            self.assertTrue(rec["seccomp"])
        for args in (("--exec", "import os"), ("--exec", "pass", "--timeout", "nan"), ("--file", "missing\x1bfile"), ("--goal", "test", "--server", "http://example.org")):
            bad = cli(*args, "--json")
            self.assertTrue(bad.returncode != 0 and not json.loads(bad.stdout)["ok"])
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "code.py"
            src.write_text("print('hello\\x1b')", encoding="utf-8")
            self.assertEqual(cli("--file", str(src)).stdout, "hello\n")
        self.assertEqual(cli("--session", "mine", stdin="x = 41\nfor i in range(2):\n    print(x+i)\n\nquit\nprint(99)\n").stdout, "41\n42\n")
        self.assertEqual(cli(stdin="2 + 2\n").stdout, "4\n")
        with server("```py\nprint(1+2)\n```", "Three") as (url, reqs):
            pa = cli("--goal", "sum", "--server", url, "--model", "local", "--max-turns", "2", "--json")
            self.assertTrue(pa.returncode == 0 and json.loads(pa.stdout)["answer"] == "Three" and reqs[0][1]["model"] == "local" and "3" in reqs[1][1]["messages"][-1]["content"])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sc, mods = root / "usr/bin/sandrune", root / "usr/share/sandrune/python/tools/sandrune"
            sc.parent.mkdir(parents=True)
            mods.mkdir(parents=True)
            shutil.copy2(TOOLS / "sandrune", sc)
            for fn in ("model_recommender.py", "code_mode.py", "hardware.py", "planner_base.py", "planner_catalogs.json", "sandrune_common.py"):
                shutil.copy2(TOOLS / fn, mods / fn)
            for env in ({}, {"SANDRUNE_PYTHON_DIR": str(mods.parents[1])}):
                rp = cli("--exec", 'sr.recommend(task="coding", mem_gib=24, bw_gbs=102)["best"]["name"]', "--json", script=sc, cwd=root, env=env)
                self.assertTrue(rp.returncode == 0 and json.loads(rp.stdout)["result"], rp.stderr + rp.stdout)
            tui = root / "usr/bin/sandrune-tui"
            shutil.copy2(TOOLS / "sandrune-tui", tui)
            to = subprocess.run([sys.executable, str(tui), "--once"], cwd=root, capture_output=True, text=True, timeout=15)
            self.assertTrue(to.returncode == 0 and "Rec: " in to.stdout and "Rec: unavailable" not in to.stdout, to.stderr)

    def test_roast_mesh_seccomp_worker_and_xml_regressions(self):
        @contextlib.contextmanager
        def _raw_srv(payload_obj):
            class _H(BaseHTTPRequestHandler):
                def log_message(self, *_: object) -> None:
                    return

                def do_POST(self):
                    self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    body = json.dumps(payload_obj).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)

            with _ts.EphemeralHTTPTestServer(_H) as srv:
                yield srv.base_url

        with _raw_srv({"choices": [{"finish_reason": "stop", "message": {"content": "", "reasoning_content": "```python\nprint(42)\n```"}}]}) as url:
            r = cm.run_agent_loop("test", server_url=url, max_turns=2, timeout_s=5.0)
            self.assertTrue(not r["ok"] and r["turns"] == [])
        with _raw_srv({"choices": [{"finish_reason": "length", "message": {"content": "partial"}}]}) as url:
            r = cm.run_agent_loop("test", server_url=url, max_turns=2, timeout_s=5.0)
            self.assertTrue(not r["ok"] and "truncated" in r["error"])
        self.assertEqual((cm.execute_code("result = 42", session_id="roast-result-bleed")["result"], cm.execute_code("x = 1", session_id="roast-result-bleed")["result"]), (42, None))
        pf = subprocess.run([sys.executable, str(TOOLS / "sandrune"), "code", "--json"], input="1/0\n", capture_output=True, text=True, timeout=15)
        self.assertTrue(pf.returncode != 0 and not json.loads(pf.stdout.strip())["ok"])

        seen_auth = []

        class _MeshH(BaseHTTPRequestHandler):
            echo500 = False

            def log_message(self, *_: object) -> None:
                return

            def do_GET(self):
                b = b'{"status":"ok"}' if self.path == "/health" else json.dumps({"data": [] if self.echo500 else [{"id": "mesh-test-model"}]}).encode("utf-8")
                self.send_response(200 if self.path in ("/health", "/v1/models") else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                if self.path in ("/health", "/v1/models"):
                    self.wfile.write(b)

            def do_POST(self):
                auth = self.headers.get("Authorization")
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.echo500:
                    b = f"echo: {auth or ''}".encode("utf-8")
                    self.send_response(500)
                else:
                    seen_auth.append(auth)
                    b = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "Mesh chat OK"}}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        with _ts.EphemeralHTTPTestServer(_MeshH) as ms, _ts.EphemeralHTTPTestServer(type("_E500", (_MeshH,), {"echo500": True})) as es, tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": td}):
            mm = cm._mesh_module()
            saved = mm.save_mesh_peer("127.0.0.1", ms.port, name="CodeModeMeshPeer", token="mesh-secret-tok")
            rp = cm.execute_code("sr.peers(include_mdns=False, include_tailnet=False, include_local=False, timeout_s=1.0)")
            match = [p for p in rp["result"]["peers"] if p["id"] == saved["id"]]
            self.assertTrue(rp["ok"] and "mesh-secret-tok" not in json.dumps(rp) and match and match[0]["online"] and "mesh-test-model" in match[0]["models"])
            self.assertFalse(cm.execute_code("sr.peers(include_mdns='yes')")["ok"])
            rc = cm.execute_code(f"sr.chat('ping', peer_id={saved['id']!r})", allow_chat=True)
            self.assertEqual((rc["ok"], rc["result"], seen_auth), (True, "Mesh chat OK", ["Bearer mesh-secret-tok"]))
            self.assertFalse(cm.execute_code("sr.chat('ping', peer_id='peer-000000000000')", allow_chat=True)["ok"])
            s5 = mm.save_mesh_peer("127.0.0.1", es.port, name="Echo500", token="sr_echo_secret_777")
            r5 = cm.execute_code(f"sr.chat('hi', peer_id={s5['id']!r})", allow_chat=True)
            self.assertTrue(not r5["ok"] and "sr_echo_secret_777" not in json.dumps(r5) and "[REDACTED]" in json.dumps(r5))
            rs = cm.execute_code("sr.serve_cmd('/m/muse.gguf', draft_model='/m/dflash-muse.gguf', spec_type='dflash')")
            self.assertTrue(rs["ok"] and "--draft-model" in rs["result"]["cmd"] and "--spec-type" in rs["result"]["cmd"] and not cm.execute_code("sr.serve_cmd('/m/muse.gguf', spec_type='dflash')")["ok"])

        def _inproc(allow):
            req = {"jsonrpc": "2.0", "id": 0, "method": "execute", "params": {"code": "result = 42", "memory": 256, "seconds": 5.0, "output": 4096, "state": {}, "persist": False, "allow_unsandboxed": allow}}
            fi, fo = io.BytesIO(json.dumps(req).encode("ascii") + b"\n"), io.BytesIO()
            with mock.patch.object(cm, "_restrict_linux", return_value=False), mock.patch.object(_res, "setrlimit"), mock.patch.object(sys, "stdin", mock.Mock(buffer=fi)), mock.patch.object(sys, "stdout", mock.Mock(buffer=fo)), mock.patch.object(sys, "stderr", io.StringIO()):
                cm._worker()
            return json.loads(fo.getvalue().decode("ascii"))["result"]

        d, a = _inproc(False), _inproc(True)
        self.assertTrue(not d["seccomp"] and d["result"] is None and "SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE" in (d["error"] or "") and not a["seccomp"] and a["error"] is None and a["result"] == 42)
        seen_r = []
        with mock.patch.object(cm, "_run_worker", side_effect=lambda req, *_: (seen_r.append(dict(req)), {"stdout": "", "stderr": "", "error": None, "result": 1, "truncated": False, "seccomp": True, "state": {}})[1]):
            for val, exp in ((None, False), ("0", False), ("true", False), ("1", True)):
                with mock.patch.dict(os.environ, {} if val is None else {"SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE": val}, clear=False):
                    if val is None:
                        os.environ.pop("SANDRUNE_ALLOW_UNSANDBOXED_CODE_MODE", None)
                    seen_r.clear()
                    cm.execute_code("pass")
                    self.assertEqual(seen_r[0]["allow_unsandboxed"], exp)

        proc = mock.Mock(pid=424242, poll=mock.Mock(return_value=None), wait=mock.Mock(return_value=-9), stdin=mock.Mock(), stdout=mock.Mock(), __enter__=lambda s: s, __exit__=lambda *_: False)
        ft, de = mock.Mock(), mock.Mock(wait=mock.Mock(return_value=False))
        with mock.patch("subprocess.Popen", return_value=proc), mock.patch("os.killpg") as mk, mock.patch("threading.Thread", return_value=ft), mock.patch("threading.Event", return_value=de), self.assertRaises(TimeoutError):
            cm._run_worker({"code": "pass", "memory": 64, "seconds": 1.0, "output": 256, "state": {}, "persist": False}, {}, [], 4, time.monotonic() + 0.1)
        mk.assert_called_once_with(424242, _signal.SIGKILL)
        proc.wait.assert_called_once_with(timeout=2.0)
        ft.join.assert_called_once_with(timeout=2.0)

        p2 = mock.Mock(pid=515151, poll=mock.Mock(return_value=None), wait=mock.Mock(side_effect=[subprocess.TimeoutExpired("worker", 0.1), -9]), stdin=mock.Mock(), stdout=mock.Mock(), __enter__=lambda s: s, __exit__=lambda *_: False)
        with mock.patch("subprocess.Popen", return_value=p2), mock.patch("os.killpg"), mock.patch("threading.Thread", side_effect=lambda target=None, daemon=True: mock.Mock(start=mock.Mock(side_effect=target))), mock.patch.object(cm, "_exchange", return_value={"stdout": "", "stderr": "", "error": None, "result": 1, "truncated": False, "seccomp": True, "state": {}}), self.assertRaisesRegex(TimeoutError, "failed to exit"):
            cm._run_worker({"code": "pass", "memory": 64, "seconds": 1.0, "output": 256, "state": {}, "persist": False}, {}, [], 4, time.monotonic() + 1.0)

        base = {"error": None, "stdout": "x" * 100, "stderr": "", "result": None, "truncated": False}
        ex = len(cm._json(base).encode("utf-8"))
        out = cm.format_observation(base, max_bytes=ex)
        self.assertTrue(len(out.encode("utf-8")) <= ex and out.startswith("Observation\n") and json.loads(out.split("\n", 1)[1])["truncated"])
        be = {"error": "E" * 2000, "stdout": "S" * 500, "stderr": "R" * 500, "result": "V" * 500, "truncated": False}
        for lim in (96, 128, 256, 512):
            obs = cm.format_observation(be, max_bytes=lim)
            self.assertTrue(len(obs.encode("utf-8")) <= lim and json.loads(obs.split("\n", 1)[1])["truncated"])

        cli_src = (TOOLS / "sandrune").read_text(encoding="utf-8")
        for var in ("GGML_VK_FA_SPARSE_DISABLE", "GGML_VK_FA_QTOK_FOLD_DISABLE", "GGML_VK_FORCE_Q6_K_SB8", "GGML_VK_FORCE_Q4_0_SB8", "GGML_VK_FORCE_IQ3_SB8", "GGML_VK_FORCE_MMVQ", "GGML_VK_FORCE_STREAM_K", "GGML_VK_AGX_PREFETCH_B", "GGML_VK_AGX_BK32_PINGPONG", "GGML_VK_Q1_0_SG_SIZE", "GGML_VK_ENABLE_MEMORY_PRIORITY", "GGML_VK_FORCE_XE_FA", "SANDRUNE_PIPELINE_CACHE"):
            self.assertIn(f'"{var}"', cli_src)

        ro = cm.execute_code("import sr\nimport mcp\nprint(sr.status()['ok'])", host_handlers={"status": lambda: {"ok": True}})
        self.assertEqual((ro["ok"], ro["stdout"]), (True, "True\n"))
        for bad in ("import os", "import sr as s", "from sr import status"):
            rb = cm.execute_code(bad)
            self.assertTrue(not rb["ok"] and "restricted import" in rb["error"])
        xml_sdk = '<function name="python"><param name="code"><![CDATA[print(sr.status()["coopmat"])]]></param></function>'
        xml_plain = '<function name="python"><param name="code"><![CDATA[print(1 + 2)]]></param></function>'
        self.assertEqual((cm.extract_python_blocks(xml_sdk), cm.extract_tool_python_blocks(xml_sdk, require_sdk_ref=True), cm.extract_python_blocks(xml_plain), cm.extract_tool_python_blocks(xml_plain, require_sdk_ref=True), cm.extract_tool_python_blocks("```python\nprint(sr.models())\n```\n" + xml_sdk, require_sdk_ref=True)),
                         (['print(sr.status()["coopmat"])'], ['print(sr.status()["coopmat"])'], ["print(1 + 2)"], [], ["print(sr.models())"]))
        self.assertTrue(not cm.execute_code('sr.ceiling("/etc/passwd")')["ok"] and "sr.models()" in cm.execute_code('sr.ceiling("/etc/passwd")')["error"])
        fake_cli, fake_roof = cm._script("sandrune"), mock.Mock(compute_gguf_ceiling=mock.Mock(return_value={"decode_ceiling_tps": 50.36, "bytes_per_token_gb": 2.026}))
        with mock.patch.object(fake_cli, "_discover_local_model_entries", return_value=[{"path": "/tmp/mock-minicpm5.gguf", "name": "mock-minicpm5.gguf", "size_gib": 8.03, "arch": "minicpm5_moe"}]), mock.patch.object(fake_cli, "get_vulkan_summary", return_value={"device": "Apple M4", "coopmat": False, "driver": "Metal", "error": None}), mock.patch.object(fake_cli, "detect_peak_bw", return_value=102.0), mock.patch.object(fake_cli, "_roof", fake_roof):
            rc = cm.execute_code('sr.ceiling("/tmp/mock-minicpm5.gguf", ctx=16384, kv_type="q8_0")')
        self.assertTrue(rc["ok"] and abs(rc["result"]["decode_ceiling_tps"] - 50.36) < 1e-9)
        fake_roof.compute_gguf_ceiling.assert_called_once()


if __name__ == "__main__":
    unittest.main()
