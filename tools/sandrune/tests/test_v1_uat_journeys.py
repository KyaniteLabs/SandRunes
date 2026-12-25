#!/usr/bin/env python3
"""End-to-end UAT journeys for SandRunes v0.10.3 across CLI, TUI, Web GUI, Router, MCP, and SWM."""

from __future__ import annotations

import http.client
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

TOOLS_DIR = _ts.SANDRUNE_DIR
import code_mode  # noqa: E402
import mcp_bridge  # noqa: E402
import mesh_router  # noqa: E402
import session_store  # noqa: E402
import ui_server  # noqa: E402


def _http_req(port: int, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(method, path, body=body, headers=dict(headers or {}))
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


class TestV1UatJourneys(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli_mod = _ts.load_cli_module("sandrune_cli_uat", TOOLS_DIR / "sandrune")
        cls.tui_mod = _ts.load_cli_module("sandrune_tui_uat", TOOLS_DIR / "sandrune-tui")

    def test_j1_cli_help_and_serve_groups(self) -> None:
        r_top = _ts.run_cli(["--help"], timeout=15)
        self.assertEqual(r_top.returncode, 0, r_top.stderr)
        for tok in ("Start", "Inspect", "Mesh", "Lab & Ops", "doctor", "models", "advise", "waybar", "bench", "prof", "serve", "preload", "bootstrap", "pair"):
            self.assertIn(tok, r_top.stdout)
        in_cmds = False
        for line in r_top.stdout.splitlines():
            if line.strip().startswith("{"):
                in_cmds = True
                continue
            if in_cmds and line.startswith("  ") and not line.startswith("    "):
                parts = line.strip().split(None, 1)
                if len(parts) == 1 and parts[0].isidentifier():
                    self.fail(f"Blank help description for CLI subcommand: {parts[0]}")
        r_serve = _ts.run_cli(["serve", "--help"], timeout=15)
        self.assertEqual(r_serve.returncode, 0, r_serve.stderr)
        for grp in ("Basic & Lifecycle", "Memory, Context & KV", "Speculative & Adapters", "Mesh, RPC & Security", "Experimental Kernel Toggles"):
            self.assertIn(grp, r_serve.stdout)

    def test_j2_pair_uri_roundtrip_and_cli(self) -> None:
        parsed = session_store.parse_pairing_uri(session_store.build_pairing_uri(host="100.64.10.20", port=46810, role="chat", token="tok_demo_12345", name="Node A"))
        self.assertEqual((parsed["host"], parsed["port"], parsed["role"], parsed["token"], parsed["name"]), ("100.64.10.20", 46810, "chat", "tok_demo_12345", "Node A"))
        for bad in ("sandrunes://pair?host=100.64.10.20&port=8080&role=owner", "http://100.64.10.20:8080"):
            with self.assertRaises(ValueError):
                session_store.parse_pairing_uri(bad)
        r = _ts.run_cli(["pair", "--host", "100.64.10.20", "--port", "46810", "--role", "admin", "--name", "Desk", "--json"], timeout=15)
        self.assertEqual(r.returncode, 0, r.stderr)
        pl = json.loads(r.stdout)
        self.assertTrue(pl["role"] == "admin" and pl["uri"].startswith("sandrunes://pair?"))

    def test_j3_j4_j5_serve_rm_and_ui_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            m = t / "tiny.gguf"
            m.write_bytes(b"GGUF\x03\x00\x00\x00")
            bd = t / "bin"
            bd.mkdir()
            srv = bd / "llama-server"
            srv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(srv, 0o755)
            env = {**os.environ, "HOME": tmp, "SANDRUNE_BIN_DIR": str(bd)}
            if sys.platform == "darwin":
                rf = _ts.run_cli(["serve", str(m), "--alias", "tiny", "--no-autoconfig", "--cache-ram", "0", "--port", "49123"], env=env, timeout=15)
                self.assertEqual(rf.returncode, 0, rf.stderr)
                self.assertTrue("--foreground" in rf.stderr and not (t / ".config" / "systemd" / "user").exists())
                rd = _ts.run_cli(["serve", str(m), "--alias", "tiny", "--no-autoconfig", "--cache-ram", "0", "--port", "49123", "--dry-run"], env=env, timeout=15)
                self.assertEqual(rd.returncode, 0, rd.stderr)
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": tmp}, clear=False):
                self.cli_mod._write_daemon_manifest(49124, {"pid": os.getpid(), "port": 49124, "host": "127.0.0.1", "alias": "fake", "cmd_fingerprint": "/nonexistent/definitely-not-llama-server"})
                with mock.patch.object(os, "kill") as km, self.assertRaises(SystemExit) as exc:
                    self.cli_mod._serve_daemon_status(49124, stop=True)
                self.assertNotEqual(exc.exception.code, 0)
                self.assertTrue(all(c.args[1] == 0 for c in km.call_args_list))

            dm = t / "dummy.gguf"
            dm.write_bytes(b"GGUF\x03\x00\x00\x00")
            rm_env = {**os.environ, "SANDRUNE_MODELS_DIR": tmp}
            r_ref = _ts.run_cli(["rm", "dummy.gguf", "--models-dir", tmp], env=rm_env, input_text="", timeout=15)
            self.assertTrue(r_ref.returncode != 0 and dm.exists())
            r_ok = _ts.run_cli(["rm", "dummy.gguf", "--models-dir", tmp, "--yes"], env=rm_env, input_text="", timeout=15)
            self.assertTrue(r_ok.returncode == 0 and not dm.exists(), r_ok.stderr)

            r_ui = _ts.run_cli(["ui", "serve", "--prefix", str(t / "missing-ui")], timeout=15)
            self.assertTrue(r_ui.returncode != 0 and "not installed" in (r_ui.stdout + r_ui.stderr).lower())

    def test_j6_j7_chat_and_tui(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = mock.Mock(prompt=None, server="http://127.0.0.1:49199", peer=None, model="local", system=None, no_auto_code=True, max_turns=2, timeout=5.0, llm_timeout=5.0, allow_chat=False, context_budget_tokens=None, no_mcp=True, session="uat-chat-sess", json=False)
            out = io.StringIO()
            inputs = iter(["/help", "/quit"])
            with mock.patch("builtins.input", side_effect=lambda _p="": next(inputs)), mock.patch.dict(os.environ, {"XDG_DATA_HOME": tmp}, clear=False), mock.patch("sys.stdout", out):
                self.cli_mod.cmd_chat(args)
            self.assertIn("/help", out.getvalue())
            with mock.patch("builtins.input", side_effect=KeyboardInterrupt), mock.patch.dict(os.environ, {"XDG_DATA_HOME": tmp}, clear=False), mock.patch("sys.stdout", io.StringIO()):
                self.cli_mod.cmd_chat(args)

        cm = self.tui_mod.CodeModeState()
        cm.chat.target_peer = {"id": "peer-a", "name": "Node-A", "host": "100.64.1.2", "port": 46810}
        cm.chat.history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        cm.draft, cm.editing = "next prompt", True
        with mock.patch.object(cm.chat, "request") as rm, mock.patch.object(self.tui_mod.threading, "Thread") as tm:
            def _sync(target=None, args=(), daemon=False):
                m = mock.Mock()
                m.start.side_effect = lambda: target(*args) if target else None
                return m

            tm.side_effect = _sync
            cm.prompt_key(10)
            rm.assert_called_once_with("next prompt")
        self.assertEqual((cm.draft, cm.chat.target_peer["id"], len(cm.chat.history)), ("", "peer-a", 2))
        with mock.patch.object(self.tui_mod.shutil, "which", return_value=None), mock.patch.object(self.tui_mod.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout="12345 llama-server -m /models/test.gguf --port 46810\n", stderr="")):
            units = self.tui_mod.get_systemd_units()
        self.assertTrue(any("llama-server" in u.name or "llama-server" in u.desc for u in units))

    def test_j8_live_ui_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "ui"
            ui_server.ui_install(prefix=str(prefix))
            httpd, _ = ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=str(prefix), allow_ephemeral_port=True)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                with mock.patch.dict(os.environ, {"XDG_DATA_HOME": tmp}, clear=False):
                    st, raw = _http_req(port, "GET", "/api/health")
                    self.assertEqual((st, json.loads(raw)["loopback_client"]), (200, True))
                    hdrs = {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}", "Host": f"127.0.0.1:{port}"}
                    for ev in ({"source": "user", "type": "message", "payload": {"text": "uat ping"}}, {"source": "systemone", "type": "decision", "payload": {"output_tokens": 0}}):
                        self.assertEqual(_http_req(port, "POST", "/api/sessions/uat-s1/events", json.dumps(ev).encode(), hdrs)[0], 200)
                    sg, rg = _http_req(port, "GET", "/api/sessions/uat-s1?after_seq=1")
                    evs = json.loads(rg)["events"]
                    self.assertEqual((sg, [e["seq"] for e in evs], evs[0]["source"]), (200, [2], "systemone"))
                    self.assertNotEqual(_http_req(port, "POST", "/api/stt/start", b"", {"Host": f"localhost:{port}", "Origin": f"http://localhost:{port}", "X-Sandrune-STT": "1", "Content-Type": "application/octet-stream", "Sec-Fetch-Site": "same-origin"})[0], 403)
                    self.assertEqual(_http_req(port, "POST", "/api/stt/start", b"", {"Host": "localhost", "Origin": "http://localhost", "X-Sandrune-STT": "1", "Content-Type": "application/octet-stream", "Sec-Fetch-Site": "same-origin"})[0], 403)
                    with mock.patch.object(ui_server, "_is_loopback_peer", return_value=False):
                        httpd.allow_tailnet = True  # type: ignore[attr-defined]
                        sr, rr = _http_req(port, "GET", "/api/health")
                        self.assertEqual((sr, json.loads(rr)["loopback_client"]), (200, False))
            finally:
                httpd.shutdown()
                httpd.server_close()
                t.join(timeout=3)

    def test_j9_systemone_mcp_and_swm(self) -> None:
        self.assertTrue(hasattr(mesh_router, "RouterHTTPServer") or hasattr(mesh_router, "MeshRouter"))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "mcp_servers.json"
            cfg.write_text('{"servers":{"demo":{"transport":"stdio","command":["echo"],"enabled":true,"read_only":false}}}\n', encoding="utf-8")
            os.chmod(cfg, 0o600)
            with mock.patch.object(mcp_bridge, "mcp_config_path", return_value=cfg), mock.patch.object(mcp_bridge, "_stdio_rpc_exchange") as rpc_m:
                with self.assertRaises(mcp_bridge.PreconditionFailedError):
                    mcp_bridge.call_mcp_tool("demo", "mutate", {"x": 1}, expected_state_hash="0" * 64, current_state={"x": 2})
                rpc_m.assert_not_called()
            reg = code_mode.SWMSkillRegistry(registry_dir=Path(tmp) / "skills")

            @code_mode.swm_skill("bound_ctx", precondition=lambda s: s.get("ctx", 0) > 0, postcondition=lambda before, after: after.get("ctx", 0) <= before.get("cap", 8192), description="Bound ctx to cap")
            def bound_ctx(s: dict, *, bad: bool = False) -> dict:
                return {**s, "ctx": s["cap"] * 2 if bad else min(s["ctx"], s["cap"])}

            rec = reg.register(bound_ctx, positive_traces=[{"step": i, "payload": "z" * 180} for i in range(4)], positive_states=[{"ctx": 16384, "cap": 8192}, {"ctx": 4096, "cap": 8192}], counterfactual_states=[{"ctx": 0, "cap": 8192}])
            self.assertEqual((rec["status"], reg.execute_skill("bound_ctx", {"ctx": 16384, "cap": 8192})["ctx"]), ("admitted", 8192))
            with self.assertRaises(code_mode.SWMPostconditionError):
                reg.execute_skill("bound_ctx", {"ctx": 4096, "cap": 8192}, bad=True)
            self.assertEqual(reg.get_record("bound_ctx")["status"], "quarantined")


if __name__ == "__main__":
    unittest.main()
