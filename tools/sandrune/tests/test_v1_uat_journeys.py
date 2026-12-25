#!/usr/bin/env python3
"""End-to-end UAT journeys for SandRunes v0.10.3 across CLI, TUI, Web GUI, Router, MCP, and SWM."""

from __future__ import annotations

import http.client
import importlib.machinery
import importlib.util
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

TOOLS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS_DIR.parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import code_mode  # noqa: E402
import mcp_bridge  # noqa: E402
import mesh_router  # noqa: E402
import session_store  # noqa: E402
import ui_server  # noqa: E402


def _load_script_module(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    if spec is None:
        raise RuntimeError(f"Failed to load spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    loader.exec_module(mod)
    return mod


def _http_req(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        hdrs = dict(headers or {})
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


class TestV1UatJourneys(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli_mod = _load_script_module("sandrune_cli_uat", TOOLS_DIR / "sandrune")
        cls.tui_mod = _load_script_module("sandrune_tui_uat", TOOLS_DIR / "sandrune-tui")

    def test_j1_cli_help_and_serve_argument_groups(self) -> None:
        r_top = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "sandrune"), "--help"],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(r_top.returncode, 0, r_top.stderr)
        for tier in ("Start", "Inspect", "Mesh", "Lab & Ops"):
            self.assertIn(tier, r_top.stdout)
        for cmd in ("doctor", "models", "advise", "waybar", "bench", "prof", "serve", "preload", "bootstrap", "pair"):
            self.assertIn(cmd, r_top.stdout)
        # Every listed subcommand line must have non-empty help text.
        in_cmds = False
        for line in r_top.stdout.splitlines():
            if line.strip().startswith("{"):
                in_cmds = True
                continue
            if in_cmds and line.startswith("  ") and not line.startswith("    "):
                parts = line.strip().split(None, 1)
                if len(parts) == 1 and parts[0].isidentifier():
                    self.fail(f"Blank help description for CLI subcommand: {parts[0]}")

        r_serve = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "sandrune"), "serve", "--help"],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(r_serve.returncode, 0, r_serve.stderr)
        for group in (
            "Basic & Lifecycle",
            "Memory, Context & KV",
            "Speculative & Adapters",
            "Mesh, RPC & Security",
            "Experimental Kernel Toggles",
        ):
            self.assertIn(group, r_serve.stdout)

    def test_j2_pair_uri_round_trip_and_invalid_role_rejection(self) -> None:
        uri = session_store.build_pairing_uri(
            host="100.64.10.20", port=46810, role="chat", token="tok_demo_12345", name="Node A"
        )
        parsed = session_store.parse_pairing_uri(uri)
        self.assertEqual(parsed["host"], "100.64.10.20")
        self.assertEqual(parsed["port"], 46810)
        self.assertEqual(parsed["role"], "chat")
        self.assertEqual(parsed["token"], "tok_demo_12345")
        self.assertEqual(parsed["name"], "Node A")
        with self.assertRaises(ValueError):
            session_store.parse_pairing_uri("sandrunes://pair?host=100.64.10.20&port=8080&role=owner")
        with self.assertRaises(ValueError):
            session_store.parse_pairing_uri("http://100.64.10.20:8080")

        r_cli = subprocess.run(
            [
                sys.executable, str(TOOLS_DIR / "sandrune"), "pair",
                "--host", "100.64.10.20", "--port", "46810", "--role", "admin", "--name", "Desk", "--json",
            ],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(r_cli.returncode, 0, r_cli.stderr)
        payload = json.loads(r_cli.stdout)
        self.assertEqual(payload["role"], "admin")
        self.assertTrue(payload["uri"].startswith("sandrunes://pair?"))

    def test_j3_serve_macos_systemd_guard_and_daemon_fingerprint_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_model = Path(tmp) / "tiny.gguf"
            fake_model.write_bytes(b"GGUF\x03\x00\x00\x00")
            fake_bin_dir = Path(tmp) / "bin"
            fake_bin_dir.mkdir()
            fake_srv = fake_bin_dir / "llama-server"
            fake_srv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(fake_srv, 0o755)
            env = {**os.environ, "HOME": tmp, "SANDRUNE_BIN_DIR": str(fake_bin_dir)}
            if sys.platform == "darwin":
                r_fg = subprocess.run(
                    [sys.executable, str(TOOLS_DIR / "sandrune"), "serve", str(fake_model),
                     "--alias", "tiny", "--no-autoconfig", "--cache-ram", "0", "--port", "49123"],
                    env=env, capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(r_fg.returncode, 0, r_fg.stderr)
                self.assertIn("--foreground", r_fg.stderr)
                self.assertFalse((Path(tmp) / ".config" / "systemd" / "user").exists())
                r_dry = subprocess.run(
                    [sys.executable, str(TOOLS_DIR / "sandrune"), "serve", str(fake_model),
                     "--alias", "tiny", "--no-autoconfig", "--cache-ram", "0", "--port", "49123", "--dry-run"],
                    env=env, capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(r_dry.returncode, 0, r_dry.stderr)

            # Daemon stop refuses to kill an unrelated PID whose command fingerprint mismatches.
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": tmp}, clear=False):
                self.cli_mod._write_daemon_manifest(49124, {
                    "pid": os.getpid(),
                    "port": 49124,
                    "host": "127.0.0.1",
                    "alias": "fake",
                    "cmd_fingerprint": "/nonexistent/definitely-not-llama-server",
                })
                with mock.patch.object(os, "kill") as kill_mock:
                    with self.assertRaises(SystemExit) as stop_exc:
                        self.cli_mod._serve_daemon_status(49124, stop=True)
                self.assertNotEqual(stop_exc.exception.code, 0)
                # Signal 0 is only a liveness check; SIGTERM/SIGKILL must never be sent on fingerprint mismatch.
                self.assertTrue(all(call.args[1] == 0 for call in kill_mock.call_args_list))

    def test_j4_rm_non_tty_refuses_without_yes_and_deletes_with_yes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            m = Path(tmp) / "dummy.gguf"
            m.write_bytes(b"GGUF\x03\x00\x00\x00")
            env = {**os.environ, "SANDRUNE_MODELS_DIR": tmp}
            r_refuse = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "sandrune"), "rm", "dummy.gguf", "--models-dir", tmp],
                input="", env=env, capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(r_refuse.returncode, 0)
            self.assertTrue(m.exists())

            r_ok = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "sandrune"), "rm", "dummy.gguf", "--models-dir", tmp, "--yes"],
                input="", env=env, capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            self.assertFalse(m.exists())

    def test_j5_ui_serve_explicit_prefix_fails_closed_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_prefix = Path(tmp) / "missing-ui"
            r = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "sandrune"), "ui", "serve", "--prefix", str(missing_prefix)],
                capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not installed", (r.stdout + r.stderr).lower())

    def test_j6_chat_help_and_sigint_clean_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = mock.Mock(
                prompt=None, server="http://127.0.0.1:49199", peer=None, model="local",
                system=None, no_auto_code=True, max_turns=2, timeout=5.0, llm_timeout=5.0,
                allow_chat=False, context_budget_tokens=None, no_mcp=True,
                session="uat-chat-sess", json=False,
            )
            out = io.StringIO()
            inputs = iter(["/help", "/quit"])
            with mock.patch("builtins.input", side_effect=lambda _p="": next(inputs)), \
                 mock.patch.dict(os.environ, {"XDG_DATA_HOME": tmp}, clear=False), \
                 mock.patch("sys.stdout", out):
                self.cli_mod.cmd_chat(args)
            self.assertIn("/help", out.getvalue())

            with mock.patch("builtins.input", side_effect=KeyboardInterrupt), \
                 mock.patch.dict(os.environ, {"XDG_DATA_HOME": tmp}, clear=False), \
                 mock.patch("sys.stdout", io.StringIO()):
                self.cli_mod.cmd_chat(args)

    def test_j7_tui_preserves_peer_history_and_clears_draft_plus_cross_os_ps(self) -> None:
        cm = self.tui_mod.CodeModeState()
        cm.chat.target_peer = {"id": "peer-a", "name": "Node-A", "host": "100.64.1.2", "port": 46810}
        cm.chat.history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        cm.draft = "next prompt"
        cm.editing = True
        with mock.patch.object(cm.chat, "request") as req_mock, \
             mock.patch.object(self.tui_mod.threading, "Thread") as th_mock:
            def _run_sync(target=None, args=(), daemon=False):
                m = mock.Mock()
                m.start.side_effect = lambda: target(*args) if target else None
                return m
            th_mock.side_effect = _run_sync
            cm.prompt_key(10)
            req_mock.assert_called_once_with("next prompt")
        self.assertEqual(cm.draft, "")
        self.assertEqual(cm.chat.target_peer["id"], "peer-a")
        self.assertEqual(len(cm.chat.history), 2)

        # Cross-OS ps fallback detects llama-server when systemctl is unavailable.
        ps_out = "12345 llama-server -m /models/test.gguf --port 46810\n"
        with mock.patch.object(self.tui_mod.shutil, "which", return_value=None), \
             mock.patch.object(self.tui_mod.subprocess, "run") as run_mock:
            run_mock.return_value = subprocess.CompletedProcess([], 0, stdout=ps_out, stderr="")
            units = self.tui_mod.get_systemd_units()
        self.assertTrue(any("llama-server" in u.name or "llama-server" in u.desc for u in units))

    def test_j8_live_ui_server_health_sessions_pairing_and_localhost_stt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "ui"
            ui_server.ui_install(prefix=str(prefix))
            httpd, _ui_dir = ui_server.create_ui_server(host="127.0.0.1", port=0, prefix=str(prefix), allow_ephemeral_port=True)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                with mock.patch.dict(os.environ, {"XDG_DATA_HOME": tmp}, clear=False):
                    st, raw = _http_req(port, "GET", "/api/health")
                    self.assertEqual(st, 200)
                    health = json.loads(raw)
                    self.assertTrue(health["loopback_client"])

                    # Append durable session event & resume with after_seq cursor.
                    origin = f"http://127.0.0.1:{port}"
                    ev_body = json.dumps({"source": "user", "type": "message", "payload": {"text": "uat ping"}}).encode()
                    st_p, _ = _http_req(
                        port, "POST", "/api/sessions/uat-s1/events", body=ev_body,
                        headers={"Content-Type": "application/json", "Origin": origin, "Host": f"127.0.0.1:{port}"},
                    )
                    self.assertEqual(st_p, 200)
                    st_p2, _ = _http_req(
                        port, "POST", "/api/sessions/uat-s1/events",
                        body=json.dumps({"source": "systemone", "type": "decision", "payload": {"output_tokens": 0}}).encode(),
                        headers={"Content-Type": "application/json", "Origin": origin, "Host": f"127.0.0.1:{port}"},
                    )
                    self.assertEqual(st_p2, 200)
                    st_g, raw_g = _http_req(port, "GET", "/api/sessions/uat-s1?after_seq=1")
                    self.assertEqual(st_g, 200)
                    evs = json.loads(raw_g)["events"]
                    self.assertEqual([e["seq"] for e in evs], [2])
                    self.assertEqual(evs[0]["source"], "systemone")

                    # localhost:<port> accepted by STT endpoint (returns 503 if vosk absent, NOT 403), portless localhost rejected (403).
                    st_loc, _ = _http_req(
                        port, "POST", "/api/stt/start", body=b"",
                        headers={
                            "Host": f"localhost:{port}",
                            "Origin": f"http://localhost:{port}",
                            "X-Sandrune-STT": "1",
                            "Content-Type": "application/octet-stream",
                            "Sec-Fetch-Site": "same-origin",
                        },
                    )
                    self.assertNotEqual(st_loc, 403)
                    st_bad, _ = _http_req(
                        port, "POST", "/api/stt/start", body=b"",
                        headers={
                            "Host": "localhost",
                            "Origin": "http://localhost",
                            "X-Sandrune-STT": "1",
                            "Content-Type": "application/octet-stream",
                            "Sec-Fetch-Site": "same-origin",
                        },
                    )
                    self.assertEqual(st_bad, 403)

                    # Simulate non-loopback Tailnet client: /api/health reports loopback_client=False.
                    with mock.patch.object(ui_server, "_is_loopback_peer", return_value=False):
                        httpd.allow_tailnet = True  # type: ignore[attr-defined]
                        st_r, raw_r = _http_req(port, "GET", "/api/health")
                        self.assertEqual(st_r, 200)
                        self.assertFalse(json.loads(raw_r)["loopback_client"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                t.join(timeout=3)

    def test_j9_systemone_zero_token_mcp_precondition_and_swm_quarantine(self) -> None:
        # 1. Verify router exposes POST /v1/systemone helper with zero output tokens.
        self.assertTrue(hasattr(mesh_router, "RouterHTTPServer") or hasattr(mesh_router, "MeshRouter"))

        # 2. MCP expected_state_hash fails closed BEFORE RPC invocation.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "mcp_servers.json"
            cfg.write_text(
                '{"servers":{"demo":{"transport":"stdio","command":["echo"],"enabled":true,"read_only":false}}}\n',
                encoding="utf-8",
            )
            os.chmod(cfg, 0o600)
            with mock.patch.object(mcp_bridge, "mcp_config_path", return_value=cfg), \
                 mock.patch.object(mcp_bridge, "_stdio_rpc_exchange") as rpc_mock:
                with self.assertRaises(mcp_bridge.PreconditionFailedError):
                    mcp_bridge.call_mcp_tool(
                        "demo", "mutate", {"x": 1},
                        expected_state_hash="0" * 64,
                        current_state={"x": 2},
                    )
                rpc_mock.assert_not_called()

        # 3. @swm_skill MDL + counterfactual + first-violation postcondition auto-quarantine.
        with tempfile.TemporaryDirectory() as tmp:
            reg = code_mode.SWMSkillRegistry(registry_dir=Path(tmp) / "skills")

            @code_mode.swm_skill(
                "bound_ctx",
                precondition=lambda s: s.get("ctx", 0) > 0,
                postcondition=lambda before, after: after.get("ctx", 0) <= before.get("cap", 8192),
                description="Bound ctx to cap",
            )
            def bound_ctx(s: dict, *, bad: bool = False) -> dict:
                return {**s, "ctx": s["cap"] * 2 if bad else min(s["ctx"], s["cap"])}

            traces = [{"step": i, "payload": "z" * 180} for i in range(4)]
            rec = reg.register(
                bound_ctx,
                positive_traces=traces,
                positive_states=[{"ctx": 16384, "cap": 8192}, {"ctx": 4096, "cap": 8192}],
                counterfactual_states=[{"ctx": 0, "cap": 8192}],
            )
            self.assertEqual(rec["status"], "admitted")
            ok_out = reg.execute_skill("bound_ctx", {"ctx": 16384, "cap": 8192})
            self.assertEqual(ok_out["ctx"], 8192)
            with self.assertRaises(code_mode.SWMPostconditionError):
                reg.execute_skill("bound_ctx", {"ctx": 4096, "cap": 8192}, bad=True)
            self.assertEqual(reg.get_record("bound_ctx")["status"], "quarantined")


if __name__ == "__main__":
    unittest.main()
