#!/usr/bin/env python3
"""
Unit and end-to-end tests for SandRunes Mesh (LAN mDNS + Tailnet peer discovery,
SSRF guardrails, CLI peers/serve --share, and Web GUI /api/peers + /api/chat/stream).
"""

from __future__ import annotations

import http.client
import http.server
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mesh  # noqa: E402
import ui_server  # noqa: E402


class _MockLlamaHandler(http.server.BaseHTTPRequestHandler):
    required_token: str | None = None
    seen_auth_headers: list[str | None] = []
    seen_health_auth: list[str | None] = []
    model_id: str = "qwen4-35b-a3b"

    def log_message(self, format: str, *args) -> None:
        return

    def _authorized(self) -> bool:
        auth = self.headers.get("Authorization")
        self.__class__.seen_auth_headers.append(auth)
        if not self.__class__.required_token:
            return True
        return auth == f"Bearer {self.__class__.required_token}"

    def do_GET(self) -> None:
        # Match real llama-server (server-http.cpp): /health is public; /v1/models requires API key.
        if self.path == "/health":
            self.__class__.seen_health_auth.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
            return
        if not self._authorized():
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"unauthorized"}')
            return
        if self.path == "/v1/models":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            body = json.dumps({"data": [{"id": self.__class__.model_id}]}).encode("utf-8")
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if not self._authorized():
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"unauthorized"}')
            return
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        frames = [
            {"choices": [{"delta": {"reasoning_content": "plan "}}]},
            {"choices": [{"delta": {"content": "hello from fleet"}}], "usage": {"completion_tokens": 3}},
        ]
        for ev in frames:
            self.wfile.write(b"data: " + json.dumps(ev).encode("utf-8") + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestSandruneMesh(unittest.TestCase):
    def test_host_classification_and_ssrf_guard(self) -> None:
        self.assertEqual(mesh.classify_mesh_host("127.0.0.1"), ("127.0.0.1", "loopback"))
        self.assertEqual(mesh.classify_mesh_host("localhost"), ("localhost", "loopback"))
        self.assertEqual(mesh.classify_mesh_host("100.64.0.5"), ("100.64.0.5", "tailnet"))
        self.assertEqual(mesh.classify_mesh_host("100.127.255.254"), ("100.127.255.254", "tailnet"))
        self.assertEqual(mesh.classify_mesh_host("fd7a:115c:a1e0::42"), ("fd7a:115c:a1e0::42", "tailnet"))
        self.assertEqual(mesh.classify_mesh_host("m4-air.tail1234.ts.net"), ("m4-air.tail1234.ts.net", "tailnet"))
        self.assertEqual(mesh.classify_mesh_host("192.168.1.42"), ("192.168.1.42", "lan"))
        self.assertEqual(mesh.classify_mesh_host("10.0.0.12"), ("10.0.0.12", "lan"))
        self.assertEqual(mesh.classify_mesh_host("172.20.10.4"), ("172.20.10.4", "lan"))
        self.assertEqual(mesh.classify_mesh_host("studio.local"), ("studio.local", "lan"))

        forbidden = [
            "169.254.169.254",
            "fe80::1",
            "8.8.8.8",
            "1.1.1.1",
            "0.0.0.0",
            "224.0.0.251",
            "evil.example",
            "127.0.0.1@evil.example",
            "100.63.255.255",
            "100.128.0.1",
            "192.168.1.1\nX-Inject: 1",
        ]
        for bad in forbidden:
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                mesh.classify_mesh_host(bad)

        ep = mesh.parse_mesh_target("http://100.64.10.20:8081")
        self.assertEqual((ep["host"], ep["port"], ep["transport"]), ("100.64.10.20", 8081, "tailnet"))
        with self.assertRaises(ValueError):
            mesh.parse_mesh_target("http://user:pass@100.64.10.20:8081")
        with self.assertRaises(ValueError):
            mesh.parse_mesh_target("http://100.64.10.20:8081/v1?x=1")

    def test_dns_pinning_ssrf_rebinding_offline_peer_and_strict_peer_id(self) -> None:
        # Strict peer_id validation rejects trailing newline or whitespace
        self.assertTrue(mesh.is_valid_peer_id("peer-0123456789ab"))
        self.assertFalse(mesh.is_valid_peer_id("peer-0123456789ab\n"))
        self.assertFalse(mesh.is_valid_peer_id(" peer-0123456789ab"))
        self.assertFalse(mesh.is_valid_peer_id("peer-0123456789ab "))

        # Rogue .local / .ts.net DNS resolving to metadata, link-local, or public IP MUST fail closed
        for bad_ip in ("169.254.169.254", "8.8.8.8", "fe80::1", "::ffff:169.254.169.254"):
            fake_infos = [(2, 1, 6, "", (bad_ip, 8080))]
            with mock.patch.object(mesh.socket, "getaddrinfo", return_value=fake_infos):
                with self.assertRaises(ValueError, msg=f"expected DNS rejection for {bad_ip}"):
                    mesh.resolve_and_pin_mesh_host("rogue.local", 8080)
                with self.assertRaises(ValueError, msg=f"expected DNS rejection for {bad_ip}"):
                    mesh.resolve_and_pin_mesh_host("rogue.tail1234.ts.net", 8080)

        # Split-DNS returning one private IP + one metadata IP MUST also fail closed
        mixed_infos = [
            (2, 1, 6, "", ("192.168.1.50", 8080)),
            (2, 1, 6, "", ("169.254.169.254", 8080)),
        ]
        with mock.patch.object(mesh.socket, "getaddrinfo", return_value=mixed_infos):
            with self.assertRaises(ValueError):
                mesh.resolve_and_pin_mesh_host("split.local", 8080)

        # Valid .local resolving to RFC1918 pins directly to the numeric IP and preserves Host header
        ok_infos = [(2, 1, 6, "", ("192.168.1.77", 8081))]
        with mock.patch.object(mesh.socket, "getaddrinfo", return_value=ok_infos):
            pinned = mesh.resolve_and_pin_mesh_host("studio.local", 8081)
            self.assertEqual(pinned["pinned_ip"], "192.168.1.77")
            self.assertEqual(pinned["host_header"], "studio.local:8081")
            conn, _ = mesh.open_pinned_mesh_connection("studio.local", 8081, scheme="https")
            self.assertIsInstance(conn, mesh._PinnedHTTPSConnection)
            self.assertEqual(conn.host, "192.168.1.77")
            self.assertEqual(conn._sni_host, "studio.local")
            conn.close()

        # resolve_peer_for_chat MUST reject offline and auth_required peers
        pid = mesh.make_peer_id("192.168.1.77", 8081)
        offline_peer = {
            "id": pid,
            "host": "192.168.1.77",
            "port": 8081,
            "scheme": "http",
            "status": "offline",
            "online": False,
            "source": "saved",
        }
        with self.assertRaises(ValueError):
            mesh.resolve_peer_for_chat(pid, [offline_peer])
        auth_peer = {**offline_peer, "status": "auth_required", "online": False}
        with self.assertRaises(ValueError):
            mesh.resolve_peer_for_chat(pid, [auth_peer])
        online_peer = {**offline_peer, "status": "online", "online": True}
        resolved = mesh.resolve_peer_for_chat(pid, [online_peer])
        self.assertEqual(resolved["pinned_ip"], "192.168.1.77")

    def test_mdns_wire_roundtrip(self) -> None:
        query = mesh.build_mdns_ptr_query()
        self.assertGreater(len(query), 12)
        pkt = mesh.build_mdns_service_response(
            "m4-air",
            "m4-air.local",
            "192.168.1.77",
            8081,
            {
                "v": "1",
                "node": "M4 Air",
                "arch": "arm64",
                "gpu": "Apple M4",
                "model": "qwen4-35b-a3b",
                "auth": "bearer",
                "ts": "100.64.1.9",
            },
        )
        peers = mesh.parse_mdns_response(pkt)
        self.assertEqual(len(peers), 1)
        p = peers[0]
        self.assertEqual(p["host"], "192.168.1.77")
        self.assertEqual(p["port"], 8081)
        self.assertEqual(p["transport"], "lan")
        self.assertEqual(p["name"], "M4 Air")
        self.assertEqual(p["gpu"], "Apple M4")
        self.assertEqual(p["advertised_model"], "qwen4-35b-a3b")
        self.assertTrue(p["auth_required"])
        self.assertEqual(p["tailnet_ip"], "100.64.1.9")

    def test_saved_peers_persistence_0600_and_tailnet_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "mesh_peers.json"
            saved = mesh.save_mesh_peer(
                "100.64.1.9", 8081, name="M4 Air", token="sr_secret_tok_123", path=cfg
            )
            self.assertEqual(saved["transport"], "tailnet")
            self.assertTrue(saved["has_token"])
            self.assertNotIn("token", saved)
            if os.name == "posix":
                mode = stat.S_IMODE(cfg.stat().st_mode)
                self.assertEqual(mode, 0o600)

            loaded = mesh.load_saved_peers(cfg)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["token"], "sr_secret_tok_123")
            self.assertTrue(mesh.remove_mesh_peer(saved["id"], path=cfg))
            self.assertEqual(mesh.load_saved_peers(cfg), [])

        mock_ts = {
            "Self": {"TailscaleIPs": ["100.64.0.1", "fd7a:115c:a1e0::1"]},
            "Peer": {
                "a": {"Online": True, "HostName": "m4-air", "DNSName": "m4-air.ts.net.", "TailscaleIPs": ["100.64.1.9"], "OS": "macOS"},
                "b": {"Online": False, "HostName": "offline-box", "DNSName": "offline.ts.net.", "TailscaleIPs": ["100.64.1.10"], "OS": "linux"},
                "c": {"Online": True, "HostName": "bad-ip", "TailscaleIPs": ["8.8.8.8"], "OS": "linux"},
            },
        }
        self.assertEqual(mesh.detect_local_tailnet_ip(mock_ts), "100.64.0.1")
        cands = mesh.discover_tailnet_candidates(ports=(8080,), ts_status=mock_ts)
        self.assertEqual(len(cands), 1)
        self.assertEqual((cands[0]["name"], cands[0]["host"], cands[0]["port"]), ("m4-air", "100.64.1.9", 8080))

    def test_live_probe_auth_and_ui_server_peer_chat_stream(self) -> None:
        _MockLlamaHandler.required_token = "sr_fleet_test_token"
        _MockLlamaHandler.seen_auth_headers = []
        _MockLlamaHandler.seen_health_auth = []
        _MockLlamaHandler.model_id = "qwen4-35b-a3b"
        llama_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockLlamaHandler)
        llama_port = llama_srv.server_port
        lt = threading.Thread(target=llama_srv.serve_forever, daemon=True)
        lt.start()

        try:
            # 1. Unauthenticated probe detects auth_required cleanly
            unauth = mesh.probe_mesh_peer({"host": "127.0.0.1", "port": llama_port, "name": "MockPeer"})
            self.assertEqual(unauth["status"], "auth_required")
            self.assertTrue(unauth["auth_required"])

            # 2. Authenticated probe returns online + loaded model AND never leaks token on /health
            auth_ok = mesh.probe_mesh_peer(
                {"host": "127.0.0.1", "port": llama_port, "name": "MockPeer", "token": "sr_fleet_test_token"}
            )
            self.assertEqual(auth_ok["status"], "online")
            self.assertEqual(auth_ok["models"], ["qwen4-35b-a3b"])
            self.assertIsNotNone(auth_ok["latency_ms"])
            self.assertTrue(all(h is None for h in _MockLlamaHandler.seen_health_auth))

            # 3. End-to-end ui_server /api/peers + /api/chat/stream via peer_id
            with tempfile.TemporaryDirectory() as td:
                cfg_dir = Path(td)
                with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(cfg_dir)}):
                    saved = mesh.save_mesh_peer(
                        "127.0.0.1", llama_port, name="MockFleet", token="sr_fleet_test_token"
                    )
                    provider = ui_server.LiveProbeProvider(ui_meta={"version": "test"})
                    ui_srv = ui_server._SandruneUIHTTPServer(("127.0.0.1", 0), b"<html></html>", provider)
                    ui_port = ui_srv.server_port
                    ut = threading.Thread(target=ui_srv.serve_forever, daemon=True)
                    ut.start()
                    try:
                        conn = http.client.HTTPConnection("127.0.0.1", ui_port, timeout=10)
                        try:
                            # GET /api/peers never leaks token
                            conn.request("GET", "/api/peers?refresh=1")
                            resp = conn.getresponse()
                            self.assertEqual(resp.status, 200)
                            body = json.loads(resp.read().decode("utf-8"))
                            self.assertNotIn("sr_fleet_test_token", json.dumps(body))
                            found = [p for p in body["peers"] if p["id"] == saved["id"]]
                            self.assertEqual(len(found), 1)
                            self.assertTrue(found[0]["online"])
                            self.assertTrue(found[0]["has_token"])

                            # POST /api/peers rejects public SSRF target
                            bad_payload = json.dumps({"action": "add", "address": "http://169.254.169.254:80"})
                            conn.request(
                                "POST",
                                "/api/peers",
                                bad_payload,
                                {
                                    "Content-Type": "application/json",
                                    "Origin": f"http://127.0.0.1:{ui_port}",
                                },
                            )
                            bad_resp = conn.getresponse()
                            _ = bad_resp.read()
                            self.assertEqual(bad_resp.status, 400)

                            # POST /api/chat/stream routes via verified peer_id with Bearer auth
                            chat_payload = json.dumps({
                                "peer_id": saved["id"],
                                "model": "qwen4-35b-a3b",
                                "prompt": "ping",
                            })
                            conn.request(
                                "POST",
                                "/api/chat/stream",
                                chat_payload,
                                {
                                    "Content-Type": "application/json",
                                    "Origin": f"http://127.0.0.1:{ui_port}",
                                },
                            )
                            c_resp = conn.getresponse()
                            self.assertEqual(c_resp.status, 200)
                            raw_sse = c_resp.read().decode("utf-8")
                            self.assertIn("hello from fleet", raw_sse)
                            self.assertIn('"done": true', raw_sse)
                            self.assertIn("Bearer sr_fleet_test_token", _MockLlamaHandler.seen_auth_headers)
                        finally:
                            conn.close()
                    finally:
                        ui_srv.shutdown()
                        ui_srv.server_close()
        finally:
            llama_srv.shutdown()
            llama_srv.server_close()

    def test_cli_peers_add_remove_and_help(self) -> None:
        cli = _REPO_ROOT / "tools" / "sandrune" / "sandrune"
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, XDG_CONFIG_HOME=td)
            res = subprocess.run(
                [sys.executable, str(cli), "peers", "--add", "100.64.2.3:8081", "--name", "Deck", "--json"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            added = json.loads(res.stdout)
            self.assertEqual(added["peer"]["transport"], "tailnet")
            pid = added["peer"]["id"]

            rm = subprocess.run(
                [sys.executable, str(cli), "peers", "--remove", pid, "--json"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(rm.returncode, 0, rm.stderr + rm.stdout)
            self.assertTrue(json.loads(rm.stdout)["removed"])

            # Public internet host rejected cleanly
            bad = subprocess.run(
                [sys.executable, str(cli), "peers", "--add", "evil.example:8080"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)

    def test_security_audit_hardening_regressions(self) -> None:
        # 1. IPv6 zone IDs and port 0 coercion rejected (Helium #2, NEW-12)
        with self.assertRaises(ValueError):
            mesh.classify_mesh_host("fd12::1%eth0")
        with self.assertRaises(ValueError):
            mesh.parse_mesh_target("http://127.0.0.1:0")

        # 2. Saved token bound to (pinned_ip, scheme) — LAN spoof & HTTPS->HTTP downgrade blocked (P1-1, P2-6, NEW-8)
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "mesh_peers.json"
            saved = mesh.save_mesh_peer(
                "studio.local",
                8080,
                scheme="https",
                token="sr_super_secret",
                pinned_ip="192.168.1.50",
                path=cfg,
            )
            self.assertEqual(saved["pinned_ip"], "192.168.1.50")

            # Attacker resolves studio.local to different RFC1918 IP -> token quarantined & refused
            fake_infos = [(2, 1, 6, "", ("192.168.1.99", 8080))]
            online_peer = {
                "id": saved["id"],
                "host": "studio.local",
                "port": 8080,
                "scheme": "https",
                "status": "online",
                "online": True,
                "source": "saved",
            }
            with mock.patch("socket.getaddrinfo", return_value=fake_infos):
                with self.assertRaises(ValueError):
                    mesh.resolve_peer_for_chat(saved["id"], [online_peer], saved_path=cfg)

            # Scheme downgrade (https -> http) -> refused
            http_downgrade = {**online_peer, "scheme": "http"}
            good_infos = [(2, 1, 6, "", ("192.168.1.50", 8080))]
            with mock.patch("socket.getaddrinfo", return_value=good_infos):
                with self.assertRaises(ValueError):
                    mesh.resolve_peer_for_chat(saved["id"], [http_downgrade], saved_path=cfg)

            # Untrusted auto-discovered mDNS peer blocked when trusted_only=True (NEW-2)
            mdns_peer = {
                "id": mesh.make_peer_id("192.168.1.88", 8080),
                "host": "192.168.1.88",
                "port": 8080,
                "scheme": "http",
                "transport": "lan",
                "status": "online",
                "online": True,
                "source": "mdns",
            }
            with self.assertRaises(ValueError):
                mesh.resolve_peer_for_chat(mdns_peer["id"], [mdns_peer], saved_path=cfg, trusted_only=True)

        # 3. _is_local_host_header rejects bracketed IPv6 trailing garbage (NEW-11)
        self.assertTrue(ui_server._is_local_host_header("[::1]"))
        self.assertTrue(ui_server._is_local_host_header("[::1]:8090"))
        self.assertFalse(ui_server._is_local_host_header("[::1]evil"))
        self.assertFalse(ui_server._is_local_host_header("[::1]:abc"))

        # 4. Web GUI rejects cross-site GET /api/peers?refresh=1 (P2-7)
        provider = ui_server.LiveProbeProvider(ui_meta={"version": "test"})
        ui_srv = ui_server._SandruneUIHTTPServer(("127.0.0.1", 0), b"<html></html>", provider)
        ut = threading.Thread(target=ui_srv.serve_forever, daemon=True)
        ut.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", ui_srv.server_port, timeout=5)
            try:
                conn.request("GET", "/api/peers?refresh=1", headers={"Sec-Fetch-Site": "cross-site"})
                resp = conn.getresponse()
                _ = resp.read()
                self.assertEqual(resp.status, 403)
            finally:
                conn.close()
        finally:
            ui_srv.shutdown()
            ui_srv.server_close()

        # 5. CLI --token-stdin + comma-separated --spec-type + leading-dash --share-name (NEW-3, NEW-10, Helium #3)
        cli = _REPO_ROOT / "tools" / "sandrune" / "sandrune"
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, XDG_CONFIG_HOME=td)
            r_in = subprocess.run(
                [sys.executable, str(cli), "peers", "--add", "100.64.2.9:8081", "--token-stdin", "--json"],
                input="sr_stdin_secret_token\n",
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_in.returncode, 0, r_in.stderr + r_in.stdout)
            self.assertTrue(json.loads(r_in.stdout)["peer"]["has_token"])

            dummy = Path(td) / "model.gguf"
            dummy.write_bytes(b"GGUF" + b"\x00" * 64)
            r_spec = subprocess.run(
                [sys.executable, str(cli), "serve", str(dummy), "--alias", "m1", "--spec-type", "ngram-mod,dflash", "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(r_spec.returncode, 0)
            self.assertIn("requires --draft-model", r_spec.stderr)

            r_dash = subprocess.run(
                [sys.executable, str(cli), "serve", str(dummy), "--alias", "m1", "--share-name", "-evil", "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(r_dash.returncode, 0)
            self.assertIn("--share-name", r_dash.stderr)

    def test_remove_mesh_peer_preserves_pinned_ip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "mesh_peers.json"
            a = mesh.save_mesh_peer(
                "studio.local",
                8081,
                name="StudioA",
                token="tok_a",
                pinned_ip="192.168.1.10",
                path=cfg,
            )
            b = mesh.save_mesh_peer(
                "mini.local",
                8082,
                name="MiniB",
                token="tok_b",
                pinned_ip="192.168.1.20",
                path=cfg,
            )
            self.assertTrue(mesh.remove_mesh_peer(b["id"], path=cfg))
            remaining = mesh.load_saved_peers(cfg)
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0]["id"], a["id"])
            self.assertEqual(remaining[0]["pinned_ip"], "192.168.1.10")
            self.assertEqual(remaining[0]["token"], "tok_a")

    def test_shared_mesh_ssrf_conformance_vectors(self) -> None:
        import mcp_bridge

        vec_path = _REPO_ROOT / "tests" / "mesh_ssrf_vectors.json"
        vectors = json.loads(vec_path.read_text(encoding="utf-8"))

        for case in vectors["allowed_hosts"]:
            canon, transport = mesh.classify_mesh_host(case["input"])
            self.assertEqual(canon, case["canonical"], case)
            self.assertEqual(transport, case["transport"], case)

        for bad in vectors["rejected_hosts"]:
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                mesh.classify_mesh_host(bad)

        for case in vectors["peer_ids"]:
            self.assertEqual(mesh.make_peer_id(case["host"], case["port"]), case["expected"], case)

        for case in vectors["dns_pinning_cases"]:
            infos = [
                (10 if ":" in ip else 2, 1, 6, "", (ip, case["port"]))
                for ip in case["resolved_ips"]
            ]
            with mock.patch.object(mesh.socket, "getaddrinfo", return_value=infos):
                if case["expect_ok"]:
                    pinned = mesh.resolve_and_pin_mesh_host(
                        case["host"],
                        case["port"],
                        expected_pinned_ip=case["expected_pinned_ip"],
                    )
                    self.assertEqual(pinned["pinned_ip"], case["expect_pinned_ip"], case["name"])
                    mcp_pinned = mcp_bridge._resolve_mcp_http_url(
                        f"http://{case['host']}:{case['port']}/mcp",
                        expected_pinned_ip=case["expected_pinned_ip"],
                    )
                    self.assertEqual(mcp_pinned["pinned_ip"], case["expect_pinned_ip"], case["name"])
                else:
                    with self.assertRaises(ValueError, msg=case["name"]):
                        mesh.resolve_and_pin_mesh_host(
                            case["host"],
                            case["port"],
                            expected_pinned_ip=case["expected_pinned_ip"],
                        )
                    with self.assertRaises(ValueError, msg=case["name"]):
                        mcp_bridge._resolve_mcp_http_url(
                            f"http://{case['host']}:{case['port']}/mcp",
                            expected_pinned_ip=case["expected_pinned_ip"],
                        )

    def test_discover_mesh_peers_suppresses_offline_mdns_ghost_with_online_tailnet_twin(self) -> None:
        mdns_twin = {
            "id": "lan-twin",
            "host": "192.168.1.75",
            "port": 46810,
            "scheme": "http",
            "transport": "lan",
            "base_url": "http://192.168.1.75:18080",
            "name": "Mesh Twin",
            "tailnet_ip": "100.64.0.42",
            "source": "mdns",
        }
        mdns_solo = {
            "id": "lan-solo",
            "host": "192.168.1.99",
            "port": 18080,
            "scheme": "http",
            "transport": "lan",
            "base_url": "http://192.168.1.99:18080",
            "name": "Solo Box",
            "source": "mdns",
        }
        ts_online = {
            "id": "ts-twin",
            "host": "100.64.0.42",
            "port": 46796,
            "scheme": "http",
            "transport": "tailnet",
            "base_url": "http://100.64.0.42:46796",
            "name": "Mesh Twin",
            "source": "tailnet",
        }

        def _fake_probe(cand, timeout_s=1.0):
            out = dict(cand)
            out["status"] = "online" if cand["host"] == "100.64.0.42" else "offline"
            out["latency_ms"] = 12.0 if out["status"] == "online" else None
            return out

        with mock.patch.object(mesh, "load_saved_peers", return_value=[]), \
                mock.patch.object(mesh, "parse_env_peers", return_value=[]), \
                mock.patch.object(mesh, "discover_mdns_peers", return_value=[mdns_twin, mdns_solo]), \
                mock.patch.object(mesh, "discover_tailnet_candidates", return_value=[ts_online]), \
                mock.patch.object(mesh, "probe_mesh_peer", side_effect=_fake_probe):
            res = mesh.discover_mesh_peers(include_mdns=True, include_tailnet=True, include_local=False)

        ids = {p["id"] for p in res}
        self.assertIn("ts-twin", ids)
        self.assertNotIn("lan-twin", ids)
        self.assertIn("lan-solo", ids)


if __name__ == "__main__":
    unittest.main()
