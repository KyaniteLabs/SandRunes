#!/usr/bin/env python3
"""Unit and E2E tests for SandRunes Mesh (mDNS/Tailnet discovery, SSRF guards, CLI, Web GUI)."""

from __future__ import annotations

import http.client
import http.server
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from tests import _test_support as _ts  # noqa: E402
import mesh  # noqa: E402
import ui_server  # noqa: E402


class _MockLlamaHandler(http.server.BaseHTTPRequestHandler):
    required_token: str | None = None
    seen_auth_headers: list[str | None] = []
    seen_health_auth: list[str | None] = []
    model_id: str = "qwen4-35b-a3b"

    def log_message(self, *_: object) -> None:
        return

    def _authorized(self) -> bool:
        auth = self.headers.get("Authorization")
        self.__class__.seen_auth_headers.append(auth)
        return (not self.__class__.required_token) or auth == f"Bearer {self.__class__.required_token}"

    def _send_json(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.__class__.seen_health_auth.append(self.headers.get("Authorization"))
            self._send_json(200, b'{"status":"ok"}')
            return
        if not self._authorized():
            self._send_json(401, b'{"error":"unauthorized"}')
            return
        if self.path == "/v1/models":
            self._send_json(200, json.dumps({"data": [{"id": self.__class__.model_id}]}).encode("utf-8"))
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if not self._authorized():
            self._send_json(401, b'{"error":"unauthorized"}')
            return
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for ev in ({"choices": [{"delta": {"reasoning_content": "plan "}}]}, {"choices": [{"delta": {"content": "hello from fleet"}}], "usage": {"completion_tokens": 3}}):
            self.wfile.write(b"data: " + json.dumps(ev).encode("utf-8") + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestSandruneMesh(unittest.TestCase):
    def test_host_classification_and_ssrf_guard(self) -> None:
        allowed = (
            ("127.0.0.1", "loopback"), ("localhost", "loopback"), ("100.64.0.5", "tailnet"),
            ("100.127.255.254", "tailnet"), ("fd7a:115c:a1e0::42", "tailnet"), ("m4-air.tail1234.ts.net", "tailnet"),
            ("192.168.1.42", "lan"), ("10.0.0.12", "lan"), ("172.20.10.4", "lan"), ("studio.local", "lan"),
        )
        for host, transport in allowed:
            with self.subTest(host=host):
                self.assertEqual(mesh.classify_mesh_host(host), (host, transport))
        for bad in ("169.254.169.254", "fe80::1", "8.8.8.8", "1.1.1.1", "0.0.0.0", "224.0.0.251", "evil.example", "127.0.0.1@evil.example", "100.63.255.255", "100.128.0.1", "192.168.1.1\nX-Inject: 1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mesh.classify_mesh_host(bad)
        ep = mesh.parse_mesh_target("http://100.64.10.20:8081")
        self.assertEqual((ep["host"], ep["port"], ep["transport"]), ("100.64.10.20", 8081, "tailnet"))
        for bad_url in ("http://user:pass@100.64.10.20:8081", "http://100.64.10.20:8081/v1?x=1"):
            with self.assertRaises(ValueError):
                mesh.parse_mesh_target(bad_url)

    def test_dns_pinning_ssrf_rebinding_offline_peer_and_strict_peer_id(self) -> None:
        self.assertTrue(mesh.is_valid_peer_id("peer-0123456789ab"))
        for bad_id in ("peer-0123456789ab\n", " peer-0123456789ab", "peer-0123456789ab "):
            self.assertFalse(mesh.is_valid_peer_id(bad_id))
        for bad_ip in ("169.254.169.254", "8.8.8.8", "fe80::1", "::ffff:169.254.169.254"):
            with mock.patch.object(mesh.socket, "getaddrinfo", return_value=[(2, 1, 6, "", (bad_ip, 8080))]):
                for host in ("rogue.local", "rogue.tail1234.ts.net"):
                    with self.assertRaises(ValueError, msg=f"{host} -> {bad_ip}"):
                        mesh.resolve_and_pin_mesh_host(host, 8080)
        mixed = [(2, 1, 6, "", ("192.168.1.50", 8080)), (2, 1, 6, "", ("169.254.169.254", 8080))]
        with mock.patch.object(mesh.socket, "getaddrinfo", return_value=mixed), self.assertRaises(ValueError):
            mesh.resolve_and_pin_mesh_host("split.local", 8080)
        with mock.patch.object(mesh.socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("192.168.1.77", 8081))]):
            pinned = mesh.resolve_and_pin_mesh_host("studio.local", 8081)
            self.assertEqual((pinned["pinned_ip"], pinned["host_header"]), ("192.168.1.77", "studio.local:8081"))
            conn, _ = mesh.open_pinned_mesh_connection("studio.local", 8081, scheme="https")
            self.assertIsInstance(conn, mesh._PinnedHTTPSConnection)
            self.assertEqual((conn.host, conn._sni_host), ("192.168.1.77", "studio.local"))
            conn.close()
        pid = mesh.make_peer_id("192.168.1.77", 8081)
        base_peer = {"id": pid, "host": "192.168.1.77", "port": 8081, "scheme": "http", "source": "saved"}
        for st in ("offline", "auth_required"):
            with self.assertRaises(ValueError):
                mesh.resolve_peer_for_chat(pid, [{**base_peer, "status": st, "online": False}])
        self.assertEqual(mesh.resolve_peer_for_chat(pid, [{**base_peer, "status": "online", "online": True}])["pinned_ip"], "192.168.1.77")

    def test_mdns_wire_roundtrip_and_persistence(self) -> None:
        self.assertGreater(len(mesh.build_mdns_ptr_query()), 12)
        pkt = mesh.build_mdns_service_response("m4-air", "m4-air.local", "192.168.1.77", 8081, {"v": "1", "node": "M4 Air", "arch": "arm64", "gpu": "Apple M4", "model": "qwen4-35b-a3b", "auth": "bearer", "ts": "100.64.1.9"})
        peers = mesh.parse_mdns_response(pkt)
        self.assertEqual(len(peers), 1)
        p = peers[0]
        self.assertEqual((p["host"], p["port"], p["transport"], p["name"], p["gpu"], p["advertised_model"], p["auth_required"], p["tailnet_ip"]),
                         ("192.168.1.77", 8081, "lan", "M4 Air", "Apple M4", "qwen4-35b-a3b", True, "100.64.1.9"))
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "mesh_peers.json"
            saved = mesh.save_mesh_peer("100.64.1.9", 8081, name="M4 Air", token="sr_secret_tok_123", path=cfg)
            self.assertEqual((saved["transport"], saved["has_token"]), ("tailnet", True))
            self.assertNotIn("token", saved)
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(cfg.stat().st_mode), 0o600)
            loaded = mesh.load_saved_peers(cfg)
            self.assertEqual((len(loaded), loaded[0]["token"]), (1, "sr_secret_tok_123"))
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
        self.assertEqual((len(cands), cands[0]["name"], cands[0]["host"], cands[0]["port"]), (1, "m4-air", "100.64.1.9", 8080))

    def test_live_probe_auth_and_ui_server_peer_chat_stream(self) -> None:
        _MockLlamaHandler.required_token = "sr_fleet_test_token"
        _MockLlamaHandler.seen_auth_headers, _MockLlamaHandler.seen_health_auth, _MockLlamaHandler.model_id = [], [], "qwen4-35b-a3b"
        with _ts.EphemeralHTTPTestServer(_MockLlamaHandler) as llama_srv:
            lp = llama_srv.port
            unauth = mesh.probe_mesh_peer({"host": "127.0.0.1", "port": lp, "name": "MockPeer"})
            self.assertEqual((unauth["status"], unauth["auth_required"]), ("auth_required", True))
            auth_ok = mesh.probe_mesh_peer({"host": "127.0.0.1", "port": lp, "name": "MockPeer", "token": "sr_fleet_test_token"})
            self.assertEqual((auth_ok["status"], auth_ok["models"]), ("online", ["qwen4-35b-a3b"]))
            self.assertIsNotNone(auth_ok["latency_ms"])
            self.assertTrue(all(h is None for h in _MockLlamaHandler.seen_health_auth))
            with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": td}):
                saved = mesh.save_mesh_peer("127.0.0.1", lp, name="MockFleet", token="sr_fleet_test_token")
                ui_srv = ui_server._SandruneUIHTTPServer(("127.0.0.1", 0), b"<html></html>", ui_server.LiveProbeProvider(ui_meta={"version": "test"}))
                import threading
                threading.Thread(target=ui_srv.serve_forever, daemon=True).start()
                try:
                    up = ui_srv.server_port
                    st, body, _ = _ts.http_json(up, "/api/peers?refresh=1")
                    self.assertEqual(st, 200)
                    self.assertNotIn("sr_fleet_test_token", json.dumps(body))
                    found = [p for p in body["peers"] if p["id"] == saved["id"]]
                    self.assertTrue(len(found) == 1 and found[0]["online"] and found[0]["has_token"])
                    st_bad, _, _ = _ts.http_json(up, "/api/peers", method="POST", body={"action": "add", "address": "http://169.254.169.254:80"}, headers={"Origin": f"http://127.0.0.1:{up}"})
                    self.assertEqual(st_bad, 400)
                    conn = http.client.HTTPConnection("127.0.0.1", up, timeout=10)
                    try:
                        conn.request("POST", "/api/chat/stream", json.dumps({"peer_id": saved["id"], "model": "qwen4-35b-a3b", "prompt": "ping"}), {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{up}"})
                        resp = conn.getresponse()
                        raw_sse = resp.read().decode("utf-8")
                        self.assertEqual(resp.status, 200)
                        self.assertIn("hello from fleet", raw_sse)
                        self.assertIn('"done": true', raw_sse)
                        self.assertIn("Bearer sr_fleet_test_token", _MockLlamaHandler.seen_auth_headers)
                    finally:
                        conn.close()
                    st_csrf, _, _ = _ts.http_json(up, "/api/peers?refresh=1", headers={"Sec-Fetch-Site": "cross-site"})
                    self.assertEqual(st_csrf, 403)
                finally:
                    ui_srv.shutdown()
                    ui_srv.server_close()

    def test_cli_peers_and_security_audit_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = {"XDG_CONFIG_HOME": td}
            res = _ts.run_cli(["peers", "--add", "100.64.2.3:8081", "--name", "Deck", "--json"], env=env)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            added = json.loads(res.stdout)
            self.assertEqual(added["peer"]["transport"], "tailnet")
            rm = _ts.run_cli(["peers", "--remove", added["peer"]["id"], "--json"], env=env)
            self.assertEqual(rm.returncode, 0, rm.stderr + rm.stdout)
            self.assertTrue(json.loads(rm.stdout)["removed"])
            self.assertNotEqual(_ts.run_cli(["peers", "--add", "evil.example:8080"], env=env).returncode, 0)
            r_in = _ts.run_cli(["peers", "--add", "100.64.2.9:8081", "--token-stdin", "--json"], env=env, input_text="sr_stdin_secret_token\n")
            self.assertEqual(r_in.returncode, 0, r_in.stderr + r_in.stdout)
            self.assertTrue(json.loads(r_in.stdout)["peer"]["has_token"])
            dummy = Path(td) / "model.gguf"
            dummy.write_bytes(b"GGUF" + b"\x00" * 64)
            r_spec = _ts.run_cli(["serve", str(dummy), "--alias", "m1", "--spec-type", "ngram-mod,dflash", "--dry-run"], env=env)
            self.assertNotEqual(r_spec.returncode, 0)
            self.assertIn("requires --draft-model", r_spec.stderr)
            r_dash = _ts.run_cli(["serve", str(dummy), "--alias", "m1", "--share-name", "-evil", "--dry-run"], env=env)
            self.assertNotEqual(r_dash.returncode, 0)
            self.assertIn("--share-name", r_dash.stderr)

        with self.assertRaises(ValueError):
            mesh.classify_mesh_host("fd12::1%eth0")
        with self.assertRaises(ValueError):
            mesh.parse_mesh_target("http://127.0.0.1:0")
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "mesh_peers.json"
            saved = mesh.save_mesh_peer("studio.local", 8080, scheme="https", token="sr_super_secret", pinned_ip="192.168.1.50", path=cfg)
            self.assertEqual(saved["pinned_ip"], "192.168.1.50")
            online = {"id": saved["id"], "host": "studio.local", "port": 8080, "scheme": "https", "status": "online", "online": True, "source": "saved"}
            with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("192.168.1.99", 8080))]), self.assertRaises(ValueError):
                mesh.resolve_peer_for_chat(saved["id"], [online], saved_path=cfg)
            with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("192.168.1.50", 8080))]), self.assertRaises(ValueError):
                mesh.resolve_peer_for_chat(saved["id"], [{**online, "scheme": "http"}], saved_path=cfg)
            mdns_p = {"id": mesh.make_peer_id("192.168.1.88", 8080), "host": "192.168.1.88", "port": 8080, "scheme": "http", "transport": "lan", "status": "online", "online": True, "source": "mdns"}
            with self.assertRaises(ValueError):
                mesh.resolve_peer_for_chat(mdns_p["id"], [mdns_p], saved_path=cfg, trusted_only=True)
        for hdr, exp in (("[::1]", True), ("[::1]:8090", True), ("[::1]evil", False), ("[::1]:abc", False)):
            self.assertEqual(ui_server._is_local_host_header(hdr), exp)

    def test_remove_peer_preserves_pinned_ip_and_suppresses_mdns_ghost(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "mesh_peers.json"
            a = mesh.save_mesh_peer("studio.local", 8081, name="StudioA", token="tok_a", pinned_ip="192.168.1.10", path=cfg)
            b = mesh.save_mesh_peer("mini.local", 8082, name="MiniB", token="tok_b", pinned_ip="192.168.1.20", path=cfg)
            self.assertTrue(mesh.remove_mesh_peer(b["id"], path=cfg))
            rem = mesh.load_saved_peers(cfg)
            self.assertEqual((len(rem), rem[0]["id"], rem[0]["pinned_ip"], rem[0]["token"]), (1, a["id"], "192.168.1.10", "tok_a"))

        mdns_twin = {"id": "lan-twin", "host": "192.168.1.75", "port": 46810, "scheme": "http", "transport": "lan", "base_url": "http://192.168.1.75:18080", "name": "Mesh Twin", "tailnet_ip": "100.64.0.42", "source": "mdns"}
        mdns_solo = {"id": "lan-solo", "host": "192.168.1.99", "port": 18080, "scheme": "http", "transport": "lan", "base_url": "http://192.168.1.99:18080", "name": "Solo Box", "source": "mdns"}
        ts_online = {"id": "ts-twin", "host": "100.64.0.42", "port": 46796, "scheme": "http", "transport": "tailnet", "base_url": "http://100.64.0.42:46796", "name": "Mesh Twin", "source": "tailnet"}

        def _fake_probe(cand, timeout_s=1.0):
            on = cand["host"] == "100.64.0.42"
            return {**cand, "status": "online" if on else "offline", "latency_ms": 12.0 if on else None}

        with mock.patch.object(mesh, "load_saved_peers", return_value=[]), mock.patch.object(mesh, "parse_env_peers", return_value=[]), \
             mock.patch.object(mesh, "discover_mdns_peers", return_value=[mdns_twin, mdns_solo]), \
             mock.patch.object(mesh, "discover_tailnet_candidates", return_value=[ts_online]), \
             mock.patch.object(mesh, "probe_mesh_peer", side_effect=_fake_probe):
            ids = {p["id"] for p in mesh.discover_mesh_peers(include_mdns=True, include_tailnet=True, include_local=False)}
        self.assertIn("ts-twin", ids)
        self.assertNotIn("lan-twin", ids)
        self.assertIn("lan-solo", ids)

    def test_shared_mesh_ssrf_conformance_vectors(self) -> None:
        import mcp_bridge
        vectors = json.loads((_ts.REPO_ROOT / "tests/mesh_ssrf_vectors.json").read_text(encoding="utf-8"))
        for c in vectors["allowed_hosts"]:
            self.assertEqual(mesh.classify_mesh_host(c["input"]), (c["canonical"], c["transport"]), c)
        for bad in vectors["rejected_hosts"]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                mesh.classify_mesh_host(bad)
        for c in vectors["peer_ids"]:
            self.assertEqual(mesh.make_peer_id(c["host"], c["port"]), c["expected"], c)
        for c in vectors["dns_pinning_cases"]:
            infos = [(10 if ":" in ip else 2, 1, 6, "", (ip, c["port"])) for ip in c["resolved_ips"]]
            with mock.patch.object(mesh.socket, "getaddrinfo", return_value=infos):
                if c["expect_ok"]:
                    self.assertEqual(mesh.resolve_and_pin_mesh_host(c["host"], c["port"], expected_pinned_ip=c["expected_pinned_ip"])["pinned_ip"], c["expect_pinned_ip"], c["name"])
                    self.assertEqual(mcp_bridge._resolve_mcp_http_url(f"http://{c['host']}:{c['port']}/mcp", expected_pinned_ip=c["expected_pinned_ip"])["pinned_ip"], c["expect_pinned_ip"], c["name"])
                else:
                    with self.assertRaises(ValueError, msg=c["name"]):
                        mesh.resolve_and_pin_mesh_host(c["host"], c["port"], expected_pinned_ip=c["expected_pinned_ip"])
                    with self.assertRaises(ValueError, msg=c["name"]):
                        mcp_bridge._resolve_mcp_http_url(f"http://{c['host']}:{c['port']}/mcp", expected_pinned_ip=c["expected_pinned_ip"])

    def test_mdns_udp_responder_split_sockets_roundtrip(self) -> None:
        import socket
        import threading
        import time

        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.bind(("127.0.0.1", 0))
        mdns_port = probe.getsockname()[1]
        probe.close()

        adv = mesh.MeshAdvertiser(
            port=18089,
            node_name="loop-node",
            scope="tailnet",
            lan_ip="192.168.1.50",
            service_type="_sandrune-test._tcp",
        )
        with mock.patch.object(mesh, "MESH_MDNS_PORT", mdns_port):
            thread = threading.Thread(target=adv._run_udp_responder, daemon=True)
            thread.start()
            client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            client.bind(("127.0.0.1", 0))
            client.settimeout(2.0)
            try:
                query = mesh.build_mdns_ptr_query(adv.mdns_service)
                data = None
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    client.sendto(query, ("127.0.0.1", mdns_port))
                    try:
                        data, _ = client.recvfrom(4096)
                        break
                    except socket.timeout:
                        continue
                self.assertIsNotNone(data, "expected UDP mDNS response from split tx_sock")
                parsed = mesh.parse_mdns_response(data or b"", service=adv.mdns_service)
                self.assertTrue(any(p.get("name") == "loop-node" and p.get("port") == 18089 for p in parsed), parsed)
            finally:
                adv._stop.set()
                client.close()
                thread.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
