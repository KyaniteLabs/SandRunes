#!/usr/bin/env python3
"""HTTP tests for the shared JSON POST prologue in ui_server.py (_guard_json_post).

Every route that uses the prologue must answer a denial the same way, and a body the JSON parser
cannot handle must produce a 400, never an unhandled error in the server thread."""

from __future__ import annotations

import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ui_server  # noqa: E402

# (route, whether the prologue itself reads the JSON body)
GUARD_ROUTES: tuple[tuple[str, bool], ...] = (
    ("/api/mesh/control", True),
    ("/api/fleet/failover-drill", True),
    ("/api/sessions/guard-probe/events", False),
    ("/api/peers", True),
    ("/api/runner/models", True),
    ("/api/mcp", True),
)

# 16,384 bytes: inside every route's size limit, and deeper than the JSON parser accepts on
# interpreters that still recurse.
DEEPLY_NESTED = b"[" * 8192 + b"]" * 8192


def _post(port: int, path: str, body: bytes, headers: dict[str, str]) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, json.loads(data.decode("utf-8")) if data else {}
    finally:
        conn.close()


class TestSharedJsonPostGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        prefix = str(root / "ui")
        ui_server.ui_install(prefix=prefix)
        cls.httpd, _ = ui_server.create_ui_server(
            host="127.0.0.1", port=0, prefix=prefix, models_dir=str(root / "models"), allow_ephemeral_port=True,
            cache_dir=root / "cache", evolve_dir=root / "no_evolve",
        )
        (root / "models").mkdir(exist_ok=True)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        cls.thread.start()
        cls._env = mock.patch.dict(os.environ, {"SANDRUNE_MCP_CONFIG": str(root / "no_mcp_config.json")})
        cls._env.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._env.stop()
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def _same_origin(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.port}"}

    def test_cross_origin_post_is_forbidden_on_every_route(self) -> None:
        for route, _reads_body in GUARD_ROUTES:
            with self.subTest(route=route):
                headers = self._same_origin()
                headers["Origin"] = "http://evil.example"
                status, payload = _post(self.port, route, b"{}", headers)
                self.assertEqual((status, payload.get("error")), (403, "forbidden_origin"))

    def test_non_json_content_type_is_rejected_on_every_route(self) -> None:
        for route, _reads_body in GUARD_ROUTES:
            with self.subTest(route=route):
                headers = self._same_origin()
                headers["Content-Type"] = "text/plain"
                status, payload = _post(self.port, route, b"{}", headers)
                self.assertEqual((status, payload.get("error")), (415, "unsupported_media_type"))

    def test_empty_body_is_a_400_on_every_body_route(self) -> None:
        for route, reads_body in GUARD_ROUTES:
            if not reads_body:
                continue
            with self.subTest(route=route):
                status, payload = _post(self.port, route, b"", self._same_origin())
                self.assertEqual((status, payload.get("error")), (400, "empty_body"))

    def test_deeply_nested_body_is_a_400_and_never_an_unhandled_error(self) -> None:
        with mock.patch.object(type(self.httpd), "handle_error") as handle_error:
            for route, reads_body in GUARD_ROUTES:
                if not reads_body:
                    continue
                with self.subTest(route=route):
                    status, payload = _post(self.port, route, DEEPLY_NESTED, self._same_origin())
                    self.assertEqual(status, 400, payload)
                    # invalid_json where the parser recurses, invalid_body where it does not.
                    self.assertIn(payload.get("error"), ("invalid_json", "invalid_body"), payload)
            handle_error.assert_not_called()


if __name__ == "__main__":
    unittest.main()
