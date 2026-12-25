#!/usr/bin/env python3
"""Live llama-server HTTP security regression tests (offline, fail-closed)."""

from __future__ import annotations

from pathlib import Path
import socket
import sys
import tempfile
import unittest

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))
import test_server_wave1_runtime as _srv  # noqa: E402
from tests import _test_support as _ts  # noqa: E402

API_KEY = "sk-sandrune-security-test-key"


def _raw_request(port: int, method: str, path: str, headers: dict[str, str], body: bytes = b"") -> tuple[int, str]:
    lines = [f"{method} {path} HTTP/1.1", *[f"{k}: {v}" for k, v in headers.items()],
             f"Content-Length: {len(body)}", "Connection: close"]
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body
    with socket.create_connection(("127.0.0.1", port), timeout=15.0) as sock:
        sock.sendall(raw)
        chunks = iter(lambda: sock.recv(65536), b"")
        text = b"".join(chunks).decode("utf-8", errors="replace")
    status_line = text.split("\r\n", 1)[0]
    try:
        return int(status_line.split(" ")[1]), text
    except (IndexError, ValueError):
        raise AssertionError(f"unparsable HTTP status line: {status_line!r} (body: {text[:200]!r})")


class TestServerSecurity(unittest.TestCase):
    port: int | None = None
    srv: _srv.LiveServer | None = None
    tmpdir: tempfile.TemporaryDirectory | None = None

    @classmethod
    def setUpClass(cls) -> None:
        bdir = _srv.require_build_dir("live llama-server security tests", require_fixture=True)
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="srv_sec_")
        env = _srv.clean_server_env(bdir, ())
        model = _srv.dump_server_fixtures(bdir, Path(cls.tmpdir.name), env)
        cls.port = _ts.pick_free_port()
        args = ["-m", str(model), "-ngl", "0", "-c", "64", "-np", "1", "-t", "2",
                "--no-ui", "--cors-origins", "localhost", "--api-key", API_KEY]
        cls.srv = _srv.LiveServer(bdir / "bin" / "llama-server", args, env, cls.port)
        cls.srv.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.srv is not None:
            cls.srv.__exit__(None, None, None)
            cls.srv = None
        if cls.tmpdir is not None:
            cls.tmpdir.cleanup()
            cls.tmpdir = None

    def test_security_guards_matrix(self) -> None:
        assert self.port is not None
        host = f"127.0.0.1:{self.port}"
        cases = (
            ("GET", "/props", {"Host": "evil.example"}, b"", 403),
            ("POST", "/tokenize", {"Host": host, "Origin": "https://evil.example", "Content-Type": "text/plain"}, b'{"content": "hello"}', 403),
            ("POST", "/tokenize", {"Host": host, "Origin": f"http://{host}", "Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}, b'{"content": "hello"}', 200),
            ("GET", "/health", {"Host": host}, b"", 200),
            ("GET", "/v1/models", {"Host": host}, b"", 401),
            ("GET", "/v1/models", {"Host": host, "Authorization": f"Bearer {API_KEY}"}, b"", 200),
        )
        for method, path, headers, body, expected in cases:
            with self.subTest(method=method, path=path, expected=expected):
                status, _ = _raw_request(self.port, method, path, headers, body)
                self.assertEqual(status, expected)


if __name__ == "__main__":
    unittest.main()
