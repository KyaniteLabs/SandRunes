#!/usr/bin/env python3
"""Live llama-server HTTP security regression tests (offline, fail-closed).

`tools/server/tests/unit/test_security.py` downloads its models from Hugging Face
(`ggml-org-dev/test-model-stories260K`), so it cannot run in a network-restricted CI
job. These tests cover the same guards on a 100% local synthetic GGUF produced by the
SandRunes fixture binary, so the DNS-rebinding / CSRF / API-key enforcement that
`sandrune serve` depends on is exercised in CI:

  * DNS rebinding: a loopback connection with a foreign `Host` is rejected (403).
  * CSRF: a cross-origin simple request (`Origin`) is rejected (403).
  * `/v1/*` API-key gating: unauthenticated requests get 401, authenticated get 200.

Set SANDRUNE_TEST_BUILD_DIR to a build directory containing bin/llama-server and
bin/test-minicpm5-compounding-loop to execute these tests. When
SANDRUNE_CI_REQUIRE_SERVER_SECURITY=1 is set the tests FAIL (not skip) when the
binaries are missing, so the guard cannot silently regress to a false green.
"""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

API_KEY = "sk-sandrune-security-test-key"


def _flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _raw_request(port: int, method: str, path: str, headers: dict[str, str], body: bytes = b"") -> tuple[int, str]:
    """Send a raw HTTP/1.1 request so the test fully controls Host/Origin headers."""
    lines = [f"{method} {path} HTTP/1.1", *[f"{k}: {v}" for k, v in headers.items()]]
    lines.append(f"Content-Length: {len(body)}")
    lines.append("Connection: close")
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body
    with socket.create_connection(("127.0.0.1", port), timeout=15.0) as sock:
        sock.sendall(raw)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    text = b"".join(chunks).decode("utf-8", errors="replace")
    status_line = text.split("\r\n", 1)[0]
    try:
        status = int(status_line.split(" ")[1])
    except (IndexError, ValueError):
        raise AssertionError(f"unparsable HTTP status line: {status_line!r} (body: {text[:200]!r})")
    return status, text


class TestServerSecurity(unittest.TestCase):
    build_dir: Path | None = None
    port: int | None = None
    proc: subprocess.Popen | None = None
    tmpdir: tempfile.TemporaryDirectory | None = None
    log_path: Path | None = None

    @classmethod
    def _require_build_dir(cls) -> Path:
        raw = os.environ.get("SANDRUNE_TEST_BUILD_DIR", "").strip()
        required = _flag_enabled("SANDRUNE_CI_REQUIRE_SERVER_SECURITY")
        if not raw:
            msg = "Set SANDRUNE_TEST_BUILD_DIR to run live llama-server security tests"
            raise RuntimeError(msg) if required else unittest.SkipTest(msg)
        bdir = Path(raw).resolve()
        s_bin = bdir / "bin" / "llama-server"
        f_bin = bdir / "bin" / "test-minicpm5-compounding-loop"
        if not s_bin.is_file() or not f_bin.is_file():
            msg = f"{bdir} is missing bin/llama-server or bin/test-minicpm5-compounding-loop"
            raise RuntimeError(msg) if required else unittest.SkipTest(msg)
        return bdir

    @classmethod
    def setUpClass(cls) -> None:
        bdir = cls._require_build_dir()
        server_bin = bdir / "bin" / "llama-server"
        fixture_bin = bdir / "bin" / "test-minicpm5-compounding-loop"

        cls.tmpdir = tempfile.TemporaryDirectory(prefix="srv_sec_")
        fixtures = Path(cls.tmpdir.name)
        bin_dir = str(bdir / "bin")
        env = os.environ.copy()
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev_ld}" if prev_ld else bin_dir

        dump = subprocess.run(
            [str(fixture_bin), "--dump-server-fixtures", str(fixtures)],
            env=env, capture_output=True, text=True, timeout=120.0,
        )
        if dump.returncode != 0 or "Wrote server fixtures" not in dump.stdout:
            raise RuntimeError(f"fixture dump failed:\n{dump.stdout}\n{dump.stderr}")

        model = fixtures / "mcpm5.gguf"
        cls.port = _pick_free_port()
        cls.log_path = fixtures / "server.log"
        log_file = open(cls.log_path, "w+", encoding="utf-8")
        cls.proc = subprocess.Popen(
            [
                str(server_bin),
                "-m", str(model),
                "-ngl", "0",
                "-c", "64",
                "-np", "1",
                "-t", "2",
                "--host", "127.0.0.1",
                "--port", str(cls.port),
                "--no-ui",
                "--cors-origins", "localhost",
                "--api-key", API_KEY,
            ],
            env=env, stdout=log_file, stderr=subprocess.STDOUT, text=True,
        )
        cls._wait_healthy(server_bin, log_file)

    @classmethod
    def _wait_healthy(cls, server_bin: Path, log_file) -> None:
        assert cls.port is not None and cls.proc is not None
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if cls.proc.poll() is not None:
                log_file.flush()
                text = cls.log_path.read_text(encoding="utf-8", errors="replace") if cls.log_path else ""
                raise RuntimeError(f"llama-server exited early (rc={cls.proc.returncode}):\n{text}")
            try:
                status, _ = _raw_request(cls.port, "GET", "/health", {"Host": f"127.0.0.1:{cls.port}"})
                if status == 200:
                    return
            except OSError:
                pass
            time.sleep(0.1)
        raise RuntimeError("llama-server did not become healthy in time")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.proc is not None and cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait(timeout=5.0)
        if cls.tmpdir is not None:
            cls.tmpdir.cleanup()
            cls.tmpdir = None

    def _host(self) -> str:
        assert self.port is not None
        return f"127.0.0.1:{self.port}"

    def test_dns_rebinding_foreign_host_rejected(self) -> None:
        assert self.port is not None
        status, _ = _raw_request(self.port, "GET", "/props", {"Host": "evil.example"})
        self.assertEqual(status, 403, "a foreign Host on a loopback connection must be rejected")

    def test_csrf_cross_origin_simple_request_rejected(self) -> None:
        assert self.port is not None
        status, _ = _raw_request(
            self.port, "POST", "/tokenize",
            {"Host": self._host(), "Origin": "https://evil.example", "Content-Type": "text/plain"},
            body=b'{"content": "hello"}',
        )
        self.assertEqual(status, 403, "a cross-origin simple request must be rejected")

    def test_same_origin_authenticated_request_allowed(self) -> None:
        assert self.port is not None
        status, _ = _raw_request(
            self.port, "POST", "/tokenize",
            {
                "Host": self._host(),
                "Origin": f"http://{self._host()}",
                "Content-Type": "application/json",
                "Authorization": f"Bearer {API_KEY}",
            },
            body=b'{"content": "hello"}',
        )
        self.assertEqual(status, 200, "a same-origin authenticated request must succeed")

    def test_health_endpoint_is_public(self) -> None:
        assert self.port is not None
        status, _ = _raw_request(self.port, "GET", "/health", {"Host": self._host()})
        self.assertEqual(status, 200)

    def test_v1_models_requires_api_key(self) -> None:
        assert self.port is not None
        status, _ = _raw_request(self.port, "GET", "/v1/models", {"Host": self._host()})
        self.assertEqual(status, 401, "an unauthenticated /v1/* request must be rejected")

    def test_v1_models_with_api_key_allowed(self) -> None:
        assert self.port is not None
        status, _ = _raw_request(
            self.port, "GET", "/v1/models",
            {"Host": self._host(), "Authorization": f"Bearer {API_KEY}"},
        )
        self.assertEqual(status, 200, "an authenticated /v1/* request must succeed")


if __name__ == "__main__":
    unittest.main()
