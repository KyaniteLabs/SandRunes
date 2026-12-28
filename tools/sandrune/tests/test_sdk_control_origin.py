"""Control endpoints must be explicitly selected, never inferred from an HTTP 404."""

from pathlib import Path
import http.client
import json
import socket
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sdk" / "python"))
from sandrunes_sdk.client import SandRunesClient, SandRunesError


class TestControlOrigin(unittest.TestCase):
    def test_no_fallback_on_404(self):
        for api_key in (None, "synthetic-key"):
            for method in ("GET", "POST"):
                with self.subTest(api_key=bool(api_key), method=method):
                    client = SandRunesClient("http://127.0.0.1:8080", api_key=api_key)
                    with patch("urllib.request.urlopen") as send:
                        send.side_effect = HTTPError("http://127.0.0.1:8080", 404, "not found", {}, None)
                        with self.assertRaises(SandRunesError) as error:
                            if method == "GET":
                                client.mesh_status()
                            else:
                                client.fleet_plan({"synthetic": True})
                        self.assertEqual(error.exception.status, 404)
                        self.assertEqual(send.call_count, 1)
                        self.assertEqual(send.call_args.args[0].host, "127.0.0.1:8080")

    def test_explicit_control_origin_and_inference_separation(self):
        client = SandRunesClient("http://127.0.0.1:8080", control_url="http://127.0.0.1:9099", api_key="synthetic-key")
        with patch("urllib.request.urlopen") as send:
            send.return_value.__enter__.return_value.read.return_value = b'{"ok": true}'
            self.assertEqual(client.fleet_plan({"synthetic": True}), {"ok": True})
            req = send.call_args.args[0]
            self.assertEqual(req.host, "127.0.0.1:9099")
            self.assertEqual(req.get_header("Authorization"), "Bearer synthetic-key")
            self.assertEqual(json.loads(req.data), {"synthetic": True})
            client.models()
            self.assertEqual(send.call_args.args[0].host, "127.0.0.1:8080")

    def test_scheme_validation_stale_socket_and_no_post_retry(self):
        with self.assertRaises(SandRunesError):
            SandRunesClient._split_origin("file:///etc/passwd")
        client = SandRunesClient("http://127.0.0.1:8080")
        s_srv, s_cli = socket.socketpair()
        try:
            s_srv.close()
            fake_conn = http.client.HTTPConnection("127.0.0.1", 8080, timeout=1.0)
            fake_conn.sock = s_cli
            client._release_conn(("http", "127.0.0.1", 8080), fake_conn, True)
            with patch.object(http.client.HTTPConnection, "connect") as mock_connect:
                fresh, reused = client._acquire_conn(("http", "127.0.0.1", 8080))
                self.assertFalse(reused)
                self.assertIsNot(fresh, fake_conn)
                mock_connect.assert_called_once()
        finally:
            try:
                s_cli.close()
            except OSError:
                pass
        calls = {"n": 0}
        class _DroppingConn:
            sock = None
            timeout = 1.0
            def request(self, *args, **kwargs):
                calls["n"] += 1
            def getresponse(self):
                raise http.client.RemoteDisconnected("peer dropped")
            def close(self):
                pass
        with patch.object(client, "_acquire_conn", return_value=(_DroppingConn(), True)):
            with self.assertRaises(SandRunesError):
                client._do_request_json("http://127.0.0.1:8080", "POST", "/v1/chat/completions", b"{}")
        self.assertEqual(calls["n"], 1)

    def test_stream_chat_chunked_done_reuses_socket(self):
        import http.server
        import threading
        class _H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *args):
                return
            def do_POST(self):
                body = b'data: {"ok": 1}\n\ndata: [DONE]\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(f"{len(body):x}\r\n".encode("ascii") + body + b"\r\n0\r\n\r\n")
                self.wfile.flush()
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        with SandRunesClient(f"http://127.0.0.1:{srv.server_address[1]}") as cli:
            self.assertEqual(list(cli.stream_chat([{"role": "user", "content": "hi"}])), [{"ok": 1}])
            self.assertEqual(len(cli._conns.get(("http", "127.0.0.1", srv.server_address[1]), [])), 1)


if __name__ == "__main__":
    unittest.main()
