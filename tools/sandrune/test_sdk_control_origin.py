"""Control endpoints must be explicitly selected, never inferred from an HTTP 404."""

from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sdk" / "python"))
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


if __name__ == "__main__":
    unittest.main()
