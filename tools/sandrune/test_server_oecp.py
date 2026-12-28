"""Cross-check OECP discovery using the same local GGUF on both transports."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))
import neuralsplice as ns  # noqa: E402
import test_server_wave1_runtime as srv  # noqa: E402


class TestDiscovery(unittest.TestCase):
    def test_discovery(self) -> None:
        build = srv.require_build_dir("OECP discovery", require_fixture=True)
        env = srv.clean_server_env(build)
        with tempfile.TemporaryDirectory() as tmp:
            model = srv.dump_server_fixtures(build, Path(tmp), env)
            self.check_model(build, model, env)

    def check_model(self, build: Path, model: Path, env: dict[str, str]) -> None:
        exe = build / "bin" / "test-neuralsplice-oecp"
        native = json.loads(subprocess.check_output(
            [str(exe), "--capabilities", str(model)], env=env, timeout=90))
        port = srv._ts.pick_free_port()
        args = ["-m", str(model), "-ngl", "0", "-np", "1", "-t", "2", "-c", "128",
                "--no-ui", "--cors-origins", "localhost"]

        def get(route: str) -> dict:
            status, doc = srv.http_json(port, route)
            self.assertEqual(status, 200, route)
            return doc

        with srv.LiveServer(build / "bin" / "llama-server", args, env, port):
            caps = get("/.well-known/oecp")
            self.assertEqual(caps, get("/v1/oecp/capabilities"))
            self.assertEqual(caps["supported_levels"], [0])
            self.assertEqual(native["supported_levels"], [0, 1])
            tok = caps["models"][0]["tokenizer"]
            self.assertEqual(tok, native["tokenizer"])
            self.assertRegex(tok["vocab_fingerprint"], r"^0x[0-9a-f]{16}$")
            self.assertTrue(tok["probe_token_ids"])
            self.assertEqual(tok["vocab_fingerprint"], ns.compute_vocab_fingerprint(
                tok["vocab_size"], tok["eos_token_ids"], tok["probe_token_ids"]))
            status, live = srv.http_json(port, "/tokenize", {
                "content": ns.OECP_VOCAB_PROBE_V1, "add_special": False})
            self.assertEqual(status, 200)
            self.assertEqual(live["tokens"], tok["probe_token_ids"])
            engine = caps["engine"]
            self.assertEqual(engine["name"], "sandrune")
            self.assertRegex(engine["version"], r"^[0-9]+\.[0-9]+\.[0-9]+")
            self.assertTrue(engine["build"])
            self.assertEqual(engine["build"], engine["build_id"])
            for key, value in engine.items():
                self.assertEqual(native["engine"][key], value)
            self.assertEqual(get("/props")["engine"], engine)
            for route in ("/models", "/v1/models"):
                doc = get(route)
                self.assertEqual(doc["engine"], engine)
                self.assertEqual(doc["data"][0]["engine"], engine)
                self.assertEqual(doc["data"][0]["owned_by"], "llamacpp")
                self.assertEqual(doc["models"][0]["engine"], engine)


if __name__ == "__main__":
    unittest.main()
