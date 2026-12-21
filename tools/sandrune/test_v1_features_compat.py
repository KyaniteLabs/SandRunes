#!/usr/bin/env python3
"""Unit and live-loopback tests for SandRunes v1.0 features & universal silicon compatibility."""

from __future__ import annotations

import http.server
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.request

REPO = Path(__file__).resolve().parents[2]
TOOLS_SR = REPO / "tools" / "sandrune"
SDK_PY = REPO / "sdk" / "python"
for _p in (str(REPO), str(TOOLS_SR), str(SDK_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import autoconfig_serve  # noqa: E402
import hub_cli  # noqa: E402
import mesh_router  # noqa: E402
import ollama_compat  # noqa: E402
import silicon_receipt  # noqa: E402
from tools.sandrune.evolve.autotune_db import ShapeSpecializedAutotuneDB  # noqa: E402
from sandrunes_sdk import SandRunesClient, SandRunesError  # noqa: E402


class TestSiliconProbingAndSeededDB(unittest.TestCase):
    def test_linux_arm64_does_not_misidentify_rpi_as_honeykrisp(self) -> None:
        def fake_dt(path: str) -> str:
            if path.endswith("compatible"):
                return "raspberrypi,5-model-b brcm,bcm2712"
            if path.endswith("model"):
                return "raspberry pi 5 model b rev 1.0"
            return ""

        with mock.patch.object(autoconfig_serve, "_read_dt_text", side_effect=fake_dt):
            vendor, dev_id, label, bw, is_uma = autoconfig_serve._detect_linux_silicon("aarch64", 8.0)
        self.assertEqual(vendor, "broadcom")
        self.assertIn("rpi_", dev_id)
        self.assertIn("Raspberry Pi", label)
        self.assertAlmostEqual(bw, 17.0)
        self.assertTrue(is_uma)

    def test_linux_arm64_rk3588_and_jetson_and_asahi_distinguished(self) -> None:
        with mock.patch.object(autoconfig_serve, "_read_dt_text", return_value="rockchip,rk3588"):
            vendor, _, _, bw, _ = autoconfig_serve._detect_linux_silicon("aarch64", 16.0)
            self.assertEqual(vendor, "rockchip")
            self.assertAlmostEqual(bw, 34.0)

        with mock.patch.object(autoconfig_serve, "_read_dt_text", return_value="nvidia,tegra234"):
            vendor, _, _, bw, _ = autoconfig_serve._detect_linux_silicon("aarch64", 8.0)
            self.assertEqual(vendor, "nvidia")
            self.assertAlmostEqual(bw, 68.0)

        with mock.patch.object(autoconfig_serve, "_read_dt_text", return_value="apple,j314s apple,t6000"):
            vendor, _, _, bw, _ = autoconfig_serve._detect_linux_silicon("aarch64", 16.0)
            self.assertEqual(vendor, "honeykrisp")
            self.assertAlmostEqual(bw, 166.9)

        with mock.patch.object(autoconfig_serve, "_read_dt_text", return_value=""):
            vendor, _, _, bw, _ = autoconfig_serve._detect_linux_silicon("riscv64", 16.0)
            self.assertEqual(vendor, "riscv")
            self.assertAlmostEqual(bw, 20.0)

    def test_seeded_autotune_db_loads_and_resolves_as_fallback(self) -> None:
        seed_path = TOOLS_SR / "evolve" / "seeded_autotune_db.json"
        self.assertTrue(seed_path.is_file(), "seeded_autotune_db.json must ship in repo")
        db = ShapeSpecializedAutotuneDB(seed_path)
        self.assertGreaterEqual(len(db), 4)
        resolved, src = silicon_receipt.resolve_autotune_db_path(environ={"HOME": "/nonexistent-sr-home"})
        self.assertEqual(src, "shipped_seed")
        self.assertEqual(Path(resolved or "").resolve(), seed_path.resolve())

    def test_community_receipt_validator_fail_closed(self) -> None:
        good = silicon_receipt.make_receipt()
        validated = silicon_receipt.validate_community_receipt(good)
        self.assertEqual(validated["schema"], silicon_receipt.SCHEMA)

        leaked = dict(good)
        leaked["note"] = "/Users/alice/secret"
        with self.assertRaises(ValueError):
            silicon_receipt.validate_community_receipt(leaked)

        bad_schema = dict(good)
        bad_schema["schema"] = "wrong.v1"
        with self.assertRaises(ValueError):
            silicon_receipt.validate_community_receipt(bad_schema)

        for bad_mut in (
            {"ram_gib": float("nan")},
            {"ram_gib": float("inf")},
            {"page_size_bytes": True},
            {"support_tier": "certified"},
            {"gpu_backend": [None]},
            {"simd_features": [123]},
        ):
            bad = dict(good)
            bad.update(bad_mut)
            with self.assertRaises(ValueError, msg=f"should reject {bad_mut}"):
                silicon_receipt.validate_community_receipt(bad)

    def test_seeded_db_keys_match_vulkan_runtime_conventions(self) -> None:
        seed_path = TOOLS_SR / "evolve" / "seeded_autotune_db.json"
        raw = json.loads(seed_path.read_text(encoding="utf-8"))
        entries = raw.get("entries") or {}
        self.assertGreaterEqual(len(entries), 4)
        for row in entries.values():
            key = row["key"]
            self.assertIn(key["gpu_vendor"], {"apple", "amd", "nvidia", "intel", "qualcomm"})
            self.assertRegex(key["driver_version"], r"^\d+\.\d+(?:\.\d+)?$")
            self.assertEqual(key["kv_type"], "none")


class TestHubCliAndLauncher(unittest.TestCase):
    def test_resolve_alias_and_hf_and_reject_traversal(self) -> None:
        r_alias = hub_cli.resolve_model_spec("qwen3:4b")
        self.assertEqual(r_alias["kind"], "hf")
        self.assertIn("Qwen3-4B", r_alias["hf_spec"])

        r_hf = hub_cli.resolve_model_spec("hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M")
        self.assertEqual(r_hf["hf_spec"], "unsloth/Qwen3-8B-GGUF:Q4_K_M")

        with self.assertRaises(ValueError):
            hub_cli.resolve_model_spec("unsloth/../evil:Q4")

        with self.assertRaises(ValueError):
            hub_cli.resolve_model_spec("bad\x00spec")

    def test_remove_local_model_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "tiny.gguf"
            f.write_bytes(b"GGUF\x03\x00\x00\x00")
            dry = hub_cli.remove_local_model("tiny.gguf", models_dir=td, dry_run=True)
            self.assertTrue(dry["dry_run"])
            self.assertTrue(f.exists())
            real = hub_cli.remove_local_model("tiny.gguf", models_dir=td, dry_run=False)
            self.assertTrue(real["removed"])
            self.assertFalse(f.exists())

            with self.assertRaises(ValueError):
                hub_cli.remove_local_model("../escape.gguf", models_dir=td)

    def test_launch_plans(self) -> None:
        for tool in hub_cli.SUPPORTED_LAUNCH_TARGETS:
            plan = hub_cli.build_launch_plan(tool, base_url="http://127.0.0.1:8080", model="qwen3:4b")
            self.assertEqual(plan["tool"], tool)
            self.assertTrue(plan["env"])
        p_claude = hub_cli.build_launch_plan("claude", base_url="http://127.0.0.1:8080", model="qwen3:4b")
        self.assertEqual(p_claude["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8080")
        p_codex = hub_cli.build_launch_plan("codex", base_url="http://127.0.0.1:8080", model="qwen3:4b")
        self.assertEqual(p_codex["env"]["OPENAI_BASE_URL"], "http://127.0.0.1:8080/v1")


class TestOllamaCompatAndMeshParity(unittest.TestCase):
    def test_ollama_translation_roundtrip(self) -> None:
        oai = ollama_compat.ollama_chat_to_openai_request({
            "model": "qwen3:4b",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 64},
            "format": "json",
        })
        self.assertEqual(oai["max_tokens"], 64)
        self.assertEqual(oai["response_format"], {"type": "json_object"})

        resp = ollama_compat.openai_chat_to_ollama_response({
            "model": "qwen3:4b",
            "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }, model="qwen3:4b")
        self.assertEqual(resp["message"]["content"], "hello")
        self.assertEqual(resp["eval_count"], 3)

        nd = ollama_compat.openai_sse_line_to_ollama_ndjson(
            'data: {"model":"qwen3:4b","choices":[{"delta":{"content":"tok"}}]}',
            model="qwen3:4b",
        )
        self.assertIsNotNone(nd)
        parsed = json.loads(nd.decode("utf-8"))
        self.assertEqual(parsed["message"]["content"], "tok")
        self.assertFalse(parsed["done"])

    def test_live_router_ollama_and_extended_v1_endpoints(self) -> None:
        # Spin up a fake upstream llama-server backend + live SandruneRouterHTTPServer
        class FakeBackendHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                raw_in = self.rfile.read(n) if n else b""
                if self.path == "/v1/audio/transcriptions":
                    ct_in = self.headers.get("Content-Type", "")
                    out_tr = json.dumps({
                        "text": "hello sandrunes",
                        "content_type_seen": ct_in,
                        "bytes_seen": len(raw_in),
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out_tr)))
                    self.end_headers()
                    self.wfile.write(out_tr)
                    return
                body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                if self.path == "/v1/chat/completions":
                    if body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        self.wfile.write(b'data: {"choices":[{"delta":{"content":"pong"}}]}\n\n')
                        self.wfile.write(b"data: [DONE]\n\n")
                        return
                    out = {
                        "id": "chatcmpl-1",
                        "model": body.get("model", "demo"),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 1},
                    }
                elif self.path == "/v1/responses":
                    if body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        self.wfile.write(b'event: response.output_text.delta\ndata: {"delta":"hi"}\n\n')
                        return
                    if body.get("input") == "trigger_400":
                        raw_e = json.dumps({"error": {"message": "bad_input"}}).encode("utf-8")
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw_e)))
                        self.end_headers()
                        self.wfile.write(raw_e)
                        return
                    out = {"id": "resp-1", "object": "response", "output_text": "ok"}
                elif self.path == "/v1/audio/speech":
                    pcm = b"\x00\x01\x02\x03"
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/pcm")
                    self.send_header("Content-Length", str(len(pcm)))
                    self.end_headers()
                    self.wfile.write(pcm)
                    return
                elif self.path == "/v1/rerank":
                    out = {"results": [{"index": 0, "relevance_score": 0.99}]}
                elif self.path == "/v1/messages/count_tokens":
                    out = {"input_tokens": 12}
                elif self.path == "/v1/embeddings":
                    out = {"object": "list", "data": [{"index": 0, "embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 2}}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        backend = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeBackendHandler)
        bport = backend.server_port
        bthread = threading.Thread(target=backend.serve_forever, daemon=True)
        bthread.start()

        router = mesh_router.MeshRouter()
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router)
        node = {
            "id": "local-test",
            "node_id": "local-test",
            "name": "local-test",
            "host": "127.0.0.1",
            "ip": "127.0.0.1",
            "port": bport,
            "role": "serving",
            "status": "online",
            "online": True,
            "is_local": True,
            "transport": "loopback",
            "source": "local",
            "models": ["qwen3:4b", "inactive-model"],
            "active_model": "qwen3:4b",
            "link_mode": "LOCAL",
            "slots_idle": 2,
            "slots_total": 2,
        }
        srv.get_topology = lambda: {"nodes": [node], "generated_at": "2026-12-21T00:00:00Z"}  # type: ignore[method-assign]
        rport = srv.server_port
        rthread = threading.Thread(target=srv.serve_forever, daemon=True)
        rthread.start()

        try:
            base = f"http://127.0.0.1:{rport}"
            # Ollama /api/version & /api/tags & /api/chat & /api/embed
            with urllib.request.urlopen(f"{base}/api/version", timeout=5) as r:
                self.assertIn("sandrunes", json.loads(r.read())["version"])
            with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as r:
                tags = json.loads(r.read())
                tag_names = {m["name"] for m in tags["models"]}
                self.assertEqual(tag_names, {"qwen3:4b", "inactive-model"})
            with urllib.request.urlopen(f"{base}/api/ps", timeout=5) as r:
                ps = json.loads(r.read())
                self.assertEqual([m["name"] for m in ps["models"]], ["qwen3:4b"])

            # /v1/sandrune/discover returns sanitized Bet #1 zero-copy inventory JSON
            with urllib.request.urlopen(f"{base}/v1/sandrune/discover?source=local&sanitized=1", timeout=5) as r:
                disc = json.loads(r.read())
                self.assertEqual(disc["schema"], "sandrune.discovered_models.v1")
                self.assertTrue(disc["zero_copy"])
                self.assertIn("by_format", disc)
                self.assertIn("sidecars", disc)

            # /v1/sandrune/optimize/status & /api/pull live checks (Bet #3 + Ollama pull)
            with urllib.request.urlopen(f"{base}/v1/sandrune/optimize/status", timeout=5) as r:
                opt_st = json.loads(r.read())
                self.assertEqual(opt_st["schema"], "sandrune.self_opt_profiles.v1")
            req_pull = urllib.request.Request(
                f"{base}/api/pull",
                data=json.dumps({"model": "qwen3:4b"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_pull, timeout=5) as r:
                pull_res = json.loads(r.read())
                self.assertEqual(pull_res["status"], "planned")
                self.assertIn("Qwen3-4B", pull_res["hf_spec"])

            # Bet #2 external server head-to-head benchmark helper live against loopback router
            import prove as _prove_live
            ext_bench = _prove_live.benchmark_external_server(base, model="qwen3:4b", max_tokens=8)
            self.assertEqual(ext_bench["text"], "pong")
            self.assertGreaterEqual(ext_bench["ttft_ms"], 0.0)
            self.assertEqual(_prove_live.check_token_parity("pong", "pong"), "PASS")
            self.assertEqual(_prove_live.check_token_parity("pong", "other"), "FAIL")

            # /v1/audio/transcriptions preserves multipart Content-Type boundary & raw bytes verbatim
            boundary = "----SandRunesTestBoundary123"
            mp_body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
                "RIFFDATA\r\n"
                f"--{boundary}--\r\n"
            ).encode("utf-8")
            req_stt = urllib.request.Request(
                f"{base}/v1/audio/transcriptions",
                data=mp_body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urllib.request.urlopen(req_stt, timeout=5) as r:
                stt = json.loads(r.read())
                self.assertEqual(stt["text"], "hello sandrunes")
                self.assertIn(boundary, stt["content_type_seen"])
                self.assertEqual(stt["bytes_seen"], len(mp_body))

            # Execute TypeScript SDK live against running router when Node 22+ is available
            if shutil.which("node"):
                ts_script = (
                    'import { SandRunesClient } from "./sdk/typescript/src/index.ts";'
                    f'const c = new SandRunesClient({{ baseUrl: "{base}", defaultPriority: "interactive" }});'
                    'const h = await c.health();'
                    'const r = await c.responses({ model: "qwen3:4b", input: "hi" });'
                    'const rr = await c.rerank("q", ["doc1"], "qwen3:4b");'
                    'if (h.status !== "ok" || r.output_text !== "ok" || rr.results[0].index !== 0) process.exit(2);'
                )
                ts_proc = subprocess.run(
                    ["node", "--experimental-strip-types", "--input-type=module", "-e", ts_script],
                    cwd=str(REPO),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(ts_proc.returncode, 0, ts_proc.stderr)

            # /api/show returns 404 for unknown models, 200 for known models
            req_show_bad = urllib.request.Request(
                f"{base}/api/show",
                data=json.dumps({"model": "nonexistent-model"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_404:
                urllib.request.urlopen(req_show_bad, timeout=5)
            self.assertEqual(ctx_404.exception.code, 404)
            ctx_404.exception.close()

            # Upstream 400 preserved verbatim (not turned into 503)
            req_400 = urllib.request.Request(
                f"{base}/v1/responses",
                data=json.dumps({"model": "qwen3:4b", "input": "trigger_400"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_400:
                urllib.request.urlopen(req_400, timeout=5)
            self.assertEqual(ctx_400.exception.code, 400)
            ctx_400.exception.close()

            # Streaming /v1/responses preserves text/event-stream
            req_sse = urllib.request.Request(
                f"{base}/v1/responses",
                data=json.dumps({"model": "qwen3:4b", "input": "hi", "stream": True}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_sse, timeout=5) as r:
                self.assertIn("text/event-stream", r.headers.get("Content-Type", ""))
                self.assertIn(b"response.output_text.delta", r.read())

            # /v1/audio/speech preserves upstream audio/pcm Content-Type
            req_pcm = urllib.request.Request(
                f"{base}/v1/audio/speech",
                data=json.dumps({"model": "qwen3:4b", "input": "hello"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_pcm, timeout=5) as r:
                self.assertEqual(r.headers.get("Content-Type"), "audio/pcm")
                self.assertEqual(r.read(), b"\x00\x01\x02\x03")

            req = urllib.request.Request(
                f"{base}/api/chat",
                data=json.dumps({"model": "qwen3:4b", "messages": [{"role": "user", "content": "ping"}], "stream": False}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                c = json.loads(r.read())
                self.assertEqual(c["message"]["content"], "pong")

            req_emb = urllib.request.Request(
                f"{base}/api/embed",
                data=json.dumps({"model": "qwen3:4b", "input": "hello"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_emb, timeout=5) as r:
                e = json.loads(r.read())
                self.assertEqual(e["embeddings"], [[0.1, 0.2]])

            # First-party Python SDK against live router (chat, responses, rerank, embeddings)
            client = SandRunesClient(base, default_priority="interactive")
            self.assertEqual(client.health()["status"], "ok")
            self.assertEqual(client.responses(model="qwen3:4b", input="hi")["output_text"], "ok")
            self.assertEqual(client.rerank("q", ["doc1"], model="qwen3:4b")["results"][0]["index"], 0)
            self.assertEqual(client.embeddings("hi", model="qwen3:4b")["data"][0]["embedding"], [0.1, 0.2])
            self.assertEqual(client.chat([{"role": "user", "content": "hi"}], model="qwen3:4b")["choices"][0]["message"]["content"], "pong")
            chunks = list(client.stream_chat([{"role": "user", "content": "hi"}], model="qwen3:4b"))
            self.assertEqual(chunks[0]["choices"][0]["delta"]["content"], "pong")

            with self.assertRaises(SandRunesError):
                client._request_json("GET", "/nonexistent-404")
        finally:
            srv.shutdown()
            srv.server_close()
            router.close()
            backend.shutdown()
            backend.server_close()


class TestCliCommandsV1(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(TOOLS_SR / "sandrune"), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_pull_run_launch_receipt_validate_dry_run(self) -> None:
        p1 = self._run_cli("pull", "qwen3:4b", "--dry-run", "--json")
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertIn("Qwen3-4B", json.loads(p1.stdout)["hf_spec"])

        p2 = self._run_cli("run", "qwen3:4b", "--dry-run", "--json")
        self.assertEqual(p2.returncode, 0, p2.stderr)
        p2_data = json.loads(p2.stdout)
        self.assertIn("-hf", p2_data["argv"])
        self.assertNotIn("-cnv", p2_data["argv"])
        self.assertIn("LLAMA_CACHE", p2_data["env"])

        p3 = self._run_cli("launch", "claude", "--json")
        self.assertEqual(p3.returncode, 0, p3.stderr)
        self.assertIn("ANTHROPIC_BASE_URL", json.loads(p3.stdout)["env"])

        with tempfile.TemporaryDirectory() as td:
            out_r = Path(td) / "receipt.json"
            p4 = self._run_cli("receipt", "--out", str(out_r))
            self.assertEqual(p4.returncode, 0, p4.stderr)
            p5 = self._run_cli("receipt", "--validate", str(out_r))
            self.assertEqual(p5.returncode, 0, p5.stderr)
            self.assertTrue(json.loads(p5.stdout)["valid"])

    def test_serve_router_dry_run_pins_loopback_cors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "llama-server"
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            env = os.environ.copy()
            env["SANDRUNES_BIN_DIR"] = td
            proc = subprocess.run(
                [
                    sys.executable, str(TOOLS_SR / "sandrune"),
                    "serve", "--router", "--models-dir", td, "--models-max", "3",
                    "--device", "CUDA0", "--dry-run",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("--models-dir", proc.stdout)
            self.assertIn('"--models-max" "3"', proc.stdout)
            self.assertIn('"--cors-origins" "localhost"', proc.stdout)
            self.assertIn('"--device" "CUDA0"', proc.stdout)


class TestIpadDogfoodMeshFixes(unittest.TestCase):
    def test_ios_info_plist_declares_both_bonjour_services(self) -> None:
        plist_text = (REPO / "mobile" / "ios" / "App" / "Info.plist").read_text(encoding="utf-8")
        self.assertIn("<string>_sandrune._tcp</string>", plist_text)
        self.assertIn("<string>_sandrune-node._tcp</string>", plist_text)

    def test_ios_and_android_parse_manifest_servers_port_and_topology_fanout(self) -> None:
        swift_src = (REPO / "mobile" / "ios" / "Sources" / "SandruneKit" / "Mesh" / "SandruneMesh.swift").read_text(encoding="utf-8")
        self.assertIn("struct SandruneNodeServerInfo", swift_src)
        self.assertIn("manifest.servers", swift_src)
        self.assertIn("func fetchTopologyPeers(", swift_src)
        self.assertIn("/v1/sandrune/topology", swift_src)

        kt_src = (REPO / "mobile" / "android" / "kotlin" / "tech" / "kyanitelabs" / "sandrune" / "SandruneMeshClient.kt").read_text(encoding="utf-8")
        self.assertIn("data class NodeServerInfo", kt_src)
        self.assertIn("manifest.servers", kt_src)
        self.assertIn("fun fetchTopologyPeers(", kt_src)
        self.assertIn("/v1/sandrune/topology", kt_src)

    def test_ios_and_android_anti_loop_sampler_chain_parity(self) -> None:
        hdr = (REPO / "mobile" / "common" / "sandrune_mobile_sampler.h").read_text(encoding="utf-8")
        for sym in (
            "llama_sampler_init_penalties",
            "llama_sampler_init_top_k",
            "llama_sampler_init_top_p",
            "llama_sampler_init_min_p",
            "llama_sampler_accept",
        ):
            self.assertIn(sym, hdr)

        ios_mm = (REPO / "mobile" / "ios" / "src" / "sandrune_ios.mm").read_text(encoding="utf-8")
        self.assertIn("sandrune_mobile_build_sampler_chain", ios_mm)
        self.assertIn("sandrune_mobile_accept_prompt_tokens", ios_mm)

        android_jni = (REPO / "mobile" / "android" / "jni" / "sandrune_jni.cpp").read_text(encoding="utf-8")
        self.assertIn("sandrune_mobile_build_sampler_chain", android_jni)
        self.assertIn("sandrune_mobile_accept_prompt_tokens", android_jni)

        swift_eng = (REPO / "mobile" / "ios" / "Sources" / "SandruneKit" / "SandruneEngine.swift").read_text(encoding="utf-8")
        self.assertIn("applySamplerConfig(", swift_eng)
        kt_eng = (REPO / "mobile" / "android" / "kotlin" / "tech" / "kyanitelabs" / "sandrune" / "SandruneEngine.kt").read_text(encoding="utf-8")
        self.assertIn("setSamplerConfig(", kt_eng)


class TestViralBetsOneAndTwo(unittest.TestCase):
    def test_bet1_zero_copy_discovery_ollama_lmstudio_hf_and_fit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Fake Ollama manifest + sha256 GGUF blob
            ollama_root = root / "ollama"
            blobs = ollama_root / "blobs"
            mf_dir = ollama_root / "manifests" / "registry.ollama.ai" / "library" / "qwen3"
            blobs.mkdir(parents=True)
            mf_dir.mkdir(parents=True)
            digest_hex = "a" * 64
            blob_file = blobs / f"sha256-{digest_hex}"
            blob_file.write_bytes(b"GGUF" + b"\x00" * 4096)
            (mf_dir / "8b").write_text(
                json.dumps({
                    "layers": [
                        {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{digest_hex}", "size": 4100}
                    ]
                }),
                encoding="utf-8",
            )

            # 2. Fake LM Studio model + sibling mmproj
            lms_dir = root / "lmstudio" / "org" / "gemma"
            lms_dir.mkdir(parents=True)
            (lms_dir / "gemma-4-e4b-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 2048)
            (lms_dir / "mmproj-gemma-f16.gguf").write_bytes(b"GGUF" + b"\x00" * 512)

            # 3. Fake nested HF snapshot cache + remove_local_model nested check
            hf_dir = root / "hf" / "models--unsloth--Qwen3-4B-GGUF" / "snapshots" / "rev123"
            hf_dir.mkdir(parents=True)
            hf_gguf = hf_dir / "Qwen3-4B-Q4_K_M.gguf"
            hf_gguf.write_bytes(b"GGUF" + b"\x00" * 1024)

            # Non-GGUF file must be ignored
            (lms_dir / "not-a-model.gguf").write_bytes(b"FAKE" + b"\x00" * 64)

            host = autoconfig_serve.HostProfile(
                device_id="test_16g",
                label="Test 16 GiB UMA",
                total_ram_gib=16.0,
                vram_gib=16.0,
                is_uma=True,
                vendor="apple",
                bw_gbs=120.0,
            )
            inv = hub_cli.discover_local_ggufs(
                source="all",
                ollama_dirs=[ollama_root],
                lmstudio_dirs=[root / "lmstudio"],
                hf_dirs=[root / "hf"],
                local_dirs=[],
                host=host,
                sanitized=True,
            )
            self.assertTrue(inv["zero_copy"])
            self.assertEqual(inv["count"], 3)
            self.assertEqual(inv["by_source"], {"ollama": 1, "lmstudio": 1, "hf": 1})
            ids = {m["id"] for m in inv["models"]}
            self.assertIn("qwen3:8b", ids)
            self.assertIn("unsloth/Qwen3-4B-GGUF:Q4_K_M", ids)
            lms_entry = next(m for m in inv["models"] if m["source"] == "lmstudio")
            self.assertEqual(lms_entry["mmproj_path"], "mmproj-gemma-f16.gguf")
            self.assertEqual(lms_entry["fit"]["fit_verdict"], "fits")
            # Sanitized paths must never leak the tempdir path
            for m in inv["models"]:
                self.assertNotIn(str(root), m["path"])

            # Zero-copy match resolves Ollama tag directly to blob path
            hit = hub_cli.find_discovered_model(
                "qwen3:8b",
                ollama_dirs=[ollama_root],
                lmstudio_dirs=[],
                hf_dirs=[],
                local_dirs=[],
                host=host,
            )
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(Path(hit["path"]).resolve(), blob_file.resolve())

            # Nested HF snapshot removal works safely inside models_dir
            rm_res = hub_cli.remove_local_model("Qwen3-4B-Q4_K_M.gguf", models_dir=str(root / "hf"), dry_run=True)
            self.assertTrue(rm_res["dry_run"])
            self.assertEqual(Path(rm_res["path"]).resolve(), hf_gguf.resolve())

    def test_bet2_prove_receipt_png_card_honest_losses_and_tamper_rejection(self) -> None:
        import prove

        host = autoconfig_serve.HostProfile(
            device_id="m1pro_hk_0x6f",
            label="Apple M1 Pro 16 GiB (Honeykrisp)",
            total_ram_gib=16.0,
            vram_gib=16.0,
            is_uma=True,
            vendor="honeykrisp",
            bw_gbs=166.9,
            bw_is_empirical=True,
        )
        # Test both a gain and a negative regression (losses MUST remain visible)
        receipt = prove.build_prove_receipt(
            model_name="/Users/secret-user/models/Qwen3-4B-Q4_K_M.gguf",
            model_size_bytes=int(2.5 * (1024 ** 3)),
            model_quant="Q4_K_M",
            model_sha256_prefix="deadbeef01234567",
            sandrunes_pp_tps=390.4,
            sandrunes_tg_tps=48.0,
            stock_pp_tps=161.0,
            stock_tg_tps=50.0,
            correctness_verdict="PASS",
            measured_dram_bw_gbs=166.9,
            host=host,
            compare_stock=True,
        )
        self.assertEqual(receipt["schema"], "sandrune.prove_receipt.v1")
        # Full host path stripped to basename only
        self.assertEqual(receipt["model"]["name"], "Qwen3-4B-Q4_K_M.gguf")
        self.assertGreater(receipt["results"]["delta_pp_pct"], 100.0)
        self.assertLess(receipt["results"]["delta_tg_pct"], 0.0)  # loss stays visible!
        self.assertIn("--compare-stock", receipt["replay_command"])
        self.assertNotIn("secret-user", json.dumps(receipt))

        # Validation passes on clean receipt and fails closed on tampering or leaked paths
        prove.validate_prove_receipt(receipt)
        tampered = json.loads(json.dumps(receipt))
        tampered["results"]["sandrunes"]["pp_tps"] = 9999.0
        with self.assertRaises(ValueError):
            prove.validate_prove_receipt(tampered)

        with tempfile.TemporaryDirectory() as td:
            card_path = Path(td) / "prove_card.png"
            out_json = Path(td) / "prove_receipt.json"
            prove.render_prove_card_png(receipt, card_path)
            raw = card_path.read_bytes()
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertIn(b"IHDR", raw[:32])
            self.assertTrue(raw.endswith(b"IEND\xaeB`\x82"))

            # CLI dry-run + --verify end-to-end
            p1 = subprocess.run(
                [
                    sys.executable, str(TOOLS_SR / "sandrune"),
                    "prove", "qwen3-4b.gguf", "--dry-run", "--json",
                    "--out-json", str(out_json), "--out-card", str(card_path),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p1.returncode, 0, p1.stderr)
            self.assertTrue(out_json.is_file())
            p2 = subprocess.run(
                [sys.executable, str(TOOLS_SR / "sandrune"), "prove", "--verify", str(out_json)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p2.returncode, 0, p2.stderr)
            self.assertTrue(json.loads(p2.stdout)["valid"])

            # CLI discover --json smoke test
            p3 = subprocess.run(
                [sys.executable, str(TOOLS_SR / "sandrune"), "discover", "--source", "local", "--sanitized", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p3.returncode, 0, p3.stderr)
            self.assertEqual(json.loads(p3.stdout)["schema"], "sandrune.discovered_models.v1")

    def test_bet1_universal_format_first_shards_sidecars_and_safetensors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            custom = Path(td) / "vault"
            custom.mkdir()
            # Multi-shard GGUF (2/2 complete) + sibling .keng + .kloop + LoRA sidecar
            (custom / "DeepModel-Q4_K_M-00001-of-00002.gguf").write_bytes(b"GGUF" + b"\x00" * 1024)
            (custom / "DeepModel-Q4_K_M-00002-of-00002.gguf").write_bytes(b"GGUF" + b"\x00" * 2048)
            (custom / "deep-lora-adapter.gguf").write_bytes(b"GGUF" + b"\x00" * 512)
            (custom / "memory.keng").write_bytes(b"KENG" + b"\x00" * 256)
            (custom / "loop.kloop").write_bytes(b"KLOO" + b"\x00" * 128)
            # Convertible Hugging Face SafeTensors repo
            st_dir = custom / "MyHFModel"
            st_dir.mkdir()
            (st_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
            hdr = b'{"weight":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
            (st_dir / "model.safetensors").write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\x00\x00")

            host = autoconfig_serve.HostProfile(
                device_id="test_16g", label="Test 16 GiB", total_ram_gib=16.0,
                vram_gib=16.0, is_uma=True, vendor="apple", bw_gbs=120.0,
            )
            inv = hub_cli.discover_local_models(
                source="custom",
                extra_dirs=[custom],
                host=host,
                sanitized=True,
            )
            self.assertEqual(inv["count"], 2)
            self.assertEqual(inv["by_format"], {"gguf_sharded": 1, "safetensors_convertible": 1})
            sharded = next(m for m in inv["models"] if m["format"] == "gguf_sharded")
            self.assertTrue(sharded["ready_to_run"])
            self.assertEqual(sharded["shards_present"], 2)
            self.assertEqual(sharded["shards_total"], 2)
            self.assertEqual(sharded["size_bytes"], 3080)
            self.assertEqual(sharded["engram_path"], "memory.keng")
            self.assertEqual(sharded["kloop_path"], "loop.kloop")
            conv = next(m for m in inv["models"] if m["format"] == "safetensors_convertible")
            self.assertFalse(conv["ready_to_run"])
            self.assertTrue(conv["convertible"])
            self.assertIn("convert_hf_to_gguf.py", conv["convert_command"])
            sidecar_kinds = {s["kind"] for s in inv["sidecars"]}
            self.assertEqual(sidecar_kinds, {"lora", "engram_v2", "kloop"})

    def test_bet3_self_optimize_abba_drift_numerical_and_rollback(self) -> None:
        import self_optimize

        # 1. Thermal drift (> 8%) aborts safely
        d_res = self_optimize.evaluate_abba_trial(100.0, 120.0, 118.0, 85.0)
        self.assertEqual(d_res["state"], "aborted_thermal_drift")
        self.assertFalse(d_res["accepted"])

        # 2. Numerical mismatch rejected even with huge speedup
        n_res = self_optimize.evaluate_abba_trial(100.0, 150.0, 150.0, 100.0, numerical_ok=False)
        self.assertEqual(n_res["state"], "rejected_numerical")
        self.assertFalse(n_res["accepted"])

        # 3. Noisy trial without strict ABBA dominance retained_default
        noisy = self_optimize.evaluate_abba_trial(98.0, 108.0, 101.0, 102.0)
        self.assertEqual(noisy["state"], "retained_default")
        self.assertFalse(noisy["accepted"])

        # 4. Verified improvement persists and rolls back cleanly
        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "self_opt.json"
            host = autoconfig_serve.HostProfile(
                device_id="m4_test", label="Apple M4", total_ram_gib=24.0,
                vram_gib=24.0, is_uma=True, vendor="metal", bw_gbs=120.0,
            )

            def fake_eval(cand: object) -> tuple[float, bool]:
                if cand is None:
                    return (50.0, True)
                if getattr(cand, "candidate_id", "") == "metal_ub1024_q8":
                    return (60.0, True)
                return (50.5, True)

            res = self_optimize.run_self_optimize(
                "qwen3-4b.gguf",
                backend="metal",
                evaluator=fake_eval,
                profiles_path=store,
                host=host,
            )
            self.assertEqual(res["state"], "verified_improvement")
            self.assertEqual(res["winner"]["candidate_id"], "metal_ub1024_q8")
            self.assertAlmostEqual(res["winner"]["gain_pct"], 20.0, places=1)
            self.assertEqual(self_optimize.get_optimize_status(store)["count"], 1)

            rb = self_optimize.rollback_profile("qwen3-4b.gguf", backend="metal", profiles_path=store, host=host)
            self.assertTrue(rb["rolled_back"])
            self.assertEqual(self_optimize.get_optimize_status(store)["count"], 0)

            p_cli = subprocess.run(
                [sys.executable, str(TOOLS_SR / "sandrune"), "optimize", "qwen3-4b.gguf", "--dry-run", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_cli.returncode, 0, p_cli.stderr)
            self.assertEqual(json.loads(p_cli.stdout)["schema"], "sandrune.self_opt_profiles.v1")


if __name__ == "__main__":
    unittest.main()
