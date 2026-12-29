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
import unittest
from unittest import mock
import urllib.error
import urllib.request

REPO = Path(__file__).resolve().parents[2]
TOOLS_SR = REPO / "tools/sandrune"
for _p in (str(REPO), str(TOOLS_SR), str(REPO / "sdk/python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tests import _test_support as _ts  # noqa: E402
import autoconfig_serve  # noqa: E402
import hub_cli  # noqa: E402
import mesh_router  # noqa: E402
import ollama_compat  # noqa: E402
import silicon_receipt  # noqa: E402
from tools.sandrune.evolve.autotune_db import ShapeSpecializedAutotuneDB  # noqa: E402
from sandrunes_sdk import SandRunesClient, SandRunesError  # noqa: E402


class TestSiliconProbingAndSeededDB(unittest.TestCase):
    def test_linux_silicon_detection_matrix(self) -> None:
        def fake_rpi(path: str) -> str:
            return "raspberrypi,5-model-b brcm,bcm2712" if path.endswith("compatible") else ("raspberry pi 5 model b rev 1.0" if path.endswith("model") else "")

        with mock.patch.object(autoconfig_serve, "_read_dt_text", side_effect=fake_rpi):
            vendor, dev_id, label, bw, is_uma = autoconfig_serve._detect_linux_silicon("aarch64", 8.0)
        self.assertEqual((vendor, is_uma), ("broadcom", True))
        self.assertTrue("rpi_" in dev_id and "Raspberry Pi" in label)
        self.assertAlmostEqual(bw, 17.0)
        for arch, dt, ram, exp_v, exp_bw in (
            ("aarch64", "rockchip,rk3588", 16.0, "rockchip", 34.0),
            ("aarch64", "nvidia,tegra234", 8.0, "nvidia", 68.0),
            ("aarch64", "apple,j314s apple,t6000", 16.0, "honeykrisp", 166.9),
            ("riscv64", "", 16.0, "riscv", 20.0),
        ):
            with self.subTest(arch=arch, dt=dt), mock.patch.object(autoconfig_serve, "_read_dt_text", return_value=dt):
                v, _, _, bw, _ = autoconfig_serve._detect_linux_silicon(arch, ram)
                self.assertEqual(v, exp_v)
                self.assertAlmostEqual(bw, exp_bw)

    def test_seeded_db_and_community_receipt_validator(self) -> None:
        seed_path = TOOLS_SR / "evolve/seeded_autotune_db.json"
        self.assertTrue(seed_path.is_file())
        self.assertGreaterEqual(len(ShapeSpecializedAutotuneDB(seed_path)), 4)
        resolved, src = silicon_receipt.resolve_autotune_db_path(environ={"HOME": "/nonexistent-sr-home"})
        self.assertEqual((src, Path(resolved or "").resolve()), ("shipped_seed", seed_path.resolve()))
        entries = json.loads(seed_path.read_text(encoding="utf-8")).get("entries") or {}
        self.assertGreaterEqual(len(entries), 4)
        for row in entries.values():
            key = row["key"]
            self.assertIn(key["gpu_vendor"], {"apple", "amd", "nvidia", "intel", "qualcomm"})
            self.assertRegex(key["driver_version"], r"^\d+\.\d+(?:\.\d+)?$")
            self.assertEqual(key["kv_type"], "none")
        good = silicon_receipt.make_receipt()
        self.assertEqual(silicon_receipt.validate_community_receipt(good)["schema"], silicon_receipt.SCHEMA)
        for mut in ({"note": "/Users/alice/secret"}, {"schema": "wrong.v1"}, {"ram_gib": float("nan")}, {"ram_gib": float("inf")}, {"page_size_bytes": True}, {"support_tier": "certified"}, {"gpu_backend": [None]}, {"simd_features": [123]}):
            with self.subTest(mut=mut), self.assertRaises(ValueError):
                silicon_receipt.validate_community_receipt({**good, **mut})


class TestHubCliAndLauncher(unittest.TestCase):
    def test_resolve_remove_and_launch_plans(self) -> None:
        self.assertEqual(hub_cli.resolve_model_spec("qwen3:4b")["kind"], "hf")
        self.assertIn("Qwen3-4B", hub_cli.resolve_model_spec("qwen3:4b")["hf_spec"])
        self.assertEqual(hub_cli.resolve_model_spec("hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M")["hf_spec"], "unsloth/Qwen3-8B-GGUF:Q4_K_M")
        for bad in ("unsloth/../evil:Q4", "bad\x00spec"):
            with self.assertRaises(ValueError):
                hub_cli.resolve_model_spec(bad)
        with tempfile.TemporaryDirectory() as td:
            sub = Path(td) / "sub"
            other = Path(td) / "other"
            sub.mkdir()
            other.mkdir()
            real_gguf = sub / "real.gguf"
            real_gguf.write_bytes(b"GGUF\x03\x00\x00\x00")
            rel_spec = "../sub/real.gguf"
            prev_cwd = os.getcwd()
            try:
                os.chdir(other)
                res_rel = hub_cli.resolve_model_spec(rel_spec, allow_local_path=True)
                self.assertEqual((res_rel["kind"], res_rel["path"]), ("local", str(real_gguf.resolve())))
                for blocked in ("/etc/passwd", "./real.gguf", str(real_gguf)):
                    with self.assertRaises(ValueError):
                        hub_cli.build_pull_command(blocked, allow_local_path=False)
                    with self.assertRaises(ValueError):
                        hub_cli.build_remote_pull_command(blocked)
                self.assertFalse(hub_cli.build_pull_command("qwen3:4b", allow_local_path=False)["already_local"])
                self.assertFalse(hub_cli.build_remote_pull_command("qwen3:4b")["already_local"])
            finally:
                os.chdir(prev_cwd)
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "tiny.gguf"
            f.write_bytes(b"GGUF\x03\x00\x00\x00")
            self.assertTrue(hub_cli.remove_local_model("tiny.gguf", models_dir=td, dry_run=True)["dry_run"] and f.exists())
            self.assertTrue(hub_cli.remove_local_model("tiny.gguf", models_dir=td, dry_run=False)["removed"] and not f.exists())
            with self.assertRaises(ValueError):
                hub_cli.remove_local_model("../escape.gguf", models_dir=td)
        for tool in hub_cli.SUPPORTED_LAUNCH_TARGETS:
            plan = hub_cli.build_launch_plan(tool, base_url="http://127.0.0.1:8080", model="qwen3:4b")
            self.assertTrue(plan["tool"] == tool and plan["env"])
        self.assertEqual(hub_cli.build_launch_plan("claude", base_url="http://127.0.0.1:8080", model="qwen3:4b")["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8080")
        self.assertEqual(hub_cli.build_launch_plan("codex", base_url="http://127.0.0.1:8080", model="qwen3:4b")["env"]["OPENAI_BASE_URL"], "http://127.0.0.1:8080/v1")


class TestOllamaCompatAndMeshParity(unittest.TestCase):
    def test_ollama_translation_roundtrip(self) -> None:
        oai = ollama_compat.ollama_chat_to_openai_request({"model": "qwen3:4b", "messages": [{"role": "user", "content": "hi"}], "stream": False, "options": {"temperature": 0.2, "num_predict": 64}, "format": "json"})
        self.assertEqual((oai["max_tokens"], oai["response_format"]), (64, {"type": "json_object"}))
        resp = ollama_compat.openai_chat_to_ollama_response({"model": "qwen3:4b", "choices": [{"message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}, model="qwen3:4b")
        self.assertEqual((resp["message"]["content"], resp["eval_count"]), ("hello", 3))
        nd = ollama_compat.openai_sse_line_to_ollama_ndjson('data: {"model":"qwen3:4b","choices":[{"delta":{"content":"tok"}}]}', model="qwen3:4b")
        self.assertIsNotNone(nd)
        parsed = json.loads(nd.decode("utf-8"))
        self.assertEqual((parsed["message"]["content"], parsed["done"]), ("tok", False))

    def test_live_router_ollama_and_extended_v1_endpoints(self) -> None:
        class FakeBackend(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_: object) -> None:
                return

            def _reply(self, code: int, body: bytes, ctype: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                raw_in = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/v1/audio/transcriptions":
                    return self._reply(200, json.dumps({"text": "hello sandrunes", "content_type_seen": self.headers.get("Content-Type", ""), "bytes_seen": len(raw_in)}).encode())
                if self.path == "/v1/audio/speech":
                    return self._reply(200, b"\x00\x01\x02\x03", "audio/pcm")
                body = json.loads(raw_in.decode("utf-8")) if raw_in else {}
                if self.path in ("/v1/chat/completions", "/v1/responses") and body.get("stream"):
                    frame = b'data: {"choices":[{"delta":{"content":"pong"}}]}\n\ndata: [DONE]\n\n' if self.path == "/v1/chat/completions" else b'event: response.output_text.delta\ndata: {"delta":"hi"}\n\n'
                    return self._reply(200, frame, "text/event-stream")
                if self.path == "/v1/responses" and body.get("input") == "trigger_400":
                    return self._reply(400, b'{"error":{"message":"bad_input"}}')
                table = {
                    "/v1/chat/completions": {"id": "chatcmpl-1", "model": body.get("model", "demo"), "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 4, "completion_tokens": 1}},
                    "/v1/responses": {"id": "resp-1", "object": "response", "output_text": "ok"},
                    "/v1/rerank": {"results": [{"index": 0, "relevance_score": 0.99}]},
                    "/v1/messages/count_tokens": {"input_tokens": 12},
                    "/v1/embeddings": {"object": "list", "data": [{"index": 0, "embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 2}},
                }
                if self.path not in table:
                    self.send_response(404)
                    self.end_headers()
                    return
                self._reply(200, json.dumps(table[self.path]).encode())

        import threading
        with _ts.EphemeralHTTPTestServer(FakeBackend) as backend:
            router = mesh_router.MeshRouter()
            srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router)
            node = {"id": "local-test", "node_id": "local-test", "name": "local-test", "host": "127.0.0.1", "ip": "127.0.0.1", "port": backend.port, "role": "serving", "status": "online", "online": True, "is_local": True, "transport": "loopback", "source": "local", "models": ["qwen3:4b", "inactive-model"], "active_model": "qwen3:4b", "link_mode": "LOCAL", "slots_idle": 2, "slots_total": 2}
            srv.get_topology = lambda: {"nodes": [node], "generated_at": "2026-12-21T00:00:00Z"}  # type: ignore[method-assign]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                rp, base = srv.server_port, f"http://127.0.0.1:{srv.server_port}"
                self.assertIn("sandrunes", _ts.http_json(rp, "/api/version")[1]["version"])
                self.assertEqual({m["name"] for m in _ts.http_json(rp, "/api/tags")[1]["models"]}, {"qwen3:4b", "inactive-model"})
                self.assertEqual([m["name"] for m in _ts.http_json(rp, "/api/ps")[1]["models"]], ["qwen3:4b"])
                disc = _ts.http_json(rp, "/v1/sandrune/discover?source=local&sanitized=1")[1]
                self.assertTrue(disc["schema"] == "sandrune.discovered_models.v1" and disc["zero_copy"] and "by_format" in disc and "sidecars" in disc)
                self.assertEqual(_ts.http_json(rp, "/v1/sandrune/optimize/status")[1]["schema"], "sandrune.self_opt_profiles.v1")
                pull = _ts.http_json(rp, "/api/pull", method="POST", body={"model": "qwen3:4b"})[1]
                self.assertTrue(pull["status"] == "planned" and "Qwen3-4B" in pull["hf_spec"])
                import prove as _prove_live
                ext = _prove_live.benchmark_external_server(base, model="qwen3:4b", max_tokens=8)
                self.assertTrue(ext["text"] == "pong" and ext["ttft_ms"] >= 0.0)
                self.assertEqual((_prove_live.check_token_parity("pong", "pong"), _prove_live.check_token_parity("pong", "other")), ("PASS", "FAIL"))
                bnd = "----SandRunesTestBoundary123"
                mp = f"--{bnd}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFFDATA\r\n--{bnd}--\r\n".encode()
                st, stt, _ = _ts.http_json(rp, "/v1/audio/transcriptions", method="POST", body=mp, headers={"Content-Type": f"multipart/form-data; boundary={bnd}"})
                self.assertEqual((st, stt["text"], stt["bytes_seen"]), (200, "hello sandrunes", len(mp)))
                self.assertIn(bnd, stt["content_type_seen"])
                if shutil.which("node"):
                    ts_js = f'import {{ SandRunesClient }} from "./sdk/typescript/src/index.ts";const c = new SandRunesClient({{ baseUrl: "{base}", defaultPriority: "interactive" }});const h = await c.health();const r = await c.responses({{ model: "qwen3:4b", input: "hi" }});const rr = await c.rerank("q", ["doc1"], "qwen3:4b");if (h.status !== "ok" || r.output_text !== "ok" || rr.results[0].index !== 0) process.exit(2);'
                    self.assertEqual(subprocess.run(["node", "--experimental-strip-types", "--input-type=module", "-e", ts_js], cwd=str(REPO), capture_output=True, text=True).returncode, 0)
                self.assertEqual(_ts.http_json(rp, "/api/show", method="POST", body={"model": "nonexistent-model"})[0], 404)
                self.assertEqual(_ts.http_json(rp, "/v1/responses", method="POST", body={"model": "qwen3:4b", "input": "trigger_400"})[0], 400)
                req_sse = urllib.request.Request(f"{base}/v1/responses", data=b'{"model":"qwen3:4b","input":"hi","stream":true}', headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req_sse, timeout=5) as r:
                    self.assertIn("text/event-stream", r.headers.get("Content-Type", ""))
                    self.assertIn(b"response.output_text.delta", r.read())
                req_pcm = urllib.request.Request(f"{base}/v1/audio/speech", data=b'{"model":"qwen3:4b","input":"hello"}', headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req_pcm, timeout=5) as r:
                    self.assertEqual((r.headers.get("Content-Type"), r.read()), ("audio/pcm", b"\x00\x01\x02\x03"))
                self.assertEqual(_ts.http_json(rp, "/api/chat", method="POST", body={"model": "qwen3:4b", "messages": [{"role": "user", "content": "ping"}], "stream": False})[1]["message"]["content"], "pong")
                self.assertEqual(_ts.http_json(rp, "/api/embed", method="POST", body={"model": "qwen3:4b", "input": "hello"})[1]["embeddings"], [[0.1, 0.2]])
                c = SandRunesClient(base, default_priority="interactive")
                self.assertEqual(c.health()["status"], "ok")
                self.assertEqual(c.responses(model="qwen3:4b", input="hi")["output_text"], "ok")
                self.assertEqual(c.rerank("q", ["doc1"], model="qwen3:4b")["results"][0]["index"], 0)
                self.assertEqual(c.embeddings("hi", model="qwen3:4b")["data"][0]["embedding"], [0.1, 0.2])
                self.assertEqual(c.chat([{"role": "user", "content": "hi"}], model="qwen3:4b")["choices"][0]["message"]["content"], "pong")
                self.assertEqual(list(c.stream_chat([{"role": "user", "content": "hi"}], model="qwen3:4b"))[0]["choices"][0]["delta"]["content"], "pong")
                with self.assertRaises(SandRunesError):
                    c._request_json("GET", "/nonexistent-404")
            finally:
                srv.shutdown()
                srv.server_close()
                router.close()


class TestCliCommandsV1AndMobileFixes(unittest.TestCase):
    def test_pull_run_launch_receipt_and_router_serve(self) -> None:
        p1 = _ts.run_cli(["pull", "qwen3:4b", "--dry-run", "--json"])
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertIn("Qwen3-4B", json.loads(p1.stdout)["hf_spec"])
        p2 = _ts.run_cli(["run", "qwen3:4b", "--dry-run", "--json"])
        self.assertEqual(p2.returncode, 0, p2.stderr)
        d2 = json.loads(p2.stdout)
        self.assertTrue("-hf" in d2["argv"] and "-cnv" not in d2["argv"] and "LLAMA_CACHE" in d2["env"])
        p3 = _ts.run_cli(["launch", "claude", "--json"])
        self.assertEqual(p3.returncode, 0, p3.stderr)
        self.assertIn("ANTHROPIC_BASE_URL", json.loads(p3.stdout)["env"])
        with tempfile.TemporaryDirectory() as td:
            out_r = Path(td) / "receipt.json"
            self.assertEqual(_ts.run_cli(["receipt", "--out", str(out_r)]).returncode, 0)
            p5 = _ts.run_cli(["receipt", "--validate", str(out_r)])
            self.assertTrue(p5.returncode == 0 and json.loads(p5.stdout)["valid"])
            fb = Path(td) / "llama-server"
            fb.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fb.chmod(0o755)
            pr = _ts.run_cli(["serve", "--router", "--models-dir", td, "--models-max", "3", "--device", "CUDA0", "--dry-run"], env={"SANDRUNES_BIN_DIR": td})
            self.assertEqual(pr.returncode, 0, pr.stderr)
            for tok in ("--models-dir", '"--models-max" "3"', '"--cors-origins" "localhost"', '"--device" "CUDA0"'):
                self.assertIn(tok, pr.stdout)

    def test_mobile_bonjour_manifest_and_sampler_parity(self) -> None:
        checks = (
            ("mobile/ios/App/Info.plist", ("<string>_sandrune._tcp</string>", "<string>_sandrune-node._tcp</string>")),
            ("mobile/ios/Sources/SandruneKit/Mesh/SandruneMesh.swift", ("struct SandruneNodeServerInfo", "manifest.servers", "func fetchTopologyPeers(", "/v1/sandrune/topology")),
            ("mobile/android/kotlin/tech/kyanitelabs/sandrune/SandruneMeshClient.kt", ("data class NodeServerInfo", "manifest.servers", "fun fetchTopologyPeers(", "/v1/sandrune/topology")),
            ("mobile/common/sandrune_mobile_sampler.h", ("llama_sampler_init_penalties", "llama_sampler_init_top_k", "llama_sampler_init_top_p", "llama_sampler_init_min_p", "llama_sampler_accept")),
            ("mobile/ios/src/sandrune_ios.mm", ("sandrune_mobile_build_sampler_chain", "sandrune_mobile_accept_prompt_tokens")),
            ("mobile/android/jni/sandrune_jni.cpp", ("sandrune_mobile_build_sampler_chain", "sandrune_mobile_accept_prompt_tokens")),
            ("mobile/ios/Sources/SandruneKit/SandruneEngine.swift", ("applySamplerConfig(",)),
            ("mobile/android/kotlin/tech/kyanitelabs/sandrune/SandruneEngine.kt", ("setSamplerConfig(",)),
        )
        for rel, toks in checks:
            txt = (REPO / rel).read_text(encoding="utf-8")
            for tok in toks:
                self.assertIn(tok, txt, f"{rel}: missing {tok}")


class TestViralBetsOneTwoThree(unittest.TestCase):
    def test_bet1_discovery_and_universal_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            blobs, mf_dir = root / "ollama/blobs", root / "ollama/manifests/registry.ollama.ai/library/qwen3"
            blobs.mkdir(parents=True)
            mf_dir.mkdir(parents=True)
            dhex = "a" * 64
            blob_file = blobs / f"sha256-{dhex}"
            blob_file.write_bytes(b"GGUF" + b"\x00" * 4096)
            (mf_dir / "8b").write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{dhex}", "size": 4100}]}), encoding="utf-8")
            lms = root / "lmstudio/org/gemma"
            lms.mkdir(parents=True)
            (lms / "gemma-4-e4b-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 2048)
            (lms / "mmproj-gemma-f16.gguf").write_bytes(b"GGUF" + b"\x00" * 512)
            (lms / "not-a-model.gguf").write_bytes(b"FAKE" + b"\x00" * 64)
            hf = root / "hf/models--unsloth--Qwen3-4B-GGUF/snapshots/rev123"
            hf.mkdir(parents=True)
            hf_gguf = hf / "Qwen3-4B-Q4_K_M.gguf"
            hf_gguf.write_bytes(b"GGUF" + b"\x00" * 1024)
            host = autoconfig_serve.HostProfile(device_id="test_16g", label="Test 16 GiB UMA", total_ram_gib=16.0, vram_gib=16.0, is_uma=True, vendor="apple", bw_gbs=120.0)
            inv = hub_cli.discover_local_ggufs(source="all", ollama_dirs=[root / "ollama"], lmstudio_dirs=[root / "lmstudio"], hf_dirs=[root / "hf"], local_dirs=[], host=host, sanitized=True)
            self.assertEqual((inv["zero_copy"], inv["count"], inv["by_source"]), (True, 3, {"ollama": 1, "lmstudio": 1, "hf": 1}))
            self.assertTrue({"qwen3:8b", "unsloth/Qwen3-4B-GGUF:Q4_K_M"} <= {m["id"] for m in inv["models"]})
            le = next(m for m in inv["models"] if m["source"] == "lmstudio")
            self.assertEqual((le["mmproj_path"], le["fit"]["fit_verdict"]), ("mmproj-gemma-f16.gguf", "fits"))
            for m in inv["models"]:
                self.assertNotIn(str(root), m["path"])
            hit = hub_cli.find_discovered_model("qwen3:8b", ollama_dirs=[root / "ollama"], lmstudio_dirs=[], hf_dirs=[], local_dirs=[], host=host)
            self.assertIsNotNone(hit)
            self.assertEqual(Path(hit["path"]).resolve(), blob_file.resolve())
            rm = hub_cli.remove_local_model("Qwen3-4B-Q4_K_M.gguf", models_dir=str(root / "hf"), dry_run=True)
            self.assertTrue(rm["dry_run"] and Path(rm["path"]).resolve() == hf_gguf.resolve())

            custom = root / "vault"
            custom.mkdir()
            for fname, data in (("DeepModel-Q4_K_M-00001-of-00002.gguf", b"GGUF" + b"\x00" * 1024), ("DeepModel-Q4_K_M-00002-of-00002.gguf", b"GGUF" + b"\x00" * 2048),
                                ("deep-lora-adapter.gguf", b"GGUF" + b"\x00" * 512), ("memory.keng", b"KENG" + b"\x00" * 256), ("loop.kloop", b"KLOO" + b"\x00" * 128)):
                (custom / fname).write_bytes(data)
            st_dir = custom / "MyHFModel"
            st_dir.mkdir()
            (st_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
            hdr = b'{"weight":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
            (st_dir / "model.safetensors").write_bytes(len(hdr).to_bytes(8, "little") + hdr + b"\x00\x00")
            inv2 = hub_cli.discover_local_models(source="custom", extra_dirs=[custom], host=host, sanitized=True)
            self.assertEqual((inv2["count"], inv2["by_format"]), (2, {"gguf_sharded": 1, "safetensors_convertible": 1}))
            sh = next(m for m in inv2["models"] if m["format"] == "gguf_sharded")
            self.assertEqual((sh["ready_to_run"], sh["shards_present"], sh["shards_total"], sh["size_bytes"], sh["engram_path"], sh["kloop_path"]), (True, 2, 2, 3080, "memory.keng", "loop.kloop"))
            cv = next(m for m in inv2["models"] if m["format"] == "safetensors_convertible")
            self.assertTrue(not cv["ready_to_run"] and cv["convertible"] and "convert_hf_to_gguf.py" in cv["convert_command"])
            self.assertEqual({s["kind"] for s in inv2["sidecars"]}, {"lora", "engram_v2", "kloop"})

    def test_bet2_prove_and_bet3_self_optimize(self) -> None:
        import prove, re, self_optimize
        host = autoconfig_serve.HostProfile(device_id="m1pro_hk_0x6f", label="Apple M1 Pro 16 GiB (Honeykrisp)", total_ram_gib=16.0, vram_gib=16.0, is_uma=True, vendor="honeykrisp", bw_gbs=166.9, bw_is_empirical=True)
        rec = prove.build_prove_receipt(model_name="/Users/secret-user/models/Qwen3-4B-Q4_K_M.gguf", model_size_bytes=int(2.5 * 1024 ** 3), model_quant="Q4_K_M", model_sha256_prefix="deadbeef01234567", sandrunes_pp_tps=390.4, sandrunes_tg_tps=48.0, stock_pp_tps=161.0, stock_tg_tps=50.0, correctness_verdict="PASS", measured_dram_bw_gbs=166.9, host=host, compare_stock=True)
        self.assertEqual((rec["schema"], rec["model"]["name"]), ("sandrune.prove_receipt.v1", "Qwen3-4B-Q4_K_M.gguf"))
        self.assertTrue(rec["results"]["delta_pp_pct"] > 100.0 and rec["results"]["delta_tg_pct"] < 0.0 and "--compare-stock" in rec["replay_command"] and "secret-user" not in json.dumps(rec))
        prove.validate_prove_receipt(rec)
        tampered = json.loads(json.dumps(rec))
        tampered["results"]["sandrunes"]["pp_tps"] = 9999.0
        with self.assertRaises(ValueError):
            prove.validate_prove_receipt(tampered)
        with tempfile.TemporaryDirectory() as td:
            card, out_j = Path(td) / "prove_card.png", Path(td) / "prove_receipt.json"
            prove.render_prove_card_png(rec, card)
            raw = card.read_bytes()
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n") and b"IHDR" in raw[:32] and raw.endswith(b"IEND\xaeB`\x82"))
            self.assertEqual(_ts.run_cli(["prove", "qwen3-4b.gguf", "--dry-run", "--json", "--out-json", str(out_j), "--out-card", str(card)]).returncode, 0)
            pv = _ts.run_cli(["prove", "--verify", str(out_j)])
            self.assertTrue(pv.returncode == 0 and json.loads(pv.stdout)["valid"])
            md_proc = _ts.run_cli(["prove", "qwen3-4b.gguf", "--dry-run", "--compare-stock", "--markdown"])
            self.assertEqual(md_proc.returncode, 0, md_proc.stderr)
            self.assertIn("Privacy verified locally", md_proc.stdout)
            self.assertIn("<details>", md_proc.stdout)
            m_json = re.search(r"```json\s*(\{.*?\})\s*```", md_proc.stdout, flags=re.S)
            self.assertIsNotNone(m_json)
            assert m_json is not None
            prove.validate_prove_receipt(json.loads(m_json.group(1)))
            for leak in (
                "172.20.10.2",
                "mybox.tail99.ts.net",
                "laptop.local",
                "aa:bb:cc:dd:ee:ff",
                "hf_abcdefghijklmnopqrstuv",
                "/Users/alice/m.gguf",
            ):
                bad = json.loads(json.dumps(rec))
                bad["hardware"]["label"] = f"Test GPU {leak}"
                with self.assertRaises(ValueError, msg=f"failed to reject leak: {leak}"):
                    prove.validate_prove_receipt(bad)
            # Open-ended silicon intake: shipped M6/M5 Ultra detection, driver metadata extraction, Generic upgrade, M7+ labels, no dropdown.
            for brand_s, ram_g, exp_bw in (("Apple M6", 16.0, 153.0), ("Apple M6", 32.0, 170.0), ("Apple M5 Ultra", 96.0, 1200.0)):
                with mock.patch("autoconfig_serve.subprocess.check_output", return_value=f"{brand_s}\n"):
                    got_name, got_bw = autoconfig_serve._detect_darwin_apple_chip(ram_g)
                self.assertEqual((got_name, got_bw), (brand_s, exp_bw))
            parsed_hw = prove.parse_llama_bench_json(json.dumps([
                {"n_prompt": 512, "n_gen": 0, "avg_ts": 412.5, "gpu_info": "Apple M6", "cpu_info": "Apple M6", "backends": "Metal,BLAS"},
                {"n_prompt": 0, "n_gen": 64, "avg_ts": 58.2, "stddev_ts": 0.4, "gpu_info": "Apple M6", "cpu_info": "Apple M6", "backends": "Metal,BLAS"},
            ]))
            self.assertEqual((parsed_hw["gpu_info"], parsed_hw["cpu_info"], parsed_hw["backends"]), ("Apple M6", "Apple M6", "Metal,BLAS"))
            gen_mac = autoconfig_serve.HostProfile(device_id="generic_darwin_arm64", label="Generic darwin arm64 32 GiB", total_ram_gib=32.0, vram_gib=24.0, is_uma=True, vendor="apple", bw_gbs=170.0)
            up_mac = prove.build_prove_receipt(model_name="qwen3-4b.gguf", host=gen_mac, reported_gpu_info="Apple M6", reported_cpu_info="Apple M6", reported_backends="Metal,BLAS")
            self.assertEqual(up_mac["hardware"]["label"], "Apple M6 (32 GiB)")
            self.assertEqual(up_mac["hardware"]["reported_backends"], "Metal,BLAS")
            self.assertIn("Driver / CPU Info", prove.format_prove_markdown(up_mac))
            gen_rv = autoconfig_serve.HostProfile(device_id="generic_linux_riscv64", label="Generic linux riscv64 16 GiB", total_ram_gib=16.0, vram_gib=0.0, is_uma=True, vendor="riscv", bw_gbs=20.0)
            up_rv = prove.build_prove_receipt(model_name="qwen3-4b.gguf", host=gen_rv, reported_cpu_info="SpacemiT K1-X 8-Core RISC-V")
            self.assertEqual(up_rv["hardware"]["label"], "SpacemiT K1-X 8-Core RISC-V (16 GiB)")
            for custom_lbl in ("Apple M5 Ultra", "Apple M7 Ultra", "SpacemiT K1 RISC-V"):
                lbl_proc = _ts.run_cli(["prove", "qwen3-4b.gguf", "--dry-run", "--device-label", custom_lbl, "--markdown"])
                self.assertEqual(lbl_proc.returncode, 0, lbl_proc.stderr)
                self.assertIn(custom_lbl, lbl_proc.stdout)
                m_lbl = re.search(r"```json\s*(\{.*?\})\s*```", lbl_proc.stdout, flags=re.S)
                self.assertIsNotNone(m_lbl)
                assert m_lbl is not None
                lbl_rec = json.loads(m_lbl.group(1))
                self.assertEqual(lbl_rec["hardware"]["label"], custom_lbl)
                prove.validate_prove_receipt(lbl_rec)
            for bad_lbl in ("/Users/alice/m5", "192.168.1.5", "myhost.local", "node.tail99.ts.net"):
                bad_proc = _ts.run_cli(["prove", "qwen3-4b.gguf", "--dry-run", "--device-label", bad_lbl, "--json"])
                self.assertNotEqual(bad_proc.returncode, 0, f"CLI failed to reject leaky --device-label: {bad_lbl}")
            tmpl_text = (REPO / ".github/ISSUE_TEMPLATE/050-silicon-receipt.yml").read_text(encoding="utf-8")
            self.assertNotIn("type: dropdown", tmpl_text)
            self.assertIn("Apple M5 / M5 Ultra / M6 / M7+", tmpl_text)
            pd = _ts.run_cli(["discover", "--source", "local", "--sanitized", "--json"])
            self.assertTrue(pd.returncode == 0 and json.loads(pd.stdout)["schema"] == "sandrune.discovered_models.v1")

        self.assertEqual((self_optimize.evaluate_abba_trial(100.0, 120.0, 118.0, 85.0)["state"], self_optimize.evaluate_abba_trial(100.0, 120.0, 118.0, 85.0)["accepted"]), ("aborted_thermal_drift", False))
        self.assertEqual((self_optimize.evaluate_abba_trial(100.0, 150.0, 150.0, 100.0, numerical_ok=False)["state"], self_optimize.evaluate_abba_trial(100.0, 150.0, 150.0, 100.0, numerical_ok=False)["accepted"]), ("rejected_numerical", False))
        self.assertEqual((self_optimize.evaluate_abba_trial(98.0, 108.0, 101.0, 102.0)["state"], self_optimize.evaluate_abba_trial(98.0, 108.0, 101.0, 102.0)["accepted"]), ("retained_default", False))
        with tempfile.TemporaryDirectory() as td:
            store = Path(td) / "self_opt.json"
            m4 = autoconfig_serve.HostProfile(device_id="m4_test", label="Apple M4", total_ram_gib=24.0, vram_gib=24.0, is_uma=True, vendor="metal", bw_gbs=120.0)

            def fake_eval(cand: object) -> tuple[float, bool]:
                return (50.0, True) if cand is None else ((60.0, True) if getattr(cand, "candidate_id", "") == "metal_ub1024_q8" else (50.5, True))

            res = self_optimize.run_self_optimize("qwen3-4b.gguf", backend="metal", evaluator=fake_eval, profiles_path=store, host=m4)
            self.assertEqual((res["state"], res["winner"]["candidate_id"]), ("verified_improvement", "metal_ub1024_q8"))
            self.assertAlmostEqual(res["winner"]["gain_pct"], 20.0, places=1)
            self.assertEqual(self_optimize.get_optimize_status(store)["count"], 1)
            self.assertTrue(self_optimize.rollback_profile("qwen3-4b.gguf", backend="metal", profiles_path=store, host=m4)["rolled_back"])
            self.assertEqual(self_optimize.get_optimize_status(store)["count"], 0)
            po = _ts.run_cli(["optimize", "qwen3-4b.gguf", "--dry-run", "--json"])
            self.assertTrue(po.returncode == 0 and json.loads(po.stdout)["schema"] == "sandrune.self_opt_profiles.v1")


if __name__ == "__main__":
    unittest.main()
