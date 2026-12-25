#!/usr/bin/env python3
"""Wave 6 Lane 6A runtime tests: SV-10, SV-07, SP-05, SV-13/KV-15/QT-05/QT-13, TP-12/SV-12/TP-03."""

from __future__ import annotations

import http.server
import json
import os
from pathlib import Path
import threading
import time
import unittest
from unittest import mock
import tempfile

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

import autoconfig_serve  # noqa: E402
import corpus_ngram  # noqa: E402
import mesh_router  # noqa: E402
from tools.sandrune.lab import workload_harness  # noqa: E402


def _write_gguf(
    path: Path, *, arch: str, n_layers: int, n_embd: int, n_head: int, n_kv: int, vocab: int,
    swa_window: int = 0, full_interval: int = 0, expert_count: int = 0, ffn_dim: int = 4096, ffn_type: int = 0,
) -> Path:
    meta: dict = {
        "general.architecture": arch, f"{arch}.block_count": n_layers, f"{arch}.embedding_length": n_embd,
        f"{arch}.attention.head_count": n_head, f"{arch}.attention.head_count_kv": n_kv,
    }
    if swa_window > 0:
        meta[f"{arch}.attention.sliding_window"] = swa_window
    if full_interval > 0:
        meta[f"{arch}.full_attention_interval"] = full_interval
    if expert_count > 0:
        meta[f"{arch}.expert_count"] = expert_count
        meta[f"{arch}.expert_used_count"] = 2
    tensors = [("token_embd.weight", [n_embd, vocab], 1, 0), ("output.weight", [n_embd, vocab], 1, 0), ("output_norm.weight", [n_embd], 0, 0)]
    for i in range(n_layers):
        tensors += [(f"blk.{i}.attn_q.weight", [n_embd, n_embd], 1, 0), (f"blk.{i}.attn_norm.weight", [n_embd], 0, 0)]
        suf, dims = ("_exps", [n_embd, ffn_dim, expert_count]) if expert_count > 1 else ("", [n_embd, ffn_dim])
        down_dims = [ffn_dim, n_embd, expert_count] if expert_count > 1 else [ffn_dim, n_embd]
        tensors += [(f"blk.{i}.ffn_gate{suf}.weight", dims, ffn_type, 0), (f"blk.{i}.ffn_up{suf}.weight", dims, ffn_type, 0), (f"blk.{i}.ffn_down{suf}.weight", down_dims, ffn_type, 0)]
    return _ts.write_synthetic_gguf(path, metadata=meta, tensors=tensors)


class _MockOpenAIServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, name: str = "Wave6Peer", *, stream_delay_s: float = 0.0) -> None:
        self.peer_name, self.stream_delay_s = name, stream_delay_s
        self.requests: list[dict[str, object]] = []
        self._lock, self._seq = threading.Lock(), 0
        super().__init__(("127.0.0.1", 0), _MockOpenAIHandler)

    def record(self, entry: dict[str, object]) -> int:
        with self._lock:
            self._seq += 1
            self.requests.append(entry)
            return self._seq


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send(self, payload: bytes, ctype: str = "application/json") -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        srv: _MockOpenAIServer = self.server  # type: ignore[assignment]
        raw = self.rfile.read(int(self.headers.get("Content-Length") or "0"))
        body = json.loads(raw.decode("utf-8")) if raw else {}
        hdrs = {k.lower(): v for k, v in self.headers.items()}
        seq = srv.record({"path": self.path, "headers": hdrs, "body": body})
        model, stream = str(body.get("model") or "wave6-model"), bool(body.get("stream", False))
        stage, bidx = hdrs.get("x-sandrune-shared-prefix-stage", ""), hdrs.get("x-sandrune-shared-prefix-index", "0")
        if self.path == "/v1/embeddings":
            return self._send(json.dumps({"object": "list", "model": model, "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3, float(seq)]}], "usage": {"prompt_tokens": 8, "total_tokens": 8}}).encode())
        if self.path == "/v1/completions":
            if stream:
                if srv.stream_delay_s > 0:
                    time.sleep(srv.stream_delay_s)
                chunks = [{"id": f"c-{seq}", "choices": [{"index": 0, "text": f"tok-{seq}", "finish_reason": None}]}, {"id": f"c-{seq}", "choices": [{"index": 0, "text": " done", "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 60}}}]
                return self._send(b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n", "text/event-stream")
            return self._send(json.dumps({"id": f"cmpl-{seq}", "object": "text_completion", "model": model, "choices": [{"index": 0, "text": f"seq={seq}:stage={stage}:b={bidx}", "finish_reason": "stop"}], "usage": {"prompt_tokens": 80, "completion_tokens": 1 if stage == "warm" else 10, "prompt_tokens_details": {"cached_tokens": 40 if stage == "branch" else 0}}, "timings": {"cache_n": 40 if seq > 1 else 0, "predicted_n": 10}}).encode())
        if stream:
            if srv.stream_delay_s > 0:
                time.sleep(srv.stream_delay_s)
            chunks = [{"id": f"chat-{seq}", "choices": [{"index": 0, "delta": {"content": f"hi-{seq}"}, "finish_reason": None}]}, {"id": f"chat-{seq}", "choices": [{"index": 0, "delta": {"content": " end"}, "finish_reason": "stop"}]}, {"id": f"chat-{seq}", "choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 16, "prompt_tokens_details": {"cached_tokens": 75 if seq > 1 else 0}}}]
            return self._send(b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n", "text/event-stream")
        self._send(json.dumps({"id": f"chat-{seq}", "object": "chat.completion", "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": f"reply-{seq}-b{bidx}"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 1 if stage == "warm" else 20, "prompt_tokens_details": {"cached_tokens": 50 if (stage == "branch" or seq > 1) else 0}}, "timings": {"cache_n": 50 if seq > 1 else 0, "predicted_n": 20}}).encode())


def _peer_node(peer: _MockOpenAIServer, node_id: str = "peer-w6", model: str = "wave6-model") -> dict[str, object]:
    return {"id": node_id, "node_id": node_id, "name": peer.peer_name, "host": "127.0.0.1", "port": peer.server_port, "scheme": "http", "role": "serving", "status": "online", "online": True, "is_local": True, "transport": "loopback", "link_mode": "direct", "active_model": model, "models": [model], "slots_total": 8, "slots_busy": 0}


def _req(port: int, method: str, path: str, body: dict | None = None):
    st, data, hdrs = _ts.http_json(port, path, method=method, body=body, timeout=5.0)
    return st, hdrs, data


class TestWave6RouterMultipliers(unittest.TestCase):
    def _start(self, **pkw):
        peer = _MockOpenAIServer(**pkw)
        router = mesh_router.MeshRouter()
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router)
        for obj in (router,):
            self.addCleanup(obj.close)
        for s in (peer, srv):
            self.addCleanup(s.shutdown)
            self.addCleanup(s.server_close)
            threading.Thread(target=s.serve_forever, daemon=True).start()
        return peer, router, srv

    def test_sv10_deterministic_result_cache_hits_and_bypasses(self) -> None:
        peer, _, srv = self._start()
        topo = {"nodes": [_peer_node(peer)], "counts": {"serving": 1, "total": 1}, "generated_at": 1700000100.0}
        env = {"SANDRUNE_ROUTER_RESULT_CACHE": "1", "SANDRUNE_ROUTER_RESULT_CACHE_MAX": "16", "SANDRUNE_ROUTER_RESULT_CACHE_TTL_S": "300", "SANDRUNE_ROUTER_SHARED_PREFIX_N": "0"}
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
            det = {"model": "wave6-model", "messages": [{"role": "user", "content": "deterministic prompt"}], "temperature": 0, "max_tokens": 32, "seed": 42}
            c1, h1, d1 = _req(srv.server_port, "POST", "/v1/chat/completions", det)
            c2, h2, d2 = _req(srv.server_port, "POST", "/v1/chat/completions", det)
            self.assertEqual((c1, c2, h1.get("x-sandrune-result-cache"), h2.get("x-sandrune-result-cache"), d1, len(peer.requests)), (200, 200, "MISS", "HIT", d2, 1))
            rnd = {**det, "temperature": 0.7}
            c3, h3, d3 = _req(srv.server_port, "POST", "/v1/chat/completions", rnd)
            c4, h4, d4 = _req(srv.server_port, "POST", "/v1/chat/completions", rnd)
            self.assertTrue((c3, c4) == (200, 200) and "x-sandrune-result-cache" not in h3 and "x-sandrune-result-cache" not in h4 and d3["choices"][0]["message"]["content"] != d4["choices"][0]["message"]["content"] and len(peer.requests) == 3)
            emb = {"model": "wave6-model", "input": "hello world"}
            ce1, he1, de1 = _req(srv.server_port, "POST", "/v1/embeddings", emb)
            ce2, he2, de2 = _req(srv.server_port, "POST", "/v1/embeddings", emb)
            self.assertEqual((ce1, ce2, he1.get("x-sandrune-result-cache"), he2.get("x-sandrune-result-cache"), de1, len(peer.requests)), (200, 200, "MISS", "HIT", de2, 4))
            cmp_b = {"model": "wave6-model", "prompt": "print(1)", "temperature": 0.0, "max_tokens": 16}
            cc1, hc1, _ = _req(srv.server_port, "POST", "/v1/completions", cmp_b)
            cc2, hc2, _ = _req(srv.server_port, "POST", "/v1/completions", cmp_b)
            self.assertEqual((cc1, cc2, hc1.get("x-sandrune-result-cache"), hc2.get("x-sandrune-result-cache"), len(peer.requests)), (200, 200, "MISS", "HIT", 5))
            _, _, tj = _req(srv.server_port, "GET", "/v1/sandrune/topology")
            _, _, sj = _req(srv.server_port, "GET", "/v1/sandrune/status")
            self.assertEqual((tj["result_cache_hits"], tj["result_cache_misses"], tj["result_cache"]["enabled"], sj["result_cache_hits"], sj["result_cache_misses"]), (3, 3, True, 3, 3))

    def test_sv10_default_off_and_lru_ttl(self) -> None:
        cache = mesh_router.BoundedResultCache(max_entries=2, ttl_s=10.0)
        cache.put("a", b'{"v":1}', now=1.0)
        cache.put("b", b'{"v":2}', now=2.0)
        self.assertIsNotNone(cache.get("a", now=3.0))
        cache.put("c", b'{"v":3}', now=4.0)
        self.assertTrue(cache.get("b", now=4.1) is None and cache.get("a", now=4.1) is not None and cache.get("a", now=20.0) is None)
        peer, _, srv = self._start()
        # Verify opt-in MeshRouter(result_cache=None) default-off env path stays disabled.
        topo = {"nodes": [_peer_node(peer)], "counts": {"serving": 1, "total": 1}, "generated_at": 1700000101.0}
        clean = {k: v for k, v in os.environ.items() if k != "SANDRUNE_ROUTER_RESULT_CACHE"}
        with mock.patch.dict(os.environ, clean, clear=True), mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
            body = {"model": "wave6-model", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}
            _, h1, _ = _req(srv.server_port, "POST", "/v1/chat/completions", body)
            _, h2, _ = _req(srv.server_port, "POST", "/v1/chat/completions", body)
            self.assertTrue("x-sandrune-result-cache" not in h1 and "x-sandrune-result-cache" not in h2 and len(peer.requests) == 2)

    def test_sv07_shared_prefix_best_of_3_chat_and_completions(self) -> None:
        peer, _, srv = self._start()
        topo = {"nodes": [_peer_node(peer)], "counts": {"serving": 1, "total": 1}, "generated_at": 1700000200.0}
        with mock.patch.dict(os.environ, {"SANDRUNE_ROUTER_SHARED_PREFIX_N": "1", "SANDRUNE_ROUTER_RESULT_CACHE": "0"}, clear=False), mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
            body = {"model": "wave6-model", "messages": [{"role": "user", "content": "shared prefix task"}], "temperature": 0.8, "max_tokens": 32, "n": 3}
            code, hdrs, data = _req(srv.server_port, "POST", "/v1/chat/completions", body)
            self.assertEqual((code, hdrs.get("x-sandrune-shared-prefix-n"), data["object"], [c["index"] for c in data["choices"]], data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"], len(peer.requests)),
                             (200, "3", "chat.completion", [0, 1, 2], 300, 60, 4))
            warm = [r for r in peer.requests if r["headers"].get("x-sandrune-shared-prefix-stage") == "warm"]
            br = [r for r in peer.requests if r["headers"].get("x-sandrune-shared-prefix-stage") == "branch"]
            self.assertTrue(len(warm) == 1 and warm[0]["body"]["max_tokens"] == 1 and warm[0]["body"]["n"] == 1 and warm[0]["body"]["cache_prompt"] is True and len(br) == 3 and all(r["body"]["n"] == 1 and r["body"]["cache_prompt"] is True for r in br))
            self.assertEqual(_req(srv.server_port, "POST", "/v1/chat/completions", {**body, "n": 9})[0], 400)
            peer.requests.clear()
            cc, ch, cd = _req(srv.server_port, "POST", "/v1/completions", {"model": "wave6-model", "prompt": "def f():", "n": 2, "max_tokens": 16, "temperature": 0.7})
            self.assertEqual((cc, ch.get("x-sandrune-shared-prefix-n"), [c["index"] for c in cd["choices"]], len(peer.requests)), (200, "2", [0, 1], 3))
            _, _, tj = _req(srv.server_port, "GET", "/v1/sandrune/topology")
            self.assertEqual((tj["shared_prefix_n_calls"], tj["shared_prefix_n_branches"]), (2, 5))


class TestWave6CorpusAutoconfigWorkload(unittest.TestCase):
    def test_sp05_build_atomic_reload_roundtrip_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, jpath, bpath = root / "sample.py", root / "corpus.json", root / "corpus_static.bin"
            src.write_text("def alpha_beta():\n    return alpha_beta_gamma\n" * 4, encoding="utf-8")
            c = corpus_ngram.CorpusNgramCache(ngram_max=4, max_entries=512)
            c.update_from_files([src])
            c.update_from_texts(["def alpha_beta(): return alpha_beta_gamma"])
            c.save_atomic(jpath, static_bin_path=bpath)
            rel = corpus_ngram.CorpusNgramCache.load(jpath)
            self.assertEqual(rel.query_text("return", top_k=3)[0]["token"], "alpha_beta_gamma")
            bmap = corpus_ngram.read_llama_ngram_cache(bpath)
            self.assertEqual(len(bmap), len(rel._table))
            for k, v in rel._table.items():
                self.assertEqual(bmap[k], v)
            self.assertEqual(corpus_ngram.emit_lookup_flags(static_path=bpath, dynamic_path=root / "dyn.bin"), ["--lookup-cache-static", str(bpath.absolute()), "--lookup-cache-dynamic", str((root / "dyn.bin").absolute())])
            sym = root / "sym.bin"
            sym.symlink_to(bpath)
            with self.assertRaises(ValueError):
                corpus_ngram.emit_lookup_flags(static_path=sym)

    def test_sv13_autoconfig_and_qt13_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            swa_g = _write_gguf(root / "swa_small.gguf", arch="gemma3", n_layers=8, n_embd=512, n_head=8, n_kv=2, vocab=131072, swa_window=1024, ffn_dim=1024, ffn_type=1)
            host = autoconfig_serve.HostProfile(device_id="unseen_test_chip_32g", label="Unseen Test Chip 32 GiB", total_ram_gib=32.0, vram_gib=32.0, is_uma=True, vendor="honeykrisp", bw_gbs=200.0, os_name="linux", arch="aarch64", coopmat_available=True)
            plan = autoconfig_serve.autoconfig_serve(swa_g, host_profile=host, ctx=4096, parallel=1)
            self.assertTrue(plan["policies"]["kv15"]["swa_mode"] == "swa_full" and "--swa-full" in plan["argv"] and not plan["policies"]["qt05"]["offload_needed"] and "-ot" not in plan["argv"] and "--cache-ram" in plan["argv"])
            self.assertTrue("SANDRUNE_PIPELINE_CACHE" in plan["env"] and plan["env"].get("SANDRUNE_PUSH_DESCRIPTORS") == "1" and plan["env"].get("SANDRUNE_TARGET_VOCAB_LIMIT") is None and plan["env"].get("SANDRUNE_DRAFT_VOCAB_LIMIT") is None)
            cap = autoconfig_serve.autoconfig_serve(swa_g, host_profile=host, ctx=4096, parallel=1, target_vocab_cap=32768, draft_vocab_cap=32768)
            self.assertEqual((cap["env"].get("SANDRUNE_TARGET_VOCAB_LIMIT"), cap["env"].get("SANDRUNE_DRAFT_VOCAB_LIMIT"), plan["policies"]["ke06"]["bootstrap"], plan["policies"]["ke06"]["schema"]), ("32768", "32768", True, "sandrune.roof.device_anchors.v1"))

            moe_g = _write_gguf(root / "moe_tight.gguf", arch="qwen3moe", n_layers=24, n_embd=1024, n_head=8, n_kv=2, vocab=32000, swa_window=2048, full_interval=4, expert_count=16, ffn_dim=2048, ffn_type=0)
            uma_h = autoconfig_serve.HostProfile(device_id="m1_8gb", label="Apple M1 8 GiB", total_ram_gib=8.0, vram_gib=8.0, is_uma=True, vendor="apple", bw_gbs=62.3, os_name="darwin", arch="arm64")
            up = autoconfig_serve.autoconfig_serve(moe_g, host_profile=uma_h, ctx=8192, parallel=2)
            self.assertTrue(up["policies"]["kv15"]["swa_mode"] == "ring_checkpoints" and "-ctxcp" in up["argv"] and "-cms" in up["argv"] and up["policies"]["qt05"]["offload_needed"] and not up["policies"]["qt05"]["fits_after_offload"] and "-ot" not in up["argv"] and not up["policies"]["ke06"]["bootstrap"])
            disc_h = autoconfig_serve.HostProfile(device_id="rtx_2060_6gb", label="NVIDIA GeForce RTX 2060", total_ram_gib=32.0, vram_gib=6.5, is_uma=False, vendor="nvidia", bw_gbs=336.0, os_name="linux", arch="x86_64")
            dp = autoconfig_serve.autoconfig_serve(moe_g, host_profile=disc_h, ctx=8192, parallel=2)
            self.assertTrue(dp["policies"]["kv15"]["swa_mode"] == "ring_checkpoints" and dp["policies"]["qt05"]["offload_needed"] and "-ot" in dp["argv"] and r"\.ffn_(gate|up|down|gate_up)_exps\.=CPU" in dp["policies"]["qt05"]["overrides"] and dp["policies"]["qt05"]["fits_after_offload"])
            den_g = _write_gguf(root / "dense_tight.gguf", arch="llama", n_layers=32, n_embd=2048, n_head=16, n_kv=4, vocab=32000, ffn_dim=8192, ffn_type=0)
            den_p = autoconfig_serve.autoconfig_serve(den_g, host_profile=disc_h, ctx=4096, parallel=1)
            self.assertTrue(den_p["policies"]["qt05"]["offload_needed"] and any("blk\\." in ov and "ffn_.*=CPU" in ov for ov in den_p["policies"]["qt05"]["overrides"]))

        conv = autoconfig_serve.build_pipeline_argv("convert", hf_dir="/models/hf", gguf_path="/models/out.gguf", out_type="f16", quant_type="Q4_K_M")
        self.assertTrue(len(conv) == 2 and "--outtype" in conv[0] and conv[1][-1] == "Q4_K_M")
        self.assertEqual(autoconfig_serve.build_pipeline_argv("pull", hf_repo="Qwen/Qwen3-4B-GGUF:Q4_K_M")[0][1:3], ["-hf", "Qwen/Qwen3-4B-GGUF:Q4_K_M"])
        self.assertEqual(autoconfig_serve.build_pipeline_argv("run", gguf_path="/models/out.gguf")[0][:3], ["llama-server", "-m", "/models/out.gguf"])
        for stage, kw in (("pull", {"hf_repo": "bad repo; rm -rf /"}), ("run", {"gguf_path": "/tmp/bad\nname.gguf"})):
            with self.assertRaises(ValueError):
                autoconfig_serve.build_pipeline_argv(stage, **kw)

    def test_tp12_sv12_tp03_live_mock_stream_and_nonstream(self) -> None:
        peer = _MockOpenAIServer(stream_delay_s=0.005)
        self.addCleanup(peer.shutdown)
        self.addCleanup(peer.server_close)
        threading.Thread(target=peer.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as td:
            gguf = _write_gguf(Path(td) / "roof_test.gguf", arch="llama", n_layers=4, n_embd=512, n_head=8, n_kv=2, vocab=32000, ffn_dim=1024, ffn_type=1)
            url = f"http://127.0.0.1:{peer.server_port}"
            rep = workload_harness.run_workload(
                url=url, model="wave6-model", concurrency=2, turns=2, shared_prefix_chars=256, max_tokens=16, stream=True,
                gguf_path=gguf, device_bw_gbs=166.9, device_compute_tflops=2.7, active_params_b=1.0,
                power_reader=lambda: {"power_sensor": "mock_rapl", "watts": 10.0, "temp_c": 52.0},
            )
            self.assertEqual((rep["requests"]["total"], rep["requests"]["ok"], rep["requests"]["errors"], rep["ttft_mode"], rep["wka_roofline"]["status"], rep["energy"]["power_sensor"]), (4, 4, 0, "stream_first_delta", "ok", "mock_rapl"))
            self.assertTrue(rep["ttft_ms"]["p50"] is not None and rep["ttft_ms"]["p99"] is not None and rep["aggregate_tok_per_sec"] > 0 and rep["prefix_cache_hit_rate"] > 0 and "W" in rep["wka_roofline"]["bottleneck_shares"] and rep["energy"]["tokens_per_joule"] > 0)
            ru = workload_harness.run_workload(url=url, model="wave6-model", concurrency=1, turns=1, stream=False, endpoint="/v1/completions", power_reader=lambda: {"power_sensor": "unavailable", "watts": None, "temp_c": None})
            self.assertEqual((ru["requests"]["ok"], ru["ttft_mode"], ru["energy"]["power_sensor"], ru["energy"]["tokens_per_joule"], ru["wka_roofline"]["status"]), (1, "non_stream_e2e", "unavailable", None, "unavailable"))


if __name__ == "__main__":
    unittest.main()
