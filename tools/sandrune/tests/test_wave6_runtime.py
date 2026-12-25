#!/usr/bin/env python3
"""
Wave 6 Lane 6A comprehensive runtime test suite:
  - SV-10: bounded deterministic result cache in mesh_router.py
  - SV-07: shared-prefix parallel Best-of-N in mesh_router.py
  - SP-05: corpus_ngram.py persistent n-gram cache + llama-lookup binary format
  - SV-13/KV-15/QT-05/QT-14/SV-11/KE-06/QT-13: autoconfig_serve.py on synthetic GGUF v3 files
  - TP-12/SV-12/TP-03: workload_harness.py against live mock OpenAI HTTP server
"""

from __future__ import annotations

import http.client
import http.server
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import autoconfig_serve  # noqa: E402
import corpus_ngram  # noqa: E402
import mesh_router  # noqa: E402
from tools.sandrune.lab import workload_harness  # noqa: E402


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_kv_str(key: str, val: str) -> bytes:
    return _gguf_str(key) + struct.pack("<I", 8) + _gguf_str(val)


def _gguf_kv_u32(key: str, val: int) -> bytes:
    return _gguf_str(key) + struct.pack("<II", 4, int(val))


def _write_synthetic_gguf(
    path: Path,
    *,
    arch: str,
    n_layers: int,
    n_embd: int,
    n_head: int,
    n_kv: int,
    vocab: int,
    swa_window: int = 0,
    full_interval: int = 0,
    expert_count: int = 0,
    ffn_dim: int = 4096,
    ffn_type: int = 0,  # F32 = 4 bytes/elem
) -> Path:
    """Write a minimal valid GGUF v3 header + tensor descriptors (no weight payload needed)."""
    kvs = [
        _gguf_kv_str("general.architecture", arch),
        _gguf_kv_u32(f"{arch}.block_count", n_layers),
        _gguf_kv_u32(f"{arch}.embedding_length", n_embd),
        _gguf_kv_u32(f"{arch}.attention.head_count", n_head),
        _gguf_kv_u32(f"{arch}.attention.head_count_kv", n_kv),
    ]
    if swa_window > 0:
        kvs.append(_gguf_kv_u32(f"{arch}.attention.sliding_window", swa_window))
    if full_interval > 0:
        kvs.append(_gguf_kv_u32(f"{arch}.full_attention_interval", full_interval))
    if expert_count > 0:
        kvs.append(_gguf_kv_u32(f"{arch}.expert_count", expert_count))
        kvs.append(_gguf_kv_u32(f"{arch}.expert_used_count", 2))

    tensors: list[tuple[str, tuple[int, ...], int]] = [
        ("token_embd.weight", (n_embd, vocab), 1),
        ("output.weight", (n_embd, vocab), 1),
        ("output_norm.weight", (n_embd,), 0),
    ]
    for i in range(n_layers):
        tensors.append((f"blk.{i}.attn_q.weight", (n_embd, n_embd), 1))
        tensors.append((f"blk.{i}.attn_norm.weight", (n_embd,), 0))
        if expert_count > 1:
            tensors.append((f"blk.{i}.ffn_gate_exps.weight", (n_embd, ffn_dim, expert_count), ffn_type))
            tensors.append((f"blk.{i}.ffn_up_exps.weight", (n_embd, ffn_dim, expert_count), ffn_type))
            tensors.append((f"blk.{i}.ffn_down_exps.weight", (ffn_dim, n_embd, expert_count), ffn_type))
        else:
            tensors.append((f"blk.{i}.ffn_gate.weight", (n_embd, ffn_dim), ffn_type))
            tensors.append((f"blk.{i}.ffn_up.weight", (n_embd, ffn_dim), ffn_type))
            tensors.append((f"blk.{i}.ffn_down.weight", (ffn_dim, n_embd), ffn_type))

    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    t_blobs: list[bytes] = []
    offset = 0
    for name, dims, gtype in tensors:
        blob = _gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            blob += struct.pack("<Q", d)
        blob += struct.pack("<IQ", gtype, offset)
        t_blobs.append(blob)
        offset += 64

    path.write_bytes(hdr + b"".join(kvs) + b"".join(t_blobs))
    return path


class _MockOpenAIServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, name: str = "Wave6Peer", *, stream_delay_s: float = 0.0) -> None:
        self.peer_name = name
        self.stream_delay_s = stream_delay_s
        self.requests: list[dict[str, object]] = []
        self._lock = threading.Lock()
        self._seq = 0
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

    def do_POST(self) -> None:
        srv: _MockOpenAIServer = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        body = json.loads(raw.decode("utf-8")) if raw else {}
        hdrs = {k.lower(): v for k, v in self.headers.items()}
        seq = srv.record({
            "path": self.path,
            "headers": hdrs,
            "body": body,
        })
        model = str(body.get("model") or "wave6-model")
        want_stream = bool(body.get("stream", False))

        if self.path == "/v1/embeddings":
            resp_obj = {
                "object": "list",
                "model": model,
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3, float(seq)]}],
                "usage": {"prompt_tokens": 8, "total_tokens": 8},
            }
            payload = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/v1/completions":
            if want_stream:
                if srv.stream_delay_s > 0:
                    time.sleep(srv.stream_delay_s)
                chunks = [
                    {"id": f"c-{seq}", "choices": [{"index": 0, "text": f"tok-{seq}", "finish_reason": None}]},
                    {
                        "id": f"c-{seq}",
                        "choices": [{"index": 0, "text": " done", "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 60}},
                    },
                ]
                out = b"".join(f"data: {json.dumps(c)}\n\n".encode("utf-8") for c in chunks) + b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)
                return
            stage = hdrs.get("x-sandrune-shared-prefix-stage", "")
            bidx = hdrs.get("x-sandrune-shared-prefix-index", "0")
            resp_obj = {
                "id": f"cmpl-{seq}",
                "object": "text_completion",
                "model": model,
                "choices": [{"index": 0, "text": f"seq={seq}:stage={stage}:b={bidx}", "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 1 if stage == "warm" else 10,
                    "prompt_tokens_details": {"cached_tokens": 40 if stage == "branch" else 0},
                },
                "timings": {"cache_n": 40 if seq > 1 else 0, "predicted_n": 10},
            }
            payload = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            return

        # /v1/chat/completions
        if want_stream:
            if srv.stream_delay_s > 0:
                time.sleep(srv.stream_delay_s)
            chunks = [
                {"id": f"chat-{seq}", "choices": [{"index": 0, "delta": {"content": f"hi-{seq}"}, "finish_reason": None}]},
                {"id": f"chat-{seq}", "choices": [{"index": 0, "delta": {"content": " end"}, "finish_reason": "stop"}]},
                {
                    "id": f"chat-{seq}",
                    "choices": [],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 16, "prompt_tokens_details": {"cached_tokens": 75 if seq > 1 else 0}},
                },
            ]
            out = b"".join(f"data: {json.dumps(c)}\n\n".encode("utf-8") for c in chunks) + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(out)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out)
            return

        stage = hdrs.get("x-sandrune-shared-prefix-stage", "")
        bidx = hdrs.get("x-sandrune-shared-prefix-index", "0")
        resp_obj = {
            "id": f"chat-{seq}",
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": f"reply-{seq}-b{bidx}"},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 1 if stage == "warm" else 20,
                "prompt_tokens_details": {"cached_tokens": 50 if (stage == "branch" or seq > 1) else 0},
            },
            "timings": {"cache_n": 50 if seq > 1 else 0, "predicted_n": 20},
        }
        payload = json.dumps(resp_obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)


def _peer_node(peer: _MockOpenAIServer, node_id: str = "peer-w6", model: str = "wave6-model") -> dict[str, object]:
    return {
        "id": node_id,
        "node_id": node_id,
        "name": peer.peer_name,
        "host": "127.0.0.1",
        "port": peer.server_port,
        "scheme": "http",
        "role": "serving",
        "status": "online",
        "online": True,
        "is_local": True,
        "transport": "loopback",
        "link_mode": "direct",
        "active_model": model,
        "models": [model],
        "slots_total": 8,
        "slots_busy": 0,
    }


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, object] | None = None,
) -> tuple[int, dict[str, str], dict[str, object]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs: dict[str, str] = {}
    raw = b""
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
        hdrs["Content-Length"] = str(len(raw))
    conn.request(method, path, body=raw if body is not None else None, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read().decode("utf-8")
    resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, resp_hdrs, json.loads(data)


class TestWave6RouterMultipliers(unittest.TestCase):
    def _start_peer(self, **kwargs: object) -> _MockOpenAIServer:
        peer = _MockOpenAIServer(**kwargs)  # type: ignore[arg-type]
        self.addCleanup(peer.shutdown)
        self.addCleanup(peer.server_close)
        threading.Thread(target=peer.serve_forever, daemon=True).start()
        return peer

    def _start_router(self) -> tuple[mesh_router.MeshRouter, mesh_router.SandruneRouterHTTPServer]:
        router = mesh_router.MeshRouter()
        self.addCleanup(router.close)
        srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router)
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return router, srv

    def test_sv10_deterministic_result_cache_hits_and_bypasses(self) -> None:
        peer = self._start_peer()
        topo = {"nodes": [_peer_node(peer)], "counts": {"serving": 1, "total": 1}, "generated_at": 1700000100.0}
        _, srv = self._start_router()

        env = {
            "SANDRUNE_ROUTER_RESULT_CACHE": "1",
            "SANDRUNE_ROUTER_RESULT_CACHE_MAX": "16",
            "SANDRUNE_ROUTER_RESULT_CACHE_TTL_S": "300",
            "SANDRUNE_ROUTER_SHARED_PREFIX_N": "0",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
                det_body = {
                    "model": "wave6-model",
                    "messages": [{"role": "user", "content": "deterministic prompt"}],
                    "temperature": 0,
                    "max_tokens": 32,
                    "seed": 42,
                }
                c1, h1, d1 = _http_json(srv.server_port, "POST", "/v1/chat/completions", body=det_body)
                c2, h2, d2 = _http_json(srv.server_port, "POST", "/v1/chat/completions", body=det_body)
                self.assertEqual(c1, 200)
                self.assertEqual(c2, 200)
                self.assertEqual(h1.get("x-sandrune-result-cache"), "MISS")
                self.assertEqual(h2.get("x-sandrune-result-cache"), "HIT")
                self.assertEqual(d1, d2)
                self.assertEqual(len(peer.requests), 1)

                # temperature=0.7 bypasses cache completely
                rand_body = {**det_body, "temperature": 0.7}
                c3, h3, d3 = _http_json(srv.server_port, "POST", "/v1/chat/completions", body=rand_body)
                c4, h4, d4 = _http_json(srv.server_port, "POST", "/v1/chat/completions", body=rand_body)
                self.assertEqual(c3, 200)
                self.assertEqual(c4, 200)
                self.assertNotIn("x-sandrune-result-cache", h3)
                self.assertNotIn("x-sandrune-result-cache", h4)
                self.assertNotEqual(d3["choices"][0]["message"]["content"], d4["choices"][0]["message"]["content"])
                self.assertEqual(len(peer.requests), 3)

                # /v1/embeddings always cached
                emb_body = {"model": "wave6-model", "input": "hello world"}
                ce1, he1, de1 = _http_json(srv.server_port, "POST", "/v1/embeddings", body=emb_body)
                ce2, he2, de2 = _http_json(srv.server_port, "POST", "/v1/embeddings", body=emb_body)
                self.assertEqual(ce1, 200)
                self.assertEqual(ce2, 200)
                self.assertEqual(he1.get("x-sandrune-result-cache"), "MISS")
                self.assertEqual(he2.get("x-sandrune-result-cache"), "HIT")
                self.assertEqual(de1, de2)
                self.assertEqual(len(peer.requests), 4)

                # /v1/completions with temperature=0 cached
                cmp_body = {"model": "wave6-model", "prompt": "print(1)", "temperature": 0.0, "max_tokens": 16}
                cc1, hc1, _ = _http_json(srv.server_port, "POST", "/v1/completions", body=cmp_body)
                cc2, hc2, _ = _http_json(srv.server_port, "POST", "/v1/completions", body=cmp_body)
                self.assertEqual(cc1, 200)
                self.assertEqual(cc2, 200)
                self.assertEqual(hc1.get("x-sandrune-result-cache"), "MISS")
                self.assertEqual(hc2.get("x-sandrune-result-cache"), "HIT")
                self.assertEqual(len(peer.requests), 5)

                _, _, topo_json = _http_json(srv.server_port, "GET", "/v1/sandrune/topology")
                self.assertEqual(topo_json["result_cache_hits"], 3)
                self.assertEqual(topo_json["result_cache_misses"], 3)
                self.assertTrue(topo_json["result_cache"]["enabled"])

                _, _, status_json = _http_json(srv.server_port, "GET", "/v1/sandrune/status")
                self.assertEqual(status_json["result_cache_hits"], 3)
                self.assertEqual(status_json["result_cache_misses"], 3)

    def test_sv10_default_off_and_lru_ttl(self) -> None:
        cache = mesh_router.BoundedResultCache(max_entries=2, ttl_s=10.0)
        cache.put("a", b'{"v":1}', now=1.0)
        cache.put("b", b'{"v":2}', now=2.0)
        self.assertIsNotNone(cache.get("a", now=3.0))  # touch a so b is LRU
        cache.put("c", b'{"v":3}', now=4.0)
        self.assertIsNone(cache.get("b", now=4.1))  # evicted
        self.assertIsNotNone(cache.get("a", now=4.1))
        self.assertIsNone(cache.get("a", now=20.0))  # TTL expired

        peer = self._start_peer()
        topo = {"nodes": [_peer_node(peer)], "counts": {"serving": 1, "total": 1}, "generated_at": 1700000101.0}
        _, srv = self._start_router()
        clean_env = {k: v for k, v in os.environ.items() if k != "SANDRUNE_ROUTER_RESULT_CACHE"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
                body = {"model": "wave6-model", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}
                _, h1, _ = _http_json(srv.server_port, "POST", "/v1/chat/completions", body=body)
                _, h2, _ = _http_json(srv.server_port, "POST", "/v1/chat/completions", body=body)
                self.assertNotIn("x-sandrune-result-cache", h1)
                self.assertNotIn("x-sandrune-result-cache", h2)
                self.assertEqual(len(peer.requests), 2)

    def test_sv07_shared_prefix_best_of_3_chat_and_completions(self) -> None:
        peer = self._start_peer()
        topo = {"nodes": [_peer_node(peer)], "counts": {"serving": 1, "total": 1}, "generated_at": 1700000200.0}
        _, srv = self._start_router()

        env = {"SANDRUNE_ROUTER_SHARED_PREFIX_N": "1", "SANDRUNE_ROUTER_RESULT_CACHE": "0"}
        with mock.patch.dict(os.environ, env, clear=False):
            with mock.patch.object(mesh_router.mesh, "discover_mesh_topology", return_value=topo):
                body = {
                    "model": "wave6-model",
                    "messages": [{"role": "user", "content": "shared prefix task"}],
                    "temperature": 0.8,
                    "max_tokens": 32,
                    "n": 3,
                }
                code, hdrs, data = _http_json(srv.server_port, "POST", "/v1/chat/completions", body=body)
                self.assertEqual(code, 200)
                self.assertEqual(hdrs.get("x-sandrune-shared-prefix-n"), "3")
                self.assertEqual(data["object"], "chat.completion")
                choices = data["choices"]
                self.assertEqual([c["index"] for c in choices], [0, 1, 2])
                self.assertEqual(data["usage"]["prompt_tokens"], 300)
                self.assertEqual(data["usage"]["completion_tokens"], 60)

                # Backend sees EXACTLY 1 warm call + 3 branch calls
                self.assertEqual(len(peer.requests), 4)
                warm_reqs = [r for r in peer.requests if r["headers"].get("x-sandrune-shared-prefix-stage") == "warm"]
                br_reqs = [r for r in peer.requests if r["headers"].get("x-sandrune-shared-prefix-stage") == "branch"]
                self.assertEqual(len(warm_reqs), 1)
                self.assertEqual(warm_reqs[0]["body"]["max_tokens"], 1)
                self.assertEqual(warm_reqs[0]["body"]["n"], 1)
                self.assertIs(warm_reqs[0]["body"]["cache_prompt"], True)
                self.assertEqual(len(br_reqs), 3)
                self.assertTrue(all(r["body"]["n"] == 1 and r["body"]["cache_prompt"] is True for r in br_reqs))

                # Reject n > 8 cleanly (fail-closed 400)
                bad_code, _, _ = _http_json(srv.server_port, "POST", "/v1/chat/completions", body={**body, "n": 9})
                self.assertEqual(bad_code, 400)

                # /v1/completions Best-of-2
                peer.requests.clear()
                cc, ch, cd = _http_json(
                    srv.server_port,
                    "POST",
                    "/v1/completions",
                    body={"model": "wave6-model", "prompt": "def f():", "n": 2, "max_tokens": 16, "temperature": 0.7},
                )
                self.assertEqual(cc, 200)
                self.assertEqual(ch.get("x-sandrune-shared-prefix-n"), "2")
                self.assertEqual([c["index"] for c in cd["choices"]], [0, 1])
                self.assertEqual(len(peer.requests), 3)

                _, _, topo_json = _http_json(srv.server_port, "GET", "/v1/sandrune/topology")
                self.assertEqual(topo_json["shared_prefix_n_calls"], 2)
                self.assertEqual(topo_json["shared_prefix_n_branches"], 5)


class TestWave6CorpusNgram(unittest.TestCase):
    def test_sp05_build_atomic_reload_roundtrip_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "sample.py"
            src.write_text("def alpha_beta():\n    return alpha_beta_gamma\n" * 4, encoding="utf-8")
            jpath = root / "corpus.json"
            bpath = root / "corpus_static.bin"

            cache = corpus_ngram.CorpusNgramCache(ngram_max=4, max_entries=512)
            cache.update_from_files([src])
            cache.update_from_texts(["def alpha_beta(): return alpha_beta_gamma"])
            cache.save_atomic(jpath, static_bin_path=bpath)

            reloaded = corpus_ngram.CorpusNgramCache.load(jpath)
            preds = reloaded.query_text("return", top_k=3)
            self.assertTrue(len(preds) >= 1)
            self.assertEqual(preds[0]["token"], "alpha_beta_gamma")

            # Verify exact binary llama-lookup round-trip
            bin_map = corpus_ngram.read_llama_ngram_cache(bpath)
            self.assertEqual(len(bin_map), len(reloaded._table))
            for key, bucket in reloaded._table.items():
                self.assertEqual(bin_map[key], bucket)

            # Emit exact llama-server flags
            flags = corpus_ngram.emit_lookup_flags(static_path=bpath, dynamic_path=root / "dyn.bin")
            self.assertEqual(flags, ["--lookup-cache-static", str(bpath.absolute()), "--lookup-cache-dynamic", str((root / "dyn.bin").absolute())])

            # Symlink refused fail-closed
            sym = root / "sym.bin"
            sym.symlink_to(bpath)
            with self.assertRaises(ValueError):
                corpus_ngram.emit_lookup_flags(static_path=sym)


class TestWave6AutoconfigServe(unittest.TestCase):
    def test_sv13_dense_fitting_and_swa_full(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf = _write_synthetic_gguf(
                Path(td) / "swa_small.gguf",
                arch="gemma3",
                n_layers=8,
                n_embd=512,
                n_head=8,
                n_kv=2,
                vocab=131072,
                swa_window=1024,
                ffn_dim=1024,
                ffn_type=1,  # F16 small
            )
            host = autoconfig_serve.HostProfile(
                device_id="unseen_test_chip_32g",
                label="Unseen Test Chip 32 GiB",
                total_ram_gib=32.0,
                vram_gib=32.0,
                is_uma=True,
                vendor="honeykrisp",
                bw_gbs=200.0,
                os_name="linux",
                arch="aarch64",
                coopmat_available=True,
            )
            plan = autoconfig_serve.autoconfig_serve(gguf, host_profile=host, ctx=4096, parallel=1)
            self.assertEqual(plan["policies"]["kv15"]["swa_mode"], "swa_full")
            self.assertIn("--swa-full", plan["argv"])
            self.assertFalse(plan["policies"]["qt05"]["offload_needed"])
            self.assertNotIn("-ot", plan["argv"])
            self.assertIn("--cache-ram", plan["argv"])
            self.assertIn("SANDRUNE_PIPELINE_CACHE", plan["env"])
            self.assertEqual(plan["env"].get("SANDRUNE_PUSH_DESCRIPTORS"), "1")
            self.assertIsNone(plan["env"].get("SANDRUNE_TARGET_VOCAB_LIMIT"))
            self.assertIsNone(plan["env"].get("SANDRUNE_DRAFT_VOCAB_LIMIT"))
            capped = autoconfig_serve.autoconfig_serve(
                gguf,
                host_profile=host,
                ctx=4096,
                parallel=1,
                target_vocab_cap=32768,
                draft_vocab_cap=32768,
            )
            self.assertEqual(capped["env"].get("SANDRUNE_TARGET_VOCAB_LIMIT"), "32768")
            self.assertEqual(capped["env"].get("SANDRUNE_DRAFT_VOCAB_LIMIT"), "32768")
            self.assertTrue(plan["policies"]["ke06"]["bootstrap"])
            self.assertEqual(plan["policies"]["ke06"]["schema"], "sandrune.roof.device_anchors.v1")

    def test_sv13_tight_uma_moe_offload_and_swa_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Make MoE expert tensors exceed safe budget (6.0 GiB) of an 8 GiB UMA host.
            gguf = _write_synthetic_gguf(
                Path(td) / "moe_tight.gguf",
                arch="qwen3moe",
                n_layers=24,
                n_embd=1024,
                n_head=8,
                n_kv=2,
                vocab=32000,
                swa_window=2048,
                full_interval=4,
                expert_count=16,
                ffn_dim=2048,
                ffn_type=0,  # F32 (~9.0 GiB experts)
            )
            tight_uma_host = autoconfig_serve.HostProfile(
                device_id="m1_8gb",
                label="Apple M1 8 GiB",
                total_ram_gib=8.0,
                vram_gib=8.0,
                is_uma=True,
                vendor="apple",
                bw_gbs=62.3,
                os_name="darwin",
                arch="arm64",
            )
            uma_plan = autoconfig_serve.autoconfig_serve(gguf, host_profile=tight_uma_host, ctx=8192, parallel=2)
            self.assertEqual(uma_plan["policies"]["kv15"]["swa_mode"], "ring_checkpoints")
            self.assertIn("-ctxcp", uma_plan["argv"])
            self.assertIn("-cms", uma_plan["argv"])
            # UMA CPU and GPU share physical LPDDR RAM; -ot ...=CPU saves 0 bytes on UMA.
            self.assertTrue(uma_plan["policies"]["qt05"]["offload_needed"])
            self.assertFalse(uma_plan["policies"]["qt05"]["fits_after_offload"])
            self.assertNotIn("-ot", uma_plan["argv"])
            self.assertFalse(uma_plan["policies"]["ke06"]["bootstrap"])  # m1_8gb is in roof_device_anchors.json

            # Discrete GPU (6.5 GiB safe-ish VRAM + 32 GiB host RAM) legitimately offloads experts/FFNs to host CPU RAM.
            discrete_host = autoconfig_serve.HostProfile(
                device_id="rtx_2060_6gb",
                label="NVIDIA GeForce RTX 2060",
                total_ram_gib=32.0,
                vram_gib=6.5,
                is_uma=False,
                vendor="nvidia",
                bw_gbs=336.0,
                os_name="linux",
                arch="x86_64",
            )
            plan = autoconfig_serve.autoconfig_serve(gguf, host_profile=discrete_host, ctx=8192, parallel=2)
            self.assertEqual(plan["policies"]["kv15"]["swa_mode"], "ring_checkpoints")
            self.assertTrue(plan["policies"]["qt05"]["offload_needed"])
            self.assertIn("-ot", plan["argv"])
            self.assertIn(r"\.ffn_(gate|up|down|gate_up)_exps\.=CPU", plan["policies"]["qt05"]["overrides"])
            self.assertTrue(plan["policies"]["qt05"]["fits_after_offload"])

            dense_gguf = _write_synthetic_gguf(
                Path(td) / "dense_tight.gguf",
                arch="llama",
                n_layers=32,
                n_embd=2048,
                n_head=16,
                n_kv=4,
                vocab=32000,
                ffn_dim=8192,
                ffn_type=0,  # F32 (~6.0 GiB FFN)
            )
            dense_plan = autoconfig_serve.autoconfig_serve(dense_gguf, host_profile=discrete_host, ctx=4096, parallel=1)
            self.assertTrue(dense_plan["policies"]["qt05"]["offload_needed"])
            self.assertTrue(any("blk\\." in ov and "ffn_.*=CPU" in ov for ov in dense_plan["policies"]["qt05"]["overrides"]))

    def test_qt13_pipeline_argv_and_validation(self) -> None:
        conv = autoconfig_serve.build_pipeline_argv(
            "convert",
            hf_dir="/models/hf",
            gguf_path="/models/out.gguf",
            out_type="f16",
            quant_type="Q4_K_M",
        )
        self.assertEqual(len(conv), 2)
        self.assertIn("--outtype", conv[0])
        self.assertEqual(conv[1][-1], "Q4_K_M")

        pull = autoconfig_serve.build_pipeline_argv("pull", hf_repo="Qwen/Qwen3-4B-GGUF:Q4_K_M")
        self.assertEqual(pull[0][1:3], ["-hf", "Qwen/Qwen3-4B-GGUF:Q4_K_M"])

        run_cmds = autoconfig_serve.build_pipeline_argv("run", gguf_path="/models/out.gguf")
        self.assertEqual(run_cmds[0][:3], ["llama-server", "-m", "/models/out.gguf"])

        with self.assertRaises(ValueError):
            autoconfig_serve.build_pipeline_argv("pull", hf_repo="bad repo; rm -rf /")
        with self.assertRaises(ValueError):
            autoconfig_serve.build_pipeline_argv("run", gguf_path="/tmp/bad\nname.gguf")


class TestWave6WorkloadHarness(unittest.TestCase):
    def test_tp12_sv12_tp03_live_mock_stream_and_nonstream(self) -> None:
        peer = _MockOpenAIServer(stream_delay_s=0.005)
        self.addCleanup(peer.shutdown)
        self.addCleanup(peer.server_close)
        threading.Thread(target=peer.serve_forever, daemon=True).start()

        with tempfile.TemporaryDirectory() as td:
            gguf = _write_synthetic_gguf(
                Path(td) / "roof_test.gguf",
                arch="llama",
                n_layers=4,
                n_embd=512,
                n_head=8,
                n_kv=2,
                vocab=32000,
                ffn_dim=1024,
                ffn_type=1,
            )
            url = f"http://127.0.0.1:{peer.server_port}"
            rep = workload_harness.run_workload(
                url=url,
                model="wave6-model",
                concurrency=2,
                turns=2,
                shared_prefix_chars=256,
                max_tokens=16,
                stream=True,
                gguf_path=gguf,
                device_bw_gbs=166.9,
                device_compute_tflops=2.7,
                active_params_b=1.0,
                power_reader=lambda: {"power_sensor": "mock_rapl", "watts": 10.0, "temp_c": 52.0},
            )
            self.assertEqual(rep["requests"]["total"], 4)
            self.assertEqual(rep["requests"]["ok"], 4)
            self.assertEqual(rep["requests"]["errors"], 0)
            self.assertEqual(rep["ttft_mode"], "stream_first_delta")
            self.assertIsNotNone(rep["ttft_ms"]["p50"])
            self.assertIsNotNone(rep["ttft_ms"]["p99"])
            self.assertGreater(rep["aggregate_tok_per_sec"], 0.0)
            self.assertGreater(rep["prefix_cache_hit_rate"], 0.0)
            self.assertEqual(rep["wka_roofline"]["status"], "ok")
            self.assertIn("W", rep["wka_roofline"]["bottleneck_shares"])
            self.assertEqual(rep["energy"]["power_sensor"], "mock_rapl")
            self.assertGreater(rep["energy"]["tokens_per_joule"], 0.0)

            # Honest unavailable power sensor reporting
            rep_unavail = workload_harness.run_workload(
                url=url,
                model="wave6-model",
                concurrency=1,
                turns=1,
                stream=False,
                endpoint="/v1/completions",
                power_reader=lambda: {"power_sensor": "unavailable", "watts": None, "temp_c": None},
            )
            self.assertEqual(rep_unavail["requests"]["ok"], 1)
            self.assertEqual(rep_unavail["ttft_mode"], "non_stream_e2e")
            self.assertEqual(rep_unavail["energy"]["power_sensor"], "unavailable")
            self.assertIsNone(rep_unavail["energy"]["tokens_per_joule"])
            self.assertEqual(rep_unavail["wka_roofline"]["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
