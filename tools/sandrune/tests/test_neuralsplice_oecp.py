#!/usr/bin/env python3
"""Unit and live-loopback tests for tools/sandrune/neuralsplice.py and mesh_router OECP-1 L0."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zlib

_SANDRUNE_DIR = Path(__file__).resolve().parents[1]
if str(_SANDRUNE_DIR) not in sys.path:
    sys.path.insert(0, str(_SANDRUNE_DIR))

import mesh_router  # noqa: E402
import neuralsplice as ns  # noqa: E402


def _make_minimal_gguf(path: Path, arch: str = "qwen3_5", n_layer: int = 32, vocab_n: int = 5, eos_id: int = 2) -> None:
    def gstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs: list[bytes] = []
    kvs.append(gstr("general.architecture") + struct.pack("<I", 8) + gstr(arch))
    kvs.append(gstr("general.name") + struct.pack("<I", 8) + gstr("tiny-test"))
    kvs.append(gstr(f"{arch}.block_count") + struct.pack("<II", 4, n_layer))
    kvs.append(gstr(f"{arch}.attention.sliding_window") + struct.pack("<II", 4, 4096))
    kvs.append(gstr(f"{arch}.attention.sliding_window_pattern") + struct.pack("<II", 4, 4))
    toks_blob = b"".join(gstr(f"t{i}") for i in range(vocab_n))
    kvs.append(gstr("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, vocab_n) + toks_blob)
    kvs.append(gstr("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, eos_id))
    hdr = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs)
    path.write_bytes(hdr)


class _DummyTopoRouter(mesh_router.MeshRouter):
    pass


def _start_router(tc: unittest.TestCase):
    nodes = [{
        "id": "node-a",
        "name": "node-a",
        "role": "serving",
        "online": True,
        "host": "127.0.0.1",
        "port": 18080,
        "active_model": "qwen3-4b",
        "models": ["qwen3-4b"],
        "transport": "loopback",
    }]
    topo = {"generated_at": "2026-12-25T00:00:00Z", "nodes": nodes}
    router = _DummyTopoRouter()
    srv = mesh_router.SandruneRouterHTTPServer(("127.0.0.1", 0), router)
    srv.get_topology = lambda: topo  # type: ignore[method-assign]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    tc.addCleanup(srv.server_close)
    tc.addCleanup(srv.shutdown)
    return f"http://127.0.0.1:{srv.server_address[1]}"


class TestNeuralSpliceOecp(unittest.TestCase):
    def test_vocab_fingerprint_and_status_codes(self) -> None:
        self.assertEqual(len(ns.OecpStatus), 12)
        self.assertNotIn(429, ns.STATUS_HTTP_CODES.values())
        self.assertEqual(ns.STATUS_HTTP_CODES[ns.OecpStatus.OECP_ERR_UNSUPPORTED], 501)
        self.assertEqual(ns.STATUS_HTTP_CODES[ns.OecpStatus.OECP_ERR_ROLLBACK_RANGE], 409)
        eos = [151645, 151643]
        probe = [10, 20, 30]
        raw = struct.pack("<II", 151936, 2) + struct.pack("<II", 151643, 151645) + struct.pack("<I", 3) + struct.pack("<III", 10, 20, 30)
        want = f"0x{int.from_bytes(hashlib.sha256(raw).digest()[:8], 'little'):016x}"
        self.assertEqual(ns.compute_vocab_fingerprint(151936, eos, probe), want)
        self.assertEqual(ns.compute_vocab_fingerprint(151936, list(reversed(eos)), probe), want)

    def test_uds_header_codec_and_capacity_guard(self) -> None:
        hdr = ns.encode_uds_header(0x0024, 99, 3, 128)
        self.assertEqual(len(hdr), 24)
        self.assertEqual(ns.decode_uds_header(hdr), (0x0024, 99, 3, 128))
        with self.assertRaises(ns.OecpError) as ctx:
            ns.encode_uds_header(0x0024, 1, 0, ns.UDS_MAX_PAYLOAD + 1)
        self.assertEqual(ctx.exception.code, ns.OecpStatus.OECP_ERR_CAPACITY)
        bad_magic = b"NOPE" + hdr[4:]
        with self.assertRaises(ns.OecpError) as ctx2:
            ns.decode_uds_header(bad_magic)
        self.assertEqual(ctx2.exception.code, ns.OecpStatus.OECP_ERR_INTEGRITY)

    def test_gguf_oecp_facts_and_symlink_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "tiny.gguf"
            _make_minimal_gguf(gp)
            facts = ns.gguf_oecp_facts(gp)
            self.assertEqual(facts["architecture"], "qwen3_5")
            self.assertEqual(facts["topology_kind"], "hybrid_gdn")
            self.assertEqual(facts["n_layer"], 32)
            self.assertEqual(facts["sliding_window"], 4096)
            self.assertEqual(facts["sliding_window_pattern"], 4)
            self.assertEqual(facts["vocab_size"], 5)
            self.assertEqual(facts["eos_token_ids"], [2])
            sym = Path(td) / "link.gguf"
            sym.symlink_to(gp)
            with self.assertRaises(ValueError):
                ns.gguf_oecp_facts(sym)
            short = Path(td) / "short.gguf"
            short.write_bytes(b"GGUF")
            with self.assertRaises(ValueError):
                ns.gguf_oecp_facts(short)
        for arch in ("qwen35", "qwen35moe", "qwen38", "lfm3", "lfm3moe", "dory2"):
            self.assertEqual(ns._ARCH_TOPOLOGY[arch], "hybrid_gdn")
        for arch in ("glm4", "glm4moe", "minicpm5_moe"):
            self.assertEqual(ns._ARCH_TOPOLOGY[arch], "dense_kv")

    def test_native_draft_advertisement(self) -> None:
        off = ns.build_native_draft_advertisement([])
        self.assertFalse(off["native_speculation"])
        on = ns.build_native_draft_advertisement(["mtp", "loop_draft", "mtp"], ["in_process"])
        self.assertTrue(on["native_speculation"])
        self.assertEqual(on["spec_mechanisms"], ["mtp", "loop_draft"])
        self.assertEqual(on["draft_sources"], ["in_process"])

    def test_xkv1_roundtrip_hybrid_loop_index_and_rejections(self) -> None:
        desc = {
            "version": 1,
            "model_id": "qwen3_5-test",
            "n_layer": 2,
            "n_head_kv": 2,
            "head_dim": 4,
            "head_dim_v": 4,
            "n_tokens": 8,
            "state_layers": [0],
            "state_shapes": {"conv": [3, 4], "delta": [2, 2, 2]},
        }
        chunks = [
            (0, 0, 0, 4, b"a" * 16), (0, 0, 4, 4, b"b" * 16),
            (0, 1, 0, 8, b"c" * 32),
            (1, 0, 0, 8, b"d" * 32), (1, 1, 0, 8, b"e" * 32),
        ]
        states = [(0, 0, b"x" * 16), (0, 1, b"y" * 16)]
        blob = ns.encode_xkv1_stream(desc, chunks, tokens=list(range(8)), states=states)
        dec = ns.decode_xkv1_stream(blob)
        self.assertEqual(dec["tokens"], list(range(8)))
        self.assertEqual(len(dec["states"]), 2)

        # Flip 1 byte inside payload -> CRC rejection
        bad_crc = bytearray(blob)
        bad_crc[len(blob) - 30] ^= 0x01
        with self.assertRaises(ns.OecpError) as ctx_crc:
            ns.decode_xkv1_stream(bytes(bad_crc))
        self.assertEqual(ctx_crc.exception.code, ns.OecpStatus.OECP_ERR_INTEGRITY)

        # Trailing bytes after END -> rejection
        with self.assertRaises(ns.OecpError):
            ns.decode_xkv1_stream(blob + b"\x00")

        # Missing STATE -> rejection
        blob_no_state = ns.encode_xkv1_stream(desc, chunks, states=[(0, 0, b"x" * 16)])
        with self.assertRaises(ns.OecpError):
            ns.decode_xkv1_stream(blob_no_state)

        # Tiling gap -> rejection
        gap_chunks = list(chunks)
        gap_chunks[1] = (0, 0, 5, 3, b"b" * 12)
        with self.assertRaises(ns.OecpError):
            ns.decode_xkv1_stream(ns.encode_xkv1_stream(desc, gap_chunks, states=states))

        # GLM-5.4 latent + loop + index
        glm_desc = {
            "version": 1,
            "model_id": "glm5.4-test",
            "n_layer": 2,
            "n_head_kv": 1,
            "head_dim": 8,
            "head_dim_v": 4,
            "n_tokens": 10,
            "latent": True,
            "loop": {"start": 0, "end": 1, "count": 2, "window": 4},
            "index": {"layers": [0], "dim": 4, "fmt": "f16"},
        }
        glm_chunks = [
            (0, 0, 0, 10, b"k0"), (0, 1, 0, 10, b"v0"), (0, 2, 0, 10, b"ix"),
            (1, 0, 6, 4, b"k1"), (1, 1, 6, 4, b"v1"),
        ]
        glm_dec = ns.decode_xkv1_stream(ns.encode_xkv1_stream(glm_desc, glm_chunks))
        self.assertTrue(glm_dec["descriptor"]["latent"])

    def test_cxl_shm_roundtrip_permissions_and_tamper(self) -> None:
        if not ns.is_cxl_shm_available():
            self.skipTest("POSIX mmap/fcntl unavailable")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "region.ocxl"
            reg = ns.CxlShmRegion.create(p, 8192, max_slots=8)
            try:
                self.assertEqual(p.stat().st_mode & 0o777, 0o600)
                info = reg.publish(7, b"kv-payload-1234", prefix_hash_lo=42, layer_index=3, token_count=16)
                self.assertEqual(info.data_offset % 64, 0)
                self.assertEqual(info.payload_crc32, zlib.crc32(b"kv-payload-1234") & 0xFFFFFFFF)
                meta, payload = reg.read_slot(7)
                self.assertEqual(payload, b"kv-payload-1234")
                self.assertEqual(meta.prefix_hash_lo, 42)
                reg.reset()
                self.assertEqual(reg.header().active_slots, 0)
            finally:
                reg.close()
            # Mode check rejects world-readable file
            p.chmod(0o644)
            with self.assertRaises(ns.OecpError) as ctx_mode:
                ns.CxlShmRegion.open(p, require_private_mode=True)
            self.assertEqual(ctx_mode.exception.code, ns.OecpStatus.OECP_ERR_INTEGRITY)
            p.chmod(0o600)
            sym = Path(td) / "sym.ocxl"
            sym.symlink_to(p)
            with self.assertRaises(ns.OecpError):
                ns.CxlShmRegion.open(sym, require_private_mode=True)

    def test_mesh_router_oecp_l0_and_verify(self) -> None:
        base = _start_router(self)
        receipt = ns.verify_oecp_endpoint(base, steps=8, timeout=5.0)
        self.assertEqual(receipt["schema"], "oecp-conformance-v1")
        self.assertEqual(receipt["tests"]["T0.1"], "pass")
        self.assertEqual(receipt["tests"]["T0.4"], "pass")
        self.assertEqual(receipt["tests"]["T1.1"], "skip")
        self.assertEqual(receipt["verdict"], "PASS")
        # Also verify PUT /v1/oecp/state fails closed with 501 OECP_ERR_UNSUPPORTED
        req = urllib.request.Request(base + "/v1/oecp/state", data=b"{}", headers={"Content-Type": "application/json"}, method="PUT")
        with self.assertRaises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=5.0)
        with exc.exception:
            self.assertEqual(exc.exception.code, 501)
            body = json.loads(exc.exception.read().decode("utf-8"))
        self.assertEqual(body["error"]["code"], 1)
        self.assertEqual(body["error"]["name"], "OECP_ERR_UNSUPPORTED")
        # Discover finds the live loopback router
        found = ns.discover_oecp_endpoints([base], timeout=2.0)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0]["oecp_live"])
        self.assertEqual(found[0]["supported_levels"], [0])
        seen_auth: list[str] = []
        orig_do_get = mesh_router._RouterRequestHandler.do_GET
        def _cap_get(hself):
            seen_auth.append(hself.headers.get("Authorization") or "")
            return orig_do_get(hself)
        with mock.patch.object(mesh_router._RouterRequestHandler, "do_GET", _cap_get):
            ns.verify_oecp_endpoint(base, steps=4, timeout=5.0, api_key="k-test")
        self.assertIn("Bearer k-test", seen_auth)

    def test_post_roast_hardening_guards(self) -> None:
        with self.assertRaises(ns.OecpError):
            ns._validate_xkv_descriptor({"version": True, "model_id": "m", "n_layer": 1, "n_head_kv": 1, "head_dim": 8, "head_dim_v": 8, "n_tokens": 0})
        with self.assertRaises(ns.OecpError):
            ns._validate_xkv_descriptor({"version": 1, "model_id": "m", "n_layer": 999999, "n_head_kv": 1, "head_dim": 8, "head_dim_v": 8, "n_tokens": 0})
        st_scheme, body_scheme = ns._http_json("file:///etc/passwd")
        self.assertEqual(st_scheme, 0)
        self.assertIn("unsupported URL", str(body_scheme))
        with tempfile.TemporaryDirectory() as td:
            bad_gguf = Path(td) / "huge_arr.gguf"
            bad_gguf.write_bytes(
                b"GGUF"
                + struct.pack("<IQQ", 3, 0, 1)
                + struct.pack("<Q", 1) + b"a"
                + struct.pack("<IIQ", 9, 8, 1000000)
            )
            with self.assertRaises(ValueError):
                ns.gguf_oecp_facts(bad_gguf)
            shm_p = Path(td) / "region.cxl"
            r1 = ns.CxlShmRegion.create(shm_p, max_slots=4, data_capacity=4096)
            r2 = ns.CxlShmRegion.open(shm_p)
            try:
                with r1._fabric_flock():
                    with self.assertRaises(ns.OecpError) as ctx:
                        with r2._fabric_flock():
                            pass
                    self.assertEqual(ctx.exception.code, ns.OecpStatus.OECP_ERR_BUSY)
                orig_flush = r1._flush
                calls = {"n": 0}
                def _boom_flush(off: int, length: int) -> None:
                    calls["n"] += 1
                    if calls["n"] == 2:
                        raise RuntimeError("injected flush failure")
                    orig_flush(off, length)
                r1._flush = _boom_flush  # type: ignore[method-assign]
                with self.assertRaises(RuntimeError):
                    r1.publish(7, b"abc", owner_id=1)
                r1._flush = orig_flush  # type: ignore[method-assign]
                with self.assertRaises(ns.OecpError):
                    r1.read_slot(7)
                self.assertEqual(r1.header().active_slots, 0)
            finally:
                r2.close()
                r1.close()


    def test_xkv_verify_mmap_bounded_heap_and_corruption_reject(self) -> None:
        import tracemalloc
        import zlib
        desc = {
            "version": 1, "model_id": "test-xkv", "n_layer": 2, "n_head_kv": 8,
            "head_dim": 64, "head_dim_v": 64, "n_tokens": 16,
            "kv_dtype": "f16", "vocab_fingerprint": "0000000000000000",
            "topology": "dense_kv", "state_layers": [],
        }

        def pack(ftype: int, seq: int, payload: bytes) -> bytes:
            crc = zlib.crc32(payload) & 0xFFFFFFFF
            return ns._XKV_HDR_STRUCT.pack(ns.XKV_MAGIC, ftype, 0, 0, seq, crc, len(payload)) + payload

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "stream_16m.xkv1"
            body = b"\x02" * (4 * 1024 * 1024)
            with p.open("wb") as fh:
                fh.write(pack(ns.XKV_TYPE_DESCRIPTOR, 0, json.dumps(desc).encode("utf-8")))
                fh.write(pack(ns.XKV_TYPE_TOKENS, 1, struct.pack("<16I", *range(16))))
                seq = 2
                for layer in range(2):
                    for tensor in range(2):
                        fh.write(pack(ns.XKV_TYPE_CHUNK, seq, ns._XKV_CHUNK_HDR.pack(layer, tensor, 0, 0, 0, 16) + body))
                        seq += 1
                fh.write(pack(ns.XKV_TYPE_END, seq, b""))
            tracemalloc.start()
            try:
                rc = ns.cli_main(["xkv-verify", str(p)])
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(rc, 0)
            self.assertLess(peak, 2 * 1024 * 1024)
            data = bytearray(p.read_bytes())
            data[len(data) // 2] ^= 0x01
            p.write_bytes(data)
            self.assertNotEqual(ns.cli_main(["xkv-verify", str(p)]), 0)

    def test_router_version_dynamic_and_rope_theta_finite(self) -> None:
        import math
        caps = ns.build_router_oecp_capabilities("http://127.0.0.1:18092", ["m"])
        self.assertEqual(caps["engine"]["version"], ns._resolve_sandrune_version())
        self.assertEqual(caps["engine"]["build_id"], f"sandrune-router-{caps['engine']['version']}")
        custom = ns.build_router_oecp_capabilities("http://127.0.0.1:18092", ["m"], version="9.8.7")
        self.assertEqual(custom["engine"]["version"], "9.8.7")
        base_desc = {
            "version": 1, "model_id": "m", "n_layer": 1,
            "n_head_kv": 1, "head_dim": 8, "head_dim_v": 8, "n_tokens": 0,
        }
        ns._validate_xkv_descriptor({**base_desc, "rope_theta": None})
        ns._validate_xkv_descriptor({**base_desc, "rope_theta": 10000.0})
        for bad in (float("nan"), float("inf"), float("-inf"), 10**400, True, "10000"):
            with self.assertRaises(ns.OecpError) as ctx:
                ns._validate_xkv_descriptor({**base_desc, "rope_theta": bad})
            self.assertEqual(ctx.exception.code, ns.OecpStatus.OECP_ERR_STATE_FORMAT)
        # Ensure encode refuses nonfinite rope_theta with OecpError rather than ValueError.
        with self.assertRaises(ns.OecpError):
            ns.encode_xkv1_stream({**base_desc, "rope_theta": math.inf}, [])


if __name__ == "__main__":
    unittest.main()
