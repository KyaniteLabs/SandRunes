#!/usr/bin/env python3
"""Pure-stdlib unit tests for tools/sandrune/fitq_bridge.py and hub_cli FITQ 2.0 discovery."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile

try:
    from . import _test_support as _ts
except ImportError:
    import _test_support as _ts

if str(_ts.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_ts.REPO_ROOT))

from tools.sandrune import fitq_bridge as fb  # noqa: E402
from tools.sandrune import hub_cli  # noqa: E402

REF_VECTORS_V2 = Path("/tmp/fitq-ref/vectors_v2")


def _det_bytes(tag: str, nbytes: int) -> bytes:
    out, ctr = bytearray(), 0
    while len(out) < nbytes:
        out.extend(hashlib.sha256(f"{tag}:{ctr}".encode("ascii")).digest())
        ctr += 1
    return bytes(out[:nbytes])


def _enc_st_hdr(hdr_obj: dict) -> bytes:
    raw = json.dumps(hdr_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return raw + (b" " * ((fb.ALIGN_V2 - ((8 + len(raw)) % fb.ALIGN_V2)) % fb.ALIGN_V2))


def _write_shard(path: Path, parts: list[tuple[str, str, list[int], bytes]]) -> tuple[int, int, str]:
    big = sorted([p for p in parts if len(p[3]) >= fb.ALIGN_V2 or p[0].endswith(fb.ALIGNED_PART_SUFFIXES)])
    small = sorted([p for p in parts if p not in big])
    hdr: dict[str, object] = {"__metadata__": {"format": "fitq", "snapshot": "2.0", "tile_order": "input_major"}}
    blobs, pos, pidx = [], 0, 0
    for name, dtype, shape, data in big + small:
        if (len(data) >= fb.ALIGN_V2 or name.endswith(fb.ALIGNED_PART_SUFFIXES)) and (pos % fb.ALIGN_V2):
            gap = fb.ALIGN_V2 - (pos % fb.ALIGN_V2)
            hdr[f"__fitq_pad_{pidx}"] = {"dtype": "U8", "shape": [gap], "data_offsets": [pos, pos + gap]}
            blobs.append(b"\x00" * gap)
            pos, pidx = pos + gap, pidx + 1
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + len(data)]}
        blobs.append(data)
        pos += len(data)
    raw_hdr = _enc_st_hdr(hdr)
    doff = 8 + len(raw_hdr)
    tpad = (fb.SHARD_ALIGN_V2 - ((doff + pos) % fb.SHARD_ALIGN_V2)) % fb.SHARD_ALIGN_V2
    if tpad:
        hdr["__fitq_shard_pad"] = {"dtype": "U8", "shape": [tpad], "data_offsets": [pos, pos + tpad]}
        raw_hdr = _enc_st_hdr(hdr)
        if 8 + len(raw_hdr) != doff:
            doff = 8 + len(raw_hdr)
            tpad = (fb.SHARD_ALIGN_V2 - ((doff + pos) % fb.SHARD_ALIGN_V2)) % fb.SHARD_ALIGN_V2
            if tpad:
                hdr["__fitq_shard_pad"] = {"dtype": "U8", "shape": [tpad], "data_offsets": [pos, pos + tpad]}
            else:
                hdr.pop("__fitq_shard_pad", None)
            raw_hdr = _enc_st_hdr(hdr)
            doff = 8 + len(raw_hdr)
        if "__fitq_shard_pad" in hdr:
            blobs.append(b"\x00" * tpad)
    blob = struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"".join(blobs)
    path.write_bytes(blob)
    return len(blob), doff, hashlib.sha256(blob).hexdigest()


def _sign_manifest(doc: dict) -> bytes:
    raw = fb.canon(doc).encode("ascii")
    idx = raw.index(b'"signature":"') + 13
    zeroed = raw[:idx] + (b"0" * 64) + raw[idx + 64:]
    return zeroed[:idx] + hashlib.sha256(zeroed).hexdigest().encode("ascii") + zeroed[idx + 64:]


def _build_synthetic_fitq2(out_dir: Path, *, sharded: bool = False, extra_meta: dict | None = None, source_files: dict[str, bytes] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ct, n_r, k_c = fb.CODE_TYPES_V2["fq4"], 32, 32
    unit = struct.unpack(">f", struct.pack(">I", ct.unit_hex))[0]
    t_defs = [
        ("L0.in.q", {"kind": "signs", "layer": 0, "role": "signs", "shape": [32], "n": 32, "block": 32}, {"bits": ("L0.in.q.signs", "U32", [1], _det_bytes("s", 4))}, 0),
        ("model.layers.0.proj.weight", {"kind": "packed", "layer": 0, "role": "attn", "shape": [n_r, k_c], "code": "fq4", "effort": "1x", "unit": unit, "rot_in": 32, "rot_out": 1, "sign_in": "L0.in.q", "tile_order": "input_major"},
         {"streams": ("model.layers.0.proj.weight.streams", "U32", [2, 2, ct.W], _det_bytes("w", 4 * ct.W * 4)), "s_row": ("model.layers.0.proj.weight.s_row", "F32", [n_r], struct.pack(f"<{n_r}f", *(0.05 + 0.002 * i for i in range(n_r))))}, 1 if sharded else 0),
        ("model.layers.0.norm.weight", {"kind": "exact", "layer": 0, "role": "norm", "shape": [32], "dtype": "F32"}, {"data": ("model.layers.0.norm.weight", "F32", [32], struct.pack("<32f", *(1.0 + 0.01 * i for i in range(32))))}, 0),
    ]
    n_sh = 2 if sharded else 1
    sfiles = [f"model-{i + 1:05d}-of-{n_sh:05d}.safetensors" if sharded else "model.safetensors" for i in range(n_sh)]
    sparts: list[list[tuple[str, str, list[int], bytes]]] = [[] for _ in range(n_sh)]
    tensors, tsha, wmap = {}, {}, {}
    for name, base, parts, si in t_defs:
        h, pmap = hashlib.sha256(), {}
        for pn in sorted(parts):
            sn, dt, sh, data = parts[pn]
            h.update(data)
            pmap[pn] = sn
            sparts[si].append((sn, dt, sh, data))
            wmap[sn] = sfiles[si]
        tsha[name] = h.hexdigest()
        tensors[name] = {**base, "parts": pmap, "shard": si}
    smeta, total_sz = [], 0
    for si, fn in enumerate(sfiles):
        sz, doff, sha = _write_shard(out_dir / fn, sparts[si])
        smeta.append({"bytes": sz, "data_offset": doff, "file": fn, "sha256": sha})
        total_sz += sz
    (out_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total_sz}, "weight_map": dict(sorted(wmap.items()))}), encoding="utf-8")
    sf_meta = {}
    for fn, blob in (source_files or {}).items():
        (out_dir / fn).write_bytes(blob)
        sf_meta[fn] = {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    meta: dict = {"a8_block_size": 128, "names": {"embedding": "embed", "experts": "experts", "head": "head", "layers": "layers."}, "partial": None, "shards": smeta, "signature": "0" * 64, "snapshot": "2.0", "tensor_sha256": tsha, "weights_sha256": fb.logical_weights_sha256_v2(tsha, tensors)}
    if sf_meta:
        meta["source_files"] = sf_meta
    if extra_meta:
        meta.update(extra_meta)
    doc = {"format": "FITQ", "meta": meta, "tensors": tensors, "tile_order": "input_major", "version": 2}
    (out_dir / "fitq_manifest.json").write_bytes(_sign_manifest(doc))
    return doc


def _read_gguf_v3_header(path: Path) -> tuple[int, int, int, dict[str, tuple[list[int], int, int]], int]:
    raw = path.read_bytes()
    if raw[:4] != b"GGUF":
        raise AssertionError("bad GGUF magic")
    ver, n_t, n_kv = struct.unpack_from("<IQQ", raw, 4)
    pos = 24
    for _ in range(n_kv):
        (klen,) = struct.unpack_from("<Q", raw, pos)
        pos += 8 + klen
        (vt,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        if vt != 8:
            raise AssertionError(f"unexpected kv type {vt}")
        (vlen,) = struct.unpack_from("<Q", raw, pos)
        pos += 8 + vlen
    infos: dict[str, tuple[list[int], int, int]] = {}
    for _ in range(n_t):
        (nlen,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        tname = raw[pos:pos + nlen].decode("utf-8")
        pos += nlen
        (nd,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        dims = list(struct.unpack_from(f"<{nd}Q", raw, pos))
        pos += 8 * nd
        gtype, off = struct.unpack_from("<IQ", raw, pos)
        pos += 12
        infos[tname] = (dims, gtype, off)
    return ver, n_t, n_kv, infos, pos + ((fb.GGUF_ALIGN - (pos % fb.GGUF_ALIGN)) % fb.GGUF_ALIGN)


def _read_npy_from_zip(zf: zipfile.ZipFile, name: str) -> bytes:
    raw = zf.read(name)
    hlen, hstart = (struct.unpack_from("<H", raw, 8)[0], 10) if raw[6] == 1 else (struct.unpack_from("<I", raw, 8)[0], 12)
    _ = ast.literal_eval(raw[hstart:hstart + hlen].decode("latin-1"))
    return raw[hstart + hlen:]


class TestFitq2Bridge(unittest.TestCase):
    def test_normative_weights_sha256_vector(self) -> None:
        unit_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
        tsha = {"L0.in.q": "11" * 32, "model.layers.0.self_attn.q_proj.weight": "22" * 32}
        single = {
            "L0.in.q": {"block": 16, "kind": "signs", "layer": 0, "n": 16, "parts": {"bits": "L0.in.q.signs"}, "role": "signs", "shape": [16], "shard": 0},
            "model.layers.0.self_attn.q_proj.weight": {"code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0, "parts": {"s_row": "model.layers.0.self_attn.q_proj.weight.s_row", "streams": "model.layers.0.self_attn.q_proj.weight.streams"}, "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16], "sign_in": "L0.in.q", "tile_order": "input_major", "unit": unit_f32, "shard": 0},
        }
        sharded = {k: dict(v, shard=idx) for idx, (k, v) in enumerate(sorted(single.items()))}
        want = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"
        self.assertEqual(fb.logical_weights_sha256_v2(tsha, single), want)
        self.assertEqual(fb.logical_weights_sha256_v2(tsha, sharded), want)

    def test_all_15_codes_and_short_rings_and_pad_faults(self) -> None:
        self.assertEqual(len(fb.CODE_TYPES_V2), 15)
        for code, ct in fb.CODE_TYPES_V2.items():
            words = list(struct.unpack(f"<{ct.W}I", _det_bytes(f"ring:{code}", ct.W * 4)))
            self.assertTrue(fb.check_ring_pad_bits(words, 256, ct))
            q = fb.decode_ring_u8(words, 256, ct)
            self.assertTrue(len(q) == 256 and all(0 <= v <= 240 for v in q))
        for code, nvals in (("fq0p5", 64), ("fq1", 32), ("fq3", 32), ("fq5", 32)):
            ct = fb.CODE_TYPES_V2[code]
            ns = nvals // ct.V
            wc, wf = fb.ring_word_counts(ns, ct)
            words = [0] * (wc + wf)
            self.assertTrue(fb.check_ring_pad_bits(words, nvals, ct))
            self.assertEqual(len(fb.decode_ring_u8(words, nvals, ct)), nvals)
            if 32 * wc > ns * ct.kS_c:
                bad = list(words)
                bad[wc - 1] = 1
                self.assertFalse(fb.check_ring_pad_bits(bad, nvals, ct))
        for code, mask in (("fq3", 0x10000000), ("fq5", 0x40000000)):
            ct = fb.CODE_TYPES_V2[code]
            bad = [0] * sum(fb.ring_word_counts(4, ct))
            bad[-1] = mask
            self.assertFalse(fb.check_ring_pad_bits(bad, 4 * ct.V, ct))
        with self.assertRaises(fb.FitqFormatError):
            fb.decode_ring_u8([0] * 32, 256, "t4")

    def test_synthetic_single_sharded_plan_discovery_and_gguf(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d_single, d_sharded = root / "syn_single", root / "syn_sharded"
            _build_synthetic_fitq2(d_single, sharded=False, source_files={"config.json": b"{}"})
            _build_synthetic_fitq2(d_sharded, sharded=True, source_files={"config.json": b"{}"})
            ck_s, ck_sh = fb.FitqCheckpoint(d_single), fb.FitqCheckpoint(d_sharded)
            self.assertEqual(ck_s.weights_sha256, ck_sh.weights_sha256)
            plan = fb.plan_fitq_checkpoint(d_single, bw_gbs=100.0)
            self.assertEqual((plan["format"], plan["version"], plan["weights_sha256"], plan["a8_block_size"], plan["drafter_target"]), ("fitq2", 2, ck_s.weights_sha256, 128, None))
            self.assertGreater(plan["est_decode_tok_s"], 0.0)
            disc = hub_cli.discover_local_ggufs(source="local", local_dirs=[root])
            fitq_hits = [m for m in disc["models"] if m["format"] == "fitq2"]
            self.assertEqual((len(fitq_hits), [m for m in disc["models"] if m["format"] == "safetensors_convertible"]), (2, []))
            self.assertTrue(all(m["weights_sha256"] == ck_s.weights_sha256 for m in fitq_hits))
            self.assertTrue(all(not m["ready_to_run"] and m["convertible"] and "to-gguf" in str(m.get("convert_command", "")) for m in fitq_hits))
            with self.assertRaises(fb.FitqFormatError):
                fb._encode_q8_0([float("nan")] * 32)
            with self.assertRaises(fb.FitqFormatError):
                fb._encode_q8_0([float("inf")] * 32)
            for dtype, exp_t in (("f16", fb.GGML_TYPE_F16), ("q8_0", fb.GGML_TYPE_Q8_0)):
                out_g = root / f"out_{dtype}.gguf"
                res = fb.convert_fitq_to_gguf(d_single, out_g, mode="f16", out_dtype=dtype)
                ver, n_t, n_kv, infos, dstart = _read_gguf_v3_header(out_g)
                self.assertEqual((res["gguf_version"], ver, n_t, n_kv, dstart % 32), (3, 3, 2, 4, 0))
                self.assertEqual((infos["model.layers.0.proj.weight"][1], infos["model.layers.0.norm.weight"][1], infos["model.layers.0.proj.weight"][0]), (exp_t, fb.GGML_TYPE_F32, [32, 32]))
                if dtype == "f16":
                    got = struct.unpack_from("<1024e", out_g.read_bytes(), dstart + infos["model.layers.0.proj.weight"][2])
                    _, _, ref = ck_s.decode_tensor("model.layers.0.proj.weight")
                    for g, r in zip(got, ref):
                        self.assertAlmostEqual(g, r, delta=max(1e-3, abs(r) * 2e-3))
            self.assertEqual(fb.main(["verify", str(d_sharded), "--json"]), 0)
            self.assertEqual(fb.main(["plan", str(d_single), "--bw-gbs", "120"]), 0)
            kv_g = root / "out_kv.gguf"
            fb.convert_fitq_to_gguf(d_single, kv_g, mode="f16", out_dtype="f16", extra_kv=[("t.str", "ok"), ("t.u32", 7), ("t.i32", -3), ("t.f32", 1.5), ("t.bool", True), ("t.sa", ("str", ["a", "b"])), ("t.fa", ("f32", [0.5, 1.0])), ("t.ia", ("i32", [-1, 2]))])
            raw_kv = kv_g.read_bytes()
            self.assertEqual(struct.unpack_from("<Q", raw_kv, 16)[0], 12)
            self.assertIsNone(fb._load_fitq2_clib("/tmp/asan-build/libggml-base.dylib"))
            self.assertIsNone(fb._load_fitq2_clib("/tmp/nonexistent-fitq2-dir/libggml-base.dylib"))
            cand = Path("/tmp/build-base-1395a1b/bin/libggml-base.dylib")
            if cand.is_file():
                os.environ["SANDRUNES_BIN_DIR"] = str(cand.parent)
                fb._FITQ2_CLIB_CACHE.clear()
                try:
                    self.assertIsNotNone(fb._load_fitq2_clib())
                    for blk in (16, 32, 64, 128, 256):
                        vec = [math.sin(i * 1.3 + 0.1) for i in range(blk * 2)]
                        got_c = fb.fwht_f64(vec, blk)
                        fb._FITQ2_CLIB_CACHE.clear()
                        os.environ["SANDRUNES_BIN_DIR"] = "/tmp/nonexistent-fitq2-dir"
                        got_py = fb.fwht_f64(vec, blk)
                        self.assertEqual(struct.pack(f"<{len(got_c)}d", *got_c), struct.pack(f"<{len(got_py)}d", *got_py))
                        os.environ["SANDRUNES_BIN_DIR"] = str(cand.parent)
                        fb._FITQ2_CLIB_CACHE.clear()
                finally:
                    os.environ.pop("SANDRUNES_BIN_DIR", None)
                    fb._FITQ2_CLIB_CACHE.clear()
            with fb.FitqCheckpoint(d_single) as ck_ctx:
                self.assertIsInstance(ck_ctx.read_part("L0.in.q", "bits"), bytes)

    def test_refusals_and_planted_faults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            legacy = root / "old.fitq"
            legacy.write_bytes(b"FITQ")
            with self.assertRaises(fb.FitqFormatError):
                fb.FitqCheckpoint(legacy)
            amb = root / "amb"
            _build_synthetic_fitq2(amb)
            (amb / "legacy.fitq").write_bytes(b"FITQ")
            with self.assertRaises(fb.FitqFormatError):
                fb.FitqCheckpoint(amb)
            for name, body in (("dup", '{"format":"FITQ","format":"FITQ"}'), ("nan", '{"format":"FITQ","x":NaN}')):
                d = root / name
                d.mkdir()
                (d / "fitq_manifest.json").write_text(body, encoding="utf-8")
                with self.assertRaises(fb.FitqFormatError):
                    fb.FitqCheckpoint(d)
            for idx, extra in enumerate(({"sizes": {}}, {"stats": {}}, {"required_features": ["future_v9"]}, {"partial": {"layers": [0]}}, {"trim": {"layers": 1, "of": 2}}, {"source_files": {"../escape.json": {"bytes": 0, "sha256": "0" * 64}}}, {"source_files": {"bad/name.json": {"bytes": 0, "sha256": "0" * 64}}}, {"source_files": {"fitq_manifest.json": {"bytes": 0, "sha256": "0" * 64}}}, {"source_files": {"model.safetensors": {"bytes": 0, "sha256": "0" * 64}}})):
                bd = root / f"bad_{idx}"
                _build_synthetic_fitq2(bd, extra_meta=extra)
                with self.assertRaises(fb.FitqFormatError):
                    fb.FitqCheckpoint(bd)
            pm, pt = root / "fault_man", root / "fault_ten"
            _build_synthetic_fitq2(pm)
            _build_synthetic_fitq2(pt)
            mb = bytearray((pm / "fitq_manifest.json").read_bytes())
            mb[mb.index(b'"effort":"1x"') + 11] ^= 0x01
            (pm / "fitq_manifest.json").write_bytes(bytes(mb))
            with self.assertRaises(fb.FitqFormatError):
                fb.FitqCheckpoint(pm)
            sb = bytearray((pt / "model.safetensors").read_bytes())
            sb[300] ^= 0x01
            (pt / "model.safetensors").write_bytes(bytes(sb))
            with self.assertRaises(fb.FitqFormatError):
                fb.FitqCheckpoint(pt, verify_tensors=True)
            part_d = root / "partial"
            _build_synthetic_fitq2(part_d, extra_meta={"partial": {"layers": [0], "ends": True}})
            with self.assertRaises(fb.FitqFormatError):
                fb.convert_fitq_to_gguf(part_d, root / "partial.gguf")
            sym_d = root / "symlink_idx"
            _build_synthetic_fitq2(sym_d)
            ext_idx = root / "ext.index.json"
            ext_idx.write_bytes((sym_d / "model.safetensors.index.json").read_bytes())
            (sym_d / "model.safetensors.index.json").unlink()
            (sym_d / "model.safetensors.index.json").symlink_to(ext_idx)
            with self.assertRaises(fb.FitqFormatError):
                fb.FitqCheckpoint(sym_d)

    def test_live_reference_vectors_v2(self) -> None:
        if not REF_VECTORS_V2.is_dir():
            self.skipTest("reference vectors_v2 directory not present")
        exp = json.loads((REF_VECTORS_V2 / "EXPECTED.json").read_text(encoding="utf-8"))
        ck_s, ck_sh = fb.FitqCheckpoint(REF_VECTORS_V2 / "single"), fb.FitqCheckpoint(REF_VECTORS_V2 / "sharded")
        self.assertEqual((ck_s.weights_sha256, ck_s.weights_sha256), (ck_sh.weights_sha256, exp["files"]["single"]["weights_sha256"]))
        for key, ck in (("single", ck_s), ("sharded", ck_sh)):
            for tname, te in sorted(exp["files"][key]["tensors"].items()):
                stored, rot, orig = ck.decode_tensor(tname)
                if te["kind"] in ("packed", "plain8"):
                    self.assertEqual(hashlib.sha256(struct.pack(f"<{len(rot)}f", *rot)).hexdigest(), te["rotated_f32_sha256"], f"{key}:{tname}")
                    self.assertEqual(hashlib.sha256(struct.pack(f"<{len(orig)}f", *orig)).hexdigest(), te["orig_f32_sha256"], f"{key}:{tname}")
                elif te["kind"] in ("int8row", "packedrow"):
                    self.assertEqual(hashlib.sha256(struct.pack(f"<{len(rot)}f", *rot)).hexdigest(), te["values_f32_sha256"], f"{key}:{tname}")
                elif te["kind"] == "exact":
                    self.assertEqual(hashlib.sha256(stored).hexdigest(), te["raw_sha256"], f"{key}:{tname}")
                elif te["kind"] == "signs":
                    self.assertEqual(hashlib.sha256(bytes(stored)).hexdigest(), te["neg_sha256"], f"{key}:{tname}")
        with tempfile.TemporaryDirectory() as td:
            res = fb.convert_fitq_to_gguf(REF_VECTORS_V2 / "single", Path(td) / "ref_single.gguf", mode="f16", out_dtype="f16")
            self.assertEqual((res["gguf_version"], res["tensor_count"]), (3, sum(1 for r in ck_s.tensors.values() if r["kind"] != "signs")))
        e2e_dir = REF_VECTORS_V2 / "e2e_256x512"
        e2e_exp = json.loads((e2e_dir / "e2e_expected.json").read_text(encoding="utf-8"))
        ck_e2e = fb.FitqCheckpoint(e2e_dir)
        self.assertEqual((ck_e2e.weights_sha256, os.path.getsize(e2e_dir / "model.safetensors") % 16384), (e2e_exp["weights_sha256"], 0))
        with zipfile.ZipFile(e2e_dir / e2e_exp["reference_npz"]) as zf:
            x_q_raw = _read_npy_from_zip(zf, "X_q.npy")
            x_q = struct.unpack(f"<{len(x_q_raw)}b", x_q_raw)
            n_r, k_c = e2e_exp["shape"]
            batch, a8_b = e2e_exp["batch"], e2e_exp["a8_block_size"]
            n_blk, sumprod = k_c // a8_b, getattr(math, "sumprod", None)
            for code in ("fq0p5", "fq0p75", "fq1", "fq2", "fq3", "fq4", "fq5", "fq6"):
                cm = e2e_exp["codes"][code]
                q_u8 = fb.decode_packed_u8(ck_e2e.read_part(cm["tensor"], "streams"), n_r, k_c, code)
                dots = [
                    sumprod(x_q[m * k_c + b * a8_b:m * k_c + (b + 1) * a8_b], q_u8[r * k_c + b * a8_b:r * k_c + (b + 1) * a8_b])
                    if sumprod is not None else sum(xv * qv for xv, qv in zip(x_q[m * k_c + b * a8_b:m * k_c + (b + 1) * a8_b], q_u8[r * k_c + b * a8_b:r * k_c + (b + 1) * a8_b]))
                    for m in range(batch) for r in range(n_r) for b in range(n_blk)
                ]
                self.assertEqual(hashlib.sha256(struct.pack(f"<{len(dots)}i", *dots)).hexdigest(), cm["dot_u8_sha256"], f"e2e {code}")

    def test_streaming_transcode_parity_and_bounded_heap(self) -> None:
        import tracemalloc
        with tempfile.TemporaryDirectory() as td:
            ck_dir = Path(td) / "ck_stream"
            ck_dir.mkdir()
            ct = fb.CODE_TYPES_V2["fq4"]
            n_r, k_c = 512, 512
            unit = struct.unpack(">f", struct.pack(">I", ct.unit_hex))[0]
            s_bytes = _det_bytes("stream_t", n_r * (k_c // 256) * ct.W * 4)
            s_row = struct.pack(f"<{n_r}f", *(0.02 + 0.0001 * (i % 64) for i in range(n_r)))
            t_defs = [
                ("L0.in.q", {"kind": "signs", "layer": 0, "role": "signs", "shape": [k_c], "n": k_c, "block": 256}, {"bits": ("L0.in.q.signs", "U32", [k_c // 32], _det_bytes("sin_t", (k_c // 32) * 4))}, 0),
                ("model.layers.0.proj.weight", {"kind": "packed", "layer": 0, "role": "attn", "shape": [n_r, k_c], "code": "fq4", "effort": "1x", "unit": unit, "rot_in": 256, "rot_out": 256, "sign_in": "L0.in.q", "tile_order": "input_major"},
                 {"streams": ("model.layers.0.proj.weight.streams", "U32", [n_r // 16, k_c // 16, ct.W], s_bytes), "s_row": ("model.layers.0.proj.weight.s_row", "F32", [n_r], s_row), "out_signs": ("model.layers.0.proj.weight.out_signs", "U32", [n_r // 32], _det_bytes("sout_t", (n_r // 32) * 4))}, 0),
                ("model.layers.0.emb.weight", {"kind": "packedrow", "layer": 0, "role": "embed", "shape": [4, 256], "code": "fq4", "effort": "1x", "unit": unit},
                 {"streams": ("model.layers.0.emb.weight.streams", "U32", [4, fb.row_words(256, ct)], _det_bytes("pr_s", 4 * fb.row_words(256, ct) * 4)), "scale": ("model.layers.0.emb.weight.scales", "F16", [4], struct.pack("<4e", 0.25, 0.5, 0.75, 1.0))}, 0),
            ]
            tensors, tsha, wmap, sparts = {}, {}, {}, []
            for name, base, parts, _ in t_defs:
                h, pmap = hashlib.sha256(), {}
                for pn in sorted(parts):
                    sn, dt, sh, data = parts[pn]
                    h.update(data)
                    pmap[pn] = sn
                    sparts.append((sn, dt, sh, data))
                    wmap[sn] = "model.safetensors"
                tsha[name] = h.hexdigest()
                tensors[name] = {**base, "parts": pmap, "shard": 0}
            sz, doff, sha = _write_shard(ck_dir / "model.safetensors", sparts)
            (ck_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": sz}, "weight_map": dict(sorted(wmap.items()))}), encoding="utf-8")
            meta = {"a8_block_size": 128, "names": {"embedding": "embed", "experts": "experts", "head": "head", "layers": "layers."}, "partial": None, "shards": [{"bytes": sz, "data_offset": doff, "file": "model.safetensors", "sha256": sha}], "signature": "0" * 64, "snapshot": "2.0", "tensor_sha256": tsha, "weights_sha256": fb.logical_weights_sha256_v2(tsha, tensors)}
            (ck_dir / "fitq_manifest.json").write_bytes(_sign_manifest({"format": "FITQ", "meta": meta, "tensors": tensors, "tile_order": "input_major", "version": 2}))
            with fb.FitqCheckpoint(ck_dir, verify_tensors=False) as ck:
                _, _, full_orig = ck.decode_tensor("model.layers.0.proj.weight")
                streamed = bytearray()
                for blk in ck._iter_orig_f32_blocks("model.layers.0.proj.weight"):
                    streamed.extend(blk.tobytes())
                self.assertEqual(bytes(streamed), full_orig.tobytes())
                emb_full = ck._decode_orig_f32("model.layers.0.emb.weight")
                emb_stream = bytearray()
                for blk in ck._iter_orig_f32_blocks("model.layers.0.emb.weight"):
                    emb_stream.extend(blk.tobytes())
                self.assertEqual(bytes(emb_stream), emb_full.tobytes())
            tracemalloc.start()
            try:
                fb.convert_fitq_to_gguf(ck_dir, Path(td) / "out.gguf", out_dtype="f16", verify_tensors=False)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 8 * 1024 * 1024)

    def test_pack_gguf_kv_nonfinite_and_overflow(self) -> None:
        self.assertTrue(len(fb._pack_gguf_kv("k_nan", ("f32", float("nan")))) > 0)
        self.assertTrue(len(fb._pack_gguf_kv("k_inf", ("f32", float("inf")))) > 0)
        with self.assertRaises(fb.FitqFormatError):
            fb._pack_gguf_kv("k_ovf", ("f32", 1e40))
        with self.assertRaises(fb.FitqFormatError):
            fb._pack_gguf_kv("k_bad_i32", ("i32", "not_an_int"))

    def test_decode_packedrow_f32_chunked_python_fallback(self) -> None:
        from unittest import mock
        ct = fb.CODE_TYPES_V2["fq4"]
        unit = struct.unpack(">f", struct.pack(">I", ct.unit_hex))[0]
        for d in (256, 320):
            n_rows = 7
            rw = fb.row_words(d, ct)
            nfull, rem = d // 256, d % 256
            raw = bytearray(_det_bytes(f"pr_chunk_{d}", n_rows * rw * 4))
            # Zero unused tail pad bits so buffers match valid FITQ 2.0 packedrow layout.
            if rem:
                tail_words = rw - nfull * ct.W
                bits = (rem // ct.V) * ct.kS + ct.L
                extra = tail_words * 32 - bits
                if extra > 0:
                    mask = (1 << (32 - extra)) - 1
                    for r in range(n_rows):
                        off = (r * rw + rw - 1) * 4
                        w = struct.unpack_from("<I", raw, off)[0] & mask
                        struct.pack_into("<I", raw, off, w)
            scales = struct.pack(f"<{n_rows}e", *(0.1 + 0.05 * r for r in range(n_rows)))
            with mock.patch.object(fb, "_load_fitq2_clib", return_value=None):
                full_out = fb.decode_packedrow_f32(bytes(raw), scales, n_rows, d, ct, unit)
                orig_unpack = struct.unpack_from
                seen_counts: list[int] = []

                def _track_unpack(fmt: str, buf, offset: int = 0):
                    if fmt.endswith("I"):
                        seen_counts.append(int(fmt[1:-1]) // rw)
                    return orig_unpack(fmt, buf, offset)

                with mock.patch.object(fb, "_PACKED_TABLE_CHUNK_VALUES", 3 * d), mock.patch.object(
                    fb.struct, "unpack_from", side_effect=_track_unpack
                ):
                    chunked_out = fb.decode_packedrow_f32(memoryview(raw), scales, n_rows, d, ct, unit)
            self.assertEqual(seen_counts, [3, 3, 1])
            self.assertEqual(chunked_out.tobytes(), full_out.tobytes())
            with self.assertRaises(fb.FitqFormatError):
                fb.decode_packedrow_f32(bytes(raw)[:-4], scales, n_rows, d, ct, unit)


if __name__ == "__main__":
    unittest.main()
