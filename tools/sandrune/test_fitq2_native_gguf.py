#!/usr/bin/env python3
"""Unit tests for native FITQ 2.0 GGUF v3 emission in tools/sandrune/fitq_bridge.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.sandrune import fitq_bridge as fb  # noqa: E402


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


def _read_gguf_v3(path: Path) -> tuple[int, dict[str, str], dict[str, tuple[list[int], int, int]], int, bytes]:
    raw = path.read_bytes()
    if raw[:4] != b"GGUF":
        raise AssertionError("bad GGUF magic")
    ver, n_t, n_kv = struct.unpack_from("<IQQ", raw, 4)
    pos = 24
    kvs: dict[str, str] = {}
    for _ in range(n_kv):
        (klen,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        key = raw[pos:pos + klen].decode("utf-8")
        pos += klen
        (vt,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        if vt != 8:
            raise AssertionError(f"unexpected kv type {vt}")
        (vlen,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        kvs[key] = raw[pos:pos + vlen].decode("utf-8")
        pos += vlen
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
    dstart = pos + ((fb.GGUF_ALIGN - (pos % fb.GGUF_ALIGN)) % fb.GGUF_ALIGN)
    return ver, kvs, infos, dstart, raw


def _build_mixed_fitq2(out_dir: Path, a8_block_size: int | None = 64) -> tuple[bytes, bytes, bytes, bytes, bytes, bytes, bytes, bytes]:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_r, k_c = 32, 64
    ct2 = fb.CODE_TYPES_V2["fq2"]
    ct5 = fb.CODE_TYPES_V2["fq5"]
    u2 = struct.unpack(">f", struct.pack(">I", ct2.unit_hex))[0]
    u5 = struct.unpack(">f", struct.pack(">I", ct5.unit_hex))[0]
    sig_in = _det_bytes("sigin", 4 * ((k_c + 31) // 32))
    sig_out = _det_bytes("sigout", 4 * ((n_r + 31) // 32))
    fq2_streams = _det_bytes("fq2s", (k_c // 16) * (n_r // 16) * ct2.W * 4)
    fq5_streams = _det_bytes("fq5s", (k_c // 16) * (n_r // 16) * ct5.W * 4)
    p8_u8 = bytes((i * 41 + 9) & 0xFF for i in range(n_r * k_c))
    s_row = struct.pack(f"<{n_r}f", *(0.04 + 0.001 * i for i in range(n_r)))
    tbl_u8 = bytes((i * 19 + 3) & 0xFF for i in range(8 * 32))
    tbl_sc = struct.pack("<8e", *(0.02 + 0.005 * i for i in range(8)))
    prow_rw = fb.row_words(256, ct2)
    prow_streams = b"\x00" * (4 * prow_rw * 4)
    prow_sc = struct.pack("<4e", 0.05, 0.1, 0.15, 0.2)
    norm_f32 = struct.pack("<32f", *(1.0 + 0.01 * i for i in range(32)))
    bf16_raw = _det_bytes("bf16", 32 * 2)
    f16_raw = struct.pack("<32e", *(0.25 + 0.01 * i for i in range(32)))
    # F8_E4M3 code 0x38 == 1.0, 0x3C == 1.5, 0xB8 == -1.0, 0x00 == 0.0.
    f8_raw = bytes([0x38, 0x3C, 0xB8, 0x00] * 8)

    t_defs = [
        ("L0.in", {"kind": "signs", "layer": 0, "role": "signs", "shape": [k_c], "n": k_c, "block": 32},
         {"bits": ("L0.in.signs", "U32", [(k_c + 31) // 32], sig_in)}),
        ("blk.0.fq2.weight", {"kind": "packed", "layer": 0, "role": "attn", "shape": [n_r, k_c], "code": "fq2", "effort": "1x", "unit": u2, "rot_in": 32, "rot_out": 32, "sign_in": "L0.in", "tile_order": "input_major"},
         {"streams": ("blk.0.fq2.weight.streams", "U32", [k_c // 16, n_r // 16, ct2.W], fq2_streams),
          "s_row": ("blk.0.fq2.weight.s_row", "F32", [n_r], s_row),
          "out_signs": ("blk.0.fq2.weight.out_signs", "U32", [(n_r + 31) // 32], sig_out)}),
        ("blk.0.fq5.weight", {"kind": "packed", "layer": 0, "role": "ffn", "shape": [n_r, k_c], "code": "fq5", "effort": "1x", "unit": u5, "rot_in": 1, "rot_out": 1, "sign_in": None, "tile_order": "input_major"},
         {"streams": ("blk.0.fq5.weight.streams", "U32", [k_c // 16, n_r // 16, ct5.W], fq5_streams),
          "s_row": ("blk.0.fq5.weight.s_row", "F32", [n_r], s_row)}),
        ("blk.0.p8.weight", {"kind": "plain8", "layer": 0, "role": "attn", "shape": [n_r, k_c], "rot_in": 32, "rot_out": 1, "sign_in": "L0.in"},
         {"u8": ("blk.0.p8.weight.q", "U8", [n_r, k_c], p8_u8),
          "s_row": ("blk.0.p8.weight.s_row", "F32", [n_r], s_row)}),
        ("tok.weight", {"kind": "int8row", "layer": -1, "role": "table", "shape": [8, 32]},
         {"u8": ("tok.weight.q", "U8", [8, 32], tbl_u8),
          "scale": ("tok.weight.scales", "F16", [8], tbl_sc)}),
        ("prow.weight", {"kind": "packedrow", "layer": -1, "role": "table", "shape": [4, 256], "code": "fq2", "effort": "1x", "unit": u2},
         {"streams": ("prow.weight.streams", "U32", [4, prow_rw], prow_streams),
          "scale": ("prow.weight.scales", "F16", [4], prow_sc)}),
        ("blk.0.norm.weight", {"kind": "exact", "layer": 0, "role": "norm", "shape": [32], "dtype": "F32"},
         {"data": ("blk.0.norm.weight", "F32", [32], norm_f32)}),
        ("blk.0.extra.weight", {"kind": "exact", "layer": 0, "role": "norm", "shape": [32], "dtype": "BF16"},
         {"data": ("blk.0.extra.weight", "BF16", [32], bf16_raw)}),
        ("blk.0.half.weight", {"kind": "exact", "layer": 0, "role": "norm", "shape": [32], "dtype": "F16"},
         {"data": ("blk.0.half.weight", "F16", [32], f16_raw)}),
        ("blk.0.fp8.weight", {"kind": "exact", "layer": 0, "role": "norm", "shape": [32], "dtype": "F8_E4M3"},
         {"data": ("blk.0.fp8.weight", "F8_E4M3", [32], f8_raw)}),
    ]
    sparts: list[tuple[str, str, list[int], bytes]] = []
    tensors, tsha, wmap = {}, {}, {}
    for name, base, parts in t_defs:
        h, pmap = hashlib.sha256(), {}
        for pn in sorted(parts):
            sn, dt, sh, data = parts[pn]
            h.update(data)
            pmap[pn] = sn
            sparts.append((sn, dt, sh, data))
            wmap[sn] = "model.safetensors"
        tsha[name] = h.hexdigest()
        tensors[name] = {**base, "parts": pmap, "shard": 0}
    sz, doff, sha = _write_shard(out_dir / "model.safetensors", sparts)
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sz}, "weight_map": dict(sorted(wmap.items()))}),
        encoding="utf-8",
    )
    meta = {
        "a8_block_size": a8_block_size,
        "names": {"embedding": "tok", "experts": "experts", "head": "head", "layers": "blk."},
        "partial": None,
        "shards": [{"bytes": sz, "data_offset": doff, "file": "model.safetensors", "sha256": sha}],
        "signature": "0" * 64,
        "snapshot": "2.0",
        "tensor_sha256": tsha,
        "weights_sha256": fb.logical_weights_sha256_v2(tsha, tensors),
    }
    doc = {"format": "FITQ", "meta": meta, "tensors": tensors, "tile_order": "input_major", "version": 2}
    (out_dir / "fitq_manifest.json").write_bytes(_sign_manifest(doc))
    return fq2_streams, fq5_streams, p8_u8, sig_in, sig_out, bf16_raw, f16_raw, f8_raw


class TestFitq2NativeGguf(unittest.TestCase):
    def test_native_and_f16_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ck_dir = root / "ck"
            fq2_s, fq5_s, p8_u8, sig_in, sig_out, bf16_raw, f16_raw, _ = _build_mixed_fitq2(ck_dir)

            out_nat = root / "native.gguf"
            res = fb.convert_fitq_to_gguf(ck_dir, out_nat, verify_tensors=True)
            self.assertEqual(res["mode"], "native")
            ver, kvs, infos, dstart, raw = _read_gguf_v3(out_nat)
            self.assertEqual(ver, 3)
            self.assertEqual(dstart % 32, 0)
            self.assertEqual(kvs["fitq.format"], "native_v1")

            # Packed fq2 with input+output rotations.
            ct2 = fb.CODE_TYPES_V2["fq2"]
            self.assertEqual(infos["blk.0.fq2.weight.fq2_s"][:2], ([ct2.W, 2, 4], fb.GGML_TYPE_I32))
            self.assertEqual(infos["blk.0.fq2.weight.fq2_r"][:2], ([32], fb.GGML_TYPE_F32))
            self.assertEqual(infos["blk.0.fq2.weight.fq2_m"][:2], ([8], fb.GGML_TYPE_I32))
            self.assertEqual(infos["blk.0.fq2.weight.fq2_si"][:2], ([2], fb.GGML_TYPE_I32))
            self.assertEqual(infos["blk.0.fq2.weight.fq2_so"][:2], ([1], fb.GGML_TYPE_I32))
            m2 = struct.unpack_from("<8i", raw, dstart + infos["blk.0.fq2.weight.fq2_m"][2])
            self.assertEqual(m2[:7], (6, 64, 32, 1, 32, 32, 64))
            self.assertEqual(m2[7], struct.unpack(">i", struct.pack(">I", ct2.unit_hex))[0])
            self.assertEqual(raw[dstart + infos["blk.0.fq2.weight.fq2_s"][2]:dstart + infos["blk.0.fq2.weight.fq2_s"][2] + len(fq2_s)], fq2_s)
            self.assertEqual(raw[dstart + infos["blk.0.fq2.weight.fq2_si"][2]:dstart + infos["blk.0.fq2.weight.fq2_si"][2] + len(sig_in)], sig_in)
            self.assertEqual(raw[dstart + infos["blk.0.fq2.weight.fq2_so"][2]:dstart + infos["blk.0.fq2.weight.fq2_so"][2] + len(sig_out)], sig_out)

            # Packed fq5 without rotations.
            ct5 = fb.CODE_TYPES_V2["fq5"]
            self.assertEqual(infos["blk.0.fq5.weight.fq2_s"][:2], ([ct5.W, 2, 4], fb.GGML_TYPE_I32))
            self.assertNotIn("blk.0.fq5.weight.fq2_si", infos)
            self.assertNotIn("blk.0.fq5.weight.fq2_so", infos)
            m5 = struct.unpack_from("<8i", raw, dstart + infos["blk.0.fq5.weight.fq2_m"][2])
            self.assertEqual(m5[:7], (12, 64, 32, 1, 1, 1, 64))
            self.assertEqual(raw[dstart + infos["blk.0.fq5.weight.fq2_s"][2]:dstart + infos["blk.0.fq5.weight.fq2_s"][2] + len(fq5_s)], fq5_s)

            # plain8 stored as signed GGML_TYPE_I8 = u8 ^ 0x80.
            self.assertEqual(infos["blk.0.p8.weight.fq2_s"][:2], ([64, 32], fb.GGML_TYPE_I8))
            p8_got = raw[dstart + infos["blk.0.p8.weight.fq2_s"][2]:dstart + infos["blk.0.p8.weight.fq2_s"][2] + len(p8_u8)]
            self.assertEqual(p8_got, bytes(b ^ 0x80 for b in p8_u8))
            mp8 = struct.unpack_from("<8i", raw, dstart + infos["blk.0.p8.weight.fq2_m"][2])
            self.assertEqual(mp8, (-1, 64, 32, 1, 32, 1, 64, 0))

            # Tables quantized to Q8_0 (int8row + packedrow); exact preserved or converted for F8_E4M3.
            self.assertEqual(infos["tok.weight"][:2], ([32, 8], fb.GGML_TYPE_Q8_0))
            self.assertEqual(infos["prow.weight"][:2], ([256, 4], fb.GGML_TYPE_Q8_0))
            self.assertEqual(infos["blk.0.norm.weight"][:2], ([32], fb.GGML_TYPE_F32))
            self.assertEqual(infos["blk.0.extra.weight"][:2], ([32], fb.GGML_TYPE_BF16))
            self.assertEqual(raw[dstart + infos["blk.0.extra.weight"][2]:dstart + infos["blk.0.extra.weight"][2] + len(bf16_raw)], bf16_raw)
            self.assertEqual(infos["blk.0.half.weight"][:2], ([32], fb.GGML_TYPE_F16))
            self.assertEqual(raw[dstart + infos["blk.0.half.weight"][2]:dstart + infos["blk.0.half.weight"][2] + len(f16_raw)], f16_raw)
            self.assertEqual(infos["blk.0.fp8.weight"][:2], ([32], fb.GGML_TYPE_F32))
            fp8_vals = struct.unpack_from("<4f", raw, dstart + infos["blk.0.fp8.weight"][2])
            self.assertEqual(fp8_vals, (1.0, 1.5, -1.0, 0.0))

            # All tensor offsets 32-byte aligned.
            for _, (_, _, off) in infos.items():
                self.assertEqual(off % 32, 0)

            # Legacy f16 mode remains intact.
            out_f16 = root / "legacy_f16.gguf"
            res_f16 = fb.convert_fitq_to_gguf(ck_dir, out_f16, mode="f16", out_dtype="f16", verify_tensors=True)
            self.assertEqual(res_f16["mode"], "f16")
            _, kvs_f16, infos_f16, _, _ = _read_gguf_v3(out_f16)
            self.assertNotIn("fitq.format", kvs_f16)
            self.assertEqual(infos_f16["blk.0.fq2.weight"][1], fb.GGML_TYPE_F16)
            self.assertEqual(infos_f16["blk.0.p8.weight"][1], fb.GGML_TYPE_F16)

    def test_null_a8_block_size(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ck_dir = root / "ck_null_a8"
            _build_mixed_fitq2(ck_dir, a8_block_size=None)
            out_nat = root / "native_null_a8.gguf"
            fb.convert_fitq_to_gguf(ck_dir, out_nat, verify_tensors=True)
            _, _, infos, dstart, raw = _read_gguf_v3(out_nat)
            m2 = struct.unpack_from("<8i", raw, dstart + infos["blk.0.fq2.weight.fq2_m"][2])
            self.assertEqual(m2[6], 0)
            mp8 = struct.unpack_from("<8i", raw, dstart + infos["blk.0.p8.weight.fq2_m"][2])
            self.assertEqual(mp8[6], 0)


if __name__ == "__main__":
    unittest.main()
