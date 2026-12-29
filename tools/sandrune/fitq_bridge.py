#!/usr/bin/env python3
"""Pure-stdlib FITQ 2.0 Container v2 reader, verifier, decoder, sizer, and GGUF v3 transcoder."""

from __future__ import annotations

import argparse
import array
import ctypes
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import math
import mmap
import operator
import os
from pathlib import Path
import re
import secrets
import stat
import struct
import sys
from typing import Any, Iterator, Sequence

FORMAT_NAME, FILE_EXTENSION, MANIFEST_NAME, SAFETENSORS_EXT = "FITQ", ".fitq", "fitq_manifest.json", ".safetensors"
TILE_ORDER_V2, ALIGN_V2, SHARD_ALIGN_V2 = "input_major", 256, 16384
MAX_HEADER_BYTES = 16_777_216
GGUF_MAGIC, GGUF_VERSION, GGUF_ALIGN = b"GGUF", 3, 32
GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_I8, GGML_TYPE_I32, GGML_TYPE_BF16 = 0, 1, 8, 24, 26, 30
_FITQ2_CODE_NAMES: tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5",
    "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)
PAD_TENSOR_PREFIX, SHARD_PAD_TENSOR = "__fitq_pad_", "__fitq_shard_pad"
ALIGNED_PART_SUFFIXES = (".streams", ".q", ".s_row", ".scales")
KNOWN_REQUIRED_FEATURES_V2: frozenset[str] = frozenset()
LEGACY_CODES = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})
RETIRED_KINDS = frozenset({"plain6", "int6row", "packed4row", "nvfp4", "mxfp8"})
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
COMMON_KEYS = frozenset({"kind", "layer", "role", "shape", "parts"})
TABLE_KINDS, MATRIX_KINDS = ("int8row", "packedrow"), ("packed", "plain8")
KIND_KEYS_V2: dict[str, frozenset[str]] = {
    "packed": frozenset({"code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"}),
    "plain8": frozenset({"rot_in", "rot_out", "sign_in"}),
    "int8row": frozenset(), "packedrow": frozenset({"code", "effort", "unit"}),
    "exact": frozenset({"dtype"}), "signs": frozenset({"n", "block"}),
}
DTYPES: dict[str, tuple[int, str]] = {
    "BOOL": (1, "B"), "U8": (1, "B"), "I8": (1, "b"), "U16": (2, "H"), "I16": (2, "h"),
    "U32": (4, "I"), "I32": (4, "i"), "U64": (8, "Q"), "I64": (8, "q"), "F16": (2, "e"),
    "BF16": (2, "H"), "F32": (4, "f"), "F64": (8, "d"), "F8_E4M3": (1, "B"), "F8_E5M2": (1, "B"),
}
_HEX64_RE, _PLAIN_NAME_RE = re.compile(r"[0-9a-f]{64}"), re.compile(r"[A-Za-z0-9_.-]+")
_SHARD_IDX_RE = re.compile(r"^(.+?)-\d{5}-of-\d{5}\.safetensors$")
_DEC, _U32 = json.JSONDecoder(), 0xFFFFFFFF
_U32_PACK, _U32_FROM, _U64_FROM = struct.Struct("<I").pack_into, struct.Struct("<I").unpack_from, struct.Struct("<Q").unpack_from
_Q8_BLK, _F16_ST = struct.Struct("<e32b").pack_into, struct.Struct("<e")
_ZERO_1M, _DM128 = memoryview(b"\x00" * (1 << 20)), tuple(float(q) - 128.0 for q in range(256))
_FITQ2_SIGS = {
    "ggml_fitq2_code_by_name": ([ctypes.c_char_p], ctypes.c_void_p),
    "ggml_fitq2_check_pad_bits": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
    "ggml_fitq2_decode_ring_u8": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p], ctypes.c_int),
    "ggml_fitq2_decode_packed_u8": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p], ctypes.c_int),
    "ggml_fitq2_decode_packedrow_f32": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p], ctypes.c_int),
    "ggml_fitq2_fwht_f64": ([ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int], ctypes.c_int),
    "ggml_fitq2_apply_signs_f64": ([ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_void_p], ctypes.c_int),
}
_FITQ2_CLIB_CACHE: dict[str, Any] = {}
_FITQ2_CODE_PTRS: dict[tuple[int, str], int] = {}


def _load_fitq2_clib(lib_path: str | Path | None = None) -> Any:
    if lib_path is not None:
        cands = [Path(lib_path)]
    else:
        bdirs = [os.environ.get(k, "").strip() for k in ("SANDRUNES_BIN_DIR", "SANDRUNE_BIN_DIR")] + [str(Path(__file__).resolve().parents[2] / "build-sandrune" / "bin")]
        cands = [Path(d) / nm for d in bdirs if d for nm in ("libggml-base.dylib", "libggml-base.so", "ggml-base.dll")]
    key = "|".join(str(p) for p in cands)
    if key in _FITQ2_CLIB_CACHE:
        return _FITQ2_CLIB_CACHE[key]
    for cand in cands:
        if any(t in part.lower() for part in cand.parts[-3:] for t in ("asan", "tsan", "msan")) or not cand.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(cand))
            for sym, (at, rt) in _FITQ2_SIGS.items():
                fn = getattr(lib, sym)
                fn.argtypes, fn.restype = at, rt
            _FITQ2_CLIB_CACHE[key] = lib
            return lib
        except (OSError, AttributeError):
            continue
    _FITQ2_CLIB_CACHE[key] = None
    return None


def _fitq2_code_ptr(clib: Any, name: str) -> int:
    key = (id(clib), name)
    if key not in _FITQ2_CODE_PTRS:
        _FITQ2_CODE_PTRS[key] = int(clib.ggml_fitq2_code_by_name(name.encode("ascii")) or 0)
    return _FITQ2_CODE_PTRS[key]


@dataclass(frozen=True)
class CodeSpec:
    name: str
    bits: float
    V: int
    L: int
    kS: int
    W: int
    c256: int
    kS_c: int
    f_bits: int
    sc: int
    delta: int
    family: str
    unit_hex: int

    @property
    def centre(self) -> float:
        return self.c256 / 256.0

    @property
    def is_split(self) -> bool:
        return self.f_bits > 0


CODE_TYPES_V2: dict[str, CodeSpec] = {
    row[0]: CodeSpec(*row)
    for row in (
        ("fq0p5", 0.5, 16, 32, 8, 4, 384, 8, 0, 1, 0, "V16_LIN", 0x3F40BFF2),
        ("fq0p75", 0.75, 16, 32, 12, 6, 256, 12, 0, 1, 0, "V16_TERN", 0x3FA43882),
        ("fq1", 1.0, 8, 32, 8, 8, 1920, 8, 0, 1, 0, "U4_V8", 0x3E56958A),
        ("fq1p25", 1.25, 8, 32, 10, 10, 3840, 10, 0, 1, 0, "Q2", 0x3E18AD25),
        ("fq1p5", 1.5, 8, 32, 12, 12, 3840, 12, 0, 1, 0, "Q2", 0x3E19EED5),
        ("fq1p75", 1.75, 4, 32, 7, 14, 3840, 7, 0, 1, 0, "Q2", 0x3E24ED9B),
        ("fq2", 2.0, 4, 32, 8, 16, 5760, 8, 0, 1, 0, "Q3", 0x3E004030),
        ("fq2p5", 2.5, 4, 32, 10, 20, 5760, 10, 0, 1, 0, "Q3", 0x3E05617A),
        ("fq3", 3.0, 4, 32, 12, 24, 4864, 8, 1, 1, 8, "Q2", 0x3E18A01C),
        ("fq3p5", 3.5, 4, 24, 14, 28, 5376, 6, 2, 1, 4, "Q2", 0x3E14F4B8),
        ("fq4", 4.0, 4, 32, 16, 32, 7296, 8, 2, 1, 4, "Q3", 0x3DF62ACF),
        ("fq4p5", 4.5, 4, 32, 18, 36, 7296, 10, 2, 1, 4, "Q3", 0x3DFCE181),
        ("fq5", 5.0, 4, 32, 20, 40, 29312, 8, 3, 4, 7, "Q3", 0x3D073D59),
        ("fq5p5", 5.5, 4, 24, 22, 44, 24960, 6, 4, 3, 4, "Q3", 0x3D1DDC2B),
        ("fq6", 6.0, 4, 32, 24, 48, 30720, 8, 4, 3, 4, "Q4", 0x3D116618),
    )
}


class FitqFormatError(ValueError):
    """Raised when a FITQ 2.0 checkpoint violates a normative format rule."""


def _refuse(field: str, why: str) -> None:
    raise FitqFormatError(f"{field}: {why}")


def _is_int(x: Any) -> bool:
    return type(x) is int


def _is_pow2(x: Any) -> bool:
    return _is_int(x) and x >= 1 and (x & (x - 1)) == 0


def _is_pad_st_name(name: str) -> bool:
    return name == SHARD_PAD_TENSOR or name.startswith(PAD_TENSOR_PREFIX)


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f16_clamp(x: float) -> float:
    return max(-65504.0, min(65504.0, x)) if math.isfinite(x) else x


def _f8_table(ebits: int, mbits: int, bias: int, e4m3: bool) -> tuple[float, ...]:
    em, mm = (1 << ebits) - 1, (1 << mbits) - 1
    return tuple(
        math.nan if (e4m3 and ((v >> mbits) & em) == 15 and (v & mm) == 7)
        else (((-1.0 if v & 0x80 else 1.0) * math.inf if (v & mm) == 0 else math.nan) if (not e4m3 and ((v >> mbits) & em) == 31)
              else _f32((-1.0 if v & 0x80 else 1.0) * ((v & mm) * 2.0 ** (1 - bias - mbits) if ((v >> mbits) & em) == 0 else (1.0 + (v & mm) / (1 << mbits)) * 2.0 ** (((v >> mbits) & em) - bias))))
        for v in range(256)
    )


_F8_E4M3, _F8_E5M2 = _f8_table(4, 3, 7, True), _f8_table(5, 2, 15, False)


def _enc_real(x: float) -> str:
    if not math.isfinite(x):
        raise ValueError("NaN / infinity")
    if x == 0.0:
        return "-0.0" if math.copysign(1.0, x) < 0 else "0.0"
    _, digits, exp = Decimal(repr(abs(x))).as_tuple()
    ds, xe = "".join(map(str, digits)).rstrip("0") or "0", int(exp) + len(digits)
    if -4 < xe <= 16:
        body = ("0." + "0" * (-xe) + ds) if xe <= 0 else ((ds + "0" * (xe - len(ds)) + ".0") if xe >= len(ds) else ds[:xe] + "." + ds[xe:])
    else:
        e = xe - 1
        body = ds[0] + ("." + ds[1:] if len(ds) > 1 else "") + f"e{'-' if e < 0 else '+'}{abs(e):02d}"
    return ("-" if x < 0 else "") + body


def canon(v: Any) -> str:
    """Canonical ASCII JSON encoder matching FORMAT.md section 1.2."""
    if v is None or type(v) in (bool, int, str):
        return json.dumps(v, ensure_ascii=True)
    if type(v) is float:
        return _enc_real(v)
    if type(v) is list:
        return "[" + ",".join(canon(x) for x in v) + "]"
    if type(v) is dict:
        return "{" + ",".join(json.dumps(k, ensure_ascii=True) + ":" + canon(v[k]) for k in sorted(v)) + "}"
    raise ValueError(f"not a JSON value: {type(v)}")


def logical_weights_sha256_v2(tensor_sha256: dict[str, str], tensors: dict[str, Any]) -> str:
    """Layout-invariant, float-free SHA-256 digest for FITQ Container v2."""
    logical = {
        name: {k: (struct.pack(">f", float(v)).hex() if k == "unit" and type(v) in (int, float) and math.isfinite(float(v)) else v)
               for k, v in rec.items() if k not in ("parts", "shard")}
        for name, rec in tensors.items()
    }
    for name, rec in tensors.items():
        if "unit" in rec and type(rec["unit"]) in (int, float) and not math.isfinite(float(rec["unit"])):
            raise ValueError(f"non-finite unit in {name!r}: {rec['unit']!r}")
    return hashlib.sha256(canon({"tensor_sha256": tensor_sha256, "tensors": logical}).encode("ascii")).hexdigest()


def _object_spans(s: str, i: int) -> dict[str, tuple[int, int]]:
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    if s[i] != "{":
        raise ValueError("object expected")
    out, i = {}, i + 1
    while True:
        while s[i] in " \t\n\r":
            i += 1
        if s[i] == "}":
            return out
        k, i = _DEC.raw_decode(s, i)
        while s[i] in " \t\n\r:":
            i += 1
        _, b = _DEC.raw_decode(s, i)
        out[k] = (i, b)
        i = b
        while s[i] in " \t\n\r,":
            i += 1


def _pairs_no_dup(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _bad_constant(name: str) -> Any:
    raise ValueError(f"non-JSON constant {name}")


def _strict_json(raw: bytes, label: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs_no_dup, parse_constant=_bad_constant)
    except (UnicodeDecodeError, ValueError) as exc:
        _refuse(label, str(exc))
        raise AssertionError("unreachable")


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _as_code_spec(code: CodeSpec | str) -> CodeSpec:
    if isinstance(code, CodeSpec):
        return code
    if code in LEGACY_CODES or code not in CODE_TYPES_V2:
        _refuse("code", f"illegal v1 or unknown code {code!r}")
    return CODE_TYPES_V2[code]


def ring_word_counts(ns: int, ct: CodeSpec) -> tuple[int, int]:
    """Return (W_c, W_f) uint32 word counts for a ring of ns steps."""
    wf_map = {0: 0, 1: (ns + 7) // 8, 2: ns // 4, 3: (3 * ns + 7) // 8, 4: ns // 2}
    if ct.f_bits not in wf_map:
        raise FitqFormatError(f"unsupported f_bits={ct.f_bits}")
    return -(-(ns * ct.kS_c) // 32), wf_map[ct.f_bits]


def row_words(d: int, ct: CodeSpec) -> int:
    """Words per packedrow row: full 256-value pieces plus optional tail ring."""
    nfull, rem = divmod(d, 256)
    return nfull * ct.W if rem == 0 else nfull * ct.W + sum(ring_word_counts(rem // ct.V, ct))


def check_ring_pad_bits(words: Sequence[int] | Sequence[Sequence[int]], nvals: int, code: CodeSpec | str) -> bool:
    """Verify ring length constraints and that all coarse/fine pad bits are zero."""
    ct = _as_code_spec(code)
    ns = nvals // ct.V
    if nvals <= 0 or nvals > 256 or (nvals & 31) or (ct.V == 16 and (nvals % 64)) or ns * ct.kS_c < ct.L or (ns % 4) or not words:
        return False
    wc, wf = ring_word_counts(ns, ct)
    cpad = 32 * wc - ns * ct.kS_c
    cmask = (1 << cpad) - 1 if cpad else 0
    for row in ([words] if type(words[0]) is int else words):
        if len(row) != wc + wf or (cpad and (int(row[wc - 1]) & cmask)):
            return False
        if ct.f_bits == 1 and (ns % 8) == 4 and (int(row[wc + wf - 1]) & 0xF0F0F0F0):
            return False
        if ct.f_bits == 3 and (ns % 8) == 4 and ((int(row[wc + wf - 2]) | int(row[wc + wf - 1])) & 0xC0C0C0C0):
            return False
    return True


def _extract_windows(words: Sequence[int], ns: int, kS: int, L: int) -> list[int]:
    total, mask, nw = ns * kS, (1 << L) - 1, len(words)
    if total == 32 * nw:
        return [((((words[s0 // 32] & _U32) << 32) | (words[(s0 // 32 + 1) % nw] & _U32)) >> (64 - (s0 % 32) - L)) & mask
                for t in range(ns) for s0 in [((t + 1) * kS - L) % total]]
    packed = 0
    for w in words:
        packed = (packed << 32) | (w & _U32)
    packed >>= (32 * nw - total)
    out = []
    for t in range(ns):
        s0, val = ((t + 1) * kS - L) % total, 0
        for p in range(L):
            val = (val << 1) | ((packed >> (total - 1 - ((s0 + p) % total))) & 1)
        out.append(val)
    return out


def _extract_fine_words(wf: Sequence[int], ns: int, f_bits: int) -> list[int]:
    if f_bits in (1, 2, 4):
        sh, st, msk = {1: (3, 1, 0x01010101), 2: (2, 2, 0x03030303), 4: (1, 4, 0x0F0F0F0F)}[f_bits]
        return [(wf[t >> sh] >> (st * (t & ((1 << sh) - 1)))) & msk for t in range(ns)]
    out = []
    for ti in range(ns):
        g3, s = 3 * (ti >> 3), ti & 7
        if s < 6:
            out.append((wf[g3 + (s >> 1)] >> (3 * (s & 1))) & 0x07070707)
        elif s == 6:
            out.append(((wf[g3] >> 6) & 0x03030303) | ((wf[g3 + 1] >> 4) & 0x04040404))
        else:
            out.append(((wf[g3 + 1] >> 7) & 0x01010101) | ((wf[g3 + 2] >> 5) & 0x06060606))
    return out


def _decode_ring_ba(words: Sequence[int], nvals: int, ct: CodeSpec) -> bytearray:
    ns = nvals // ct.V
    wc, wf = ring_word_counts(ns, ct)
    if len(words) != wc + wf:
        raise FitqFormatError(f"{ct.name}: ring of {nvals} expects {wc}+{wf} words, got {len(words)}")
    states = _extract_windows(words[:wc], ns, ct.kS_c, ct.L)
    fine = _extract_fine_words(words[wc:], ns, ct.f_bits) if ct.is_split else None
    out, fam, nq = bytearray(nvals), ct.family, ct.V // 4
    sc, delta, is_split, v_step = ct.sc, ct.delta, ct.is_split, ct.V
    for t in range(ns):
        st, ph = states[t], t & 3
        a, b = (st * K0[ph]) & _U32, (st * K1[ph]) & _U32
        fw, base = (fine[t] if is_split and fine is not None else 0), t * v_step
        for qi in range(nq):
            if fam == "V16_LIN":
                cw = (a >> (2 * qi)) & 0x03030303
            elif fam == "V16_TERN":
                cw = (((a - ((a >> 1) & 0x55555555)) & _U32) >> (2 * qi)) & 0x03030303
            elif fam == "U4_V8":
                cw = (a & 0x0F0F0F0F) if qi == 0 else ((a >> 4) & 0x0F0F0F0F)
            elif fam == "Q2":
                x = a if qi == 0 else b
                cw = (x - 15 * ((x >> 4) & 0x0F0F0F0F)) & _U32
            elif fam == "Q3":
                cw = ((a - 15 * ((a >> 4) & 0x0F0F0F0F)) + (b & 0x0F0F0F0F)) & _U32
            else:
                cw = ((a - 15 * ((a >> 4) & 0x0F0F0F0F)) + (b - 15 * ((b >> 4) & 0x0F0F0F0F))) & _U32
            # Every byte in cw/fw stays <= 240 across all 15 codes (zero carry).
            _U32_PACK(out, base + 4 * qi, sc * cw + delta * fw if is_split else cw)
    return out


def decode_ring_u8(words: Sequence[int], nvals: int, code: CodeSpec | str) -> list[int]:
    """Decode one FITQ 2.0 circular/split-trellis ring into unsigned 8-bit codes."""
    return list(_decode_ring_ba(words, nvals, _as_code_spec(code)))


def decode_packed_u8(streams_bytes: bytes | bytearray | memoryview, n_rows: int, k_cols: int, code: CodeSpec | str) -> bytearray:
    """Decode input-major [K/16, N/16, W] packed streams into row-major [N, K] u8 codes."""
    ct = _as_code_spec(code)
    nt_n, nt_k, w_cnt = n_rows // 16, k_cols // 16, ct.W
    if len(streams_bytes) != nt_k * nt_n * w_cnt * 4:
        raise FitqFormatError(f"packed streams size mismatch for {ct.name}")
    out = bytearray(n_rows * k_cols)
    clib = _load_fitq2_clib()
    if clib is not None:
        cptr = _fitq2_code_ptr(clib, ct.name)
        sbuf = streams_bytes if isinstance(streams_bytes, bytes) else bytes(streams_bytes)
        obuf = (ctypes.c_uint8 * len(out)).from_buffer(out)
        if cptr and clib.ggml_fitq2_decode_packed_u8(cptr, sbuf, n_rows, k_cols, obuf) == 0:
            return out
    u32_all = struct.unpack(f"<{nt_k * nt_n * w_cnt}I", streams_bytes)
    for tk in range(nt_k):
        ck = tk * 16
        for tn in range(nt_n):
            off = (tk * nt_n + tn) * w_cnt
            tile = _decode_ring_ba(u32_all[off:off + w_cnt], 256, ct)
            base_n = tn * 16
            for tr in range(16):
                dst = (base_n + tr) * k_cols + ck
                src = tr * 16
                out[dst:dst + 16] = tile[src:src + 16]
    return out


_PACKED_TABLE_CHUNK_VALUES = 1 << 19


def decode_packedrow_f32(streams_bytes: bytes | bytearray | memoryview, scales_bytes: bytes | bytearray | memoryview, n_rows: int, d: int, code: CodeSpec | str, unit: float) -> array.array:
    """Decode packedrow streams + FP16 scales into flat row-major FP32 values."""
    ct = _as_code_spec(code)
    rw = row_words(d, ct)
    if len(streams_bytes) != n_rows * rw * 4 or len(scales_bytes) != n_rows * 2:
        raise FitqFormatError("packedrow buffer size mismatch")
    clib = _load_fitq2_clib()
    if clib is not None:
        cptr = _fitq2_code_ptr(clib, ct.name)
        sbuf = streams_bytes if isinstance(streams_bytes, bytes) else bytes(streams_bytes)
        scbuf = scales_bytes if isinstance(scales_bytes, bytes) else bytes(scales_bytes)
        out_arr = array.array("f", [0.0]) * (n_rows * d)
        obuf = (ctypes.c_float * len(out_arr)).from_buffer(out_arr)
        rc_c = clib.ggml_fitq2_decode_packedrow_f32(cptr, sbuf, scbuf, _f32(unit), n_rows, d, obuf) if cptr else -1
        if rc_c == 0:
            return out_arr
        if rc_c == -2:
            raise FitqFormatError(f"{ct.name}: non-zero pad bits in packedrow tail")
    scales = struct.unpack(f"<{n_rows}e", scales_bytes)
    nfull, rem, c_f, u_f = d // 256, d % 256, _f32(ct.centre), _f32(unit)
    du = [_f32((float(q) - c_f) * u_f) for q in range(256)]
    out_arr = array.array("f")
    # Bound pure-Python unpacking to a strip of rows (Morrowmake/fitq#110).
    chunk_rows = max(1, _PACKED_TABLE_CHUNK_VALUES // max(1, d))
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        n_chunk = r1 - r0
        u32_chunk = struct.unpack_from(f"<{n_chunk * rw}I", streams_bytes, r0 * rw * 4)
        for idx_in_chunk in range(n_chunk):
            sc_f32 = _f32(scales[r0 + idx_in_chunk])
            base = idx_in_chunk * rw
            q_row = bytearray()
            for p in range(nfull):
                q_row.extend(_decode_ring_ba(u32_chunk[base + p * ct.W:base + (p + 1) * ct.W], 256, ct))
            if rem:
                q_row.extend(_decode_ring_ba(u32_chunk[base + nfull * ct.W:base + rw], rem, ct))
            out_arr.extend(du[qv] * sc_f32 for qv in q_row)
    return out_arr


def _fwht_f64_arr(vec: Sequence[float] | array.array, block: int) -> array.array:
    """In-place normalized Sylvester FWHT in FP64 returning array.array('d')."""
    add, sub = operator.add, operator.sub
    clib, n = _load_fitq2_clib(), len(vec)
    arr = array.array("d", vec)
    if clib is not None and block > 1:
        is_even = (block & 0x55555555) != 0
        c_blk = block if is_even else (block >> 1)
        if c_blk > 1 and clib.ggml_fitq2_fwht_f64((ctypes.c_double * n).from_buffer(arr), n, c_blk) != 0:
            raise FitqFormatError("ggml_fitq2_fwht_f64 failed")
        if not is_even:
            half = block >> 1
            sc = math.sqrt(half) * (1.0 / math.sqrt(block))
            for base in range(0, n, block):
                mid, end = base + half, base + block
                a, b = arr[base:mid], arr[mid:end]
                arr[base:mid] = array.array("d", (x * sc for x in map(add, a, b)))
                arr[mid:end] = array.array("d", (x * sc for x in map(sub, a, b)))
        return arr
    inv = 1.0 / math.sqrt(block)
    for base in range(0, n, block):
        end = base + block
        seg = list(arr[base:end])
        if block == 2:
            seg[0], seg[1] = seg[0] + seg[1], seg[0] - seg[1]
        else:
            a0, a1, a2, a3 = seg[0::4], seg[1::4], seg[2::4], seg[3::4]
            u0, u1, u2, u3 = list(map(add, a0, a1)), list(map(sub, a0, a1)), list(map(add, a2, a3)), list(map(sub, a2, a3))
            seg[0::4], seg[1::4], seg[2::4], seg[3::4] = map(add, u0, u2), map(add, u1, u3), map(sub, u0, u2), map(sub, u1, u3)
            h = 4
            while h < block:
                step = h * 2
                for i in range(0, block, step):
                    a, b = seg[i:i + h], seg[i + h:i + step]
                    seg[i:i + h], seg[i + h:i + step] = map(add, a, b), map(sub, a, b)
                h = step
        arr[base:end] = array.array("d", (v * inv for v in seg))
    return arr


def _fwht_f64_run(vec: Sequence[float] | array.array, block: int) -> list[float]:
    return _fwht_f64_arr(vec, block).tolist()


def fwht_f64(vec: Sequence[float], block: int) -> list[float]:
    """Normalized Sylvester Walsh-Hadamard transform (1/sqrt(block)) in FP64."""
    if not _is_pow2(block) or (len(vec) % block) != 0:
        raise FitqFormatError(f"invalid FWHT block {block} for len={len(vec)}")
    return [float(x) for x in vec] if block == 1 else _fwht_f64_run(vec, block)


def _unpack_sign_bits(raw: bytes | bytearray | memoryview, n: int) -> list[int]:
    words = struct.unpack(f"<{len(raw) // 4}I", raw)
    return [(words[i >> 5] >> (i & 31)) & 1 for i in range(n)]


def unrotate_matrix_f32(wt_f32: Sequence[float], n_rows: int, k_cols: int, sig_in: Sequence[int] | None, rot_in: int, sig_out: Sequence[int] | None, rot_out: int) -> array.array:
    """Compute W = diag(s_out) had_out W_tilde had_in diag(s_in) in FP64, rounded once to FP32."""
    if rot_in == 1 and rot_out == 1:
        return wt_f32 if isinstance(wt_f32, array.array) and wt_f32.typecode == "f" else array.array("f", wt_f32)
    mul, add, sub = operator.mul, operator.add, operator.sub
    buf = _fwht_f64_arr(wt_f32, rot_in) if rot_in > 1 else array.array("d", wt_f32)
    if rot_in > 1:
        s_in = [-1.0 if b else 1.0 for b in (sig_in or ())]
        for r in range(n_rows):
            lo = r * k_cols
            buf[lo:lo + k_cols] = array.array("d", map(mul, buf[lo:lo + k_cols], s_in))
    if rot_out > 1:
        inv, s_out = 1.0 / math.sqrt(rot_out), [-1.0 if b else 1.0 for b in (sig_out or ())]
        for base in range(0, n_rows, rot_out):
            h = 1
            while h < rot_out:
                step = h * 2
                for i in range(base, base + rot_out, step):
                    for j in range(i, i + h):
                        oj, oh = j * k_cols, (j + h) * k_cols
                        a, b = buf[oj:oj + k_cols], buf[oh:oh + k_cols]
                        buf[oj:oj + k_cols] = array.array("d", map(add, a, b))
                        buf[oh:oh + k_cols] = array.array("d", map(sub, a, b))
                h = step
            for r in range(base, base + rot_out):
                o, sr = r * k_cols, s_out[r]
                buf[o:o + k_cols] = array.array("d", ((v * inv) * sr for v in buf[o:o + k_cols]))
    return array.array("f", buf)


def _exact_to_f32(dtype: str, raw: bytes | bytearray | memoryview) -> list[float]:
    itemsize, fmt = DTYPES[dtype]
    vals = struct.unpack(f"<{len(raw) // itemsize}{fmt}", raw)
    if dtype == "F32":
        return list(vals)
    if dtype == "BF16":
        return [struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in vals]
    if dtype in ("F8_E4M3", "F8_E5M2"):
        tbl = _F8_E4M3 if dtype == "F8_E4M3" else _F8_E5M2
        return [tbl[v] for v in vals]
    return [_f32(float(v)) for v in vals]


class FitqCheckpoint:
    """Validated FITQ 2.0 Container v2 checkpoint reader (pure stdlib)."""

    def __init__(self, path: str | Path, *, verify_tensors: bool = True, allow_partial: bool = False, allow_trim: bool = False) -> None:
        raw_path = str(path)
        self.is_folder = os.path.isdir(raw_path)
        if self.is_folder:
            self.folder = os.path.abspath(raw_path)
            man = os.path.join(self.folder, MANIFEST_NAME)
            fitqs = sorted(fn for fn in os.listdir(self.folder) if fn.endswith(FILE_EXTENSION) and os.path.isfile(os.path.join(self.folder, fn)))
            if (os.path.isfile(man) and fitqs) or fitqs or not os.path.isfile(man):
                _refuse("folder", f"ambiguous, legacy, or missing {MANIFEST_NAME} in {self.folder}")
            self.path = man
        else:
            ap = os.path.abspath(raw_path)
            self.folder, self.path = os.path.dirname(ap), ap
            if self.path.endswith(FILE_EXTENSION):
                _refuse("format", "legacy FITQ 1.0 .fitq binary files are not supported")
            if self.path.endswith(SAFETENSORS_EXT) and os.path.isfile(os.path.join(self.folder, MANIFEST_NAME)):
                self.path = os.path.join(self.folder, MANIFEST_NAME)
        if os.path.basename(self.path) != MANIFEST_NAME and not self.path.endswith(".json"):
            _refuse("format", f"expected FITQ 2.0 folder or {MANIFEST_NAME}")
        m_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            m_fd = os.open(self.path, m_flags)
        except OSError as exc:
            _refuse("manifest", f"manifest symlink or unreadable file refused: {exc}")
        try:
            m_st = os.fstat(m_fd)
            if not stat.S_ISREG(m_st.st_mode) or m_st.st_size > MAX_HEADER_BYTES:
                _refuse("manifest", "manifest symlink or oversized file refused")
            mf = os.fdopen(m_fd, "rb")
            m_fd = -1
        finally:
            if m_fd >= 0:
                os.close(m_fd)
        with mf:
            chunks: list[bytes] = []
            total = 0
            while True:
                piece = mf.read(65536)
                if not piece:
                    break
                total += len(piece)
                if total > MAX_HEADER_BYTES:
                    _refuse("manifest", "manifest symlink or oversized file refused")
                chunks.append(piece)
            self.manifest_bytes = b"".join(chunks)
        hdr = _strict_json(self.manifest_bytes, "manifest JSON")
        if type(hdr) is not dict or set(hdr) != {"format", "meta", "tensors", "tile_order", "version"} or hdr["format"] != FORMAT_NAME or not _is_int(hdr["version"]) or hdr["version"] != 2 or hdr["tile_order"] != TILE_ORDER_V2 or type(hdr["meta"]) is not dict or type(hdr["tensors"]) is not dict or not hdr["tensors"]:
            _refuse("manifest", "invalid FITQ 2.0 manifest header")
        self.version, self.meta, self.tensors = 2, hdr["meta"], hdr["tensors"]
        self.snapshot = self.meta.get("snapshot", "2.0")
        mn = self.meta.get("names")
        if self.snapshot not in ("2.0", "2.0-dev") or type(mn) is not dict or set(mn) != {"embedding", "experts", "head", "layers"} or not all(type(mn[k]) is str and mn[k] for k in mn):
            _refuse("meta", "invalid snapshot or missing meta.names keys")
        self.shards, self._shard_headers, self._shard_data_offsets = [], [], []
        self._shard_mmaps: list[mmap.mmap | None] = []
        self._sign_cache: dict[tuple[str, str], list[int]] = {}
        self._part_locs: dict[str, dict[str, tuple[int, int]]] = {}
        self.source_files: dict[str, dict[str, Any]] = {}
        self.weights_sha256 = ""
        try:
            self._check_meta(allow_partial=allow_partial, allow_trim=allow_trim)
            self._open_and_check_shards()
            for name in sorted(self.tensors):
                self._check_record(name, self.tensors[name])
            self._check_layout_and_integrity(verify_tensors=verify_tensors)
            self._check_source_and_values()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        mmaps = getattr(self, "_shard_mmaps", None)
        if not mmaps:
            return
        for mm in mmaps:
            if mm is not None and not mm.closed:
                mm.close()
        self._shard_mmaps = []

    def __enter__(self) -> FitqCheckpoint:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _check_meta(self, *, allow_partial: bool, allow_trim: bool) -> None:
        meta = self.meta
        if "sizes" in meta or "stats" in meta or ("optional_extensions" in meta and type(meta["optional_extensions"]) is not dict):
            _refuse("meta", "forbidden sizes/stats or invalid optional_extensions")
        if "required_features" in meta:
            rf = meta["required_features"]
            if not (type(rf) is list and all(type(x) is str and x for x in rf) and rf == sorted(set(rf))) or any(x not in KNOWN_REQUIRED_FEATURES_V2 for x in rf):
                _refuse("meta.required_features", f"malformed or unsupported features {rf!r}")
        if "partial" not in meta:
            _refuse("meta.partial", "missing required meta.partial")
        part = meta["partial"]
        if part is not None:
            ok_p = type(part) is dict and set(part) in ({"layers"}, {"layers", "ends"}) and type(part["layers"]) is list and bool(part["layers"]) and all(_is_int(x) and x >= 0 for x in part["layers"]) and part["layers"] == sorted(set(part["layers"])) and part.get("ends", True) is True
            if not ok_p or not allow_partial:
                _refuse("meta.partial", "malformed or partial checkpoint refused")
        if meta.get("trim") is not None and not (allow_partial or allow_trim):
            _refuse("meta.trim", "trimmed checkpoint refused")
        if "a8_block_size" in meta and meta["a8_block_size"] is not None and not (_is_pow2(meta["a8_block_size"]) and meta["a8_block_size"] >= 16):
            _refuse("meta.a8_block_size", "must be null or pow2 >= 16")
        shards = meta.get("shards")
        if type(shards) is not list or not shards:
            _refuse("meta.shards", "missing or empty list")
        seen: set[str] = set()
        for idx, sm in enumerate(shards):
            fn, nb, doff, sha, grp = (sm.get("file"), sm.get("bytes"), sm.get("data_offset"), sm.get("sha256"), sm.get("group")) if type(sm) is dict else (None,) * 5
            if type(sm) is not dict or (set(sm) - {"file", "bytes", "data_offset", "sha256", "group"}) or type(fn) is not str or not _PLAIN_NAME_RE.fullmatch(fn) or fn in (".", "..") or not fn.endswith(SAFETENSORS_EXT) or fn in seen:
                _refuse(f"meta.shards[{idx}]", "invalid or duplicate shard descriptor")
            seen.add(fn)
            if not _is_int(nb) or nb <= 0 or (nb % SHARD_ALIGN_V2) != 0 or not _is_int(doff) or doff <= 0 or (doff % ALIGN_V2) != 0 or doff >= nb or type(sha) is not str or not _HEX64_RE.fullmatch(sha) or (grp is not None and not (type(grp) is str and grp)):
                _refuse(f"meta.shards[{idx}]", "invalid shard size, alignment, sha256, or group")
        counts = [0] * len(shards)
        for tn, te in sorted(self.tensors.items()):
            si = te.get("shard") if type(te) is dict else None
            if not _is_int(si) or si < 0 or si >= len(shards):
                _refuse(f"tensors[{tn!r}].shard", f"invalid shard index {si!r}")
            counts[si] += 1
        if any(c == 0 for c in counts):
            _refuse("meta.shards", "empty shard with zero assigned tensors")
        self.shards = list(shards)

    def _open_and_check_shards(self) -> None:
        for sm in self.shards:
            fn, sp = sm["file"], os.path.join(self.folder, sm["file"])
            if sm["bytes"] < 8 or (sm["bytes"] % SHARD_ALIGN_V2) != 0:
                _refuse("meta.shards", f"shard {fn!r} missing, symlinked, or invalid size")
            s_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            try:
                s_fd = os.open(sp, s_flags)
            except OSError:
                _refuse("meta.shards", f"shard {fn!r} missing, symlinked, or invalid size")
            try:
                s_st = os.fstat(s_fd)
                if not stat.S_ISREG(s_st.st_mode) or s_st.st_size != sm["bytes"]:
                    _refuse("meta.shards", f"shard {fn!r} missing, symlinked, or invalid size")
                mm = mmap.mmap(s_fd, 0, access=mmap.ACCESS_READ) if s_st.st_size > 0 else None
            finally:
                os.close(s_fd)
            if mm is None:
                _refuse("meta.shards", f"shard {fn!r} truncated header length")
            try:
                (hlen,) = _U64_FROM(mm, 0)
                doff = 8 + hlen
                if hlen == 0 or hlen > MAX_HEADER_BYTES or doff > sm["bytes"] or (doff % ALIGN_V2) != 0 or doff != sm["data_offset"]:
                    _refuse("meta.shards", f"shard {fn!r} header/data_offset invalid")
                st_hdr = _strict_json(mm[8:doff], f"shard {fn!r} header JSON")
                smeta = st_hdr.get("__metadata__") if type(st_hdr) is dict else None
                if type(smeta) is not dict or smeta.get("format") != "fitq" or smeta.get("tile_order") != TILE_ORDER_V2:
                    _refuse("meta.shards", f"shard {fn!r} missing FITQ 2.0 __metadata__")
                data_len, spans = sm["bytes"] - doff, []
                with memoryview(mm) as mv:
                    for k, v in st_hdr.items():
                        if k == "__metadata__":
                            continue
                        dt, sh, offs = (v.get("dtype"), v.get("shape"), v.get("data_offsets")) if type(v) is dict else (None,) * 3
                        if dt not in DTYPES or type(sh) is not list or not all(_is_int(x) and x >= 0 for x in sh) or type(offs) is not list or len(offs) != 2 or not (_is_int(offs[0]) and _is_int(offs[1])) or not (0 <= offs[0] <= offs[1] <= data_len):
                            _refuse("meta.shards", f"shard {fn!r} entry {k!r} malformed")
                        nb = offs[1] - offs[0]
                        if nb != math.prod(sh) * DTYPES[dt][0]:
                            _refuse("meta.shards", f"shard {fn!r} entry {k!r} byte span mismatch")
                        if _is_pad_st_name(k):
                            if dt != "U8" or len(sh) != 1:
                                _refuse("meta.shards", f"shard {fn!r} pad {k!r} must be 1D U8")
                            p0, p_end = doff + offs[0], doff + offs[1]
                            while p0 < p_end:
                                step = min(1 << 20, p_end - p0)
                                if mv[p0:p0 + step] != _ZERO_1M[:step]:
                                    _refuse("meta.shards", f"non-zero pad bytes in {fn!r} ({k})")
                                p0 += step
                        elif (nb >= ALIGN_V2 or k.endswith(ALIGNED_PART_SUFFIXES)) and (offs[0] % ALIGN_V2) != 0:
                            _refuse("meta.shards", f"shard {fn!r} tensor {k!r} not 256-byte aligned")
                        spans.append((offs[0], offs[1], k))
            except BaseException:
                mm.close()
                raise
            pos = 0
            for s0, s1, k in sorted(spans):
                if s0 != pos:
                    mm.close()
                    _refuse("meta.shards", f"shard {fn!r} tensor {k!r} non-contiguous offset")
                pos = s1
            if pos != data_len:
                mm.close()
                _refuse("meta.shards", f"shard {fn!r} spans end mismatch")
            self._shard_mmaps.append(mm)
            self._shard_headers.append(st_hdr)
            self._shard_data_offsets.append(doff)

    @staticmethod
    def _part_spec(name: str, rec: dict[str, Any], pn: str) -> tuple[str, str, list[int], int]:
        kind, shape = rec["kind"], rec["shape"]
        if kind == "exact" and pn == "data":
            return name, rec["dtype"], list(shape), math.prod(shape) * DTYPES[rec["dtype"]][0]
        if kind == "signs" and pn == "bits":
            nw = (rec["n"] + 31) // 32
            return f"{name}.signs", "U32", [nw], 4 * nw
        if kind in MATRIX_KINDS:
            nr, kc = shape
            if pn == "s_row":
                return f"{name}.s_row", "F32", [nr], 4 * nr
            if pn == "out_signs":
                nw = (nr + 31) // 32
                return f"{name}.out_signs", "U32", [nw], 4 * nw
            if kind == "packed" and pn == "streams":
                w = _as_code_spec(rec["code"]).W
                return f"{name}.streams", "U32", [kc // 16, nr // 16, w], (kc // 16) * (nr // 16) * w * 4
            if kind == "plain8" and pn == "u8":
                return f"{name}.q", "U8", [nr, kc], nr * kc
        if kind in TABLE_KINDS:
            rc, d = shape
            if pn == "scale":
                return f"{name}.scales", "F16", [rc], 2 * rc
            if kind == "int8row" and pn == "u8":
                return f"{name}.q", "U8", [rc, d], rc * d
            if kind == "packedrow" and pn == "streams":
                rw = row_words(d, _as_code_spec(rec["code"]))
                return f"{name}.streams", "U32", [rc, rw], 4 * rc * rw
        _refuse(f"tensors[{name!r}].parts[{pn!r}]", f"unknown part for kind {kind!r}")
        raise AssertionError("unreachable")

    def _check_record(self, name: str, rec: Any) -> None:
        fld = f"tensors[{name!r}]"
        kind = rec.get("kind") if type(rec) is dict else None
        if type(kind) is not str or kind in RETIRED_KINDS or kind not in KIND_KEYS_V2 or set(rec) != (COMMON_KEYS | {"shard"} | KIND_KEYS_V2[kind]):
            _refuse(fld, f"invalid/retired kind or keys for {kind!r}")
        shape = rec["shape"]
        if not _is_int(rec["layer"]) or type(rec["role"]) is not str or type(shape) is not list or not all(_is_int(s) and s >= 0 for s in shape) or type(rec["parts"]) is not dict or not all(type(v) is str and v for v in rec["parts"].values()):
            _refuse(fld, "invalid layer, role, shape, or parts")
        if kind == "packed" and rec.get("tile_order") != TILE_ORDER_V2:
            _refuse(fld + ".tile_order", "expected 'input_major'")
        if "code" in rec:
            if type(rec["code"]) is not str:
                _refuse(fld + ".code", "not a string")
            _as_code_spec(rec["code"])
        if kind in ("packed", "packedrow") and (type(rec["effort"]) is not str or type(rec["unit"]) is not float or not (math.isfinite(rec["unit"]) and rec["unit"] > 0) or _f32(rec["unit"]) != rec["unit"]):
            _refuse(fld, "invalid effort or fp32 unit")
        if kind == "exact" and (rec["dtype"] not in DTYPES or math.prod(shape) < 1):
            _refuse(fld, "invalid exact dtype or shape")
        if kind == "signs" and (len(shape) != 1 or not _is_int(rec["n"]) or rec["n"] != shape[0] or rec["n"] < 1 or not _is_pow2(rec["block"]) or (rec["n"] % rec["block"])):
            _refuse(fld, "invalid signs n/block/shape")
        if kind in MATRIX_KINDS:
            if len(shape) != 2 or min(shape) < 16 or (shape[0] % 16) or (shape[1] % 16) or not _is_pow2(rec["rot_in"]) or (shape[1] % rec["rot_in"]) or not _is_pow2(rec["rot_out"]) or (shape[0] % rec["rot_out"]):
                _refuse(fld, "invalid matrix shape or rotation")
            si = rec["sign_in"]
            if (si is None) != (rec["rot_in"] == 1) or (si is not None and (type(self.tensors.get(si)) is not dict or self.tensors[si].get("kind") != "signs" or self.tensors[si].get("n") != shape[1] or self.tensors[si].get("block") != rec["rot_in"])):
                _refuse(fld + ".sign_in", f"invalid signs reference {si!r}")
        if kind in TABLE_KINDS and (len(shape) != 2 or min(shape) < 1):
            _refuse(fld + ".shape", "table shape must be [R, d] >= 1")
        if kind == "packedrow":
            d, ct = shape[1], _as_code_spec(rec["code"])
            rem = d % 256
            if (d % 32) or (ct.V == 16 and (d % 64)) or (rem and (((rem // ct.V) * ct.kS_c < ct.L) or ((rem // ct.V) % 4))):
                _refuse(fld + ".shape", f"invalid packedrow width d={d}")
        want = (
            ({"streams", "s_row", "out_signs"} if rec["rot_out"] > 1 else {"streams", "s_row"}) if kind == "packed"
            else ({"u8", "s_row", "out_signs"} if rec["rot_out"] > 1 else {"u8", "s_row"}) if kind == "plain8"
            else {"u8", "scale"} if kind == "int8row" else {"streams", "scale"} if kind == "packedrow" else {"data"} if kind == "exact" else {"bits"}
        )
        if set(rec["parts"]) != want or any(rec["parts"][pn] != self._part_spec(name, rec, pn)[0] for pn in want):
            _refuse(fld + ".parts", "parts mismatch")

    def _check_layout_and_integrity(self, *, verify_tensors: bool) -> None:
        per_shard: list[set[str]] = [set() for _ in self.shards]
        wm: dict[str, str] = {}
        for name in sorted(self.tensors):
            rec, si = self.tensors[name], self.tensors[name]["shard"]
            st_hdr, doff, fname, locs = self._shard_headers[si], self._shard_data_offsets[si], self.shards[si]["file"], {}
            for pn, st_name in sorted(rec["parts"].items()):
                if st_name not in st_hdr or _is_pad_st_name(st_name) or st_name in wm:
                    _refuse(f"tensors[{name!r}].parts[{pn!r}]", f"missing/dup {st_name!r}")
                ent = st_hdr[st_name]
                nb = ent["data_offsets"][1] - ent["data_offsets"][0]
                if (st_name, ent["dtype"], ent["shape"], nb) != self._part_spec(name, rec, pn):
                    _refuse(f"tensors[{name!r}].parts[{pn!r}]", "shard tensor spec mismatch")
                locs[pn] = (doff + ent["data_offsets"][0], nb)
                per_shard[si].add(st_name)
                wm[st_name] = fname
            self._part_locs[name] = locs
        for si, (sm, st_hdr) in enumerate(zip(self.shards, self._shard_headers)):
            if {k for k in st_hdr if k != "__metadata__" and not _is_pad_st_name(k)} != per_shard[si]:
                _refuse("meta.shards", f"shard {sm['file']!r} has unlisted keys")
        fn0 = str(self.shards[0]["file"])
        m = _SHARD_IDX_RE.match(fn0)
        idx_name = f"{m.group(1)}{SAFETENSORS_EXT}.index.json" if m else (f"{fn0[:-len(SAFETENSORS_EXT)]}{SAFETENSORS_EXT}.index.json" if fn0.endswith(SAFETENSORS_EXT) else "model.safetensors.index.json")
        idx_p = os.path.join(self.folder, idx_name)
        if not os.path.isfile(idx_p) or os.path.islink(idx_p) or os.path.getsize(idx_p) > MAX_HEADER_BYTES:
            _refuse("index", "missing, symlinked, or oversized safetensors index")
        idx_doc = _strict_json(Path(idx_p).read_bytes(), "index")
        if type(idx_doc) is not dict or idx_doc.get("weight_map") != wm:
            _refuse("index", "mismatched safetensors index weight_map")
        meta = self.meta
        ts = meta.get("tensor_sha256")
        if any(k not in meta for k in ("tensor_sha256", "weights_sha256", "signature")) or type(ts) is not dict or set(ts) != set(self.tensors):
            _refuse("meta", "missing or invalid integrity keys")
        s = self.manifest_bytes.decode("latin-1")
        a, b = _object_spans(s, _object_spans(s, 0)["meta"][0])["signature"]
        if not re.fullmatch(r'"[0-9a-f]{64}"', s[a:b]):
            _refuse("meta.signature", "not 64 lowercase hex digits")
        if meta["signature"] != hashlib.sha256(self.manifest_bytes[:a + 1] + (b"0" * 64) + self.manifest_bytes[b - 1:]).hexdigest():
            _refuse("meta.signature", "manifest signature mismatch")
        self.weights_sha256 = logical_weights_sha256_v2(ts, self.tensors)
        if meta["weights_sha256"] != self.weights_sha256:
            _refuse("meta.weights_sha256", "weights_sha256 mismatch")
        if verify_tensors:
            for si, sm in enumerate(self.shards):
                mm = self._shard_mmaps[si]
                if mm is None or mm.closed:
                    _refuse(f"meta.shards[{sm['file']!r}].sha256", "shard mapping closed")
                with memoryview(mm) as mv:  # type: ignore[arg-type]
                    if hashlib.sha256(mv).hexdigest() != sm["sha256"]:
                        _refuse(f"meta.shards[{sm['file']!r}].sha256", "shard digest mismatch")
            for name in sorted(self.tensors):
                h = hashlib.sha256()
                for pn in sorted(self.tensors[name]["parts"]):
                    with self._part_view(name, pn) as pv:
                        h.update(pv)
                if ts[name] != h.hexdigest():
                    _refuse(f"meta.tensor_sha256[{name!r}]", "tensor digest mismatch")

    def _check_source_and_values(self) -> None:
        # Note (Morrowmake/fitq#98): meta.model.config_sha256 hashes the pre-annotation
        # base config.json for drafter pairing across bit-widths, while
        # meta.source_files["config.json"].sha256 hashes the published annotated
        # config.json on disk. Folder integrity checks verify meta.source_files.
        sf = self.meta.get("source_files")
        if sf is not None:
            if type(sf) is not dict:
                _refuse("meta.source_files", "not an object")
            for fn, ent in sorted(sf.items()):
                if not _PLAIN_NAME_RE.fullmatch(fn) or fn in (".", "..", MANIFEST_NAME) or fn.endswith((FILE_EXTENSION, SAFETENSORS_EXT, SAFETENSORS_EXT + ".index.json")):
                    _refuse(f"meta.source_files[{fn!r}]", "unsafe or forbidden source file name")
                p = os.path.join(self.folder, fn)
                if type(ent) is not dict or set(ent) != {"bytes", "sha256"} or not _is_int(ent["bytes"]) or ent["bytes"] < 0 or type(ent["sha256"]) is not str or not _HEX64_RE.fullmatch(ent["sha256"]) or os.path.islink(p) or not os.path.isfile(p) or os.path.getsize(p) != ent["bytes"] or _sha256_file(p) != ent["sha256"]:
                    _refuse(f"meta.source_files[{fn!r}]", "invalid, missing, symlinked, or mismatched source file")
            self.source_files = dict(sf)
        for name, rec in sorted(self.tensors.items()):
            if "s_row" in rec["parts"]:
                with self._part_view(name, "s_row") as pv:
                    if any(((u >> 23) & 0xFF) in (0, 0xFF) for (u,) in struct.iter_unpack("<I", pv)):
                        _refuse(f"tensors[{name!r}].s_row", "invalid fp32 row scale")
            if "scale" in rec["parts"]:
                with self._part_view(name, "scale") as pv:
                    if any((b & 0x7C00) == 0x7C00 or (b & 0x7FFF) == 0 for (b,) in struct.iter_unpack("<H", pv)):
                        _refuse(f"tensors[{name!r}].scale", "invalid fp16 row scale")
            for pn in ("out_signs", "bits"):
                rem = rec["shape"][0] % 32 if pn in rec["parts"] else 0
                if rem:
                    with self._part_view(name, pn) as pv:
                        if _U32_FROM(pv, len(pv) - 4)[0] >> rem:
                            _refuse(f"tensors[{name!r}].{pn}", "non-zero unused sign bits")
            if rec["kind"] == "packedrow" and (rec["shape"][1] % 256):
                ct, (rc, d) = _as_code_spec(rec["code"]), rec["shape"]
                rw, nf = row_words(d, ct), d // 256
                tail_n = rw - ct.W * nf
                tail_fmt = f"<{tail_n}I"
                tail_rem = d % 256
                with self._part_view(name, "streams") as pv:
                    for r in range(rc):
                        tail_words = struct.unpack_from(tail_fmt, pv, (r * rw + ct.W * nf) * 4)
                        if not check_ring_pad_bits([tail_words], tail_rem, ct):
                            _refuse(f"tensors[{name!r}].streams", "non-zero pad bits in tail piece")
            if rec["kind"] == "exact" and rec["dtype"] == "BOOL":
                with self._part_view(name, "data") as pv:
                    if any(b > 1 for b in pv):
                        _refuse(f"tensors[{name!r}].data", "BOOL byte other than 0 or 1")

    def _part_view(self, name: str, part_name: str) -> memoryview:
        off, nb = self._part_locs[name][part_name]
        mm = self._shard_mmaps[self.tensors[name]["shard"]]
        if mm is None or mm.closed:
            _refuse(f"tensors[{name!r}].{part_name}", "shard mapping closed")
        return memoryview(mm)[off:off + nb]  # type: ignore[arg-type]

    def read_part(self, name: str, part_name: str) -> bytes:
        with self._part_view(name, part_name) as pv:
            return pv.tobytes()

    def _get_signs(self, name: str, part_name: str, n: int) -> list[int]:
        key = (name, part_name)
        cached = self._sign_cache.get(key)
        if cached is None:
            with self._part_view(name, part_name) as pv:
                cached = _unpack_sign_bits(pv, n)
            self._sign_cache[key] = cached
        return cached

    def _decode_matrix(self, name: str) -> tuple[bytearray, array.array, array.array]:
        rec = self.tensors[name]
        nr, kc = rec["shape"]
        with self._part_view(name, "s_row") as spv:
            s_row = struct.unpack(f"<{nr}f", spv)
        if rec["kind"] == "packed":
            ct = _as_code_spec(rec["code"])
            with self._part_view(name, "streams") as pv:
                q_u8 = decode_packed_u8(pv, nr, kc, ct)
            c_f, u_f = _f32(ct.centre), _f32(rec["unit"])
            tbl = [_f32((float(q) - c_f) * u_f) for q in range(256)]
        else:
            with self._part_view(name, "u8") as pv:
                q_u8 = bytearray(pv)
            tbl = list(_DM128)
        w_rot = array.array("f")
        for r, sr in enumerate(s_row):
            off = r * kc
            w_rot.extend(tbl[qv] * sr for qv in q_u8[off:off + kc])
        s_in = self._get_signs(rec["sign_in"], "bits", kc) if rec["sign_in"] else None
        s_out = self._get_signs(name, "out_signs", nr) if rec["rot_out"] > 1 else None
        return q_u8, w_rot, unrotate_matrix_f32(w_rot, nr, kc, s_in, rec["rot_in"], s_out, rec["rot_out"])

    def _decode_packed_u8_rows(self, pv: memoryview, r0: int, r1: int, nr: int, kc: int, ct: CodeSpec) -> bytearray:
        """Decode contiguous 16-row-aligned block [r0:r1] from input-major [K/16, N/16, W] streams."""
        nt_n, nt_k, w_cnt = nr // 16, kc // 16, ct.W
        tn0, tn1, blk_rows = r0 // 16, r1 // 16, r1 - r0
        blk_nt_n = tn1 - tn0
        out = bytearray(blk_rows * kc)
        clib = _load_fitq2_clib()
        if clib is not None:
            cptr = _fitq2_code_ptr(clib, ct.name)
            if cptr:
                span_b = blk_nt_n * w_cnt * 4
                sub = bytearray(nt_k * span_b)
                for tk in range(nt_k):
                    src_off = (tk * nt_n + tn0) * w_cnt * 4
                    dst_off = tk * span_b
                    sub[dst_off:dst_off + span_b] = pv[src_off:src_off + span_b]
                obuf = (ctypes.c_uint8 * len(out)).from_buffer(out)
                if clib.ggml_fitq2_decode_packed_u8(cptr, bytes(sub), blk_rows, kc, obuf) == 0:
                    return out
        tile_fmt = f"<{w_cnt}I"
        for tk in range(nt_k):
            ck = tk * 16
            for tn in range(tn0, tn1):
                off_b = ((tk * nt_n + tn) * w_cnt) * 4
                tile = _decode_ring_ba(struct.unpack_from(tile_fmt, pv, off_b), 256, ct)
                base_n = (tn - tn0) * 16
                for tr in range(16):
                    dst = (base_n + tr) * kc + ck
                    src = tr * 16
                    out[dst:dst + 16] = tile[src:src + 16]
        return out

    def _iter_orig_f32_blocks(self, name: str, target_rows: int = 64) -> Iterator[array.array]:
        """Yield row-aligned FP32 blocks so GGUF transcoding stays bounded in heap RAM."""
        rec = self.tensors[name]
        kind = rec["kind"]
        if kind == "exact":
            with self._part_view(name, "data") as pv:
                if rec["dtype"] == "F32" and sys.byteorder == "little":
                    step_b = 65536 * 4
                    for off in range(0, len(pv), step_b):
                        arr = array.array("f")
                        arr.frombytes(pv[off:off + step_b])
                        yield arr
                else:
                    vals = _exact_to_f32(rec["dtype"], pv)
                    for off in range(0, len(vals), 65536):
                        yield array.array("f", vals[off:off + 65536])
            return
        if kind in MATRIX_KINDS:
            nr, kc = rec["shape"]
            rot_in, rot_out = rec["rot_in"], rec["rot_out"]
            align = max(16 if kind == "packed" else 1, rot_out)
            step = align if target_rows < align else ((target_rows // align) * align)
            s_in = self._get_signs(rec["sign_in"], "bits", kc) if rec["sign_in"] else None
            s_out_all = self._get_signs(name, "out_signs", nr) if rot_out > 1 else None
            with self._part_view(name, "s_row") as spv:
                s_row = struct.unpack(f"<{nr}f", spv)
            if kind == "packed":
                ct = _as_code_spec(rec["code"])
                c_f, u_f = _f32(ct.centre), _f32(rec["unit"])
                tbl = [_f32((float(q) - c_f) * u_f) for q in range(256)]
                with self._part_view(name, "streams") as pv:
                    for r0 in range(0, nr, step):
                        r1 = min(nr, r0 + step)
                        q_blk = self._decode_packed_u8_rows(pv, r0, r1, nr, kc, ct)
                        w_blk = array.array("f")
                        for lr in range(r1 - r0):
                            sr, off = s_row[r0 + lr], lr * kc
                            w_blk.extend(tbl[qv] * sr for qv in q_blk[off:off + kc])
                        s_out_blk = s_out_all[r0:r1] if s_out_all is not None else None
                        yield unrotate_matrix_f32(w_blk, r1 - r0, kc, s_in, rot_in, s_out_blk, rot_out)
            else:
                tbl = list(_DM128)
                with self._part_view(name, "u8") as pv:
                    for r0 in range(0, nr, step):
                        r1 = min(nr, r0 + step)
                        w_blk = array.array("f")
                        for r in range(r0, r1):
                            sr, off = s_row[r], r * kc
                            w_blk.extend(tbl[qv] * sr for qv in pv[off:off + kc])
                        s_out_blk = s_out_all[r0:r1] if s_out_all is not None else None
                        yield unrotate_matrix_f32(w_blk, r1 - r0, kc, s_in, rot_in, s_out_blk, rot_out)
            return
        rc, d = rec["shape"]
        step = max(1, target_rows)
        if kind == "int8row":
            with self._part_view(name, "u8") as pv, self._part_view(name, "scale") as spv:
                for r0 in range(0, rc, step):
                    r1 = min(rc, r0 + step)
                    scales = struct.unpack_from(f"<{r1 - r0}e", spv, r0 * 2)
                    arr = array.array("f")
                    for lr, sc_raw in enumerate(scales):
                        sr, off = _f32(sc_raw), (r0 + lr) * d
                        arr.extend(sr * _DM128[qv] for qv in pv[off:off + d])
                    yield arr
            return
        ct = _as_code_spec(rec["code"])
        rw = row_words(d, ct)
        with self._part_view(name, "streams") as pv, self._part_view(name, "scale") as spv:
            for r0 in range(0, rc, step):
                r1 = min(rc, r0 + step)
                yield decode_packedrow_f32(pv[r0 * rw * 4:r1 * rw * 4], spv[r0 * 2:r1 * 2], r1 - r0, d, ct, rec["unit"])

    def _decode_orig_f32(self, name: str) -> array.array:
        rec = self.tensors[name]
        if rec["kind"] == "exact":
            with self._part_view(name, "data") as pv:
                if rec["dtype"] == "F32" and sys.byteorder == "little":
                    arr = array.array("f")
                    arr.frombytes(pv)
                    return arr
                return array.array("f", _exact_to_f32(rec["dtype"], pv))
        if rec["kind"] in MATRIX_KINDS:
            _, _, orig = self._decode_matrix(name)
            return orig
        _, _, vals = self.decode_tensor(name)
        return vals if isinstance(vals, array.array) else array.array("f", vals)

    def decode_tensor(self, name: str) -> tuple[list[int] | bytes | bytearray, list[float] | array.array, list[float] | array.array]:
        """Return (stored, rotated_f32, orig_f32) for any tensor in the checkpoint."""
        rec = self.tensors[name]
        kind, shape = rec["kind"], rec["shape"]
        if kind == "exact":
            raw = self.read_part(name, "data")
            vals = _exact_to_f32(rec["dtype"], raw)
            return raw, vals, vals
        if kind == "signs":
            bits = list(self._get_signs(name, "bits", rec["n"]))
            vals = [-1.0 if b else 1.0 for b in bits]
            return bits, vals, vals
        if kind in MATRIX_KINDS:
            return self._decode_matrix(name)
        rc, d = shape
        if kind == "int8row":
            with self._part_view(name, "u8") as pv, self._part_view(name, "scale") as spv:
                raw, scales = pv.tobytes(), struct.unpack(f"<{rc}e", spv)
            arr = array.array("f")
            for r, sc_raw in enumerate(scales):
                sr, off = _f32(sc_raw), r * d
                arr.extend(sr * _DM128[qv] for qv in raw[off:off + d])
            return list(raw), arr, arr
        with self._part_view(name, "streams") as pv, self._part_view(name, "scale") as spv:
            arr = decode_packedrow_f32(pv, spv, rc, d, rec["code"], rec["unit"])
        return [], arr, arr


def plan_fitq_checkpoint(path: str | Path, bw_gbs: float | None = None, *, verify_tensors: bool = False, allow_partial: bool = False) -> dict[str, Any]:
    """Return a structured roofline & inventory summary for a FITQ 2.0 checkpoint."""
    with FitqCheckpoint(path, verify_tensors=verify_tensors, allow_partial=allow_partial) as ck:
        gpu_b = table_b = w_b = w_el = 0
        hist: dict[str, int] = {}
        for name, rec in ck.tensors.items():
            key = rec["code"] if "code" in rec else rec["kind"]
            hist[key] = hist.get(key, 0) + 1
            nb = sum(sz for _, sz in ck._part_locs[name].values())
            table_b, gpu_b = (table_b + nb, gpu_b) if (rec["kind"] in TABLE_KINDS or rec["role"] in ("table", "table_const")) else (table_b, gpu_b + nb)
            if rec["kind"] in ("packed", "plain8", "packedrow", "int8row"):
                w_b, w_el = w_b + nb, w_el + math.prod(rec["shape"])
        drafter = ck.meta.get("drafter")
        return {
            "format": "fitq2", "version": ck.version, "snapshot": ck.snapshot, "weights_sha256": ck.weights_sha256,
            "total_gpu_bytes": gpu_b, "host_table_bytes": table_b, "effective_bpw": round((8.0 * w_b / w_el), 3) if w_el > 0 else 0.0,
            "code_histogram": dict(sorted(hist.items())), "a8_block_size": ck.meta.get("a8_block_size", 128),
            "drafter_target": drafter.get("target") if type(drafter) is dict else None,
            "est_decode_tok_s": round((float(bw_gbs) * 1e9) / gpu_b, 2) if bw_gbs and bw_gbs > 0 and gpu_b > 0 else None,
            "shard_count": len(ck.shards), "tensor_count": len(ck.tensors),
        }


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


_GGUF_NUM_TYPES: dict[str, tuple[int, str, Any]] = {
    "u8": (0, "B", int),
    "i8": (1, "b", int),
    "u16": (2, "H", int),
    "i16": (3, "h", int),
    "u32": (4, "I", int),
    "i32": (5, "i", int),
    "f32": (6, "f", float),
    "bool": (7, "B", lambda x: int(bool(x))),
    "u64": (10, "Q", int),
    "i64": (11, "q", int),
    "f64": (12, "d", float),
}


def _pack_gguf_kv(key: str, val: Any) -> bytes:
    kb = _pack_gguf_str(key)
    try:
        if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], str):
            tag, body = val
            if isinstance(body, Sequence) and not isinstance(body, (str, bytes, bytearray)):
                items = list(body)
                if tag == "str":
                    return kb + struct.pack("<IIQ", 9, 8, len(items)) + b"".join(_pack_gguf_str(str(x)) for x in items)
                spec = _GGUF_NUM_TYPES.get(tag)
                if spec is not None:
                    tcode, fc, cast = spec
                    return kb + struct.pack("<IIQ", 9, tcode, len(items)) + struct.pack(f"<{len(items)}{fc}", *(cast(x) for x in items))
            elif tag == "str":
                return kb + struct.pack("<I", 8) + _pack_gguf_str(str(body))
            else:
                spec = _GGUF_NUM_TYPES.get(tag)
                if spec is not None:
                    tcode, fc, cast = spec
                    return kb + struct.pack(f"<I{fc}", tcode, cast(body))
        elif isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
            items = list(val)
            if items and all(isinstance(x, bool) for x in items):
                return kb + struct.pack("<IIQ", 9, 7, len(items)) + struct.pack(f"<{len(items)}B", *(int(x) for x in items))
            if items and all(isinstance(x, str) for x in items):
                return kb + struct.pack("<IIQ", 9, 8, len(items)) + b"".join(_pack_gguf_str(x) for x in items)
        elif isinstance(val, bool):
            return kb + struct.pack("<IB", 7, int(val))
        elif isinstance(val, str):
            return kb + struct.pack("<I", 8) + _pack_gguf_str(val)
        elif isinstance(val, int):
            if 0 <= val <= 0xFFFFFFFF:
                return kb + struct.pack("<II", 4, val)
            if -0x80000000 <= val < 0:
                return kb + struct.pack("<Ii", 5, val)
            if val < 0:
                return kb + struct.pack("<Iq", 11, val)
            return kb + struct.pack("<IQ", 10, val)
        elif isinstance(val, float):
            return kb + struct.pack("<If", 6, val)
    except (struct.error, ValueError, TypeError, OverflowError) as exc:
        raise FitqFormatError(f"invalid GGUF KV {key!r}: {exc}") from exc
    raise FitqFormatError(f"unsupported GGUF KV value for {key!r}")


def _encode_q8_0(vals: Sequence[float]) -> bytes:
    n_blk = len(vals) // 32
    out = bytearray(n_blk * 34)
    for bi in range(n_blk):
        blk = vals[bi * 32:bi * 32 + 32]
        if not math.isfinite(sum(blk)) and not all(map(math.isfinite, blk)):
            raise FitqFormatError("non-finite value in Q8_0 encoding block")
        d_f16 = _F16_ST.unpack(_F16_ST.pack(_f16_clamp(max(map(abs, blk)) / 127.0)))[0]
        inv = (1.0 / d_f16) if d_f16 != 0.0 else 0.0
        _Q8_BLK(out, bi * 34, d_f16, *(max(-127, min(127, round(x * inv))) for x in blk))
    return bytes(out)


def convert_fitq_to_gguf(
    fitq_path: str | Path,
    out_gguf_path: str | Path,
    *,
    mode: str = "native",
    out_dtype: str = "f16",
    verify_tensors: bool = True,
    extra_kv: Sequence[tuple[str, str | int | float | bool | tuple[str, Sequence[Any]]]] | None = None,
) -> dict[str, Any]:
    """Transcode a complete, verified FITQ 2.0 checkpoint into a valid GGUF v3 file."""
    if mode not in ("native", "f16"):
        raise FitqFormatError(f"unsupported mode {mode!r}")
    if out_dtype not in ("f16", "q8_0"):
        raise FitqFormatError(f"unsupported out_dtype {out_dtype!r}")
    with FitqCheckpoint(fitq_path, verify_tensors=verify_tensors, allow_partial=False, allow_trim=False) as ck:
        mmeta = ck.meta.get("model") if type(ck.meta.get("model")) is dict else {}
        kvs: list[tuple[str, Any]] = [
            ("general.architecture", str(mmeta.get("model_type", "fitq"))),
            ("fitq.snapshot", ck.snapshot),
            ("fitq.weights_sha256", ck.weights_sha256),
            ("fitq.converter", "sandrune.fitq_bridge"),
        ]
        if mode == "native":
            kvs.append(("fitq.format", "native_v1"))
        if extra_kv:
            kvs.extend(extra_kv)
        # Each entry: (gguf_name, gguf_dims, g_type, offset, raw_len, pad, emit_spec)
        entries: list[tuple[str, list[int], int, int, int, int, tuple[str, Any]]] = []
        offset = 0

        def _add_entry(gname: str, dims: list[int], g_type: int, raw_len: int, emit_spec: tuple[str, Any]) -> None:
            nonlocal offset
            pad = (GGUF_ALIGN - (raw_len % GGUF_ALIGN)) % GGUF_ALIGN
            entries.append((gname, dims, g_type, offset, raw_len, pad, emit_spec))
            offset += raw_len + pad

        raw_a8 = ck.meta.get("a8_block_size", 128)
        a8_bsz_default = 0 if raw_a8 is None else int(raw_a8)
        for name in sorted(ck.tensors):
            rec = ck.tensors[name]
            kind = rec["kind"]
            if kind == "signs":
                continue
            shape = rec["shape"]
            n_el = math.prod(shape)
            if mode == "native" and kind in MATRIX_KINDS:
                nr, kc = shape
                if nr % 16 != 0 or kc % 16 != 0:
                    raise FitqFormatError(f"native FITQ 2.0 matrix {name!r} shape {shape} not divisible by 16")
                rot_in = int(rec["rot_in"])
                rot_out = int(rec["rot_out"])
                if kind == "packed":
                    cname = rec["code"]
                    if cname not in _FITQ2_CODE_NAMES:
                        raise FitqFormatError(f"unknown FITQ 2.0 code {cname!r} on {name!r}")
                    code_idx = _FITQ2_CODE_NAMES.index(cname)
                    ct = _as_code_spec(cname)
                    unit_i32 = struct.unpack("<i", struct.pack("<f", _f32(rec["unit"])))[0]
                    s_len = (kc // 16) * (nr // 16) * ct.W * 4
                    _add_entry(f"{name}.fq2_s", [ct.W, nr // 16, kc // 16], GGML_TYPE_I32, s_len, ("raw_part", (name, "streams")))
                else:
                    code_idx = -1
                    unit_i32 = 0
                    _add_entry(f"{name}.fq2_s", [kc, nr], GGML_TYPE_I8, nr * kc, ("u8_xor80", (name, "u8")))
                _add_entry(f"{name}.fq2_r", [nr], GGML_TYPE_F32, 4 * nr, ("raw_part", (name, "s_row")))
                meta_blob = struct.pack("<8i", code_idx, kc, nr, 1, rot_in, rot_out, a8_bsz_default, unit_i32)
                _add_entry(f"{name}.fq2_m", [8], GGML_TYPE_I32, len(meta_blob), ("bytes", meta_blob))
                sign_in_name = rec.get("sign_in")
                if rot_in > 1 and not sign_in_name:
                    raise FitqFormatError(f"native FITQ 2.0 matrix {name!r} missing sign_in for rot_in={rot_in}")
                if sign_in_name:
                    nw_in = (kc + 31) // 32
                    _add_entry(f"{name}.fq2_si", [nw_in], GGML_TYPE_I32, 4 * nw_in, ("raw_part", (sign_in_name, "bits")))
                if rot_out > 1:
                    nw_out = (nr + 31) // 32
                    _add_entry(f"{name}.fq2_so", [nw_out], GGML_TYPE_I32, 4 * nw_out, ("raw_part", (name, "out_signs")))
                continue
            if mode == "native" and kind == "exact":
                dt = rec["dtype"]
                if dt == "F16":
                    _add_entry(name, list(reversed(shape)), GGML_TYPE_F16, 2 * n_el, ("raw_part", (name, "data")))
                elif dt == "BF16":
                    _add_entry(name, list(reversed(shape)), GGML_TYPE_BF16, 2 * n_el, ("raw_part", (name, "data")))
                elif dt == "F32":
                    _add_entry(name, list(reversed(shape)), GGML_TYPE_F32, 4 * n_el, ("raw_part", (name, "data")))
                else:
                    _add_entry(name, list(reversed(shape)), GGML_TYPE_F32, 4 * n_el, ("orig_f32", name))
                continue
            if mode == "native" and kind in TABLE_KINDS:
                if len(shape) == 2 and (shape[1] % 32) == 0:
                    _add_entry(name, list(reversed(shape)), GGML_TYPE_Q8_0, (n_el // 32) * 34, ("orig_f32", name))
                else:
                    _add_entry(name, list(reversed(shape)), GGML_TYPE_F16, 2 * n_el, ("orig_f32", name))
                continue
            if kind == "exact" or len(shape) != 2:
                g_type, raw_len = GGML_TYPE_F32, 4 * n_el
            elif out_dtype == "q8_0" and (shape[1] % 32) == 0:
                g_type, raw_len = GGML_TYPE_Q8_0, (n_el // 32) * 34
            else:
                g_type, raw_len = GGML_TYPE_F16, 2 * n_el
            _add_entry(name, list(reversed(shape)), g_type, raw_len, ("orig_f32", name))
        hdr = bytearray(GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(entries), len(kvs)))
        for k, v in kvs:
            hdr.extend(_pack_gguf_kv(k, v))
        for gname, dims, g_type, off, _, _, _ in entries:
            hdr.extend(_pack_gguf_str(gname) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", g_type, off))
        hdr.extend(b"\x00" * ((GGUF_ALIGN - (len(hdr) % GGUF_ALIGN)) % GGUF_ALIGN))
        out_p = Path(out_gguf_path)
        tmp_p = out_p.with_name(f"{out_p.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        w_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        w_fd = os.open(os.fspath(tmp_p), w_flags, 0o600)
        try:
            try:
                fh = os.fdopen(w_fd, "wb")
                w_fd = -1
            finally:
                if w_fd >= 0:
                    os.close(w_fd)
            with fh:
                fh.write(hdr)
                for gname, _, g_type, _, raw_len, pad, (ekind, earg) in entries:
                    written = 0
                    if ekind == "bytes":
                        fh.write(earg)
                        written = len(earg)
                    elif ekind == "raw_part":
                        tname, pname = earg
                        with ck._part_view(tname, pname) as pv:
                            fh.write(pv)
                            written = len(pv)
                    elif ekind == "u8_xor80":
                        tname, pname = earg
                        with ck._part_view(tname, pname) as pv:
                            chunk_sz = 1 << 20
                            for off_b in range(0, len(pv), chunk_sz):
                                with pv[off_b:off_b + chunk_sz] as sl:
                                    blob = bytes(b ^ 0x80 for b in sl)
                                fh.write(blob)
                                written += len(blob)
                    else:
                        for block in ck._iter_orig_f32_blocks(earg):
                            if g_type == GGML_TYPE_F32:
                                blob = block.tobytes()
                                fh.write(blob)
                                written += len(blob)
                            elif g_type == GGML_TYPE_Q8_0:
                                blob = _encode_q8_0(block)
                                fh.write(blob)
                                written += len(blob)
                            else:
                                n_blk = len(block)
                                for off_e in range(0, n_blk, 4096):
                                    chunk = block[off_e:off_e + 4096]
                                    blob = struct.pack(f"<{len(chunk)}e", *map(_f16_clamp, chunk))
                                    fh.write(blob)
                                    written += len(blob)
                    if written != raw_len:
                        raise FitqFormatError(f"GGUF tensor {gname!r} byte count {written} != {raw_len}")
                    if pad:
                        fh.write(b"\x00" * pad)
            os.replace(tmp_p, out_p)
        except Exception:
            if tmp_p.exists():
                tmp_p.unlink()
            raise
        return {"out_path": str(out_p), "bytes": len(hdr) + offset, "tensor_count": len(entries), "mode": mode, "out_dtype": out_dtype, "weights_sha256": ck.weights_sha256, "gguf_version": GGUF_VERSION, "alignment": GGUF_ALIGN}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FITQ 2.0 Container v2 stdlib bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cname in ("verify", "inspect", "plan"):
        p = sub.add_parser(cname)
        p.add_argument("path")
        p.add_argument("--json", action="store_true")
        p.add_argument("--no-verify-tensors", action="store_true")
        p.add_argument("--allow-partial", action="store_true")
        if cname == "plan":
            p.add_argument("--bw-gbs", type=float, default=None)
    p_conv = sub.add_parser("to-gguf")
    p_conv.add_argument("path")
    p_conv.add_argument("out")
    p_conv.add_argument("--mode", choices=("native", "f16"), default="native")
    p_conv.add_argument("--out-dtype", choices=("f16", "q8_0"), default="f16")
    p_conv.add_argument("--json", action="store_true")
    p_conv.add_argument("--no-verify-tensors", action="store_true")
    args = ap.parse_args(argv)
    vt = not args.no_verify_tensors
    try:
        if args.cmd == "verify":
            ck = FitqCheckpoint(args.path, verify_tensors=vt, allow_partial=args.allow_partial)
            res: dict[str, Any] = {"ok": True, "snapshot": ck.snapshot, "weights_sha256": ck.weights_sha256, "tensors": len(ck.tensors), "shards": len(ck.shards)}
        elif args.cmd == "inspect":
            ck = FitqCheckpoint(args.path, verify_tensors=vt, allow_partial=args.allow_partial)
            res = {"snapshot": ck.snapshot, "weights_sha256": ck.weights_sha256, "meta_names": ck.meta["names"], "tensors": {k: {"kind": v["kind"], "shape": v["shape"], "code": v.get("code")} for k, v in sorted(ck.tensors.items())}}
        elif args.cmd == "plan":
            res = plan_fitq_checkpoint(args.path, bw_gbs=args.bw_gbs, verify_tensors=vt, allow_partial=args.allow_partial)
        else:
            res = convert_fitq_to_gguf(args.path, args.out, mode=args.mode, out_dtype=args.out_dtype, verify_tensors=vt)
    except (FitqFormatError, ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}) if args.json else f"ERROR: {exc}", file=sys.stdout if args.json else sys.stderr)
        return 2
    print(json.dumps(res, indent=2, sort_keys=True) if args.json else json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
