#!/usr/bin/env python3
"""NeuralSplice and OECP-1.0 interoperability module for SandRunes.

Implements pure-stdlib support for:
- OECP-1.0 constants, status codes (0..11), errors, and tokenizer fingerprinting
- Header-only GGUF metadata extraction for OECP-1 L0 discovery
- Native-draft zero-double-speculation delegation advertisements
- XKV1 Level 2 canonical KV + recurrent/MLA/loop/index wire codec
- OCXL (cxl_shm) 0600 POSIX mmap non-coherent shared-memory region
- Built-in oecp-verify conformance runner (T0.1-T0.4) and endpoint discovery

Pure Python 3 standard library -- zero third-party dependencies.
"""

from __future__ import annotations

import argparse
import array
import contextlib
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import http.client
import json
import math
import mmap
import os
from pathlib import Path
import platform
import re
import socket
import stat
import struct
import sys
import threading
import time
from typing import Any
import urllib.parse
import zlib

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

OECP_VERSION = "1.0"
OECP_ABI_VERSION = 1
NEURALSPLICE_DEFAULT_PORT = 18092
_XKV_MAX_TOTAL_BYTES = 512 * 1024 * 1024
_XKV_MAX_FRAMES = 262_144
_XKV_MAX_LAYERS = 4096
_XKV_MAX_TOKENS = 16_777_216
_HTTP_MAX_BYTES = 16 * 1024 * 1024
_FABRIC_LOCKS_GUARD = threading.Lock()
_FABRIC_LOCKS: dict[tuple[int, int], threading.Lock] = {}
OECP_RECEIPT_SCHEMA = "oecp-conformance-v1"
OECP_VOCAB_PROBE_V1 = "oecp tokenizer probe 0123456789 \u0391\u03b8\u03ae\u03bd\u03b1 \u6771\u4eac \U0001f680\n\t"

UDS_MAGIC = 0x5043454F
UDS_HEADER_SIZE = 24
UDS_MAX_PAYLOAD = 65536
_UDS_HDR_STRUCT = struct.Struct("<IHHQII")

XKV_MAGIC = b"XKV1"
XKV_TYPE_DESCRIPTOR = 1
XKV_TYPE_TOKENS = 2
XKV_TYPE_CHUNK = 3
XKV_TYPE_END = 4
XKV_TYPE_STATE = 5
XKV_PRE_DESC_MAX_BYTES = 1024 * 1024
XKV_MAX_FRAME_BYTES = 256 * 1024 * 1024
_XKV_HDR_STRUCT = struct.Struct("<4sBBHIIQ")
_XKV_CHUNK_HDR = struct.Struct("<IBBHII")
_XKV_STATE_HDR = struct.Struct("<II")

CXL_MAGIC = b"OCXL"
CXL_VERSION = 1
CXL_CACHE_LINE = 64
CXL_DIR_OFFSET = 256
CXL_SLOT_BYTES = 64
CXL_DEFAULT_SLOTS = 32
CXL_PAGE_BYTES = 4096
CXL_SHM_MODE = 0o600
CXL_MAX_SLOTS_LIMIT = 4096
CXL_SLOT_VALID = 1 << 0
CXL_SLOT_SEALED = 1 << 1
_HDR0_STRUCT = struct.Struct("<4sIIIQQQQI")
_HDR1_STRUCT = struct.Struct("<QQQQQ")
_HDR2_STRUCT = struct.Struct("<QQQ")
_SLOT_STRUCT = struct.Struct("<QQQQQIIIIII")
_OFF_HDR1 = 64
_OFF_HDR2 = 128
_HDR_CRC_COVER = 48
_SLOT_CRC_COVER = 56
_UMASK_LOCK = threading.Lock()

_GGUF_MAX_STRING = 16 * 1024 * 1024
_GGUF_MAX_KV = 65536
_GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_FMTS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_GGUF_HDR_FROM = struct.Struct("<IQQ").unpack_from
_GGUF_ARR_FROM = struct.Struct("<IQ").unpack_from
_U32_FROM = struct.Struct("<I").unpack_from
_U64_FROM = struct.Struct("<Q").unpack_from
_GGUF_VAL_FROM = {t: struct.Struct(fmt).unpack_from for t, fmt in _GGUF_FMTS.items()}
_CXL_ZERO_CHUNK = memoryview(b"\x00" * (1024 * 1024))
_GGUF_STRING = 8
_GGUF_ARRAY = 9

_ARCH_TOPOLOGY = {
    "llama": "dense_kv",
    "qwen2": "dense_kv",
    "qwen3": "dense_kv",
    "qwen3moe": "dense_kv",
    "gemma3": "dense_kv",
    "glm4": "dense_kv",
    "glm4moe": "dense_kv",
    "minicpm5_moe": "dense_kv",
    "qwen3next": "hybrid_gdn",
    "qwen3_5": "hybrid_gdn",
    "qwen3_5moe": "hybrid_gdn",
    "qwen35": "hybrid_gdn",
    "qwen35moe": "hybrid_gdn",
    "qwen3_8": "hybrid_gdn",
    "qwen38": "hybrid_gdn",
    "qwen4exp": "hybrid_gdn",
    "qwen4": "hybrid_gdn",
    "deepseek2": "mla_latent",
    "deepseek3": "mla_latent",
    "deepseek4": "mla_latent",
    "kimi_linear": "hybrid_gdn",
    "lfm2": "hybrid_gdn",
    "lfm2moe": "hybrid_gdn",
    "lfm3": "hybrid_gdn",
    "lfm3moe": "hybrid_gdn",
    "dory2": "hybrid_gdn",
    "nemochonk": "hybrid_gdn",
    "mamba": "ssm_mamba",
    "falcon_h1": "hybrid_gdn",
}


class OecpStatus(IntEnum):
    OECP_OK = 0
    OECP_ERR_UNSUPPORTED = 1
    OECP_ERR_INVALID_ARG = 2
    OECP_ERR_VOCAB_MISMATCH = 3
    OECP_ERR_EXACTNESS_LIMIT = 4
    OECP_ERR_ROLLBACK_RANGE = 5
    OECP_ERR_STATE_FORMAT = 6
    OECP_ERR_INTEGRITY = 7
    OECP_ERR_CARRIER_MISMATCH = 8
    OECP_ERR_CAPACITY = 9
    OECP_ERR_BUSY = 10
    OECP_ERR_INTERNAL = 11


STATUS_HTTP_CODES: dict[OecpStatus, int] = {
    OecpStatus.OECP_OK: 200,
    OecpStatus.OECP_ERR_UNSUPPORTED: 501,
    OecpStatus.OECP_ERR_INVALID_ARG: 400,
    OecpStatus.OECP_ERR_VOCAB_MISMATCH: 422,
    OecpStatus.OECP_ERR_EXACTNESS_LIMIT: 422,
    OecpStatus.OECP_ERR_ROLLBACK_RANGE: 409,
    OecpStatus.OECP_ERR_STATE_FORMAT: 422,
    OecpStatus.OECP_ERR_INTEGRITY: 400,
    OecpStatus.OECP_ERR_CARRIER_MISMATCH: 422,
    OecpStatus.OECP_ERR_CAPACITY: 503,
    OecpStatus.OECP_ERR_BUSY: 503,
    OecpStatus.OECP_ERR_INTERNAL: 503,
}


class OecpError(Exception):
    """Structured error carrying a canonical OECP-1 status code."""

    def __init__(self, code: int | OecpStatus, message: str = "", *, http_status: int | None = None) -> None:
        self.code = OecpStatus(int(code))
        if self.code == OecpStatus.OECP_OK:
            raise ValueError("OecpError cannot use OECP_OK")
        self.name = self.code.name
        self.message = message or self.name
        self.http_status = STATUS_HTTP_CODES[self.code] if http_status is None else int(http_status)
        super().__init__(f"{self.name} ({int(self.code)}): {self.message}")

    def to_dict(self) -> dict[str, Any]:
        return {"error": {"code": int(self.code), "name": self.name, "message": self.message}}


def error_payload(code: int | OecpStatus, message: str, name: str | None = None) -> dict[str, Any]:
    """Return canonical OECP-1 JSON error dict matching SPEC.md section 2."""
    status = OecpStatus(int(code))
    if name is not None and name != status.name:
        raise ValueError(f"OECP error name {name!r} disagrees with {status.name}")
    return {"error": {"code": int(status), "name": status.name, "message": str(message)}}


def compute_vocab_fingerprint(
    vocab_size: int,
    eos_token_ids: list[int] | tuple[int, ...],
    probe_token_ids: list[int] | tuple[int, ...],
) -> str:
    """Compute OECP-1.0 canonical SHA-256 64-bit little-endian tokenizer fingerprint."""
    eos_sorted = sorted(int(e) for e in eos_token_ids)
    probe = [int(t) for t in probe_token_ids]
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    buf = bytearray()
    buf += struct.pack("<II", int(vocab_size), len(eos_sorted))
    if eos_sorted:
        buf += struct.pack(f"<{len(eos_sorted)}I", *eos_sorted)
    buf += struct.pack("<I", len(probe))
    if probe:
        buf += struct.pack(f"<{len(probe)}I", *probe)
    digest_u64 = int.from_bytes(hashlib.sha256(buf).digest()[:8], "little")
    return f"0x{digest_u64:016x}"


def build_native_draft_advertisement(
    spec_mechanisms: list[str] | tuple[str, ...],
    draft_sources: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Build native-draft markers matching NeuralSplice composer/native_draft.py."""
    mechs = list(dict.fromkeys(str(m).strip() for m in spec_mechanisms if str(m).strip()))
    sources = list(dict.fromkeys(str(s).strip() for s in draft_sources if str(s).strip()))
    return {
        "native_speculation": bool(mechs),
        "spec_mechanisms": mechs,
        "draft_sources": sources,
    }


def _align_up(value: int, align: int) -> int:
    return (value + (align - 1)) & ~(align - 1)


def is_cxl_shm_available() -> bool:
    return os.name == "posix" and fcntl is not None


def encode_uds_header(opcode: int, req_id: int, status_or_flags: int, payload_len: int) -> bytes:
    if payload_len < 0 or payload_len > UDS_MAX_PAYLOAD:
        raise OecpError(OecpStatus.OECP_ERR_CAPACITY, f"UDS payload {payload_len} exceeds {UDS_MAX_PAYLOAD}")
    return _UDS_HDR_STRUCT.pack(UDS_MAGIC, OECP_ABI_VERSION, opcode, req_id, status_or_flags, payload_len)


def decode_uds_header(raw: bytes, max_payload: int = UDS_MAX_PAYLOAD) -> tuple[int, int, int, int]:
    if len(raw) != UDS_HEADER_SIZE:
        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "invalid UDS header length")
    magic, version, opcode, req_id, status_or_flags, payload_len = _UDS_HDR_STRUCT.unpack(raw)
    if magic != UDS_MAGIC:
        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"bad UDS magic 0x{magic:08x}")
    if version != OECP_ABI_VERSION:
        raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, f"unsupported UDS version {version}")
    if payload_len > max_payload:
        raise OecpError(OecpStatus.OECP_ERR_CAPACITY, f"UDS payload {payload_len} exceeds {max_payload}")
    return opcode, req_id, status_or_flags, payload_len


def _mm_skip_str_arr(mm: mmap.mmap, pos: int, count: int, file_size: int) -> int:
    if count * 8 > file_size - pos:
        raise ValueError("GGUF string array exceeds file size")
    u64, max_s = _U64_FROM, _GGUF_MAX_STRING
    for _ in range(count):
        if file_size - pos < 8:
            raise ValueError("truncated GGUF header")
        n = u64(mm, pos)[0]
        pos += 8
        if n > max_s or n > file_size - pos:
            raise ValueError("GGUF string exceeds limit")
        pos += n
    return pos


def gguf_oecp_facts(model_path: str | Path) -> dict[str, Any]:
    """Read OECP-1 L0 header facts from a GGUF file without reading tensors or token strings."""
    p = Path(model_path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(p), flags)
    except OSError as exc:
        raise ValueError(f"refusing non-regular or symlink GGUF path: {p}") from exc
    mm: mmap.mmap | None = None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing non-regular or symlink GGUF path: {p}")
        file_size = st.st_size
        if file_size < 24:
            raise ValueError("truncated GGUF header")
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)
    meta: dict[str, Any] = {}
    vocab_size: int | None = None
    u64, u32, arr_from, val_from = _U64_FROM, _U32_FROM, _GGUF_ARR_FROM, _GGUF_VAL_FROM
    try:
        if mm[0:4] != b"GGUF":
            raise ValueError(f"{p}: not a GGUF file")
        _ver, _tc, kv_count = _GGUF_HDR_FROM(mm, 4)
        if kv_count > _GGUF_MAX_KV:
            raise ValueError(f"{p}: kv_count {kv_count} exceeds limit")
        pos = 24
        for _ in range(kv_count):
            if file_size - pos < 8:
                raise ValueError("truncated GGUF header")
            klen = u64(mm, pos)[0]
            pos += 8
            if klen > _GGUF_MAX_STRING or klen > file_size - pos:
                raise ValueError("GGUF string exceeds limit")
            key = mm[pos:pos + klen].decode("utf-8", "replace")
            pos += klen
            if file_size - pos < 4:
                raise ValueError("truncated GGUF header")
            vtype = u32(mm, pos)[0]
            pos += 4
            if vtype == _GGUF_ARRAY:
                if file_size - pos < 12:
                    raise ValueError("truncated GGUF header")
                etype, count = arr_from(mm, pos)
                pos += 12
                if etype == _GGUF_STRING:
                    if key == "tokenizer.ggml.tokens":
                        if count * 8 > file_size - pos:
                            raise ValueError("GGUF tokens string array exceeds file size")
                        vocab_size = int(count)
                    pos = _mm_skip_str_arr(mm, pos, count, file_size)
                else:
                    elem_bytes = _GGUF_SIZES.get(etype)
                    if elem_bytes is None:
                        raise ValueError(f"unsupported GGUF array type {etype}")
                    if count * elem_bytes > file_size - pos:
                        raise ValueError("GGUF array exceeds file size")
                    pos += elem_bytes * count
                continue
            want = key in (
                "general.architecture",
                "general.name",
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.padding_token_id",
            ) or key.endswith((
                ".block_count",
                ".attention.sliding_window",
                ".attention.sliding_window_pattern",
            ))
            if vtype == _GGUF_STRING:
                if file_size - pos < 8:
                    raise ValueError("truncated GGUF header")
                slen = u64(mm, pos)[0]
                pos += 8
                if slen > _GGUF_MAX_STRING or slen > file_size - pos:
                    raise ValueError("GGUF string exceeds limit")
                if want:
                    meta[key] = mm[pos:pos + slen].decode("utf-8", "replace")
                pos += slen
            elif vtype in _GGUF_SIZES:
                sz = _GGUF_SIZES[vtype]
                if file_size - pos < sz:
                    raise ValueError("truncated GGUF header")
                if want:
                    meta[key] = val_from[vtype](mm, pos)[0]
                pos += sz
            else:
                raise ValueError(f"unsupported GGUF value type {vtype}")
    finally:
        mm.close()
    facts: dict[str, Any] = {}
    arch = meta.get("general.architecture")
    if isinstance(arch, str) and arch:
        facts["architecture"] = arch
        facts["topology_kind"] = _ARCH_TOPOLOGY.get(arch, "unknown")
        for suffix, out_key in (
            (".block_count", "n_layer"),
            (".attention.sliding_window", "sliding_window"),
            (".attention.sliding_window_pattern", "sliding_window_pattern"),
        ):
            val = meta.get(f"{arch}{suffix}")
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                facts[out_key] = val
    if isinstance(meta.get("general.name"), str):
        facts["general_name"] = meta["general.name"]
    if vocab_size is not None and vocab_size > 0:
        facts["vocab_size"] = vocab_size
    eos = meta.get("tokenizer.ggml.eos_token_id")
    if isinstance(eos, int) and not isinstance(eos, bool) and eos >= 0:
        facts["eos_token_ids"] = [eos]
    return facts


def is_oecp_path(path: str) -> bool:
    return (
        path == "/.well-known/oecp"
        or path.startswith("/.well-known/oecp/")
        or path == "/v1/oecp"
        or path.startswith("/v1/oecp/")
    )


def _resolve_sandrune_version(default: str = "0.10.3") -> str:
    """Resolve SandRunes' canonical version from PKGBUILD or pyproject.toml."""
    here = Path(__file__).resolve().parent
    pkgbuild = here / "omarchy" / "PKGBUILD"
    try:
        m = re.search(r"^pkgver=([0-9]+\.[0-9]+\.[0-9]+)", pkgbuild.read_text(encoding="utf-8"), re.M)
        if m:
            return m.group(1)
    except OSError:
        pass
    pyproject = here.parents[1] / "packaging" / "pypi" / "pyproject.toml"
    try:
        m = re.search(r'^version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"', pyproject.read_text(encoding="utf-8"), re.M)
        if m:
            return m.group(1)
    except OSError:
        pass
    return default


def build_router_oecp_capabilities(
    base_url: str,
    model_ids: list[str],
    *,
    engine_name: str = "sandrune-router",
    version: str | None = None,
    serving_online: bool = False,
) -> dict[str, Any]:
    """Build honest OECP-1.0 L0 capabilities document for SandRunes mesh_router."""
    resolved_version = _resolve_sandrune_version() if version is None else version
    models_out: list[dict[str, Any]] = []
    for mid in model_ids:
        models_out.append({
            "model_id": str(mid),
            "architecture": "unknown",
            "tokenizer": {"vocab_fingerprint": None, "probe_version": 1},
            "state_topology": {
                "kind": "unknown",
                "kv_layers": [],
                "recurrent_layers": [],
                "mla_layers": [],
                "kv_dtype": "undeclared",
                "rope_style": "undeclared",
                "rope_theta": None,
                "dim_order": "undeclared",
                "hadamard_k": 0,
                "hadamard_v": 0,
            },
            "exactness": {
                "reference_mode": True,
                "greedy_batched_exact_max_width": 1,
                "rollback_exact": False,
                "rollback_strategy": "undeclared",
                "rollback_max_depth": 0,
                "kv_import_exact": False,
                "concurrency_exact": False,
                "calibration": "router_l0_passthrough",
            },
            "features": {
                "prefill": "supported" if serving_online else "absent",
                "verify_batch": "absent",
                "verify_sampled": "absent",
                "verify_prefix_early_stop": "absent",
                "commit_rewind": "absent",
                "checkpoint": "absent",
                "draft": "absent",
                "managed_round": "absent",
                "native_drafters": [],
                "step_metrics_tap": "absent",
                "state_export": "absent",
                "state_import": "absent",
                "prefix_hash_dedup": "absent",
                "layer_span": "absent",
                "sublayer_parts": [],
                "tap_layers": "absent",
                "carrier_layout": "none",
            },
        })
    return {
        "oecp_version": OECP_VERSION,
        "engine": {"name": engine_name, "version": resolved_version, "build_id": f"sandrune-router-{resolved_version}"},
        "supported_levels": [0],
        "transports": {
            "http": {"base_url": base_url.rstrip("/")},
            "uds_bin": {"supported": False, "version": 0, "max_payload_bytes": UDS_MAX_PAYLOAD, "mode": "0600"},
            "shm_spsc": {"supported": False, "version": 0},
            "bulk_state": ["cxl_shm"] if is_cxl_shm_available() else [],
        },
        "hardware": {"accelerator_kind": "mesh", "device_name": platform.machine()},
        "models": models_out,
    }


def build_router_oecp_stats(
    *,
    requests_total: int,
    prefill_tokens_total: int,
    decode_tokens_total: int,
    prefix_tokens_reused: int = 0,
) -> dict[str, Any]:
    """Build honest OECP-1.0 /v1/oecp/stats payload from live router counters."""
    return {
        "oecp_version": OECP_VERSION,
        "mode": "router",
        "spec_decode_active": False,
        "requests_total": int(max(0, requests_total)),
        "prefill_tokens_total": int(max(0, prefill_tokens_total)),
        "decode_tokens_total": int(max(0, decode_tokens_total)),
        "spec": {
            "rounds": 0,
            "offered": 0,
            "accepted": 0,
            "verify_rows": 0,
            "draft_us_total": 0,
            "verify_us_total": 0,
            "commit_us_total": 0,
        },
        "cache": {
            "prefix_hits": 0,
            "prefix_tokens_reused": int(max(0, prefix_tokens_reused)),
            "state_exports": 0,
            "state_imports": 0,
        },
    }


def _append_xkv_frame(out: bytearray, ftype: int, seq: int, prefix: bytes, body: bytes | bytearray | memoryview = b"") -> None:
    crc = (zlib.crc32(body, zlib.crc32(prefix)) if body else zlib.crc32(prefix)) & 0xFFFFFFFF
    out += _XKV_HDR_STRUCT.pack(XKV_MAGIC, ftype, 0, 0, seq, crc, len(prefix) + len(body))
    if prefix:
        out += prefix
    if body:
        out += body


def _expected_chunk_range(desc: dict[str, Any], layer: int) -> tuple[int, int]:
    n_tokens = int(desc["n_tokens"])
    loop = desc.get("loop")
    if isinstance(loop, dict):
        start = int(loop["start"])
        end = int(loop["end"])
        window = int(loop["window"])
        span = end - start
        if layer >= end and span > 0 and window > 0 and window <= n_tokens:
            return n_tokens - window, n_tokens
    tail = int(desc.get("tail_offset_tokens", 0) or 0)
    return tail, n_tokens


def _validate_xkv_descriptor(desc: Any) -> None:
    if not isinstance(desc, dict):
        raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "XKV1 descriptor must be an object")
    for req in ("version", "model_id", "n_layer", "n_head_kv", "head_dim", "head_dim_v", "n_tokens"):
        if req not in desc:
            raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, f"XKV1 descriptor missing {req}")
    if type(desc["version"]) is not int or desc["version"] != 1:
        raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, f"unsupported XKV1 version {desc['version']!r}")
    for dim_key in ("n_layer", "n_head_kv", "head_dim", "head_dim_v", "n_tokens"):
        if type(desc[dim_key]) is not int or desc[dim_key] < 0:
            raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, f"invalid XKV1 descriptor {dim_key}")
    if desc["n_layer"] > _XKV_MAX_LAYERS or desc["n_tokens"] > _XKV_MAX_TOKENS:
        raise OecpError(OecpStatus.OECP_ERR_CAPACITY, "XKV1 descriptor dimensions exceed safety limits")
    raw_tail = desc.get("tail_offset_tokens", 0)
    if raw_tail is None:
        tail = 0
    elif type(raw_tail) is int:
        tail = raw_tail
    else:
        raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "invalid XKV1 tail_offset_tokens")
    if tail < 0 or tail > desc["n_tokens"]:
        raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "invalid XKV1 tail_offset_tokens")
    loop = desc.get("loop")
    if loop is not None:
        if not isinstance(loop, dict) or tail > 0:
            raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "XKV1 looped cache refuses prefix tail handoff")
        for lk in ("start", "end", "count", "window"):
            if lk not in loop or type(loop[lk]) is not int or loop[lk] < 0:
                raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, f"invalid XKV1 loop.{lk}")
    idx = desc.get("index")
    if idx is not None:
        if not isinstance(idx, dict) or not isinstance(idx.get("layers"), list):
            raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "invalid XKV1 index descriptor")
        if any(type(x) is not int or x < 0 for x in idx["layers"]):
            raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "invalid XKV1 index layer id")
    state_layers = desc.get("state_layers")
    if state_layers is not None:
        if not isinstance(state_layers, list) or any(type(x) is not int or x < 0 for x in state_layers):
            raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "invalid XKV1 state_layers")
    if "rope_theta" in desc and desc["rope_theta"] is not None:
        rt = desc["rope_theta"]
        if isinstance(rt, bool) or not isinstance(rt, (int, float)):
            raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "XKV1 rope_theta must be a finite number or null")
        try:
            rt_f = float(rt)
        except (TypeError, ValueError, OverflowError) as exc:
            raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "XKV1 rope_theta must be a finite number or null") from exc
        if not math.isfinite(rt_f):
            raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "XKV1 rope_theta must be a finite number or null")


def _check_tiling(label: str, intervals: list[tuple[int, int]], start: int, end: int) -> None:
    if start == end:
        if intervals:
            raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"XKV1 unexpected chunks for empty tail {label}")
        return
    ordered = sorted(intervals)
    cur = start
    for lo, hi in ordered:
        if lo != cur or hi <= lo or hi > end:
            raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"XKV1 tiling gap/overlap on {label}: got ({lo},{hi}) expected {cur}..{end}")
        cur = hi
    if cur != end:
        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"XKV1 incomplete tiling on {label}: stopped at {cur}, expected {end}")


def encode_xkv1_stream(
    descriptor: dict[str, Any],
    chunks: list[tuple[int, int, int, int, bytes]],
    *,
    tokens: list[int] | None = None,
    states: list[tuple[int, int, bytes]] = (),
) -> bytes:
    """Encode an XKV1 Level 2 stream with canonical JSON descriptor and IEEE CRC-32."""
    _validate_xkv_descriptor(descriptor)
    out = bytearray()
    seq = 0
    desc_bytes = json.dumps(descriptor, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    _append_xkv_frame(out, XKV_TYPE_DESCRIPTOR, seq, desc_bytes)
    seq += 1
    if tokens is not None:
        if len(tokens) != int(descriptor["n_tokens"]):
            raise OecpError(OecpStatus.OECP_ERR_INVALID_ARG, "TOKENS count does not match n_tokens")
        tok_arr = array.array("I", (int(t) for t in tokens))
        if sys.byteorder != "little":
            tok_arr.byteswap()
        with memoryview(tok_arr).cast("B") as tmv:
            _append_xkv_frame(out, XKV_TYPE_TOKENS, seq, b"", tmv)
        seq += 1
    for mlayer, kind, data in states:
        _append_xkv_frame(out, XKV_TYPE_STATE, seq, _XKV_STATE_HDR.pack(int(mlayer), int(kind)), data)
        seq += 1
    for layer, tensor, tok_start, tok_count, data in chunks:
        hdr = _XKV_CHUNK_HDR.pack(int(layer), int(tensor), 0, 0, int(tok_start), int(tok_count))
        _append_xkv_frame(out, XKV_TYPE_CHUNK, seq, hdr, data)
        seq += 1
    _append_xkv_frame(out, XKV_TYPE_END, seq, b"")
    return bytes(out)


def decode_xkv1_stream(data: bytes | bytearray | memoryview | mmap.mmap, *, verify_only: bool = False) -> dict[str, Any]:
    """Decode and strictly validate an XKV1 Level 2 stream before exposing state."""
    pos, total = 0, len(data)
    if total > _XKV_MAX_TOTAL_BYTES:
        raise OecpError(OecpStatus.OECP_ERR_CAPACITY, f"XKV1 stream size {total} exceeds limit {_XKV_MAX_TOTAL_BYTES}")
    mv = memoryview(data)
    if mv.ndim != 1 or mv.itemsize != 1 or not mv.c_contiguous:
        mv.release()
        raise OecpError(OecpStatus.OECP_ERR_INVALID_ARG, "XKV1 input must be a contiguous byte buffer")
    expected_seq = 0
    desc: dict[str, Any] | None = None
    idx_layers: set[int] = set()
    state_layers: set[int] = set()
    tokens: list[int] | None = None
    chunk_spans: dict[tuple[int, int], list[tuple[int, int]]] = {}
    chunk_payloads: dict[tuple[int, int], list[tuple[int, int, bytes]]] = {}
    states: dict[tuple[int, int], bytes] = {}
    saw_end = False

    try:
        while pos < total:
            if expected_seq >= _XKV_MAX_FRAMES:
                raise OecpError(OecpStatus.OECP_ERR_CAPACITY, f"XKV1 frame count exceeds limit {_XKV_MAX_FRAMES}")
            if total - pos < _XKV_HDR_STRUCT.size:
                raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "truncated XKV1 frame header")
            magic, ftype, _flags, _resv, seq, stored_crc, plen = _XKV_HDR_STRUCT.unpack_from(mv, pos)
            pos += _XKV_HDR_STRUCT.size
            if magic != XKV_MAGIC:
                raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"bad XKV1 magic: {magic!r}")
            if seq != expected_seq:
                raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"XKV1 seq mismatch: got {seq}, expected {expected_seq}")
            expected_seq += 1
            max_len = XKV_PRE_DESC_MAX_BYTES if desc is None else XKV_MAX_FRAME_BYTES
            if plen > max_len:
                raise OecpError(OecpStatus.OECP_ERR_CAPACITY, f"XKV1 frame length {plen} exceeds limit {max_len}")
            if ftype == XKV_TYPE_CHUNK and plen < _XKV_CHUNK_HDR.size:
                raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "XKV1 CHUNK shorter than 16-byte header")
            if ftype == XKV_TYPE_STATE and plen < _XKV_STATE_HDR.size:
                raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "XKV1 STATE shorter than 8-byte header")
            if ftype == XKV_TYPE_END and plen != 0:
                raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "XKV1 END frame must be empty")
            if pos + plen > total:
                raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "truncated XKV1 frame payload")
            payload_mv = mv[pos : pos + plen]
            pos += plen
            try:
                if (zlib.crc32(payload_mv) & 0xFFFFFFFF) != stored_crc:
                    raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"XKV1 CRC-32 mismatch at seq {seq}")
                if ftype == XKV_TYPE_DESCRIPTOR:
                    if desc is not None:
                        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "duplicate XKV1 DESCRIPTOR frame")
                    try:
                        parsed = json.loads(payload_mv.tobytes().decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, f"invalid XKV1 descriptor JSON: {exc}") from exc
                    _validate_xkv_descriptor(parsed)
                    desc = parsed
                    idx_layers = {int(x) for x in ((desc.get("index") or {}).get("layers") or [])}
                    state_layers = {int(x) for x in (desc.get("state_layers") or [])}
                    continue
                if desc is None:
                    raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "XKV1 frame arrived before DESCRIPTOR")
                if ftype == XKV_TYPE_TOKENS:
                    if plen != int(desc["n_tokens"]) * 4:
                        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "XKV1 TOKENS length mismatch")
                    if not verify_only:
                        tok_arr = array.array("I")
                        tok_arr.frombytes(payload_mv)
                        if sys.byteorder != "little":
                            tok_arr.byteswap()
                        tokens = tok_arr.tolist()
                elif ftype == XKV_TYPE_CHUNK:
                    layer, tensor, _p0, _p1, t_start, t_count = _XKV_CHUNK_HDR.unpack_from(payload_mv, 0)
                    if layer >= int(desc["n_layer"]):
                        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"XKV1 chunk layer {layer} out of range")
                    max_tensor = 2 if (tensor == 2 and layer in idx_layers) else 1
                    if tensor > max_tensor:
                        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"XKV1 chunk tensor {tensor} invalid for layer {layer}")
                    span = (int(t_start), int(t_start) + int(t_count))
                    key = (int(layer), int(tensor))
                    chunk_spans.setdefault(key, []).append(span)
                    if not verify_only:
                        chunk_payloads.setdefault(key, []).append((span[0], span[1], payload_mv[_XKV_CHUNK_HDR.size :].tobytes()))
                elif ftype == XKV_TYPE_STATE:
                    mlayer, kind = _XKV_STATE_HDR.unpack_from(payload_mv, 0)
                    if mlayer not in state_layers or kind not in (0, 1):
                        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"XKV1 invalid STATE ({mlayer}, {kind})")
                    skey = (int(mlayer), int(kind))
                    if skey in states:
                        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"XKV1 duplicate STATE ({mlayer}, {kind})")
                    states[skey] = b"" if verify_only else payload_mv[_XKV_STATE_HDR.size :].tobytes()
                elif ftype == XKV_TYPE_END:
                    saw_end = True
                    if pos != total:
                        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "trailing bytes after XKV1 END frame")
                    break
                else:
                    raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"unknown XKV1 frame type {ftype}")
            finally:
                payload_mv.release()
    finally:
        mv.release()

    if desc is None or not saw_end:
        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "XKV1 stream missing DESCRIPTOR or END frame")
    for layer in range(int(desc["n_layer"])):
        start, end = _expected_chunk_range(desc, layer)
        _check_tiling(f"layer {layer} K", chunk_spans.get((layer, 0), []), start, end)
        _check_tiling(f"layer {layer} V", chunk_spans.get((layer, 1), []), start, end)
        if layer in idx_layers:
            _check_tiling(f"layer {layer} INDEX", chunk_spans.get((layer, 2), []), 0, int(desc["n_tokens"]))
    state_shapes = desc.get("state_shapes") or {}
    kind_names = {0: "conv", 1: "delta"}
    for mlayer in desc.get("state_layers") or []:
        for kind_id, kind_name in kind_names.items():
            if kind_name in state_shapes and (int(mlayer), kind_id) not in states:
                raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"XKV1 missing STATE ({mlayer}, {kind_name})")
    return {"descriptor": desc, "tokens": tokens, "chunks": chunk_payloads, "states": states}


@dataclass(frozen=True)
class CxlHeaderInfo:
    version: int
    cache_line_bytes: int
    max_slots: int
    region_size: int
    dir_offset: int
    data_offset: int
    data_capacity: int
    publish_epoch: int
    fabric_lease_owner: int
    fabric_lease_seq: int
    write_cursor: int
    active_slots: int
    last_read_epoch: int
    flush_count: int
    invalidate_count: int


@dataclass(frozen=True)
class CxlSlotInfo:
    slot_id: int
    prefix_hash_lo: int
    data_offset: int
    payload_len: int
    epoch: int
    payload_crc32: int
    state_flags: int
    layer_index: int
    token_count: int


class CxlShmRegion:
    """POSIX mmap-backed OECP-1 cxl_shm (OCXL) zero-copy shared-memory region."""

    def __init__(
        self,
        path: Path,
        fd: int,
        mm: mmap.mmap,
        *,
        region_size: int,
        dir_offset: int,
        data_offset: int,
        data_capacity: int,
        max_slots: int,
    ) -> None:
        self.path = path
        self._fd = fd
        self._mm: mmap.mmap | None = mm
        self.region_size = region_size
        self.dir_offset = dir_offset
        self.data_offset = data_offset
        self.data_capacity = data_capacity
        self.max_slots = max_slots
        st = os.fstat(fd)
        self._fkey = (st.st_dev, st.st_ino)
        self._local_lock = threading.RLock()

    @classmethod
    def create(
        cls,
        path: str | Path,
        data_capacity: int,
        *,
        max_slots: int = CXL_DEFAULT_SLOTS,
        unlink_existing: bool = True,
    ) -> CxlShmRegion:
        if not is_cxl_shm_available():
            raise OecpError(OecpStatus.OECP_ERR_UNSUPPORTED, "cxl_shm requires POSIX mmap/fcntl")
        p = Path(path)
        if not str(p) or data_capacity <= 0 or max_slots <= 0 or max_slots > CXL_MAX_SLOTS_LIMIT:
            raise OecpError(OecpStatus.OECP_ERR_INVALID_ARG, "invalid cxl_shm dimensions or path")
        if unlink_existing and (p.exists() or p.is_symlink()):
            p.unlink()
        dir_offset = CXL_DIR_OFFSET
        data_offset = _align_up(dir_offset + max_slots * CXL_SLOT_BYTES, CXL_PAGE_BYTES)
        data_cap = _align_up(int(data_capacity), CXL_PAGE_BYTES)
        region_size = data_offset + data_cap
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        with _UMASK_LOCK:
            old_umask = os.umask(0o177)
            try:
                fd = os.open(os.fspath(p), flags, CXL_SHM_MODE)
            finally:
                os.umask(old_umask)
        try:
            os.fchmod(fd, CXL_SHM_MODE)
            os.ftruncate(fd, region_size)
            mm = mmap.mmap(fd, region_size, access=mmap.ACCESS_WRITE)
            hdr_body = struct.pack(
                "<4sIIIQQQQ",
                CXL_MAGIC,
                CXL_VERSION,
                CXL_CACHE_LINE,
                max_slots,
                region_size,
                dir_offset,
                data_offset,
                data_cap,
            )
            hcrc = zlib.crc32(hdr_body) & 0xFFFFFFFF
            mm[0 : _HDR0_STRUCT.size] = hdr_body + struct.pack("<I", hcrc)
            _HDR1_STRUCT.pack_into(mm, _OFF_HDR1, 0, 0, 0, 0, 0)
            _HDR2_STRUCT.pack_into(mm, _OFF_HDR2, 0, 0, 0)
            mm.flush(0, CXL_PAGE_BYTES)
        except BaseException:
            os.close(fd)
            with contextlib.suppress(OSError):
                p.unlink()
            raise
        return cls(
            p,
            fd,
            mm,
            region_size=region_size,
            dir_offset=dir_offset,
            data_offset=data_offset,
            data_capacity=data_cap,
            max_slots=max_slots,
        )

    @classmethod
    def open(cls, path: str | Path, *, require_private_mode: bool = True) -> CxlShmRegion:
        if not is_cxl_shm_available():
            raise OecpError(OecpStatus.OECP_ERR_UNSUPPORTED, "cxl_shm requires POSIX mmap/fcntl")
        p = Path(path)
        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(os.fspath(p), flags)
        except OSError as exc:
            raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"cannot open cxl_shm {p}: {exc}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "cxl_shm path is not a regular file")
            if require_private_mode and stat.S_IMODE(st.st_mode) != CXL_SHM_MODE:
                raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"cxl_shm mode must be 0600, got {oct(stat.S_IMODE(st.st_mode))}")
            if st.st_size < CXL_PAGE_BYTES:
                raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "cxl_shm smaller than header page")
            mm = mmap.mmap(fd, st.st_size, access=mmap.ACCESS_WRITE)
            try:
                raw = mm[0 : _HDR0_STRUCT.size]
                magic, version, cline, max_slots, region_size, dir_offset, data_offset, data_cap, stored_crc = (
                    _HDR0_STRUCT.unpack(raw)
                )
                if magic != CXL_MAGIC:
                    raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"bad cxl_shm magic: {magic!r}")
                if version != CXL_VERSION or cline != CXL_CACHE_LINE:
                    raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "unsupported cxl_shm version or cache line")
                if (zlib.crc32(raw[:_HDR_CRC_COVER]) & 0xFFFFFFFF) != stored_crc:
                    raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "cxl_shm header CRC-32 mismatch")
                if max_slots == 0 or max_slots > CXL_MAX_SLOTS_LIMIT or region_size > st.st_size:
                    raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "cxl_shm bounds violation")
                if dir_offset < CXL_DIR_OFFSET or (dir_offset % CXL_CACHE_LINE) != 0:
                    raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "unaligned dir_offset")
                if data_offset < CXL_PAGE_BYTES or (data_offset % CXL_PAGE_BYTES) != 0 or data_offset > region_size:
                    raise OecpError(OecpStatus.OECP_ERR_STATE_FORMAT, "unaligned data_offset")
                if max_slots * CXL_SLOT_BYTES > data_offset - dir_offset or data_cap != region_size - data_offset:
                    raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "cxl_shm directory/data bounds inconsistent")
            except BaseException:
                mm.close()
                raise
        except BaseException:
            os.close(fd)
            raise
        return cls(
            p,
            fd,
            mm,
            region_size=region_size,
            dir_offset=dir_offset,
            data_offset=data_offset,
            data_capacity=data_cap,
            max_slots=max_slots,
        )

    def close(self) -> None:
        with self._local_lock:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1

    def _require_open(self) -> mmap.mmap:
        if self._mm is None:
            raise OecpError(OecpStatus.OECP_ERR_INVALID_ARG, "CxlShmRegion is closed")
        return self._mm

    def _flush(self, offset: int, length: int) -> None:
        mm = self._require_open()
        if length <= 0:
            return
        os_page = max(CXL_PAGE_BYTES, mmap.PAGESIZE)
        start = offset & ~(os_page - 1)
        end = min(_align_up(offset + length, os_page), self.region_size)
        mm.flush(start, end - start)

    @contextlib.contextmanager
    def _fabric_flock(self):
        if fcntl is None:
            raise OecpError(OecpStatus.OECP_ERR_UNSUPPORTED, "cxl_shm requires fcntl")
        with _FABRIC_LOCKS_GUARD:
            inproc = _FABRIC_LOCKS.setdefault(self._fkey, threading.Lock())
        if not inproc.acquire(blocking=False):
            raise OecpError(OecpStatus.OECP_ERR_BUSY, "cxl_shm fabric lock is held")
        try:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise OecpError(OecpStatus.OECP_ERR_BUSY, "cxl_shm fabric lock is held") from exc
            try:
                yield
            finally:
                with contextlib.suppress(OSError):
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            inproc.release()

    def header(self) -> CxlHeaderInfo:
        with self._local_lock:
            mm = self._require_open()
            _, ver, cline, max_s, rsize, doff, dstoff, dcap, _ = _HDR0_STRUCT.unpack_from(mm, 0)
            pub, owner, lseq, cursor, active = _HDR1_STRUCT.unpack_from(mm, _OFF_HDR1)
            last_r, flushes, invals = _HDR2_STRUCT.unpack_from(mm, _OFF_HDR2)
            return CxlHeaderInfo(ver, cline, max_s, rsize, doff, dstoff, dcap, pub, owner, lseq, cursor, active, last_r, flushes, invals)

    def publish(
        self,
        slot_id: int,
        payload: bytes | bytearray | memoryview,
        *,
        owner_id: int = 1,
        prefix_hash_lo: int = 0,
        layer_index: int = 0,
        token_count: int = 0,
    ) -> CxlSlotInfo:
        if owner_id <= 0 or slot_id <= 0:
            raise OecpError(OecpStatus.OECP_ERR_INVALID_ARG, "owner_id and slot_id must be positive")
        data = memoryview(payload).cast("B")
        plen = len(data)
        aligned_len = max(_align_up(plen, CXL_CACHE_LINE), CXL_CACHE_LINE)
        with self._local_lock, self._fabric_flock():
            mm = self._require_open()
            epoch, cur_owner, lease_seq, cursor, active = _HDR1_STRUCT.unpack_from(mm, _OFF_HDR1)
            if cur_owner not in (0, owner_id):
                raise OecpError(OecpStatus.OECP_ERR_BUSY, f"fabric lease held by {cur_owner}")
            had_lease = cur_owner == owner_id
            if not had_lease:
                lease_seq += 1
                _HDR1_STRUCT.pack_into(mm, _OFF_HDR1, epoch, owner_id, lease_seq, cursor, active)
            wrote_slot_off: int | None = None
            try:
                free_idx: int | None = None
                for idx in range(self.max_slots):
                    off = self.dir_offset + idx * CXL_SLOT_BYTES
                    existing_id = _U64_FROM(mm, off)[0]
                    if existing_id == slot_id:
                        raise OecpError(OecpStatus.OECP_ERR_BUSY, f"slot_id {slot_id} already published")
                    if existing_id == 0 and free_idx is None:
                        free_idx = idx
                if free_idx is None:
                    raise OecpError(OecpStatus.OECP_ERR_CAPACITY, "all cxl_shm slots are full")
                if (cursor % CXL_CACHE_LINE) != 0 or cursor > self.data_capacity or aligned_len > self.data_capacity - cursor:
                    raise OecpError(OecpStatus.OECP_ERR_CAPACITY, "payload exceeds cxl_shm data arena")
                data_pos = self.data_offset + cursor
                if plen > 0:
                    mm[data_pos : data_pos + plen] = data
                if aligned_len > plen:
                    mm[data_pos + plen : data_pos + aligned_len] = b"\x00" * (aligned_len - plen)
                pcrc = zlib.crc32(data) & 0xFFFFFFFF
                self._flush(data_pos, aligned_len)
                new_epoch = epoch + 1
                flags = CXL_SLOT_VALID | CXL_SLOT_SEALED
                slot_body = struct.pack(
                    "<QQQQQIIII",
                    slot_id,
                    prefix_hash_lo & 0xFFFFFFFFFFFFFFFF,
                    data_pos,
                    plen,
                    new_epoch,
                    pcrc,
                    flags,
                    layer_index & 0xFFFFFFFF,
                    token_count & 0xFFFFFFFF,
                )
                ecrc = zlib.crc32(slot_body) & 0xFFFFFFFF
                slot_off = self.dir_offset + free_idx * CXL_SLOT_BYTES
                mm[slot_off : slot_off + CXL_SLOT_BYTES] = slot_body + struct.pack("<II", ecrc, 0)
                wrote_slot_off = slot_off
                self._flush(slot_off, CXL_SLOT_BYTES)
                last_r, flushes, invals = _HDR2_STRUCT.unpack_from(mm, _OFF_HDR2)
                _HDR2_STRUCT.pack_into(mm, _OFF_HDR2, last_r, flushes + 1, invals)
                next_owner = owner_id if had_lease else 0
                _HDR1_STRUCT.pack_into(mm, _OFF_HDR1, new_epoch, next_owner, lease_seq, cursor + aligned_len, active + 1)
                self._flush(0, CXL_PAGE_BYTES)
            except BaseException:
                if wrote_slot_off is not None:
                    mm[wrote_slot_off : wrote_slot_off + CXL_SLOT_BYTES] = b"\x00" * CXL_SLOT_BYTES
                    with contextlib.suppress(OSError, ValueError):
                        self._flush(wrote_slot_off, CXL_SLOT_BYTES)
                if not had_lease:
                    _HDR1_STRUCT.pack_into(mm, _OFF_HDR1, epoch, 0, lease_seq, cursor, active)
                raise
            return CxlSlotInfo(slot_id, prefix_hash_lo & 0xFFFFFFFFFFFFFFFF, data_pos, plen, new_epoch, pcrc, flags, layer_index & 0xFFFFFFFF, token_count & 0xFFFFFFFF)

    def read_slot(self, slot_id: int) -> tuple[CxlSlotInfo, bytes]:
        with self._local_lock:
            mm = self._require_open()
            for idx in range(self.max_slots):
                off = self.dir_offset + idx * CXL_SLOT_BYTES
                if _U64_FROM(mm, off)[0] != slot_id:
                    continue
                raw = mm[off : off + CXL_SLOT_BYTES]
                sid, phash, doff, plen, epoch, pcrc, flags, lidx, tcnt, ecrc, _r = _SLOT_STRUCT.unpack(raw)
                if (zlib.crc32(raw[:_SLOT_CRC_COVER]) & 0xFFFFFFFF) != ecrc:
                    raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"cxl_shm slot {slot_id} CRC mismatch")
                if not (flags & CXL_SLOT_VALID) or (doff % CXL_CACHE_LINE) != 0:
                    raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "cxl_shm slot flags/alignment invalid")
                if doff < self.data_offset or doff > self.region_size or plen > self.region_size - doff:
                    raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, "cxl_shm slot offset out of bounds")
                payload_mv = memoryview(mm)[doff : doff + plen]
                try:
                    if (zlib.crc32(payload_mv) & 0xFFFFFFFF) != pcrc:
                        raise OecpError(OecpStatus.OECP_ERR_INTEGRITY, f"cxl_shm payload CRC mismatch for slot {slot_id}")
                    payload = payload_mv.tobytes()
                finally:
                    payload_mv.release()
                return CxlSlotInfo(sid, phash, doff, plen, epoch, pcrc, flags, lidx, tcnt), payload
            raise OecpError(OecpStatus.OECP_ERR_INVALID_ARG, f"cxl_shm slot {slot_id} not found")

    def reset(self, *, owner_id: int = 1) -> None:
        with self._local_lock, self._fabric_flock():
            mm = self._require_open()
            epoch, cur_owner, lease_seq, cursor, _active = _HDR1_STRUCT.unpack_from(mm, _OFF_HDR1)
            if cur_owner not in (0, owner_id):
                raise OecpError(OecpStatus.OECP_ERR_BUSY, f"fabric lease held by {cur_owner}")
            dir_bytes = self.max_slots * CXL_SLOT_BYTES
            mm[self.dir_offset : self.dir_offset + dir_bytes] = b"\x00" * dir_bytes
            used = min(max(0, int(cursor)), self.data_capacity)
            pos, end = self.data_offset, self.data_offset + used
            while pos < end:
                step = min(len(_CXL_ZERO_CHUNK), end - pos)
                mm[pos : pos + step] = _CXL_ZERO_CHUNK[:step]
                pos += step
            self._flush(self.dir_offset, dir_bytes)
            if used:
                self._flush(self.data_offset, used)
            _HDR1_STRUCT.pack_into(mm, _OFF_HDR1, epoch + 1, cur_owner, lease_seq, 0, 0)
            self._flush(0, CXL_PAGE_BYTES)


def _open_http_conn(scheme: str, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = cls(host, port, timeout=timeout)
    conn.connect()
    if conn.sock is not None:
        with contextlib.suppress(OSError):
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return conn


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
    *,
    api_key: str | None = None,
    conn_cache: dict[tuple[str, str, int], http.client.HTTPConnection] | None = None,
) -> tuple[int, Any]:
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        return 0, {"_error": f"refusing unsupported URL: {url!r}"}
    host, port = parsed.hostname, parsed.port or (443 if scheme == "https" else 80)
    req_path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
    method, data = ("POST", json.dumps(payload).encode("utf-8")) if payload is not None else ("GET", None)
    headers = {"Content-Type": "application/json", "Connection": "keep-alive" if conn_cache is not None else "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    key = (scheme, host, port)
    for attempt in range(2):
        conn = conn_cache.pop(key, None) if conn_cache is not None else None
        reused = conn is not None
        try:
            conn = _open_http_conn(scheme, host, port, timeout) if conn is None else conn
            conn.timeout = timeout
            conn.request(method, req_path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(_HTTP_MAX_BYTES + 1)
            keep = conn_cache is not None and not resp.will_close and resp.version >= 11 and "close" not in (resp.getheader("Connection") or "").lower()
            if len(raw) > _HTTP_MAX_BYTES:
                conn.close()
                return (resp.status if resp.status >= 400 else 0), {"_error": f"body exceeds {_HTTP_MAX_BYTES} byte limit"}
            if keep and conn_cache is not None:
                conn_cache[key] = conn
            else:
                conn.close()
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, {"_raw": raw[:400].decode("utf-8", "replace")}
        except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError, http.client.BadStatusLine) as exc:
            if conn is not None:
                conn.close()
            if attempt == 0 and reused and method == "GET":
                continue
            return 0, {"_error": str(exc)}
        except (http.client.HTTPException, OSError) as exc:
            if conn is not None:
                conn.close()
            return 0, {"_error": str(exc)}
    return 0, {"_error": "connection closed"}


def _tokenize_probe(endpoint: str, timeout: float, *, api_key: str | None = None, conn_cache: dict[tuple[str, str, int], http.client.HTTPConnection] | None = None) -> list[int] | None:
    base = endpoint.rstrip("/")
    for path, body in (
        ("/tokenize", {"content": OECP_VOCAB_PROBE_V1, "add_special": False}),
        ("/v1/tokenize", {"prompt": OECP_VOCAB_PROBE_V1}),
    ):
        status, data = _http_json(base + path, body, timeout, api_key=api_key, conn_cache=conn_cache)
        if status == 200 and isinstance(data, dict):
            toks = data.get("tokens") or data.get("input_ids") or data.get("token_ids")
            if isinstance(toks, list) and toks and all(isinstance(t, int) and not isinstance(t, bool) for t in toks):
                return [int(t) for t in toks]
    return None


def _reference_run(endpoint: str, model_id: str | None, steps: int, timeout: float, *, api_key: str | None = None, conn_cache: dict[tuple[str, str, int], http.client.HTTPConnection] | None = None) -> tuple[str, Any] | None:
    base = endpoint.rstrip("/")
    prompt = "The capital of France is"
    status, data = _http_json(
        base + "/completion",
        {"prompt": prompt, "n_predict": steps, "temperature": 0, "return_tokens": True, "cache_prompt": False},
        timeout,
        api_key=api_key,
        conn_cache=conn_cache,
    )
    if status == 200 and isinstance(data, dict) and isinstance(data.get("tokens"), list):
        return "token_ids", data["tokens"]
    body: dict[str, Any] = {"prompt": prompt, "max_tokens": steps, "temperature": 0, "seed": 0}
    if model_id:
        body["model"] = model_id
    status, data = _http_json(base + "/v1/completions", body, timeout, api_key=api_key, conn_cache=conn_cache)
    if status == 200 and isinstance(data, dict):
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict) and isinstance(choices[0].get("text"), str):
            return "text", choices[0]["text"]
    return None


def verify_oecp_endpoint(
    endpoint: str,
    *,
    model: str | None = None,
    steps: int = 64,
    timeout: float = 30.0,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run normative OECP-1 T0.1-T0.4 checks and emit an oecp-conformance-v1 receipt."""
    base = endpoint.rstrip("/")
    tests: dict[str, str] = {}
    details: dict[str, str] = {}
    failures: list[str] = []
    conns: dict[tuple[str, str, int], http.client.HTTPConnection] = {}

    def record(tid: str, status: str, detail: str = "") -> None:
        tests[tid] = status
        if detail:
            details[tid] = detail
        if status == "fail":
            failures.append(f"{tid}: {detail}")

    try:
        st_caps, caps = _http_json(base + "/.well-known/oecp", None, timeout, api_key=api_key, conn_cache=conns)
        if st_caps != 200 or not isinstance(caps, dict):
            record("T0.1", "fail", f"capabilities unreachable: HTTP {st_caps}")
            caps = None
        else:
            required = ("oecp_version", "engine", "supported_levels", "transports", "hardware", "models")
            missing = [k for k in required if k not in caps]
            models = caps.get("models") if isinstance(caps.get("models"), list) else []
            if missing:
                record("T0.1", "fail", f"missing keys: {missing}")
            elif caps.get("oecp_version") != OECP_VERSION:
                record("T0.1", "fail", f"oecp_version {caps.get('oecp_version')!r} != {OECP_VERSION!r}")
            elif not models:
                record("T0.1", "fail", "models list is empty")
            else:
                st_stats, stats = _http_json(base + "/v1/oecp/stats", None, timeout, api_key=api_key, conn_cache=conns)
                if st_stats != 200 or not isinstance(stats, dict) or stats.get("oecp_version") != OECP_VERSION:
                    record("T0.1", "fail", f"/v1/oecp/stats invalid: HTTP {st_stats}")
                else:
                    record("T0.1", "pass", f"{len(models)} model(s), levels={caps.get('supported_levels')}")

        if caps is None:
            for tid in ("T0.2", "T0.3", "T0.4", "T1.1", "T1.2", "T1.3", "T1.4", "T1.5"):
                record(tid, "skip", "capabilities unreachable")
        else:
            models = [m for m in (caps.get("models") or []) if isinstance(m, dict)]
            selected = [m for m in models if not model or m.get("model_id") == model]
            checked = 0
            fp_bad: list[str] = []
            for m in selected:
                tok = m.get("tokenizer") or {}
                fp, vocab, eos, probe = tok.get("vocab_fingerprint"), tok.get("vocab_size"), tok.get("eos_token_ids"), tok.get("probe_token_ids")
                if not (fp and vocab and isinstance(eos, list) and isinstance(probe, list)):
                    continue
                checked += 1
                recomputed = compute_vocab_fingerprint(int(vocab), eos, probe)
                if recomputed != fp:
                    fp_bad.append(f"{m.get('model_id')}: {fp} != {recomputed}")
                    continue
                live = _tokenize_probe(base, timeout, api_key=api_key, conn_cache=conns)
                if live is not None and live != [int(t) for t in probe]:
                    fp_bad.append(f"{m.get('model_id')}: live /tokenize mismatch")
            if fp_bad:
                record("T0.2", "fail", "; ".join(fp_bad))
            elif checked == 0:
                record("T0.2", "skip", "no model advertises a complete fingerprint")
            else:
                record("T0.2", "pass", f"{checked} fingerprint(s) consistent")

            target_mid = model or (selected[0].get("model_id") if selected else None)
            if not target_mid:
                record("T0.3", "skip", "no model id to target")
            else:
                first = _reference_run(base, str(target_mid), steps, timeout, api_key=api_key, conn_cache=conns)
                second = _reference_run(base, str(target_mid), steps, timeout, api_key=api_key, conn_cache=conns)
                if first is None or second is None:
                    record("T0.3", "skip", "no completion endpoint available")
                elif first != second:
                    record("T0.3", "fail", f"reference runs diverged ({first[0]} vs {second[0]})")
                else:
                    record("T0.3", "pass", f"two cold greedy runs identical ({first[0]}, {steps} tokens)")

            st_ref, ref_body = _http_json(base + "/v1/oecp/session/open", {"model_id": "oecp-probe"}, timeout, api_key=api_key, conn_cache=conns)
            err = ref_body.get("error") if isinstance(ref_body, dict) else None
            if st_ref in (400, 404, 405, 422, 501, 503) and isinstance(err, dict) and err.get("code") == 1:
                record("T0.4", "pass", f"unadvertised op refused: HTTP {st_ref} {err.get('name')}")
            else:
                record("T0.4", "fail", f"expected OECP_ERR_UNSUPPORTED, got HTTP {st_ref}: {str(ref_body)[:160]}")

            levels = caps.get("supported_levels") or []
            reason = "endpoint advertises L0 only" if 1 not in levels else "L1 binary plane not driven over HTTP"
            for tid in ("T1.1", "T1.2", "T1.3", "T1.4", "T1.5"):
                record(tid, "skip", reason)
    finally:
        for conn in conns.values():
            with contextlib.suppress(OSError):
                conn.close()

    models_list = [m for m in ((caps or {}).get("models") or []) if isinstance(m, dict)]
    m0 = models_list[0] if models_list else {}
    engine = (caps or {}).get("engine") or {}
    passed = sum(1 for v in tests.values() if v == "pass")
    failed = sum(1 for v in tests.values() if v == "fail")
    skipped = sum(1 for v in tests.values() if v == "skip")
    return {
        "schema": OECP_RECEIPT_SCHEMA,
        "oecp_version": OECP_VERSION,
        "endpoint": base,
        "engine": {"name": engine.get("name"), "version": engine.get("version"), "build_id": engine.get("build_id")},
        "model_id": m0.get("model_id"),
        "vocab_fingerprint": (m0.get("tokenizer") or {}).get("vocab_fingerprint"),
        "certified_levels": sorted(set((caps or {}).get("supported_levels") or [])),
        "verify": {"steps": steps, "ran_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "tests": tests,
        "details": details,
        "summary": {"pass": passed, "fail": failed, "skip": skipped, "tested": passed + failed},
        "failures": failures,
        "verdict": "FAIL" if failed else ("PASS" if passed else "SKIP"),
    }


def discover_oecp_endpoints(
    endpoints: list[str] | None = None,
    *,
    timeout: float = 2.0,
) -> list[dict[str, Any]]:
    """Probe local/LAN endpoints including NeuralSplice :18092 for OECP-1 and native speculation."""
    targets = endpoints or [
        f"http://127.0.0.1:{NEURALSPLICE_DEFAULT_PORT}",
        "http://127.0.0.1:8080",
        "http://127.0.0.1:8088",
        "http://127.0.0.1:8000",
    ]
    found: list[dict[str, Any]] = []
    for ep in targets:
        base = ep.rstrip("/")
        st_o, oecp_doc = _http_json(base + "/.well-known/oecp", None, timeout)
        st_h, health = _http_json(base + "/health", None, timeout)
        if st_o != 200 and st_h != 200:
            continue
        found.append({
            "endpoint": base,
            "oecp_live": st_o == 200 and isinstance(oecp_doc, dict) and oecp_doc.get("oecp_version") == OECP_VERSION,
            "supported_levels": (oecp_doc.get("supported_levels") if st_o == 200 and isinstance(oecp_doc, dict) else []),
            "engine": (oecp_doc.get("engine") if st_o == 200 and isinstance(oecp_doc, dict) else None),
            "native_speculation": bool(health.get("native_speculation", False)) if st_h == 200 and isinstance(health, dict) else False,
            "spec_mechanisms": list(health.get("spec_mechanisms") or []) if st_h == 200 and isinstance(health, dict) else [],
        })
    return found


def cli_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sandrunes oecp", description="NeuralSplice / OECP-1.0 interoperability tools")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Run normative OECP-1 T0.1-T0.4 conformance suite")
    p_ver.add_argument("--endpoint", required=True, help="Target HTTP endpoint base URL")
    p_ver.add_argument("--model", default=None, help="Optional model_id filter")
    p_ver.add_argument("--steps", type=int, default=64, help="Tokens per T0.3 reference run")
    p_ver.add_argument("--timeout", type=float, default=30.0)
    p_ver.add_argument("--api-key", default=None, help="Optional Bearer API key")
    p_ver.add_argument("--receipt", default=None, help="Write JSON receipt to this path")

    p_disc = sub.add_parser("discover", help="Discover OECP-1 and NeuralSplice (:18092) endpoints")
    p_disc.add_argument("--endpoint", action="append", default=None, help="Endpoint URL to probe (repeatable)")
    p_disc.add_argument("--timeout", type=float, default=2.0)

    p_xkv = sub.add_parser("xkv-verify", help="Validate an XKV1 binary stream file")
    p_xkv.add_argument("path", help="Path to XKV1 stream file")

    p_gguf = sub.add_parser("gguf-facts", help="Print OECP-1 L0 header facts from a GGUF file")
    p_gguf.add_argument("path", help="Path to GGUF file")

    args = ap.parse_args(argv)
    if args.cmd == "verify":
        try:
            receipt = verify_oecp_endpoint(args.endpoint, model=args.model, steps=args.steps, timeout=args.timeout, api_key=args.api_key)
            txt = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
            if args.receipt:
                Path(args.receipt).write_text(txt, encoding="utf-8")
        except (OecpError, ValueError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(txt, end="")
        return 0 if receipt["verdict"] != "FAIL" else 1
    if args.cmd == "discover":
        try:
            print(json.dumps({"endpoints": discover_oecp_endpoints(args.endpoint, timeout=args.timeout)}, indent=2))
        except (OecpError, ValueError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.cmd == "xkv-verify":
        p = Path(args.path)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(os.fspath(p), flags)
        except OSError:
            print(f"ERROR: refusing non-regular XKV1 file {p}", file=sys.stderr)
            return 2
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                print(f"ERROR: refusing non-regular XKV1 file {p}", file=sys.stderr)
                return 2
            if st.st_size > _XKV_MAX_TOTAL_BYTES:
                print(f"ERROR: XKV1 file exceeds {_XKV_MAX_TOTAL_BYTES} bytes", file=sys.stderr)
                return 2
            fh = os.fdopen(fd, "rb")
            fd = -1
        finally:
            if fd >= 0:
                os.close(fd)
        try:
            with fh:
                if st.st_size == 0:
                    decoded = decode_xkv1_stream(b"", verify_only=True)
                else:
                    try:
                        mm_ctx = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                    except (OSError, ValueError) as exc:
                        raise OecpError(OecpStatus.OECP_ERR_INVALID_ARG, f"failed to mmap XKV1 file: {exc}") from exc
                    with mm_ctx as mm:
                        decoded = decode_xkv1_stream(mm, verify_only=True)
        except OecpError as exc:
            print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
            return 1
        desc = decoded["descriptor"]
        print(json.dumps({"ok": True, "model_id": desc["model_id"], "n_layer": desc["n_layer"], "n_tokens": desc["n_tokens"], "states": len(decoded["states"])}, indent=2))
        return 0
    if args.cmd == "gguf-facts":
        try:
            print(json.dumps(gguf_oecp_facts(args.path), indent=2))
        except (OecpError, ValueError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(cli_main())
