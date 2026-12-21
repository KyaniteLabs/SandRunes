#!/usr/bin/env python3
"""SP-14: multi-arch MTP (multi-token prediction) conversion metadata and
shared-buffer planner.

Pure Python stdlib. Emits deterministic serve flags and a strict JSON receipt.
Fails closed on incompatible checkpoints or infeasible VRAM budgets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA = "sandrune.mtp_planner_sp14.v1"

MTP_GGUF_KEY_TEMPLATE = (
    "{arch}.mtp.num_heads",
    "{arch}.mtp.enorm",
    "{arch}.mtp.hnorm",
    "{arch}.mtp.eh_proj",
)

# Per-architecture MTP contract. native_mtp_supported means the architecture
# has an upstream MTP recipe (draft heads + enorm/hnorm/eh_proj glue).
ARCH_SPECS: Dict[str, Dict[str, Any]] = {
    "qwen4": {
        "native_mtp_supported": True,
        "hidden_size": 2560,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "shared_embed_compatible": True,
        "shared_lm_head_compatible": True,
        "shared_compute_buf_compatible": True,
        "required_gguf_keys": tuple(t.format(arch="qwen4") for t in MTP_GGUF_KEY_TEMPLATE),
        "notes": "MTP head reuses base enorm/hnorm; eh_proj fuses embed+hidden.",
    },
    "qwen3": {
        "native_mtp_supported": False,
        "hidden_size": 4096,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "shared_embed_compatible": True,
        "shared_lm_head_compatible": True,
        "shared_compute_buf_compatible": True,
        "required_gguf_keys": tuple(t.format(arch="qwen3") for t in MTP_GGUF_KEY_TEMPLATE),
        "notes": "MTP via converted draft heads only; base arch has no native MTP.",
    },
    "deepseek2": {
        "native_mtp_supported": True,
        "hidden_size": 7168,
        "vocab_size": 129280,
        "rms_norm_eps": 1e-6,
        "shared_embed_compatible": True,
        "shared_lm_head_compatible": True,
        "shared_compute_buf_compatible": True,
        "required_gguf_keys": tuple(t.format(arch="deepseek2") for t in MTP_GGUF_KEY_TEMPLATE),
        "notes": "Reference MTP design: one extra transformer block + glue norms.",
    },
    "llama": {
        "native_mtp_supported": False,
        "hidden_size": 4096,
        "vocab_size": 128256,
        "rms_norm_eps": 1e-5,
        "shared_embed_compatible": False,
        "shared_lm_head_compatible": False,
        "shared_compute_buf_compatible": True,
        "required_gguf_keys": tuple(t.format(arch="llama") for t in MTP_GGUF_KEY_TEMPLATE),
        "notes": "Tied-embedding layouts differ; sharing guards reject it.",
    },
    "mistral": {
        "native_mtp_supported": False,
        "hidden_size": 4096,
        "vocab_size": 32768,
        "rms_norm_eps": 1e-5,
        "shared_embed_compatible": False,
        "shared_lm_head_compatible": False,
        "shared_compute_buf_compatible": True,
        "required_gguf_keys": tuple(t.format(arch="mistral") for t in MTP_GGUF_KEY_TEMPLATE),
        "notes": "Untied head, non-standard embedding init; sharing guards reject it.",
    },
    "gemma3": {
        "native_mtp_supported": False,
        "hidden_size": 3840,
        "vocab_size": 262208,
        "rms_norm_eps": 1e-6,
        "shared_embed_compatible": True,
        "shared_lm_head_compatible": True,
        "shared_compute_buf_compatible": True,
        "required_gguf_keys": tuple(t.format(arch="gemma3") for t in MTP_GGUF_KEY_TEMPLATE),
        "notes": "Tied embed==lm_head; large vocab needs --draft-vocab-limit.",
    },
    "minicpm5": {
        "native_mtp_supported": True,
        "hidden_size": 5120,
        "vocab_size": 122753,
        "rms_norm_eps": 1e-6,
        "shared_embed_compatible": True,
        "shared_lm_head_compatible": True,
        "shared_compute_buf_compatible": True,
        "required_gguf_keys": tuple(t.format(arch="minicpm5") for t in MTP_GGUF_KEY_TEMPLATE),
        "notes": "MTP glued onto k-loop recurrent pass schedule.",
    },
    "qwen35": {
        "native_mtp_supported": True,
        "hidden_size": 2560,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "shared_embed_compatible": True,
        "shared_lm_head_compatible": True,
        "shared_compute_buf_compatible": True,
        "required_gguf_keys": tuple(t.format(arch="qwen35") for t in MTP_GGUF_KEY_TEMPLATE),
        "notes": "Single nextn MTP block (blk.<n_layer>.nextn.*); Qwen3.5 / Qwopus3.5 family.",
    },
    "qwen35moe": {
        "native_mtp_supported": True,
        "hidden_size": 2048,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "shared_embed_compatible": True,
        "shared_lm_head_compatible": True,
        "shared_compute_buf_compatible": True,
        "required_gguf_keys": tuple(t.format(arch="qwen35moe") for t in MTP_GGUF_KEY_TEMPLATE),
        "notes": "Single nextn MoE MTP block (blk.<n_layer>.nextn.*); Qwen3.5-MoE family.",
    },
    "qwen4exp": {
        "native_mtp_supported": True,
        "hidden_size": 4096,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "shared_embed_compatible": True,
        "shared_lm_head_compatible": True,
        "shared_compute_buf_compatible": True,
        "required_gguf_keys": tuple(t.format(arch="qwen4exp") for t in MTP_GGUF_KEY_TEMPLATE),
        "notes": "Hyper-connection MTP block with hc_head_* and QWEN4_MTP_VOCAB_LIMIT support.",
    },
}

# Rough GGUF weight bytes per element by quant name (weights only).
WEIGHT_BYTES_PER_ELEM: Dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
    "q4_k": 0.5625,
    "q6_k": 0.6875,
}

VOCAB_LIMIT_FLAG_THRESHOLD = 65536

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_CONTROL_CHARS = set(chr(c) for c in range(0, 32)) | {chr(127)}


def _require_int64(name: str, value: Any, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("INVALID_TYPE_%s: expected int, got %s" % (name.upper(), type(value).__name__))
    if value < _INT64_MIN or value > _INT64_MAX:
        raise ValueError("INVALID_RANGE_%s: integer outside signed int64 bounds" % name.upper())
    if positive and value <= 0:
        raise ValueError("INVALID_DIMS_%s: must be positive" % name.upper())
    return value


def _reject_special_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("INVALID_TYPE_%s: expected int or float" % name.upper())
    try:
        f = float(value)
    except OverflowError:
        raise ValueError("INVALID_RANGE_%s: magnitude beyond finite float range" % name.upper())
    except (TypeError, ValueError):
        raise ValueError("INVALID_TYPE_%s: not a finite number" % name.upper())
    if math.isnan(f):
        raise ValueError("INVALID_%s: NaN" % name.upper())
    if math.isinf(f):
        raise ValueError("INVALID_%s: Inf" % name.upper())
    return f


def _check_no_control(value: str, name: str) -> str:
    if any(ch in _CONTROL_CHARS for ch in value):
        raise ValueError("INVALID_%s: control characters" % name.upper())
    return value


def get_arch_spec(arch: str) -> Dict[str, Any]:
    if not isinstance(arch, str):
        raise ValueError("INVALID_TYPE_ARCH: expected str, got %s" % type(arch).__name__)
    _check_no_control(arch, "arch")
    spec = ARCH_SPECS.get(arch)
    if spec is None:
        raise ValueError("UNKNOWN_ARCH: %r not in %s" % (arch, sorted(ARCH_SPECS)))
    return dict(spec)


def _bytes_per_elem(dtype: str) -> float:
    if not isinstance(dtype, str):
        raise ValueError("INVALID_TYPE_WEIGHT_DTYPE: expected str, got %s" % type(dtype).__name__)
    _check_no_control(dtype, "weight_dtype")
    if dtype not in WEIGHT_BYTES_PER_ELEM:
        raise ValueError("UNKNOWN_WEIGHT_DTYPE: %r" % dtype)
    return WEIGHT_BYTES_PER_ELEM[dtype]


def validate_mtp_metadata(meta_dict: Dict[str, Any], arch: str) -> Dict[str, Any]:
    """Validate GGUF metadata for MTP attachment. Raises ValueError fail-closed."""
    if not isinstance(meta_dict, dict):
        raise ValueError("INVALID_TYPE_META: expected dict, got %s" % type(meta_dict).__name__)
    spec = get_arch_spec(arch)
    problems: List[str] = []
    for key in spec["required_gguf_keys"]:
        if key not in meta_dict:
            problems.append("missing_key:%s" % key)
            continue
        val = meta_dict[key]
        if key == "%s.mtp.num_heads" % arch:
            try:
                _require_int64(key, val, positive=True)
            except ValueError as exc:
                problems.append("bad_value:%s:%s" % (key, exc))
        else:
            if not isinstance(val, str):
                problems.append("bad_type:%s:expected str, got %s" % (key, type(val).__name__))
            else:
                try:
                    _check_no_control(val, key)
                except ValueError as exc:
                    problems.append("bad_value:%s:%s" % (key, exc))
                else:
                    if not val.strip():
                        problems.append("bad_value:%s:empty string" % key)

    hidden_key = "%s.hidden_size" % arch
    if hidden_key in meta_dict:
        try:
            meta_hidden = _require_int64(hidden_key, meta_dict[hidden_key], positive=True)
        except ValueError as exc:
            problems.append("bad_value:%s:%s" % (hidden_key, exc))
        else:
            if meta_hidden != spec["hidden_size"]:
                problems.append(
                    "mismatch:hidden_size %d != catalog %d" % (meta_hidden, spec["hidden_size"])
                )

    vocab_key = "%s.vocab_size" % arch
    if vocab_key in meta_dict:
        try:
            meta_vocab = _require_int64(vocab_key, meta_dict[vocab_key], positive=True)
        except ValueError as exc:
            problems.append("bad_value:%s:%s" % (vocab_key, exc))
        else:
            if meta_vocab != spec["vocab_size"]:
                problems.append(
                    "mismatch:vocab_size %d != catalog %d" % (meta_vocab, spec["vocab_size"])
                )

    if problems:
        raise ValueError(
            "INCOMPATIBLE_MTP_METADATA: " + "; ".join(problems)
        )
    return {
        "arch": arch,
        "ok": True,
        "checked_keys": list(spec["required_gguf_keys"]),
    }


def plan_mtp_attachment(
    arch: str,
    *,
    hidden_size: int,
    vocab_size: int,
    n_mtp_heads: int = 2,
    weight_dtype: str = "q8_0",
    share_embed: bool = True,
    share_lm_head: bool = True,
    share_compute_buf: bool = True,
    vram_free_bytes: float,
) -> Dict[str, Any]:
    """Plan an MTP attachment for `arch` and return a strict-JSON receipt.

    Raises ValueError (INFEASIBLE_MTP_VRAM, UNKNOWN_ARCH, ...) fail-closed.
    """
    spec = get_arch_spec(arch)

    hidden_i = _require_int64("hidden_size", hidden_size, positive=True)
    vocab_i = _require_int64("vocab_size", vocab_size, positive=True)
    heads_i = _require_int64("n_mtp_heads", n_mtp_heads, positive=True)
    vram = _reject_special_float("vram_free_bytes", vram_free_bytes)
    if vram <= 0:
        raise ValueError("INVALID_BUDGET: vram_free_bytes must be positive")
    for flag_name, flag_val in (
        ("share_embed", share_embed),
        ("share_lm_head", share_lm_head),
        ("share_compute_buf", share_compute_buf),
    ):
        if not isinstance(flag_val, bool):
            raise ValueError(
                "INVALID_TYPE_%s: expected bool, got %s" % (flag_name.upper(), type(flag_val).__name__)
            )

    bpe = _bytes_per_elem(weight_dtype)

    # MTP draft head weights: one head block (attn qkv+o, mlp, norms) plus
    # the eh_proj glue matrix (2*hidden -> hidden) per spec recipe.
    head_bytes = heads_i * (
        (4 * hidden_i * hidden_i + 8 * hidden_i * hidden_i) * bpe
        + (2 * hidden_i) * 4.0  # two rmsnorm vectors kept in f32
    )
    eh_proj_bytes = 2 * hidden_i * hidden_i * bpe
    enorm_hnorm_bytes = 2 * hidden_i * 4.0  # norms kept in f32

    # Hypothetical unshared MTP cost: heads + glue + its own embed/lm_head copy.
    own_embed_bytes = hidden_i * vocab_i * bpe
    own_lm_head_bytes = hidden_i * vocab_i * bpe
    raw_weight_bytes = (
        head_bytes + eh_proj_bytes + enorm_hnorm_bytes + own_embed_bytes + own_lm_head_bytes
    )

    shared_embed_bytes = 0.0
    shared_lm_head_bytes = 0.0
    if share_embed:
        if not spec["shared_embed_compatible"]:
            raise ValueError("SHARED_EMBED_UNSUPPORTED: %s embed layout unsafe to share" % arch)
        shared_embed_bytes = own_embed_bytes
    if share_lm_head:
        if not spec["shared_lm_head_compatible"]:
            raise ValueError("SHARED_LM_HEAD_UNSUPPORTED: %s lm_head layout unsafe to share" % arch)
        shared_lm_head_bytes = own_lm_head_bytes
    # Deduct shared embed/lm_head copies (huge UMA savings), floored at the
    # glue cost: sharing never removes the head block itself.
    glue_bytes = head_bytes + eh_proj_bytes + enorm_hnorm_bytes
    extra_weight_bytes = max(raw_weight_bytes - shared_embed_bytes - shared_lm_head_bytes, glue_bytes)

    # Compute/KV scratch for the draft pass. Sharing the base compute buffer
    # reuses the main graph workspace; unshared adds a full draft workspace.
    kv_per_token = 2 * heads_i * hidden_i * 2  # K+V, fp16
    draft_kv_bytes = kv_per_token * 2048
    if share_compute_buf:
        if not spec["shared_compute_buf_compatible"]:
            raise ValueError("SHARED_COMPUTE_BUF_UNSUPPORTED: %s" % arch)
        extra_kv_bytes = 0
    else:
        extra_kv_bytes = draft_kv_bytes + 4 * hidden_i * 2048

    total_extra_bytes = extra_weight_bytes + extra_kv_bytes
    if total_extra_bytes > vram:
        raise ValueError(
            "INFEASIBLE_MTP_VRAM: need %d bytes, have %d" % (total_extra_bytes, int(vram))
        )

    share_lm_head_effective = share_lm_head and spec["shared_lm_head_compatible"]
    flags = [
        "--spec-type draft-mtp",
        "--draft-max %d" % heads_i,
    ]
    if vocab_i > VOCAB_LIMIT_FLAG_THRESHOLD:
        flags.append("--draft-vocab-limit %d" % VOCAB_LIMIT_FLAG_THRESHOLD)
    env_hints = {}
    if share_embed or share_lm_head_effective or share_compute_buf:
        env_hints["GGML_VK_MTP_SHARE_EMBED"] = "1" if share_embed else "0"
        env_hints["GGML_VK_MTP_SHARE_LM_HEAD"] = "1" if share_lm_head_effective else "0"
        env_hints["GGML_VK_MTP_SHARE_COMPUTE_BUF"] = "1" if share_compute_buf else "0"

    receipt = {
        "schema": SCHEMA,
        "arch": str(arch),
        "native_mtp_supported": spec["native_mtp_supported"],
        "hidden_size": hidden_i,
        "vocab_size": vocab_i,
        "n_mtp_heads": heads_i,
        "weight_dtype": str(weight_dtype),
        "sharing": {
            "share_embed": bool(share_embed and spec["shared_embed_compatible"]),
            "share_lm_head": bool(share_lm_head_effective),
            "share_compute_buf": bool(share_compute_buf and spec["shared_compute_buf_compatible"]),
        },
        "bytes": {
            "extra_weight_bytes": int(extra_weight_bytes),
            "extra_kv_bytes": int(extra_kv_bytes),
            "total_extra_bytes": int(total_extra_bytes),
            "saved_embed_bytes": int(shared_embed_bytes),
            "saved_lm_head_bytes": int(shared_lm_head_bytes),
            "vram_free_bytes": int(vram),
            "vram_headroom_bytes": int(vram - total_extra_bytes),
        },
        "serve_flags": flags,
        "env_hints": env_hints,
        "required_gguf_keys": list(spec["required_gguf_keys"]),
        "notes": spec["notes"],
    }
    json.dumps(receipt, allow_nan=False)  # strict self-check
    return receipt


def _json_parse_constant(text: str) -> Any:
    raise ValueError("INVALID_JSON_CONSTANT: %s" % text)


def _json_parse_float(text: str) -> float:
    try:
        value = float(text)
    except (ValueError, OverflowError):
        raise ValueError("INVALID_JSON_FLOAT: %r" % text)
    if not math.isfinite(value):
        raise ValueError("INVALID_JSON_FLOAT: non-finite %r" % text)
    return value


def _json_parse_int(text: str) -> int:
    try:
        value = int(text)
    except (ValueError, OverflowError):
        raise ValueError("INVALID_JSON_INT: %r" % text)
    if value < _INT64_MIN or value > _INT64_MAX:
        raise ValueError("INVALID_JSON_INT: integer outside signed int64 bounds")
    return value


def _json_object_pairs_hook(pairs: List[tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("INVALID_JSON_DUPLICATE_KEY: %r" % key)
        obj[key] = value
    return obj


def _read_json_strict(path: str) -> Dict[str, Any]:
    with open(path, "rb") as fh:
        raw = fh.read()
    text = raw.decode("utf-8")
    if text.startswith("\ufeff"):
        raise ValueError("INVALID_JSON_BOM: UTF-8 BOM is not allowed")
    try:
        obj = json.loads(
            text,
            parse_constant=_json_parse_constant,
            parse_float=_json_parse_float,
            parse_int=_json_parse_int,
            object_pairs_hook=_json_object_pairs_hook,
        )
    except RecursionError:
        raise ValueError("INVALID_JSON_RECURSION: JSON input is nested too deeply")
    if not isinstance(obj, dict):
        raise ValueError("INVALID_JSON_ROOT: expected JSON object, got %s" % type(obj).__name__)
    return obj


def _format_plan_text(receipt: Dict[str, Any]) -> str:
    b = receipt["bytes"]
    s = receipt["sharing"]
    lines = [
        "schema: %s" % receipt["schema"],
        "arch: %s (native_mtp_supported=%s)" % (receipt["arch"], receipt["native_mtp_supported"]),
        "dims: hidden_size=%d vocab_size=%d n_mtp_heads=%d weight_dtype=%s" % (
            receipt["hidden_size"], receipt["vocab_size"], receipt["n_mtp_heads"], receipt["weight_dtype"],
        ),
        "sharing: embed=%s lm_head=%s compute_buf=%s" % (
            s["share_embed"], s["share_lm_head"], s["share_compute_buf"],
        ),
        "bytes: weight=%d kv=%d total=%d headroom=%d" % (
            b["extra_weight_bytes"], b["extra_kv_bytes"], b["total_extra_bytes"], b["vram_headroom_bytes"],
        ),
        "serve_flags: %s" % " ".join(receipt["serve_flags"]),
    ]
    return "\n".join(lines)


def _format_validate_text(receipt: Dict[str, Any]) -> str:
    return "arch: %s ok=%s checked_keys=%s" % (
        receipt["arch"], receipt["ok"], ",".join(receipt["checked_keys"]),
    )


_NEXTN_BLK_RE = re.compile(r"^blk\.(\d+)\.nextn\.([a-z0-9_]+)(?:\.weight)?$")
_NEXTN_GLOBAL_NAMES = frozenset({
    "nextn.pre_projection",
    "nextn.pre_projection.weight",
    "nextn.post_projection",
    "nextn.post_projection.weight",
})
_MTP_GENERIC_RE = re.compile(r"(?:^|\.)(?:nextn|mtp)(?:\.|_|$)")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_GGUF_SCALAR_FMTS: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}
_MIN_DRAFT_VOCAB_LIMIT = 256
_MAX_DRAFT_VOCAB_LIMIT = 1048576


def _import_roofline_ceiling() -> Any:
    try:
        from tools.sandrune import roofline_ceiling as rc  # type: ignore
        return rc
    except ImportError:
        import roofline_ceiling as rc  # type: ignore
        return rc


def _read_gguf_nextn_kv(path: Path, max_kv: int = 2048) -> Dict[str, Any]:
    """Read supplementary nextn_predict_layers / vocab metadata not kept by roofline_ceiling."""
    extra: Dict[str, Any] = {}
    try:
        with path.open("rb") as fh:
            hdr = fh.read(24)
            if len(hdr) < 24 or hdr[:4] != b"GGUF":
                return extra
            version, _n_tensors, n_kv = struct.unpack("<IQQ", hdr[4:24])
            if version not in (2, 3) or n_kv > max_kv:
                return extra

            def read_str() -> str:
                raw_len = fh.read(8)
                if len(raw_len) < 8:
                    raise EOFError
                slen = struct.unpack("<Q", raw_len)[0]
                if slen > 65536:
                    fh.seek(slen, os.SEEK_CUR)
                    return ""
                return fh.read(slen).decode("utf-8", errors="replace")

            def skip_val(vtype: int, depth: int = 0) -> Any:
                if depth > 16:
                    raise ValueError("nested gguf array depth limit exceeded")
                if vtype in _GGUF_SCALAR_FMTS:
                    fmt, sz = _GGUF_SCALAR_FMTS[vtype]
                    buf = fh.read(sz)
                    if len(buf) < sz:
                        raise EOFError
                    return struct.unpack(fmt, buf)[0]
                if vtype == 8:
                    return read_str()
                if vtype == 9:
                    abuf = fh.read(12)
                    if len(abuf) < 12:
                        raise EOFError
                    atype, alen = struct.unpack("<IQ", abuf)
                    if atype in _GGUF_SCALAR_FMTS:
                        fh.seek(alen * _GGUF_SCALAR_FMTS[atype][1], os.SEEK_CUR)
                        return None
                    if atype == 8:
                        if alen > 2_000_000:
                            raise ValueError("string array too large")
                        for _ in range(alen):
                            lb = fh.read(8)
                            if len(lb) < 8:
                                raise EOFError
                            fh.seek(struct.unpack("<Q", lb)[0], os.SEEK_CUR)
                        return None
                    if alen > 200_000:
                        raise ValueError("array too large")
                    for _ in range(alen):
                        skip_val(atype, depth + 1)
                    return None
                raise ValueError("unknown gguf type %d" % vtype)

            for _ in range(n_kv):
                k = read_str()
                tbuf = fh.read(4)
                if len(tbuf) < 4:
                    raise EOFError
                vtype = struct.unpack("<I", tbuf)[0]
                v = skip_val(vtype)
                if v is not None and any(
                    k.endswith(s)
                    for s in (
                        ".nextn_predict_layers",
                        ".vocab_size",
                        ".mtp.num_heads",
                        ".hyper_connection_count",
                    )
                ):
                    extra[k] = v
    except (OSError, EOFError, struct.error, ValueError, OverflowError):
        pass
    return extra


def _tensor_by_name(tensors: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {t["name"]: t for t in tensors if isinstance(t, dict) and isinstance(t.get("name"), str)}


def inspect_gguf_mtp_tensors(
    gguf_path: str | Path,
    *,
    vram_free_bytes: Optional[float] = None,
    draft_vocab_limit: Optional[int] = None,
    share_embed: bool = True,
    share_lm_head: bool = True,
    share_compute_buf: bool = True,
    binary: str = "llama-server",
    bench_binary: str = "llama-bench",
    host: str = "127.0.0.1",
    port: int = 8080,
    n_ctx: int = 4096,
    n_gpu_layers: int = -1,
) -> Dict[str, Any]:
    """Inspect a real GGUF header for nextn/mtp tensors and emit runnable serve/bench argv.

    Reads headers and tensor descriptors via roofline_ceiling.read_gguf_header_and_tensors
    without loading model weights. Fails closed on missing/corrupt GGUFs, non-MTP GGUFs,
    missing required glue tensors, hidden/vocab mismatches, or VRAM overflow.
    """
    raw_path = str(gguf_path)
    _check_no_control(raw_path, "gguf_path")
    if not raw_path.strip():
        raise ValueError("INVALID_GGUF_PATH: path must not be empty")
    path = Path(raw_path)
    if not path.is_file():
        raise ValueError("MISSING_GGUF: file not found: %s" % raw_path)

    _check_no_control(binary, "binary")
    _check_no_control(bench_binary, "bench_binary")
    _check_no_control(host, "host")
    if not binary.strip() or not bench_binary.strip():
        raise ValueError("INVALID_BINARY: binary name must not be empty")
    if not host.strip() or any(ch.isspace() for ch in host):
        raise ValueError("INVALID_HOST: %r" % host)
    port_i = _require_int64("port", port, positive=True)
    if port_i > 65535:
        raise ValueError("INVALID_RANGE_PORT: port must be in 1..65535")
    n_ctx_i = _require_int64("n_ctx", n_ctx, positive=True)
    if isinstance(n_gpu_layers, bool) or not isinstance(n_gpu_layers, int) or n_gpu_layers < -1:
        raise ValueError("INVALID_N_GPU_LAYERS: must be an int >= -1")
    for flag_name, flag_val in (
        ("share_embed", share_embed),
        ("share_lm_head", share_lm_head),
        ("share_compute_buf", share_compute_buf),
    ):
        if not isinstance(flag_val, bool):
            raise ValueError("INVALID_TYPE_%s: expected bool" % flag_name.upper())

    rc = _import_roofline_ceiling()
    meta, tensors = rc.read_gguf_header_and_tensors(path)
    version = meta.get("_version")
    if version not in (2, 3) or not tensors:
        raise ValueError("INVALID_GGUF: unreadable or empty GGUF header in %s" % raw_path)

    extra_kv = _read_gguf_nextn_kv(path)
    for k, v in extra_kv.items():
        if k not in meta:
            meta[k] = v

    arch_raw = meta.get("general.architecture")
    arch = str(arch_raw).strip().lower() if isinstance(arch_raw, str) else ""
    if not arch:
        raise ValueError("INVALID_GGUF: missing general.architecture in %s" % raw_path)
    _check_no_control(arch, "arch")

    tmap = _tensor_by_name(tensors)

    # Collect per-block nextn tensors and global/generic MTP tensors.
    mtp_blocks: Dict[int, Dict[str, Dict[str, Any]]] = {}
    global_mtp_tensors: List[Dict[str, Any]] = []
    other_mtp_tensors: List[Dict[str, Any]] = []
    all_mtp_tensors: List[Dict[str, Any]] = []

    for t in tensors:
        name = t["name"]
        m = _NEXTN_BLK_RE.match(name)
        if m:
            blk_idx = int(m.group(1))
            suffix = m.group(2)
            mtp_blocks.setdefault(blk_idx, {})[suffix] = t
            all_mtp_tensors.append(t)
        elif name in _NEXTN_GLOBAL_NAMES:
            global_mtp_tensors.append(t)
            all_mtp_tensors.append(t)
        elif _MTP_GENERIC_RE.search(name):
            other_mtp_tensors.append(t)
            all_mtp_tensors.append(t)

    if not all_mtp_tensors:
        raise ValueError(
            "NO_MTP_TENSORS: no nextn/mtp tensors found in %s (arch=%s)" % (raw_path, arch)
        )

    # Infer model geometry from base tensors first, then metadata fallbacks.
    tok_embd = tmap.get("token_embd.weight")
    out_head = tmap.get("output.weight") or tmap.get("lm_head.weight")
    d2t = tmap.get("d2t.weight")

    n_embd = 0
    if isinstance(meta.get("%s.embedding_length" % arch), int):
        n_embd = int(meta["%s.embedding_length" % arch])
    if n_embd <= 0 and tok_embd is not None and len(tok_embd["dims"]) >= 2:
        n_embd = int(tok_embd["dims"][0])

    n_vocab = 0
    if tok_embd is not None and len(tok_embd["dims"]) >= 2:
        n_vocab = int(tok_embd["dims"][1])
    elif isinstance(meta.get("%s.vocab_size" % arch), int):
        n_vocab = int(meta["%s.vocab_size" % arch])
    elif out_head is not None and len(out_head["dims"]) >= 2:
        n_vocab = int(out_head["dims"][1])

    n_vocab_out = n_vocab
    if d2t is not None and len(d2t["dims"]) >= 1 and int(d2t["dims"][0]) > 0:
        n_vocab_out = int(d2t["dims"][0])
    elif out_head is not None and len(out_head["dims"]) >= 2:
        n_vocab_out = int(out_head["dims"][1])

    if n_embd <= 0:
        raise ValueError("MTP_GEOMETRY_UNKNOWN: could not determine embedding_length for %s" % raw_path)
    if n_vocab <= 0:
        raise ValueError("MTP_GEOMETRY_UNKNOWN: could not determine vocab_size for %s" % raw_path)

    # Validate block count against nextn_predict_layers metadata if present.
    block_indices = sorted(mtp_blocks.keys())
    n_mtp_layers = len(block_indices)
    meta_nextn_layers = meta.get("%s.nextn_predict_layers" % arch)
    if meta_nextn_layers is not None:
        meta_nl = _require_int64("nextn_predict_layers", meta_nextn_layers, positive=True)
        if n_mtp_layers > 0 and meta_nl != n_mtp_layers:
            raise ValueError(
                "MTP_LAYER_COUNT_MISMATCH: metadata %s.nextn_predict_layers=%d != detected nextn blocks=%d"
                % (arch, meta_nl, n_mtp_layers)
            )
        if n_mtp_layers == 0:
            n_mtp_layers = meta_nl

    # Validate required glue tensors and shapes per detected nextn block.
    problems: List[str] = []
    hc_count = meta.get("%s.hyper_connection_count" % arch)
    is_hc_arch = arch.startswith("qwen4exp") or (isinstance(hc_count, int) and hc_count > 1)
    expected_hnorm_dim = n_embd * int(hc_count) if (is_hc_arch and isinstance(hc_count, int) and hc_count > 1) else n_embd

    has_own_embed = False
    has_own_head = False
    own_embed_bytes = 0
    own_head_bytes = 0

    for blk_idx in block_indices:
        bt = mtp_blocks[blk_idx]
        for req in ("eh_proj", "enorm", "hnorm"):
            if req not in bt:
                problems.append("blk.%d missing nextn.%s" % (blk_idx, req))

        eh = bt.get("eh_proj")
        if eh is not None:
            dims = eh["dims"]
            if len(dims) != 2 or int(dims[0]) != 2 * n_embd or int(dims[1]) != n_embd:
                problems.append(
                    "blk.%d nextn.eh_proj dims %s != (%d, %d)"
                    % (blk_idx, tuple(dims), 2 * n_embd, n_embd)
                )

        en = bt.get("enorm")
        if en is not None:
            dims = en["dims"]
            if len(dims) != 1 or int(dims[0]) != n_embd:
                problems.append("blk.%d nextn.enorm dims %s != (%d,)" % (blk_idx, tuple(dims), n_embd))

        hn = bt.get("hnorm")
        if hn is not None:
            dims = hn["dims"]
            if len(dims) != 1:
                problems.append("blk.%d nextn.hnorm rank %d != 1" % (blk_idx, len(dims)))
            elif is_hc_arch and not isinstance(hc_count, int):
                # Without hyper_connection_count metadata, require multiple of n_embd.
                if int(dims[0]) <= 0 or int(dims[0]) % n_embd != 0:
                    problems.append(
                        "blk.%d nextn.hnorm dims %s not a multiple of n_embd=%d"
                        % (blk_idx, tuple(dims), n_embd)
                    )
            elif int(dims[0]) != expected_hnorm_dim:
                problems.append(
                    "blk.%d nextn.hnorm dims %s != (%d,)"
                    % (blk_idx, tuple(dims), expected_hnorm_dim)
                )

        et = bt.get("embed_tokens")
        if et is not None:
            has_own_embed = True
            own_embed_bytes += int(et["nbytes"])
            dims = et["dims"]
            if len(dims) != 2 or int(dims[0]) != n_embd or int(dims[1]) != n_vocab:
                problems.append(
                    "MTP_VOCAB_MISMATCH: blk.%d nextn.embed_tokens dims %s != (%d, %d)"
                    % (blk_idx, tuple(dims), n_embd, n_vocab)
                )

        sh = bt.get("shared_head_head")
        if sh is not None:
            has_own_head = True
            own_head_bytes += int(sh["nbytes"])
            dims = sh["dims"]
            if len(dims) != 2 or int(dims[0]) != n_embd or int(dims[1]) != n_vocab_out:
                problems.append(
                    "MTP_VOCAB_MISMATCH: blk.%d nextn.shared_head_head dims %s != (%d, %d)"
                    % (blk_idx, tuple(dims), n_embd, n_vocab_out)
                )

    # Check base token_embd vs output head alignment when both are present and no d2t map.
    if tok_embd is not None and out_head is not None and d2t is None:
        if len(tok_embd["dims"]) == 2 and len(out_head["dims"]) == 2:
            if int(tok_embd["dims"][0]) != int(out_head["dims"][0]):
                problems.append(
                    "MTP_HIDDEN_MISMATCH: token_embd[0]=%d != output[0]=%d"
                    % (int(tok_embd["dims"][0]), int(out_head["dims"][0]))
                )
            if int(tok_embd["dims"][1]) != int(out_head["dims"][1]):
                problems.append(
                    "MTP_VOCAB_MISMATCH: token_embd[1]=%d != output[1]=%d"
                    % (int(tok_embd["dims"][1]), int(out_head["dims"][1]))
                )

    if problems:
        raise ValueError("INCOMPATIBLE_MTP_GGUF: " + "; ".join(problems))

    # Architecture sharing guardrails.
    spec = ARCH_SPECS.get(arch)
    share_embed_ok = spec["shared_embed_compatible"] if spec else True
    share_lm_head_ok = spec["shared_lm_head_compatible"] if spec else True
    share_compute_ok = spec["shared_compute_buf_compatible"] if spec else True

    if share_embed and not share_embed_ok:
        raise ValueError("SHARED_EMBED_UNSUPPORTED: %s embed layout unsafe to share" % arch)
    if share_lm_head and not share_lm_head_ok:
        raise ValueError("SHARED_LM_HEAD_UNSUPPORTED: %s lm_head layout unsafe to share" % arch)
    if share_compute_buf and not share_compute_ok:
        raise ValueError("SHARED_COMPUTE_BUF_UNSUPPORTED: %s" % arch)

    # Sum exact tensor byte footprints from GGUF descriptors (include full MTP blocks).
    mtp_block_total_bytes = 0
    for blk_idx in block_indices:
        prefix = "blk.%d." % blk_idx
        for t in tensors:
            if t["name"].startswith(prefix):
                mtp_block_total_bytes += int(t["nbytes"])
    extra_global_bytes = sum(int(t["nbytes"]) for t in global_mtp_tensors + other_mtp_tensors)
    raw_mtp_bytes = mtp_block_total_bytes + extra_global_bytes
    saved_embed_bytes = own_embed_bytes if share_embed else 0
    saved_head_bytes = own_head_bytes if share_lm_head else 0
    effective_mtp_weight_bytes = max(0, raw_mtp_bytes - saved_embed_bytes - saved_head_bytes)

    n_heads_eff = max(1, n_mtp_layers)
    kv_per_token = 2 * n_heads_eff * n_embd * 2
    draft_kv_bytes = 0 if share_compute_buf else (kv_per_token * min(n_ctx_i, 2048) + 4 * n_embd * 2048)
    total_extra_bytes = effective_mtp_weight_bytes + draft_kv_bytes

    vram_headroom_bytes: Optional[int] = None
    vram_free_i: Optional[int] = None
    if vram_free_bytes is not None:
        vram_f = _reject_special_float("vram_free_bytes", vram_free_bytes)
        if vram_f <= 0:
            raise ValueError("INVALID_BUDGET: vram_free_bytes must be positive")
        vram_free_i = int(vram_f)
        if total_extra_bytes > vram_f:
            raise ValueError(
                "INFEASIBLE_MTP_VRAM: need %d bytes, have %d" % (total_extra_bytes, vram_free_i)
            )
        vram_headroom_bytes = vram_free_i - total_extra_bytes

    env_hints: Dict[str, str] = {
        "GGML_VK_MTP_SHARE_EMBED": "1" if share_embed else "0",
        "GGML_VK_MTP_SHARE_LM_HEAD": "1" if share_lm_head else "0",
        "GGML_VK_MTP_SHARE_COMPUTE_BUF": "1" if share_compute_buf else "0",
    }
    recommended_vocab_limit: Optional[int] = None
    if draft_vocab_limit is not None:
        dvl = _require_int64("draft_vocab_limit", draft_vocab_limit, positive=True)
        if dvl < _MIN_DRAFT_VOCAB_LIMIT or dvl > _MAX_DRAFT_VOCAB_LIMIT:
            raise ValueError(
                "INVALID_DRAFT_VOCAB_LIMIT: %d must be in %d..%d"
                % (dvl, _MIN_DRAFT_VOCAB_LIMIT, _MAX_DRAFT_VOCAB_LIMIT)
            )
        if dvl > n_vocab_out:
            raise ValueError(
                "INVALID_DRAFT_VOCAB_LIMIT: %d exceeds output vocab %d" % (dvl, n_vocab_out)
            )
        recommended_vocab_limit = dvl
        env_hints["SANDRUNE_DRAFT_VOCAB_LIMIT"] = str(dvl)
        if arch.startswith("qwen4"):
            env_hints["QWEN4_MTP_VOCAB_LIMIT"] = str(dvl)
    elif n_vocab_out > VOCAB_LIMIT_FLAG_THRESHOLD:
        recommended_vocab_limit = VOCAB_LIMIT_FLAG_THRESHOLD
        env_hints["SANDRUNE_DRAFT_VOCAB_LIMIT"] = str(VOCAB_LIMIT_FLAG_THRESHOLD)
        if arch.startswith("qwen4"):
            env_hints["QWEN4_MTP_VOCAB_LIMIT"] = str(VOCAB_LIMIT_FLAG_THRESHOLD)

    # Emit real runnable argv matching common/arg.cpp (--spec-draft-n-max replaces removed --draft-max).
    serve_argv: List[str] = [
        binary.strip(),
        "-m", raw_path,
        "--host", host.strip(),
        "--port", str(port_i),
        "-c", str(n_ctx_i),
    ]
    if n_gpu_layers >= 0:
        serve_argv.extend(["-ngl", str(n_gpu_layers)])
    serve_argv.extend([
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", str(n_heads_eff),
    ])
    if host.strip().lower() in _LOOPBACK_HOSTS:
        serve_argv.extend(["--cors-origins", "localhost"])

    bench_argv: List[str] = [
        bench_binary.strip(),
        "-m", raw_path,
        "-p", "512",
        "-n", "64",
    ]
    if n_gpu_layers >= 0:
        bench_argv.extend(["-ngl", str(n_gpu_layers)])

    receipt: Dict[str, Any] = {
        "schema": SCHEMA,
        "mode": "inspect_gguf",
        "path": raw_path,
        "arch": arch,
        "gguf_version": int(version),
        "n_tensors": len(tensors),
        "hidden_size": n_embd,
        "vocab_size": n_vocab,
        "vocab_out_size": n_vocab_out,
        "has_d2t": d2t is not None,
        "n_mtp_layers": n_heads_eff,
        "mtp_block_indices": block_indices,
        "mtp_tensor_count": len(all_mtp_tensors),
        "mtp_tensor_names": sorted(t["name"] for t in all_mtp_tensors),
        "has_own_embed_tokens": has_own_embed,
        "has_own_shared_head": has_own_head,
        "sharing": {
            "share_embed": bool(share_embed),
            "share_lm_head": bool(share_lm_head),
            "share_compute_buf": bool(share_compute_buf),
        },
        "bytes": {
            "raw_mtp_bytes": raw_mtp_bytes,
            "extra_weight_bytes": effective_mtp_weight_bytes,
            "extra_kv_bytes": draft_kv_bytes,
            "total_extra_bytes": total_extra_bytes,
            "saved_embed_bytes": saved_embed_bytes,
            "saved_lm_head_bytes": saved_head_bytes,
            "vram_free_bytes": vram_free_i,
            "vram_headroom_bytes": vram_headroom_bytes,
        },
        "recommended_draft_vocab_limit": recommended_vocab_limit,
        "download_hint_flags": ["--mtp"],
        "serve_argv": serve_argv,
        "bench_argv": bench_argv,
        "env_hints": env_hints,
        "ok": True,
    }
    json.dumps(receipt, allow_nan=False)
    return receipt


def _format_inspect_text(receipt: Dict[str, Any]) -> str:
    b = receipt["bytes"]
    return "\n".join([
        "schema: %s" % receipt["schema"],
        "arch: %s gguf_v%d blocks=%s" % (
            receipt["arch"], receipt["gguf_version"], receipt["mtp_block_indices"]
        ),
        "dims: hidden_size=%d vocab_size=%d vocab_out_size=%d n_mtp_layers=%d" % (
            receipt["hidden_size"], receipt["vocab_size"], receipt["vocab_out_size"], receipt["n_mtp_layers"]
        ),
        "mtp_tensors: %d total_extra_bytes=%d" % (
            receipt["mtp_tensor_count"], b["total_extra_bytes"]
        ),
        "serve_argv: %s" % " ".join(receipt["serve_argv"]),
        "bench_argv: %s" % " ".join(receipt["bench_argv"]),
    ])


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m tools.sandrune.mtp_planner",
        description="SP-14 multi-arch MTP planner",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan", help="plan an MTP attachment")
    p_plan.add_argument("--arch", required=True)
    p_plan.add_argument("--hidden-size", type=int, required=True)
    p_plan.add_argument("--vocab-size", type=int, required=True)
    p_plan.add_argument("--n-mtp-heads", type=int, default=2)
    p_plan.add_argument("--weight-dtype", default="q8_0")
    p_plan.add_argument("--no-share-embed", action="store_true")
    p_plan.add_argument("--no-share-lm-head", action="store_true")
    p_plan.add_argument("--no-share-compute-buf", action="store_true")
    p_plan.add_argument("--vram-free-bytes", type=float, required=True)
    p_plan.add_argument("--json", action="store_true")
    p_val = sub.add_parser("validate", help="validate GGUF metadata JSON")
    p_val.add_argument("--arch", required=True)
    p_val.add_argument("--meta", required=True, help="path to metadata JSON")
    p_val.add_argument("--json", action="store_true")
    p_ins = sub.add_parser("inspect", help="inspect live GGUF header for nextn/mtp tensors")
    p_ins.add_argument("--gguf", required=True, help="path to GGUF file")
    p_ins.add_argument("--vram-free-bytes", type=float, default=None)
    p_ins.add_argument("--draft-vocab-limit", type=int, default=None)
    p_ins.add_argument("--no-share-embed", action="store_true")
    p_ins.add_argument("--no-share-lm-head", action="store_true")
    p_ins.add_argument("--no-share-compute-buf", action="store_true")
    p_ins.add_argument("--binary", default="llama-server")
    p_ins.add_argument("--bench-binary", default="llama-bench")
    p_ins.add_argument("--host", default="127.0.0.1")
    p_ins.add_argument("--port", type=int, default=8080)
    p_ins.add_argument("--n-ctx", type=int, default=4096)
    p_ins.add_argument("--n-gpu-layers", type=int, default=-1)
    p_ins.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "plan":
            receipt = plan_mtp_attachment(
                args.arch,
                hidden_size=args.hidden_size,
                vocab_size=args.vocab_size,
                n_mtp_heads=args.n_mtp_heads,
                weight_dtype=args.weight_dtype,
                share_embed=not args.no_share_embed,
                share_lm_head=not args.no_share_lm_head,
                share_compute_buf=not args.no_share_compute_buf,
                vram_free_bytes=args.vram_free_bytes,
            )
        elif args.cmd == "inspect":
            receipt = inspect_gguf_mtp_tensors(
                args.gguf,
                vram_free_bytes=args.vram_free_bytes,
                draft_vocab_limit=args.draft_vocab_limit,
                share_embed=not args.no_share_embed,
                share_lm_head=not args.no_share_lm_head,
                share_compute_buf=not args.no_share_compute_buf,
                binary=args.binary,
                bench_binary=args.bench_binary,
                host=args.host,
                port=args.port,
                n_ctx=args.n_ctx,
                n_gpu_layers=args.n_gpu_layers,
            )
        else:
            meta = _read_json_strict(args.meta)
            receipt = validate_mtp_metadata(meta, args.arch)
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        sys.stderr.write("ERROR: %s\n" % exc)
        return 2
    if args.json:
        sys.stdout.write(json.dumps(receipt, indent=2, allow_nan=False, sort_keys=True) + "\n")
    elif args.cmd == "plan":
        sys.stdout.write(_format_plan_text(receipt) + "\n")
    elif args.cmd == "inspect":
        sys.stdout.write(_format_inspect_text(receipt) + "\n")
    else:
        sys.stdout.write(_format_validate_text(receipt) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
