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
import sys
from typing import Any, Dict, List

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
    else:
        sys.stdout.write(_format_validate_text(receipt) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
