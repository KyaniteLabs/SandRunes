#!/usr/bin/env python3
"""SP-14: multi-arch MTP conversion metadata and shared-buffer planner."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, Dict, List, Optional, Tuple

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

SCHEMA = "sandrune.mtp_planner_sp14.v1"
MTP_GGUF_KEY_TEMPLATE: Tuple[str, ...] = tuple(_pb.load_planner_catalog("mtp_planner_gguf_key_template"))
ARCH_SPECS: Dict[str, Dict[str, Any]] = {
    arch: {**spec, "required_gguf_keys": tuple(spec["required_gguf_keys"])}
    for arch, spec in _pb.load_planner_catalog("mtp_planner_arch_specs").items()
}
WEIGHT_BYTES_PER_ELEM: Dict[str, float] = dict(_pb.load_planner_catalog("mtp_planner_weight_bytes_per_elem"))
_GGUF_SCALAR_FMTS: Dict[int, Tuple[str, int]] = {
    int(k): (v[0], int(v[1])) for k, v in _pb.load_planner_catalog("mtp_planner_gguf_scalar_fmts").items()
}

VOCAB_LIMIT_FLAG_THRESHOLD = 65536
_INT64_MIN, _INT64_MAX = -(1 << 63), (1 << 63) - 1
_NEXTN_BLK_RE = re.compile(r"^blk\.(\d+)\.nextn\.([a-z0-9_]+)(?:\.weight)?$")
_NEXTN_GLOBAL_NAMES = frozenset({
    "nextn.pre_projection", "nextn.pre_projection.weight",
    "nextn.post_projection", "nextn.post_projection.weight",
})
_MTP_GENERIC_RE = re.compile(r"(?:^|\.)(?:nextn|mtp)(?:\.|_|$)")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_MIN_DRAFT_VOCAB_LIMIT, _MAX_DRAFT_VOCAB_LIMIT = 256, 1048576


def _require_int64(name: str, value: Any, *, positive: bool = False) -> int:
    tag = name.upper()
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"INVALID_TYPE_{tag}: expected int, got {type(value).__name__}")
    if value < _INT64_MIN or value > _INT64_MAX:
        raise ValueError(f"INVALID_RANGE_{tag}: integer outside signed int64 bounds")
    if positive and value <= 0:
        raise ValueError(f"INVALID_DIMS_{tag}: must be positive")
    return value


def _reject_special_float(name: str, value: Any) -> float:
    tag = name.upper()
    try:
        return _pb.require_finite_float(value, name)
    except OverflowError as exc:
        raise ValueError(f"INVALID_RANGE_{tag}: magnitude beyond finite float range") from exc
    except ValueError as exc:
        msg = str(exc)
        if "finite number" in msg:
            raise ValueError(f"INVALID_TYPE_{tag}: expected int or float") from exc
        raise ValueError(f"INVALID_{tag}: non-finite") from exc


def _check_no_control(value: str, name: str) -> str:
    if _pb.has_control_chars(value):
        raise ValueError(f"INVALID_{name.upper()}: control characters")
    return value


def _require_bool_flags(flags: Tuple[Tuple[str, Any], ...]) -> None:
    for fname, fval in flags:
        if not isinstance(fval, bool):
            raise ValueError(f"INVALID_TYPE_{fname.upper()}: expected bool, got {type(fval).__name__}")


def _check_sharing_compat(arch: str, spec: Optional[Dict[str, Any]], share_embed: bool, share_lm_head: bool, share_compute_buf: bool) -> None:
    for enabled, key, err in (
        (share_embed, "shared_embed_compatible", f"SHARED_EMBED_UNSUPPORTED: {arch} embed layout unsafe to share"),
        (share_lm_head, "shared_lm_head_compatible", f"SHARED_LM_HEAD_UNSUPPORTED: {arch} lm_head layout unsafe to share"),
        (share_compute_buf, "shared_compute_buf_compatible", f"SHARED_COMPUTE_BUF_UNSUPPORTED: {arch}"),
    ):
        if enabled and spec is not None and not spec[key]:
            raise ValueError(err)


def get_arch_spec(arch: str) -> Dict[str, Any]:
    if not isinstance(arch, str):
        raise ValueError(f"INVALID_TYPE_ARCH: expected str, got {type(arch).__name__}")
    _check_no_control(arch, "arch")
    spec = ARCH_SPECS.get(arch)
    if spec is None:
        raise ValueError(f"UNKNOWN_ARCH: {arch!r} not in {sorted(ARCH_SPECS)}")
    return dict(spec)


def _bytes_per_elem(dtype: str) -> float:
    if not isinstance(dtype, str):
        raise ValueError(f"INVALID_TYPE_WEIGHT_DTYPE: expected str, got {type(dtype).__name__}")
    _check_no_control(dtype, "weight_dtype")
    if dtype not in WEIGHT_BYTES_PER_ELEM:
        raise ValueError(f"UNKNOWN_WEIGHT_DTYPE: {dtype!r}")
    return WEIGHT_BYTES_PER_ELEM[dtype]


def validate_mtp_metadata(meta_dict: Dict[str, Any], arch: str) -> Dict[str, Any]:
    """Validate GGUF metadata for MTP attachment. Raises ValueError fail-closed."""
    if not isinstance(meta_dict, dict):
        raise ValueError(f"INVALID_TYPE_META: expected dict, got {type(meta_dict).__name__}")
    spec = get_arch_spec(arch)
    problems: List[str] = []
    for key in spec["required_gguf_keys"]:
        if key not in meta_dict:
            problems.append(f"missing_key:{key}")
            continue
        val = meta_dict[key]
        if key == f"{arch}.mtp.num_heads":
            try:
                _require_int64(key, val, positive=True)
            except ValueError as exc:
                problems.append(f"bad_value:{key}:{exc}")
        elif not isinstance(val, str):
            problems.append(f"bad_type:{key}:expected str, got {type(val).__name__}")
        else:
            try:
                _check_no_control(val, key)
            except ValueError as exc:
                problems.append(f"bad_value:{key}:{exc}")
            else:
                if not val.strip():
                    problems.append(f"bad_value:{key}:empty string")
    for field in ("hidden_size", "vocab_size"):
        key = f"{arch}.{field}"
        if key not in meta_dict:
            continue
        try:
            got = _require_int64(key, meta_dict[key], positive=True)
        except ValueError as exc:
            problems.append(f"bad_value:{key}:{exc}")
        else:
            if got != spec[field]:
                problems.append(f"mismatch:{field} {got} != catalog {spec[field]}")
    if problems:
        raise ValueError("INCOMPATIBLE_MTP_METADATA: " + "; ".join(problems))
    return {"arch": arch, "ok": True, "checked_keys": list(spec["required_gguf_keys"])}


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
    """Plan an MTP attachment for `arch` and return a strict-JSON receipt."""
    spec = get_arch_spec(arch)
    hidden_i = _require_int64("hidden_size", hidden_size, positive=True)
    vocab_i = _require_int64("vocab_size", vocab_size, positive=True)
    heads_i = _require_int64("n_mtp_heads", n_mtp_heads, positive=True)
    vram = _reject_special_float("vram_free_bytes", vram_free_bytes)
    if vram <= 0:
        raise ValueError("INVALID_BUDGET: vram_free_bytes must be positive")
    _require_bool_flags((("share_embed", share_embed), ("share_lm_head", share_lm_head), ("share_compute_buf", share_compute_buf)))
    bpe = _bytes_per_elem(weight_dtype)

    head_bytes = heads_i * (12 * hidden_i * hidden_i * bpe + 8.0 * hidden_i)
    eh_proj_bytes = 2 * hidden_i * hidden_i * bpe
    enorm_hnorm_bytes = 8.0 * hidden_i
    own_embed_bytes = own_lm_head_bytes = hidden_i * vocab_i * bpe
    glue_bytes = head_bytes + eh_proj_bytes + enorm_hnorm_bytes
    raw_weight_bytes = glue_bytes + own_embed_bytes + own_lm_head_bytes

    _check_sharing_compat(arch, spec, share_embed, share_lm_head, share_compute_buf)
    shared_embed_bytes = own_embed_bytes if share_embed else 0.0
    shared_lm_head_bytes = own_lm_head_bytes if share_lm_head else 0.0
    extra_weight_bytes = max(raw_weight_bytes - shared_embed_bytes - shared_lm_head_bytes, glue_bytes)
    extra_kv_bytes = 0 if share_compute_buf else (4 * heads_i * hidden_i * 2048 + 4 * hidden_i * 2048)
    total_extra_bytes = extra_weight_bytes + extra_kv_bytes
    if total_extra_bytes > vram:
        raise ValueError(f"INFEASIBLE_MTP_VRAM: need {int(total_extra_bytes)} bytes, have {int(vram)}")

    share_lm_head_eff = share_lm_head and spec["shared_lm_head_compatible"]
    flags = ["--spec-type draft-mtp", f"--draft-max {heads_i}"]
    if vocab_i > VOCAB_LIMIT_FLAG_THRESHOLD:
        flags.append(f"--draft-vocab-limit {VOCAB_LIMIT_FLAG_THRESHOLD}")
    env_hints = {}
    if share_embed or share_lm_head_eff or share_compute_buf:
        env_hints = {
            "GGML_VK_MTP_SHARE_EMBED": "1" if share_embed else "0",
            "GGML_VK_MTP_SHARE_LM_HEAD": "1" if share_lm_head_eff else "0",
            "GGML_VK_MTP_SHARE_COMPUTE_BUF": "1" if share_compute_buf else "0",
        }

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
            "share_lm_head": bool(share_lm_head_eff),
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
    json.dumps(receipt, allow_nan=False)
    return receipt


def _json_parse_float(text: str) -> float:
    try:
        val = float(text)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"INVALID_JSON_FLOAT: {text!r}") from exc
    if not (val == val and abs(val) != float("inf")):
        raise ValueError(f"INVALID_JSON_FLOAT: non-finite {text!r}")
    return val


def _json_parse_int(text: str) -> int:
    val = int(text)
    if val < _INT64_MIN or val > _INT64_MAX:
        raise ValueError("INVALID_JSON_INT: integer outside signed int64 bounds")
    return val


def _read_json_strict(path: str) -> Dict[str, Any]:
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8")
    if text.startswith("\ufeff"):
        raise ValueError("INVALID_JSON_BOM: UTF-8 BOM is not allowed")
    try:
        obj = json.loads(
            text,
            parse_constant=lambda t: (_ for _ in ()).throw(ValueError(f"INVALID_JSON_CONSTANT: {t}")),
            parse_float=_json_parse_float,
            parse_int=_json_parse_int,
            object_pairs_hook=_pb.reject_duplicate_json_keys,
        )
    except RecursionError as exc:
        raise ValueError("INVALID_JSON_RECURSION: JSON input is nested too deeply") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"INVALID_JSON_ROOT: expected JSON object, got {type(obj).__name__}")
    return obj


def _format_plan_text(receipt: Dict[str, Any]) -> str:
    b, s = receipt["bytes"], receipt["sharing"]
    return "\n".join([
        f"schema: {receipt['schema']}",
        f"arch: {receipt['arch']} (native_mtp_supported={receipt['native_mtp_supported']})",
        f"dims: hidden_size={receipt['hidden_size']} vocab_size={receipt['vocab_size']} n_mtp_heads={receipt['n_mtp_heads']} weight_dtype={receipt['weight_dtype']}",
        f"sharing: embed={s['share_embed']} lm_head={s['share_lm_head']} compute_buf={s['share_compute_buf']}",
        f"bytes: weight={b['extra_weight_bytes']} kv={b['extra_kv_bytes']} total={b['total_extra_bytes']} headroom={b['vram_headroom_bytes']}",
        f"serve_flags: {' '.join(receipt['serve_flags'])}",
    ])


def _format_validate_text(receipt: Dict[str, Any]) -> str:
    return f"arch: {receipt['arch']} ok={receipt['ok']} checked_keys={','.join(receipt['checked_keys'])}"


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
    wanted = (".nextn_predict_layers", ".vocab_size", ".mtp.num_heads", ".hyper_connection_count")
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
                raise ValueError(f"unknown gguf type {vtype}")

            for _ in range(n_kv):
                k = read_str()
                tbuf = fh.read(4)
                if len(tbuf) < 4:
                    raise EOFError
                v = skip_val(struct.unpack("<I", tbuf)[0])
                if v is not None and any(k.endswith(s) for s in wanted):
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
    """Inspect a live GGUF header for nextn/mtp tensors and emit runnable serve/bench argv."""
    raw_path = str(gguf_path)
    _check_no_control(raw_path, "gguf_path")
    if not raw_path.strip():
        raise ValueError("INVALID_GGUF_PATH: path must not be empty")
    path = Path(raw_path)
    if not path.is_file():
        raise ValueError(f"MISSING_GGUF: file not found: {raw_path}")
    for lbl, val in (("binary", binary), ("bench_binary", bench_binary), ("host", host)):
        _check_no_control(val, lbl)
    if not binary.strip() or not bench_binary.strip():
        raise ValueError("INVALID_BINARY: binary name must not be empty")
    if not host.strip() or any(ch.isspace() for ch in host):
        raise ValueError(f"INVALID_HOST: {host!r}")
    port_i = _require_int64("port", port, positive=True)
    if port_i > 65535:
        raise ValueError("INVALID_RANGE_PORT: port must be in 1..65535")
    n_ctx_i = _require_int64("n_ctx", n_ctx, positive=True)
    if isinstance(n_gpu_layers, bool) or not isinstance(n_gpu_layers, int) or n_gpu_layers < -1:
        raise ValueError("INVALID_N_GPU_LAYERS: must be an int >= -1")
    _require_bool_flags((("share_embed", share_embed), ("share_lm_head", share_lm_head), ("share_compute_buf", share_compute_buf)))

    meta, tensors = _import_roofline_ceiling().read_gguf_header_and_tensors(path)
    version = meta.get("_version")
    if version not in (2, 3) or not tensors:
        raise ValueError(f"INVALID_GGUF: unreadable or empty GGUF header in {raw_path}")
    for k, v in _read_gguf_nextn_kv(path).items():
        meta.setdefault(k, v)
    arch_raw = meta.get("general.architecture")
    arch = str(arch_raw).strip().lower() if isinstance(arch_raw, str) else ""
    if not arch:
        raise ValueError(f"INVALID_GGUF: missing general.architecture in {raw_path}")
    _check_no_control(arch, "arch")

    tmap = _tensor_by_name(tensors)
    mtp_blocks: Dict[int, Dict[str, Dict[str, Any]]] = {}
    global_mtp: List[Dict[str, Any]] = []
    other_mtp: List[Dict[str, Any]] = []
    all_mtp: List[Dict[str, Any]] = []
    for t in tensors:
        name = t["name"]
        m = _NEXTN_BLK_RE.match(name)
        if m:
            mtp_blocks.setdefault(int(m.group(1)), {})[m.group(2)] = t
            all_mtp.append(t)
        elif name in _NEXTN_GLOBAL_NAMES:
            global_mtp.append(t)
            all_mtp.append(t)
        elif _MTP_GENERIC_RE.search(name):
            other_mtp.append(t)
            all_mtp.append(t)
    if not all_mtp:
        raise ValueError(f"NO_MTP_TENSORS: no nextn/mtp tensors found in {raw_path} (arch={arch})")

    tok_embd = tmap.get("token_embd.weight")
    out_head = tmap.get("output.weight") or tmap.get("lm_head.weight")
    d2t = tmap.get("d2t.weight")
    n_embd = int(meta[f"{arch}.embedding_length"]) if isinstance(meta.get(f"{arch}.embedding_length"), int) else 0
    if n_embd <= 0 and tok_embd is not None and len(tok_embd["dims"]) >= 2:
        n_embd = int(tok_embd["dims"][0])
    if tok_embd is not None and len(tok_embd["dims"]) >= 2:
        n_vocab = int(tok_embd["dims"][1])
    elif isinstance(meta.get(f"{arch}.vocab_size"), int):
        n_vocab = int(meta[f"{arch}.vocab_size"])
    elif out_head is not None and len(out_head["dims"]) >= 2:
        n_vocab = int(out_head["dims"][1])
    else:
        n_vocab = 0
    n_vocab_out = (
        int(d2t["dims"][0]) if (d2t is not None and len(d2t["dims"]) >= 1 and int(d2t["dims"][0]) > 0)
        else (int(out_head["dims"][1]) if (out_head is not None and len(out_head["dims"]) >= 2) else n_vocab)
    )
    if n_embd <= 0:
        raise ValueError(f"MTP_GEOMETRY_UNKNOWN: could not determine embedding_length for {raw_path}")
    if n_vocab <= 0:
        raise ValueError(f"MTP_GEOMETRY_UNKNOWN: could not determine vocab_size for {raw_path}")

    block_indices = sorted(mtp_blocks)
    n_mtp_layers = len(block_indices)
    meta_nl_raw = meta.get(f"{arch}.nextn_predict_layers")
    if meta_nl_raw is not None:
        meta_nl = _require_int64("nextn_predict_layers", meta_nl_raw, positive=True)
        if n_mtp_layers > 0 and meta_nl != n_mtp_layers:
            raise ValueError(f"MTP_LAYER_COUNT_MISMATCH: metadata {arch}.nextn_predict_layers={meta_nl} != detected nextn blocks={n_mtp_layers}")
        if n_mtp_layers == 0:
            n_mtp_layers = meta_nl

    problems: List[str] = []
    hc_count = meta.get(f"{arch}.hyper_connection_count")
    is_hc_arch = arch.startswith("qwen4exp") or (isinstance(hc_count, int) and hc_count > 1)
    expected_hnorm = n_embd * int(hc_count) if (is_hc_arch and isinstance(hc_count, int) and hc_count > 1) else n_embd
    has_own_embed = has_own_head = False
    own_embed_bytes = own_head_bytes = 0

    for blk_idx in block_indices:
        bt = mtp_blocks[blk_idx]
        for req in ("eh_proj", "enorm", "hnorm"):
            if req not in bt:
                problems.append(f"blk.{blk_idx} missing nextn.{req}")
        for tname, expected, tag in (
            ("eh_proj", (2 * n_embd, n_embd), ""),
            ("enorm", (n_embd,), ""),
            ("embed_tokens", (n_embd, n_vocab), "MTP_VOCAB_MISMATCH: "),
            ("shared_head_head", (n_embd, n_vocab_out), "MTP_VOCAB_MISMATCH: "),
        ):
            ten = bt.get(tname)
            if ten is None:
                continue
            if tname == "embed_tokens":
                has_own_embed = True
                own_embed_bytes += int(ten["nbytes"])
            elif tname == "shared_head_head":
                has_own_head = True
                own_head_bytes += int(ten["nbytes"])
            dims = tuple(int(d) for d in ten["dims"])
            if dims != expected:
                problems.append(f"{tag}blk.{blk_idx} nextn.{tname} dims {dims} != {expected}")
        hn = bt.get("hnorm")
        if hn is not None:
            dims = hn["dims"]
            if len(dims) != 1:
                problems.append(f"blk.{blk_idx} nextn.hnorm rank {len(dims)} != 1")
            elif is_hc_arch and not isinstance(hc_count, int):
                if int(dims[0]) <= 0 or int(dims[0]) % n_embd != 0:
                    problems.append(f"blk.{blk_idx} nextn.hnorm dims {tuple(dims)} not a multiple of n_embd={n_embd}")
            elif int(dims[0]) != expected_hnorm:
                problems.append(f"blk.{blk_idx} nextn.hnorm dims {tuple(dims)} != ({expected_hnorm},)")

    if tok_embd is not None and out_head is not None and d2t is None and len(tok_embd["dims"]) == 2 and len(out_head["dims"]) == 2:
        if int(tok_embd["dims"][0]) != int(out_head["dims"][0]):
            problems.append(f"MTP_HIDDEN_MISMATCH: token_embd[0]={int(tok_embd['dims'][0])} != output[0]={int(out_head['dims'][0])}")
        if int(tok_embd["dims"][1]) != int(out_head["dims"][1]):
            problems.append(f"MTP_VOCAB_MISMATCH: token_embd[1]={int(tok_embd['dims'][1])} != output[1]={int(out_head['dims'][1])}")
    if problems:
        raise ValueError("INCOMPATIBLE_MTP_GGUF: " + "; ".join(problems))

    _check_sharing_compat(arch, ARCH_SPECS.get(arch), share_embed, share_lm_head, share_compute_buf)
    prefixes = tuple(f"blk.{i}." for i in block_indices)
    raw_mtp_bytes = sum(int(t["nbytes"]) for t in tensors if t["name"].startswith(prefixes)) + sum(int(t["nbytes"]) for t in global_mtp + other_mtp)
    saved_embed_bytes = own_embed_bytes if share_embed else 0
    saved_head_bytes = own_head_bytes if share_lm_head else 0
    eff_weight_bytes = max(0, raw_mtp_bytes - saved_embed_bytes - saved_head_bytes)
    n_heads_eff = max(1, n_mtp_layers)
    draft_kv_bytes = 0 if share_compute_buf else (4 * n_heads_eff * n_embd * min(n_ctx_i, 2048) + 4 * n_embd * 2048)
    total_extra_bytes = eff_weight_bytes + draft_kv_bytes

    vram_headroom_bytes: Optional[int] = None
    vram_free_i: Optional[int] = None
    if vram_free_bytes is not None:
        vram_f = _reject_special_float("vram_free_bytes", vram_free_bytes)
        if vram_f <= 0:
            raise ValueError("INVALID_BUDGET: vram_free_bytes must be positive")
        vram_free_i = int(vram_f)
        if total_extra_bytes > vram_f:
            raise ValueError(f"INFEASIBLE_MTP_VRAM: need {total_extra_bytes} bytes, have {vram_free_i}")
        vram_headroom_bytes = vram_free_i - total_extra_bytes

    env_hints = {
        "GGML_VK_MTP_SHARE_EMBED": "1" if share_embed else "0",
        "GGML_VK_MTP_SHARE_LM_HEAD": "1" if share_lm_head else "0",
        "GGML_VK_MTP_SHARE_COMPUTE_BUF": "1" if share_compute_buf else "0",
    }
    rec_dvl: Optional[int] = None
    if draft_vocab_limit is not None:
        dvl = _require_int64("draft_vocab_limit", draft_vocab_limit, positive=True)
        if not (_MIN_DRAFT_VOCAB_LIMIT <= dvl <= _MAX_DRAFT_VOCAB_LIMIT):
            raise ValueError(f"INVALID_DRAFT_VOCAB_LIMIT: {dvl} must be in {_MIN_DRAFT_VOCAB_LIMIT}..{_MAX_DRAFT_VOCAB_LIMIT}")
        if dvl > n_vocab_out:
            raise ValueError(f"INVALID_DRAFT_VOCAB_LIMIT: {dvl} exceeds output vocab {n_vocab_out}")
        rec_dvl = dvl
    elif n_vocab_out > VOCAB_LIMIT_FLAG_THRESHOLD:
        rec_dvl = VOCAB_LIMIT_FLAG_THRESHOLD
    if rec_dvl is not None:
        env_hints["SANDRUNE_DRAFT_VOCAB_LIMIT"] = str(rec_dvl)
        if arch.startswith("qwen4"):
            env_hints["QWEN4_MTP_VOCAB_LIMIT"] = str(rec_dvl)

    ngl_args = ["-ngl", str(n_gpu_layers)] if n_gpu_layers >= 0 else []
    serve_argv = [binary.strip(), "-m", raw_path, "--host", host.strip(), "--port", str(port_i), "-c", str(n_ctx_i), *ngl_args, "--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_heads_eff)]
    if host.strip().lower() in _LOOPBACK_HOSTS:
        serve_argv.extend(["--cors-origins", "localhost"])
    bench_argv = [bench_binary.strip(), "-m", raw_path, "-p", "512", "-n", "64", *ngl_args]

    receipt = {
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
        "mtp_tensor_count": len(all_mtp),
        "mtp_tensor_names": sorted(t["name"] for t in all_mtp),
        "has_own_embed_tokens": has_own_embed,
        "has_own_shared_head": has_own_head,
        "sharing": {"share_embed": bool(share_embed), "share_lm_head": bool(share_lm_head), "share_compute_buf": bool(share_compute_buf)},
        "bytes": {
            "raw_mtp_bytes": raw_mtp_bytes,
            "extra_weight_bytes": eff_weight_bytes,
            "extra_kv_bytes": draft_kv_bytes,
            "total_extra_bytes": total_extra_bytes,
            "saved_embed_bytes": saved_embed_bytes,
            "saved_lm_head_bytes": saved_head_bytes,
            "vram_free_bytes": vram_free_i,
            "vram_headroom_bytes": vram_headroom_bytes,
        },
        "recommended_draft_vocab_limit": rec_dvl,
        "download_hint_flags": ["--mtp"],
        "serve_argv": serve_argv,
        "bench_argv": bench_argv,
        "env_hints": env_hints,
        "ok": True,
    }
    json.dumps(receipt, allow_nan=False)
    return receipt


def _format_inspect_text(receipt: Dict[str, Any]) -> str:
    return "\n".join([
        f"schema: {receipt['schema']}",
        f"arch: {receipt['arch']} gguf_v{receipt['gguf_version']} blocks={receipt['mtp_block_indices']}",
        f"dims: hidden_size={receipt['hidden_size']} vocab_size={receipt['vocab_size']} vocab_out_size={receipt['vocab_out_size']} n_mtp_layers={receipt['n_mtp_layers']}",
        f"mtp_tensors: {receipt['mtp_tensor_count']} total_extra_bytes={receipt['bytes']['total_extra_bytes']}",
        f"serve_argv: {' '.join(receipt['serve_argv'])}",
        f"bench_argv: {' '.join(receipt['bench_argv'])}",
    ])


def _add_args(p: argparse.ArgumentParser, specs: Tuple[Tuple[str, Dict[str, Any]], ...]) -> None:
    for flag, kw in specs:
        p.add_argument(flag, **kw)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m tools.sandrune.mtp_planner", description="SP-14 multi-arch MTP planner")
    sub = parser.add_subparsers(dest="cmd", required=True)
    share_flags = (
        ("--no-share-embed", {"action": "store_true"}),
        ("--no-share-lm-head", {"action": "store_true"}),
        ("--no-share-compute-buf", {"action": "store_true"}),
    )
    _add_args(sub.add_parser("plan", help="plan an MTP attachment"), (
        ("--arch", {"required": True}), ("--hidden-size", {"type": int, "required": True}),
        ("--vocab-size", {"type": int, "required": True}), ("--n-mtp-heads", {"type": int, "default": 2}),
        ("--weight-dtype", {"default": "q8_0"}), *share_flags,
        ("--vram-free-bytes", {"type": float, "required": True}), ("--json", {"action": "store_true"}),
    ))
    _add_args(sub.add_parser("validate", help="validate GGUF metadata JSON"), (
        ("--arch", {"required": True}), ("--meta", {"required": True, "help": "path to metadata JSON"}), ("--json", {"action": "store_true"}),
    ))
    _add_args(sub.add_parser("inspect", help="inspect live GGUF header for nextn/mtp tensors"), (
        ("--gguf", {"required": True, "help": "path to GGUF file"}), ("--vram-free-bytes", {"type": float, "default": None}),
        ("--draft-vocab-limit", {"type": int, "default": None}), *share_flags,
        ("--binary", {"default": "llama-server"}), ("--bench-binary", {"default": "llama-bench"}),
        ("--host", {"default": "127.0.0.1"}), ("--port", {"type": int, "default": 8080}),
        ("--n-ctx", {"type": int, "default": 4096}), ("--n-gpu-layers", {"type": int, "default": -1}), ("--json", {"action": "store_true"}),
    ))
    args = parser.parse_args(argv)
    try:
        if args.cmd == "plan":
            receipt = plan_mtp_attachment(
                args.arch, hidden_size=args.hidden_size, vocab_size=args.vocab_size, n_mtp_heads=args.n_mtp_heads,
                weight_dtype=args.weight_dtype, share_embed=not args.no_share_embed,
                share_lm_head=not args.no_share_lm_head, share_compute_buf=not args.no_share_compute_buf,
                vram_free_bytes=args.vram_free_bytes,
            )
            fmt = _format_plan_text
        elif args.cmd == "inspect":
            receipt = inspect_gguf_mtp_tensors(
                args.gguf, vram_free_bytes=args.vram_free_bytes, draft_vocab_limit=args.draft_vocab_limit,
                share_embed=not args.no_share_embed, share_lm_head=not args.no_share_lm_head,
                share_compute_buf=not args.no_share_compute_buf, binary=args.binary, bench_binary=args.bench_binary,
                host=args.host, port=args.port, n_ctx=args.n_ctx, n_gpu_layers=args.n_gpu_layers,
            )
            fmt = _format_inspect_text
        else:
            receipt = validate_mtp_metadata(_read_json_strict(args.meta), args.arch)
            fmt = _format_validate_text
    except (ValueError, OSError, UnicodeDecodeError, OverflowError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2
    sys.stdout.write((_pb.dumps_strict_json(receipt) if args.json else fmt(receipt)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
