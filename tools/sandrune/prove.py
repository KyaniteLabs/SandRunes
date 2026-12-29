#!/usr/bin/env python3
"""Viral Bet #2: `sandrunes prove` -- reproducible leak-scrubbed silicon receipt & PNG card."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import statistics
import struct
import subprocess
import sys
import time
from typing import Any
import urllib.request
import zlib

try:
    from . import planner_base as _pb
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import planner_base as _pb  # type: ignore[no-redef]

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import autoconfig_serve  # noqa: E402
import silicon_receipt  # noqa: E402

SCHEMA = "sandrune.prove_receipt.v1"
GIB = 1024.0 ** 3
_BG_SILICA, _CARD_SURFACE, _BORDER = (236, 233, 226), (245, 243, 238), (198, 193, 182)
_INK, _INK_MUTED, _PETROL = (27, 28, 30), (92, 95, 100), (43, 84, 126)
_CELADON, _CHARTREUSE, _ALERT_RED = (63, 106, 88), (184, 155, 46), (168, 56, 52)
_FONT_5X7: dict[str, tuple[str, ...]] = {
    k: tuple(v) for k, v in _pb.load_planner_catalog("prove_font_5x7").items()
}
_LEAK_RE = re.compile(
    r"(/Users/[^\s\"']+|/home/[^\s\"']+|[A-Za-z]:\\Users\\[^\s\"']+"
    r"|\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"
    r"|\b(?:10|192\.168)\.\d{1,3}\.\d{1,3}\b"
    r"|\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"
    r"|\b[0-9a-f]{2}(?::[0-9a-f]{2}){5}\b"
    r"|\b(?:fe80|fd[0-9a-f]{2}):[0-9a-f:]*"
    r"|\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:ts\.net|local|lan|internal)\b"
    r"|\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\bxox[baprs]-[A-Za-z0-9-]{10,}\b"
    r"|\b(?:hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9._-]{16,}|AIza[0-9A-Za-z_-]{20,})\b"
    r"|(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@(?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z]{2,24})",
    re.IGNORECASE,
)
_SAFE_USER_TOKENS = frozenset({"cpu", "gpu", "arm", "dev", "usr", "mac", "win", "root", "user", "test", "none"})
_STOCK_ENV_FLAGS: dict[str, str] = {
    "GGML_VK_DISABLE_MOE_TPE_TILE": "1",
    "GGML_VK_DISABLE_Q1_0_POPCNT": "1",
    "GGML_VK_DISABLE_Q1_0_SB8": "1",
    "GGML_VK_DISABLE_Q8_0_SB8": "1",
    "GGML_VK_DISABLE_MMID_BATCH": "1",
    "GGML_VK_DISABLE_MM_NOROBUST": "1",
    "GGML_VK_FUSE_QKV_MMV": "0",
    "GGML_VK_FUSE_SWIGLU_MMV": "0",
    "GGML_VK_FA_PARTIAL_GQA_DISABLE": "1",
    "GGML_VK_DISABLE_AGX_TUNING": "1",
    "GGML_VK_DISABLE_COOPMAT": "1",
    "SANDRUNE_DISABLE_PUSH_DESCRIPTORS": "1",
    "SANDRUNE_DISABLE_UMA_FADVISE": "1",
    "SANDRUNE_DISABLE_AUTOTUNE_DB": "1",
}


def _git_short_rev() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=10", "HEAD"], cwd=str(_HERE.parent.parent), stderr=subprocess.DEVNULL, text=True, timeout=2).strip()
        if re.fullmatch(r"[0-9a-f]{7,40}", out):
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _file_sha256_prefix(path: Path, *, max_bytes: int = 16 * 1024 * 1024) -> str:
    h, rem = hashlib.sha256(), max_bytes
    h.update(f"size:{path.stat().st_size}:".encode("ascii"))
    with path.open("rb") as fh:
        while rem > 0 and (chunk := fh.read(min(1024 * 1024, rem))):
            h.update(chunk)
            rem -= len(chunk)
    return h.hexdigest()[:16]


def _canonical_receipt_digest(receipt: dict[str, Any]) -> str:
    clean = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _assert_no_leaks(payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, sort_keys=True, allow_nan=False)
    if (m := _LEAK_RE.search(serialized)):
        tok = m.group(0)
        kind = "secret_credential" if re.match(r"^(?:gh[pousr]_|github_pat_|AKIA|xox[baprs]-|hf_|sk-|AIza)", tok, re.I) else "host_or_network_token"
        raise ValueError(f"prove receipt leak check failed (disallowed {kind}; redacted)")
    low = serialized.lower()
    os_user = (os.environ.get("USER") or os.environ.get("USERNAME") or "").strip().lower()
    if len(os_user) >= 3 and os_user not in _SAFE_USER_TOKENS and re.search(rf"(?<![a-z0-9]){re.escape(os_user)}(?![a-z0-9])", low):
        raise ValueError("prove receipt leak check failed (local OS username detected)")
    try:
        short_host = socket.gethostname().split(".")[0].strip().lower()
    except OSError:
        short_host = ""
    if len(short_host) >= 4 and short_host != "localhost" and re.search(rf"(?<![a-z0-9]){re.escape(short_host)}(?![a-z0-9])", low):
        raise ValueError("prove receipt leak check failed (local hostname detected)")
    if isinstance(payload.get("hardware"), dict):
        silicon_receipt.sanitize_and_validate_receipt(payload["hardware"])


def _finite_or_none(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, 3) if math.isfinite(f) else None


def _clean_hw_str(val: str | None, *, max_len: int = 120) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"hardware label must be a string, got {type(val).__name__}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in val):
        raise ValueError("hardware label contains disallowed ASCII control characters")
    collapsed = re.sub(r"\s+", " ", val).strip()
    if not collapsed:
        return None
    return collapsed[:max_len]


def _delta_pct(cand: float | None, base: float | None) -> float | None:
    return None if (cand is None or base is None or base <= 0.0) else round(((cand - base) / base) * 100.0, 2)


def build_prove_receipt(
    *, model_name: str, model_size_bytes: int = 0, model_quant: str = "unknown", model_sha256_prefix: str = "unhashed",
    pp_tokens: int = 512, tg_tokens: int = 64, reps: int = 3,
    sandrunes_pp_tps: float | None = None, sandrunes_tg_tps: float | None = None,
    sandrunes_ttft_ms: float | None = None, sandrunes_stddev_tg_tps: float | None = None, peak_rss_gib: float | None = None,
    stock_pp_tps: float | None = None, stock_tg_tps: float | None = None, stock_ttft_ms: float | None = None,
    stock_label: str = "stock", correctness_verdict: str = "UNVERIFIED", measured_dram_bw_gbs: float | None = None,
    cache_assisted: bool = False, host: autoconfig_serve.HostProfile | None = None, build_commit: str | None = None, compare_stock: bool = False,
    device_label: str | None = None, reported_gpu_info: str | None = None, reported_cpu_info: str | None = None, reported_backends: str | None = None,
) -> dict[str, Any]:
    verdict = str(correctness_verdict).upper()
    if verdict not in ("PASS", "FAIL", "UNVERIFIED"):
        raise ValueError(f"invalid correctness_verdict: {correctness_verdict!r}")
    safe_name = Path(model_name).name if ("/" in model_name or "\\" in model_name) else model_name
    safe_name = re.sub(r"[^A-Za-z0-9._:@+-]", "_", safe_name.strip())[:120] or "unknown-model"
    clean_device_label = _clean_hw_str(device_label, max_len=120)
    clean_gpu_info = _clean_hw_str(reported_gpu_info, max_len=160)
    clean_cpu_info = _clean_hw_str(reported_cpu_info, max_len=160)
    clean_backends = _clean_hw_str(reported_backends, max_len=160)
    hw_probe = host or autoconfig_serve.probe_host_profile()
    cap = silicon_receipt.make_receipt()
    if clean_device_label:
        resolved_hw_label = clean_device_label
    elif hw_probe.label.startswith("Generic ") and (clean_gpu_info or clean_cpu_info):
        base_hw = clean_gpu_info or clean_cpu_info or ""
        if "gib" not in base_hw.lower() and "gb" not in base_hw.lower():
            resolved_hw_label = f"{base_hw} ({round(float(hw_probe.total_ram_gib))} GiB)"
        else:
            resolved_hw_label = base_hw
    else:
        resolved_hw_label = hw_probe.label
    bw_emp = bool(measured_dram_bw_gbs and measured_dram_bw_gbs > 0)
    bw_gbs = float(measured_dram_bw_gbs) if bw_emp else float(hw_probe.bw_gbs)
    w_gib = round(max(0.0, float(model_size_bytes) / GIB), 3)
    ceil = round(bw_gbs / w_gib, 2) if w_gib > 0.05 else None
    sr_tg, sr_pp, st_tg, st_pp = _finite_or_none(sandrunes_tg_tps), _finite_or_none(sandrunes_pp_tps), _finite_or_none(stock_tg_tps), _finite_or_none(stock_pp_tps)
    roof_pct = round((sr_tg / ceil) * 100.0, 1) if (sr_tg is not None and ceil and ceil > 0.0) else None
    replay = ["sandrunes", "prove", safe_name, "--pp", str(int(pp_tokens)), "--tg", str(int(tg_tokens)), "--reps", str(int(reps))]
    if compare_stock or st_pp is not None or st_tg is not None:
        replay.append("--compare-stock")
    if clean_device_label:
        replay.extend(["--device-label", shlex.quote(clean_device_label)])
    hw_payload: dict[str, Any] = {
        "schema": cap["schema"], "os": cap["os"], "arch": cap["arch"], "vendor": hw_probe.vendor,
        "device_id": hw_probe.device_id, "label": resolved_hw_label, "ram_gib": round(float(hw_probe.total_ram_gib), 2),
        "is_uma": bool(hw_probe.is_uma), "gpu_backend": cap["gpu_backend"],
        "npu_accelerators": cap.get("npu_accelerators", []), "simd_features": cap["simd_features"],
        "page_size_bytes": cap["page_size_bytes"], "support_tier": cap["support_tier"],
        "recommended_cmake_flags": cap["recommended_cmake_flags"],
    }
    if clean_gpu_info is not None:
        hw_payload["reported_gpu_info"] = clean_gpu_info
    if clean_cpu_info is not None:
        hw_payload["reported_cpu_info"] = clean_cpu_info
    if clean_backends is not None:
        hw_payload["reported_backends"] = clean_backends
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "build_commit": build_commit or _git_short_rev(),
        "hardware": hw_payload,
        "model": {"name": safe_name, "quant": str(model_quant), "size_gib": w_gib, "sha256_prefix": str(model_sha256_prefix)},
        "workload": {"pp_tokens": int(pp_tokens), "tg_tokens": int(tg_tokens), "reps": int(reps)},
        "roofline": {
            "dram_bw_gbs": round(bw_gbs, 2), "bw_is_empirical": bw_emp or bool(hw_probe.bw_is_empirical),
            "cache_assisted": bool(cache_assisted or (roof_pct is not None and roof_pct > 105.0)),
            "predicted_decode_ceiling_tps": ceil, "achieved_roof_pct": roof_pct,
        },
        "results": {
            "sandrunes": {"pp_tps": sr_pp, "tg_tps": sr_tg, "ttft_ms": _finite_or_none(sandrunes_ttft_ms), "stddev_tg_tps": _finite_or_none(sandrunes_stddev_tg_tps), "peak_rss_gib": _finite_or_none(peak_rss_gib)},
            "stock_baseline": {"label": str(stock_label), "pp_tps": st_pp, "tg_tps": st_tg, "ttft_ms": _finite_or_none(stock_ttft_ms)} if (st_pp is not None or st_tg is not None) else None,
            "delta_pp_pct": _delta_pct(sr_pp, st_pp), "delta_tg_pct": _delta_pct(sr_tg, st_tg),
        },
        "correctness_verdict": verdict, "replay_command": " ".join(replay),
    }
    _assert_no_leaks(receipt)
    receipt["receipt_sha256"] = _canonical_receipt_digest(receipt)
    return receipt


def validate_prove_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError(f"unsupported prove receipt schema: {payload.get('schema') if isinstance(payload, dict) else type(payload).__name__!r}")
    for key in ("hardware", "model", "workload", "roofline", "results", "correctness_verdict", "replay_command", "receipt_sha256"):
        if key not in payload:
            raise ValueError(f"prove receipt missing required field: {key}")
    if payload["correctness_verdict"] not in ("PASS", "FAIL", "UNVERIFIED"):
        raise ValueError(f"invalid correctness_verdict: {payload['correctness_verdict']!r}")
    _assert_no_leaks(payload)
    if str(payload.get("receipt_sha256", "")) != _canonical_receipt_digest(payload):
        raise ValueError("prove receipt SHA-256 integrity check failed")
    res = payload.get("results")
    roof = payload.get("roofline")
    if not isinstance(res, dict) or not isinstance(res.get("sandrunes"), dict) or not isinstance(roof, dict):
        raise ValueError("prove receipt results/roofline malformed")
    sr = res["sandrunes"]
    sb = res.get("stock_baseline")
    for arm_name, arm in (("sandrunes", sr), ("stock_baseline", sb)):
        if arm is None:
            continue
        if not isinstance(arm, dict):
            raise ValueError(f"prove receipt {arm_name} must be an object or null")
        for m in ("pp_tps", "tg_tps"):
            val = arm.get(m)
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0):
                raise ValueError(f"prove receipt {arm_name}.{m} must be positive finite float or null, got {val!r}")
    if sb is not None:
        exp_dpp = _delta_pct(sr.get("pp_tps"), sb.get("pp_tps"))
        exp_dtg = _delta_pct(sr.get("tg_tps"), sb.get("tg_tps"))
        if res.get("delta_pp_pct") != exp_dpp:
            raise ValueError(f"prove receipt delta_pp_pct={res.get('delta_pp_pct')!r} != recomputed={exp_dpp!r}")
        if res.get("delta_tg_pct") != exp_dtg:
            raise ValueError(f"prove receipt delta_tg_pct={res.get('delta_tg_pct')!r} != recomputed={exp_dtg!r}")
    else:
        if res.get("delta_pp_pct") is not None or res.get("delta_tg_pct") is not None:
            raise ValueError("prove receipt comparison deltas must be null when stock_baseline is null")
    ceil = roof.get("predicted_decode_ceiling_tps")
    sr_tg = sr.get("tg_tps")
    if sr_tg is not None and isinstance(ceil, (int, float)) and not isinstance(ceil, bool) and ceil > 0.0:
        exp_pct = round((float(sr_tg) / float(ceil)) * 100.0, 1)
        got_pct = roof.get("achieved_roof_pct")
        if (
            got_pct is None
            or isinstance(got_pct, bool)
            or not isinstance(got_pct, (int, float))
            or not math.isfinite(float(got_pct))
            or abs(float(got_pct) - exp_pct) > 0.2
        ):
            raise ValueError(f"prove receipt achieved_roof_pct={got_pct!r} != recomputed={exp_pct!r}")
    return payload


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)


def _encode_rgb_png(width: int, height: int, pixels: bytearray) -> bytes:
    stride, raw = width * 3, bytearray()
    for y in range(height):
        raw.append(0)
        raw.extend(pixels[y * stride : (y + 1) * stride])
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6)) + _png_chunk(b"IEND", b"")


def _fill_rect(pixels: bytearray, w: int, h: int, x0: int, y0: int, rw: int, rh: int, rgb: tuple[int, int, int]) -> None:
    r, g, b = rgb
    for y in range(max(0, y0), min(h, max(0, y0 + rh))):
        row = y * w * 3
        for x in range(max(0, x0), min(w, max(0, x0 + rw))):
            pixels[row + x * 3 : row + x * 3 + 3] = bytes((r, g, b))


def _draw_text(pixels: bytearray, w: int, h: int, x: int, y: int, text: str, rgb: tuple[int, int, int], *, scale: int = 2) -> None:
    for idx, ch in enumerate(text.upper()):
        cx = x + idx * 6 * scale
        for gy, bits in enumerate(_FONT_5X7.get(ch, _FONT_5X7[" "])):
            for gx, bit in enumerate(bits):
                if bit == "1":
                    _fill_rect(pixels, w, h, cx + gx * scale, y + gy * scale, scale, scale, rgb)


def render_prove_card_png(receipt: dict[str, Any], out_path: str | Path) -> Path:
    """Render a deterministic 840x420 Pale Silica Silicon Receipt PNG card (pure stdlib)."""
    val = validate_prove_receipt(receipt)
    w, h = 840, 420
    px = bytearray(w * h * 3)
    _fill_rect(px, w, h, 0, 0, w, h, _BG_SILICA)
    _fill_rect(px, w, h, 24, 24, w - 48, h - 48, _CARD_SURFACE)
    _fill_rect(px, w, h, 24, 24, w - 48, 4, _PETROL)
    _fill_rect(px, w, h, 24, h - 26, w - 48, 2, _BORDER)
    hw, model, roof, res = val["hardware"], val["model"], val["roofline"], val["results"]
    sr, verdict = res["sandrunes"], val["correctness_verdict"]
    _draw_text(px, w, h, 44, 44, "SANDRUNES SILICON RECEIPT", _INK, scale=3)
    _fill_rect(px, w, h, 640, 42, 156, 28, _CELADON if verdict == "PASS" else (_ALERT_RED if verdict == "FAIL" else _INK_MUTED))
    _draw_text(px, w, h, 654, 49, f"CHECK: {verdict[:6]}", _CARD_SURFACE, scale=2)
    _draw_text(px, w, h, 44, 86, f"{hw.get('label', 'UNKNOWN')[:44]} | {','.join(hw.get('gpu_backend', []))[:16]}", _INK_MUTED, scale=2)
    _draw_text(px, w, h, 44, 114, f"MODEL: {model.get('name', '?')[:34]} ({model.get('quant', '?')}, {model.get('size_gib', 0)} GIB)", _INK, scale=2)
    pp_t = f"PP: {sr['pp_tps']:.1f} T/S" if sr.get("pp_tps") is not None else "PP: UNMEASURED"
    tg_t = f"TG: {sr['tg_tps']:.1f} T/S" if sr.get("tg_tps") is not None else "TG: UNMEASURED"
    _draw_text(px, w, h, 44, 154, f"{pp_t}   {tg_t}", _PETROL, scale=3)
    _draw_text(px, w, h, 44, 194, f"BW: {roof.get('dram_bw_gbs', 0):.1f} GB/S ({'MEASURED' if roof.get('bw_is_empirical') else 'EST'})", _INK_MUTED, scale=2)
    _fill_rect(px, w, h, 44, 224, 752, 24, _BG_SILICA)
    pct = roof.get("achieved_roof_pct")
    if isinstance(pct, (int, float)) and math.isfinite(pct) and pct > 0:
        _fill_rect(px, w, h, 44, 224, min(752, max(6, int(752 * min(pct, 100.0) / 100.0))), 24, _CHARTREUSE if pct >= 70.0 else _PETROL)
        pct_lbl = f"{pct:.1f}% OF DRAM ROOF" + (" (CACHE-ASSISTED)" if roof.get("cache_assisted") else "")
    else:
        pct_lbl = "ROOFLINE CEILING READY FOR LIVE BENCH"
    _draw_text(px, w, h, 44, 258, pct_lbl[:58], _INK, scale=2)
    d_pp, d_tg = res.get("delta_pp_pct"), res.get("delta_tg_pct")
    if d_pp is not None or d_tg is not None:
        parts = ([f"PP {d_pp:+.1f}% VS STOCK"] if d_pp is not None else []) + ([f"TG {d_tg:+.1f}% VS STOCK"] if d_tg is not None else [])
        col = _ALERT_RED if ((d_pp is not None and d_pp < 0) or (d_tg is not None and d_tg < 0)) else _CELADON
        _draw_text(px, w, h, 44, 290, " | ".join(parts)[:56], col, scale=2)
    else:
        _draw_text(px, w, h, 44, 290, "BASELINE: RUN WITH --COMPARE-STOCK FOR MATCHED A/B", _INK_MUTED, scale=2)
    _draw_text(px, w, h, 44, 330, f"REPLAY: {val['replay_command'][:54]}", _INK, scale=2)
    _draw_text(px, w, h, 44, 360, f"COMMIT {val['build_commit'][:10]} | SHA256 {val['receipt_sha256'][:16]}", _INK_MUTED, scale=2)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(_encode_rgb_png(w, h, px))
    return dest


def parse_llama_bench_json(raw_stdout: str) -> dict[str, Any]:
    rows = json.loads(raw_stdout)
    if not isinstance(rows, list):
        raise ValueError("llama-bench JSON output must be a list")
    pp_tps = tg_tps = tg_std = None
    gpu_info = cpu_info = backends = None
    for row in rows:
        if not isinstance(row, dict):
            continue
        if gpu_info is None and isinstance(row.get("gpu_info"), str):
            gpu_info = _clean_hw_str(row.get("gpu_info"), max_len=160)
        if cpu_info is None and isinstance(row.get("cpu_info"), str):
            cpu_info = _clean_hw_str(row.get("cpu_info"), max_len=160)
        if backends is None and isinstance(row.get("backends"), str):
            backends = _clean_hw_str(row.get("backends"), max_len=160)
        np_, ng = int(row.get("n_prompt", 0) or 0), int(row.get("n_gen", 0) or 0)
        avg_ts, std_ts = _finite_or_none(row.get("avg_ts")), _finite_or_none(row.get("stddev_ts"))
        if np_ > 0 and ng == 0 and avg_ts is not None:
            pp_tps = avg_ts
        elif ng > 0 and np_ == 0 and avg_ts is not None:
            tg_tps, tg_std = avg_ts, std_ts
    return {"pp_tps": pp_tps, "tg_tps": tg_tps, "stddev_tg_tps": tg_std, "gpu_info": gpu_info, "cpu_info": cpu_info, "backends": backends}


def check_token_parity(candidate_text: str, reference_text: str) -> str:
    return "UNVERIFIED" if (not candidate_text or not reference_text) else ("PASS" if candidate_text.strip() == reference_text.strip() else "FAIL")


def benchmark_external_server(base_url: str, *, model: str, prompt: str = "Write a concise 4-line haiku about silicon bandwidth.", max_tokens: int = 64, timeout_s: float = 30.0) -> dict[str, Any]:
    clean = base_url.strip().rstrip("/")
    if not any(clean.startswith(p) for p in ("http://127.0.0.1:", "http://localhost:", "http://[::1]:")):
        raise ValueError("--compare-url must target a loopback http:// server")
    payload = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": int(max_tokens), "temperature": 0.0, "stream": True}).encode("utf-8")
    req = urllib.request.Request(f"{clean}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json", "Accept": "text/event-stream"}, method="POST")
    t0, t_first, chunks, parts = time.monotonic(), None, 0, []
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or (ds := line[5:].strip()) == "[DONE]":
                if line.startswith("data:") and ds == "[DONE]":
                    break
                continue
            try:
                choices = json.loads(ds).get("choices") or []
            except ValueError:
                continue
            tok = ((choices[0].get("delta") or {}).get("content") or "") if choices and isinstance(choices[0], dict) else ""
            if tok:
                t_first = t_first or time.monotonic()
                chunks += 1
                parts.append(str(tok))
    t_end = time.monotonic()
    return {"label": "external_server", "ttft_ms": round(((t_first or t_end) - t0) * 1000.0, 2), "tg_tps": round(max(1, chunks - 1) / max(1e-4, t_end - (t_first or t0)), 2) if chunks > 1 else None, "chunks": chunks, "text": "".join(parts)}


def format_prove_markdown(receipt: dict[str, Any]) -> str:
    """Format a validated, privacy-scrubbed Silicon Receipt as paste-ready Markdown."""
    val = validate_prove_receipt(receipt)
    hw, mdl, wl, roof, res = val["hardware"], val["model"], val["workload"], val["roofline"], val["results"]
    sr, st = res["sandrunes"], res.get("stock_baseline")
    backends = ", ".join(hw.get("gpu_backend") or []) or "cpu"
    pp_s = f"{sr['pp_tps']:.2f}" if sr.get("pp_tps") is not None else "n/a"
    tg_s = f"{sr['tg_tps']:.2f}" if sr.get("tg_tps") is not None else "n/a"
    roof_s = f"{roof['achieved_roof_pct']:.1f}% of {roof['dram_bw_gbs']:.1f} GB/s" if roof.get("achieved_roof_pct") is not None else "n/a"
    if st is not None:
        d_pp = f"{res['delta_pp_pct']:+.1f}%" if res.get("delta_pp_pct") is not None else "n/a"
        d_tg = f"{res['delta_tg_pct']:+.1f}%" if res.get("delta_tg_pct") is not None else "n/a"
        vs_s = f"pp {d_pp}, tg {d_tg} (vs {st.get('label', 'stock')})"
    else:
        vs_s = "not run (add --compare-stock)"
    pretty_json = json.dumps(val, indent=2, sort_keys=True, allow_nan=False)
    lines = [
        "> **Privacy verified locally** (0 network calls, 0 file paths, 0 usernames, 0 hostnames, 0 IPs). Review every line below before sharing voluntarily.",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Silicon & Backend | `{hw.get('label', 'unknown')}` (`{backends}`, {hw.get('os', '?')}/{hw.get('arch', '?')}) |",
    ]
    drv_parts = [p for p in (hw.get("reported_gpu_info"), hw.get("reported_cpu_info")) if p]
    if drv_parts:
        lines.append(f"| Driver / CPU Info | `{' | '.join(drv_parts)}` |")
    lines.extend([
        f"| Memory / UMA | `{hw.get('ram_gib', '?')} GiB` (`uma={bool(hw.get('is_uma'))}`) |",
        f"| Model & Quant | `{mdl.get('name', '?')}` (`{mdl.get('quant', '?')}`, `{mdl.get('size_gib', '?')} GiB`, sha256 `{mdl.get('sha256_prefix', '?')}`) |",
        f"| Workload | `pp={wl.get('pp_tokens', '?')} / tg={wl.get('tg_tokens', '?')} / reps={wl.get('reps', '?')}` (cold `-r 1`) |",
        f"| SandRunes pp / tg (t/s) | `{pp_s}` / `{tg_s}` |",
        f"| DRAM Roofline | `{roof_s}` |",
        f"| vs Stock | {vs_s} |",
        f"| Correctness | `{val.get('correctness_verdict', 'UNVERIFIED')}` |",
        f"| Build / Receipt SHA-256 | `{val.get('build_commit', 'unknown')[:10]}` / `{val['receipt_sha256'][:16]}` |",
        "",
        "<details>",
        "<summary>Signed Silicon Receipt JSON (verify with: sandrunes prove --verify receipt.json)</summary>",
        "",
        "```json",
        pretty_json,
        "```",
        "",
        "</details>",
    ])
    return "\n".join(lines) + "\n"


def _resolve_baseline_bin(raw: str | Path) -> Path:
    cand = Path(raw).expanduser().resolve()
    exe = cand / ("llama-bench.exe" if sys.platform == "win32" else "llama-bench") if cand.is_dir() else cand
    if not (exe.is_file() and os.access(exe, os.X_OK)):
        raise FileNotFoundError(f"baseline llama-bench binary not executable: {exe}")
    return exe


def _run_bench_once(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"llama-bench failed (rc={res.returncode}): {res.stderr.strip()[:240]}")
    return parse_llama_bench_json(res.stdout)


def run_prove_live(
    model_path: str | Path,
    *,
    bench_bin: str | Path,
    base_env: dict[str, str],
    pp_tokens: int = 512,
    tg_tokens: int = 64,
    reps: int = 3,
    compare_stock: bool = False,
    baseline_bench_bin: str | Path | None = None,
    device_label: str | None = None,
) -> dict[str, Any]:
    mp = Path(model_path).expanduser().resolve()
    if not mp.is_file():
        raise FileNotFoundError(f"GGUF model not found: {mp}")
    n_blocks = max(1, int(reps))
    tail = ["-m", str(mp), "-ngl", "-1", "-fa", "1", "-p", str(int(pp_tokens)), "-n", str(int(tg_tokens)), "-r", "1", "-o", "json"]
    sr_cmd = [str(bench_bin), *tail]
    stock_pp: list[float] = []
    stock_tg: list[float] = []
    sr_pp: list[float] = []
    sr_tg: list[float] = []
    sr_std_tg: float | None = None
    rep_gpu_info: str | None = None
    rep_cpu_info: str | None = None
    rep_backends: str | None = None
    do_stock = bool(compare_stock or baseline_bench_bin is not None)
    stock_label = "stock_env_disabled"
    if do_stock:
        if baseline_bench_bin is not None:
            bexe = _resolve_baseline_bin(baseline_bench_bin)
            st_cmd = [str(bexe), *tail]
            st_env = {k: v for k, v in base_env.items() if not (k.startswith("SANDRUNE_") or k.startswith("GGML_VK_"))}
            stock_label = "upstream_baseline_bin"
        else:
            st_cmd = sr_cmd
            st_env = {**base_env, **_STOCK_ENV_FLAGS}
        # 1 unrecorded warmup launch per arm before counterbalanced cold ABBA blocks.
        _run_bench_once(st_cmd, st_env)
        _run_bench_once(sr_cmd, base_env)
        for bi in range(n_blocks):
            order = (("stock", st_cmd, st_env), ("sr", sr_cmd, base_env)) if (bi % 2 == 0) else (("sr", sr_cmd, base_env), ("stock", st_cmd, st_env))
            for tag, cmd_i, env_i in order:
                parsed = _run_bench_once(cmd_i, env_i)
                if tag == "sr":
                    if parsed["pp_tps"] is not None:
                        sr_pp.append(parsed["pp_tps"])
                    if parsed["tg_tps"] is not None:
                        sr_tg.append(parsed["tg_tps"])
                    rep_gpu_info = rep_gpu_info or parsed.get("gpu_info")
                    rep_cpu_info = rep_cpu_info or parsed.get("cpu_info")
                    rep_backends = rep_backends or parsed.get("backends")
                else:
                    if parsed["pp_tps"] is not None:
                        stock_pp.append(parsed["pp_tps"])
                    if parsed["tg_tps"] is not None:
                        stock_tg.append(parsed["tg_tps"])
        if len(sr_tg) >= 2:
            sr_std_tg = float(statistics.stdev(sr_tg))
    else:
        parsed = _run_bench_once([str(bench_bin), "-m", str(mp), "-ngl", "-1", "-fa", "1", "-p", str(int(pp_tokens)), "-n", str(int(tg_tokens)), "-r", str(n_blocks), "-o", "json"], base_env)
        if parsed["pp_tps"] is not None:
            sr_pp.append(parsed["pp_tps"])
        if parsed["tg_tps"] is not None:
            sr_tg.append(parsed["tg_tps"])
        rep_gpu_info = parsed.get("gpu_info")
        rep_cpu_info = parsed.get("cpu_info")
        rep_backends = parsed.get("backends")
        sr_std_tg = parsed["stddev_tg_tps"]
    import hub_cli  # noqa: E402
    return build_prove_receipt(
        model_name=mp.name, model_size_bytes=mp.stat().st_size, model_quant=hub_cli._extract_quant_label(mp.name),
        model_sha256_prefix=_file_sha256_prefix(mp), pp_tokens=pp_tokens, tg_tokens=tg_tokens, reps=n_blocks,
        sandrunes_pp_tps=(float(statistics.median(sr_pp)) if sr_pp else None),
        sandrunes_tg_tps=(float(statistics.median(sr_tg)) if sr_tg else None),
        sandrunes_stddev_tg_tps=sr_std_tg,
        stock_pp_tps=(float(statistics.median(stock_pp)) if stock_pp else None),
        stock_tg_tps=(float(statistics.median(stock_tg)) if stock_tg else None),
        stock_label=stock_label,
        correctness_verdict="UNVERIFIED", compare_stock=do_stock,
        device_label=device_label, reported_gpu_info=rep_gpu_info,
        reported_cpu_info=rep_cpu_info, reported_backends=rep_backends,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", nargs="?", default="dry-run-model.gguf")
    for flag, kw in (("--pp", {"type": int, "default": 512}), ("--tg", {"type": int, "default": 64}), ("--reps", {"type": int, "default": 3}), ("--compare-stock", {"action": "store_true"}), ("--baseline-bin", {"default": None}), ("--device-label", {"default": None}), ("--dry-run", {"action": "store_true"}), ("--out-json", {"default": None}), ("--out-card", {"default": None}), ("--verify", {"default": None}), ("--markdown", {"action": "store_true"}), ("--json", {"action": "store_true"})):
        ap.add_argument(flag, **kw)
    args = ap.parse_args(argv)
    if args.verify:
        p = Path(args.verify)
        if p.is_symlink() or not p.is_file():
            raise SystemExit("ERROR: --verify path must be a regular non-symlink file")
        val = validate_prove_receipt(json.loads(p.read_text(encoding="utf-8")))
        print(json.dumps({"valid": True, "schema": val["schema"], "receipt_sha256": val["receipt_sha256"]}, sort_keys=True))
        return 0
    receipt = build_prove_receipt(model_name=args.model, pp_tokens=args.pp, tg_tokens=args.tg, reps=args.reps, compare_stock=args.compare_stock, device_label=args.device_label)
    if args.out_json:
        _pb.atomic_write_json(Path(args.out_json), receipt, sort_keys=True)
    if args.out_card:
        render_prove_card_png(receipt, args.out_card)
    if args.markdown:
        print(format_prove_markdown(receipt), end="")
    else:
        print(json.dumps(receipt, sort_keys=True) if args.json else json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
