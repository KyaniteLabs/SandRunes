#!/usr/bin/env python3
"""
Astra 6.3 Viral Bet #2: `sandrunes prove` — Reproducible Silicon Receipt Challenge.

Generates a leak-scrubbed, integrity-hashed machine-readable JSON receipt AND a
zero-dependency shareable Pale Silica PNG card containing:
  - Hardware, backend, driver, build commit, and model digest prefix
  - Measured/estimated DRAM copy bandwidth (separating cache-assisted results)
  - Predicted decode ceiling vs achieved pp/tg tok/s, TTFT, and peak memory
  - Matched stock baseline comparison (losses remain visible, never hidden)
  - Correctness verdict (PASS / FAIL / UNVERIFIED — never fabricated)
  - Exact 1-command replay string free of local paths, usernames, or IPs

Pure Python 3 standard library -- zero Pillow/matplotlib dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from typing import Any
import urllib.request
import zlib

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import autoconfig_serve  # noqa: E402
import silicon_receipt  # noqa: E402

SCHEMA = "sandrune.prove_receipt.v1"
GIB = 1024.0 ** 3

# v6.2 Pale Silica + Ink + Petrol + Celadon + Chartreuse palette (RGB tuples)
_BG_SILICA = (236, 233, 226)
_CARD_SURFACE = (245, 243, 238)
_BORDER = (198, 193, 182)
_INK = (27, 28, 30)
_INK_MUTED = (92, 95, 100)
_PETROL = (43, 84, 126)
_CELADON = (63, 106, 88)
_CHARTREUSE = (184, 155, 46)
_ALERT_RED = (168, 56, 52)

# Minimal 5x7 ASCII bitmap font (uppercase, digits, and punctuation for card rendering).
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "00100", "00100", "01000"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "/": ("00001", "00010", "00100", "00100", "01000", "10000", "00000"),
    "%": ("11001", "11010", "00100", "00100", "01011", "10011", "00000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}

_LEAK_RE = re.compile(
    r"(/Users/[^\s\"']+|/home/[^\s\"']+|[A-Za-z]:\\Users\\[^\s\"']+"
    r"|\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"
    r"|\b(?:10|192\.168)\.\d{1,3}\.\d{1,3}\b"
    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})",
    re.IGNORECASE,
)


def _git_short_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"],
            cwd=str(_HERE.parent.parent),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if re.fullmatch(r"[0-9a-f]{7,40}", out):
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _file_sha256_prefix(path: Path, *, max_bytes: int = 16 * 1024 * 1024) -> str:
    """Fast deterministic SHA-256 prefix over the GGUF header + leading 16 MiB + file size."""
    h = hashlib.sha256()
    st = path.stat()
    h.update(f"size:{st.st_size}:".encode("ascii"))
    rem = max_bytes
    with path.open("rb") as fh:
        while rem > 0:
            chunk = fh.read(min(1024 * 1024, rem))
            if not chunk:
                break
            h.update(chunk)
            rem -= len(chunk)
    return h.hexdigest()[:16]


def _canonical_receipt_digest(receipt: dict[str, Any]) -> str:
    clean = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    blob = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _assert_no_leaks(payload: dict[str, Any]) -> None:
    text = json.dumps(payload, sort_keys=True, allow_nan=False)
    m = _LEAK_RE.search(text)
    if m:
        raise ValueError(f"prove receipt leak check failed (disallowed host/user/network token): {m.group(0)!r}")
    # Also run silicon_receipt's canonical leak validator across the nested hardware block.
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


def _delta_pct(cand: float | None, base: float | None) -> float | None:
    if cand is None or base is None or base <= 0.0:
        return None
    return round(((cand - base) / base) * 100.0, 2)


def build_prove_receipt(
    *,
    model_name: str,
    model_size_bytes: int = 0,
    model_quant: str = "unknown",
    model_sha256_prefix: str = "unhashed",
    pp_tokens: int = 512,
    tg_tokens: int = 64,
    reps: int = 3,
    sandrunes_pp_tps: float | None = None,
    sandrunes_tg_tps: float | None = None,
    sandrunes_ttft_ms: float | None = None,
    sandrunes_stddev_tg_tps: float | None = None,
    peak_rss_gib: float | None = None,
    stock_pp_tps: float | None = None,
    stock_tg_tps: float | None = None,
    stock_ttft_ms: float | None = None,
    stock_label: str = "stock",
    correctness_verdict: str = "UNVERIFIED",
    measured_dram_bw_gbs: float | None = None,
    cache_assisted: bool = False,
    host: autoconfig_serve.HostProfile | None = None,
    build_commit: str | None = None,
    compare_stock: bool = False,
) -> dict[str, Any]:
    """Assemble and integrity-hash a leak-scrubbed sandrune.prove_receipt.v1 JSON document."""
    verdict = str(correctness_verdict).upper()
    if verdict not in ("PASS", "FAIL", "UNVERIFIED"):
        raise ValueError(f"invalid correctness_verdict: {correctness_verdict!r}")

    safe_model_name = Path(model_name).name if ("/" in model_name or "\\" in model_name) else model_name
    safe_model_name = re.sub(r"[^A-Za-z0-9._:@+-]", "_", safe_model_name.strip())[:120] or "unknown-model"

    hw_probe = host or autoconfig_serve.probe_host_profile()
    cap_receipt = silicon_receipt.make_receipt()
    bw_gbs = float(measured_dram_bw_gbs) if (measured_dram_bw_gbs and measured_dram_bw_gbs > 0) else float(hw_probe.bw_gbs)
    bw_is_empirical = bool(measured_dram_bw_gbs and measured_dram_bw_gbs > 0) or bool(hw_probe.bw_is_empirical)

    weights_gib = round(max(0.0, float(model_size_bytes) / GIB), 3)
    predicted_decode_ceiling = round(bw_gbs / weights_gib, 2) if weights_gib > 0.05 else None
    sr_tg = _finite_or_none(sandrunes_tg_tps)
    sr_pp = _finite_or_none(sandrunes_pp_tps)
    st_tg = _finite_or_none(stock_tg_tps)
    st_pp = _finite_or_none(stock_pp_tps)

    achieved_roof_pct = (
        round((sr_tg / predicted_decode_ceiling) * 100.0, 1)
        if (sr_tg is not None and predicted_decode_ceiling and predicted_decode_ceiling > 0.0)
        else None
    )
    # Flag cache-assisted results honestly when achieved throughput exceeds DRAM-only ceiling.
    is_cache_assisted = bool(cache_assisted or (achieved_roof_pct is not None and achieved_roof_pct > 105.0))

    replay_parts = [
        "sandrunes", "prove", safe_model_name,
        "--pp", str(int(pp_tokens)),
        "--tg", str(int(tg_tokens)),
        "--reps", str(int(reps)),
    ]
    if compare_stock or st_pp is not None or st_tg is not None:
        replay_parts.append("--compare-stock")

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "build_commit": build_commit or _git_short_rev(),
        "hardware": {
            "schema": cap_receipt["schema"],
            "os": cap_receipt["os"],
            "arch": cap_receipt["arch"],
            "vendor": hw_probe.vendor,
            "device_id": hw_probe.device_id,
            "label": hw_probe.label,
            "ram_gib": round(float(hw_probe.total_ram_gib), 2),
            "is_uma": bool(hw_probe.is_uma),
            "gpu_backend": cap_receipt["gpu_backend"],
            "npu_accelerators": cap_receipt.get("npu_accelerators", []),
            "simd_features": cap_receipt["simd_features"],
            "page_size_bytes": cap_receipt["page_size_bytes"],
            "support_tier": cap_receipt["support_tier"],
            "recommended_cmake_flags": cap_receipt["recommended_cmake_flags"],
        },
        "model": {
            "name": safe_model_name,
            "quant": str(model_quant),
            "size_gib": weights_gib,
            "sha256_prefix": str(model_sha256_prefix),
        },
        "workload": {
            "pp_tokens": int(pp_tokens),
            "tg_tokens": int(tg_tokens),
            "reps": int(reps),
        },
        "roofline": {
            "dram_bw_gbs": round(bw_gbs, 2),
            "bw_is_empirical": bw_is_empirical,
            "cache_assisted": is_cache_assisted,
            "predicted_decode_ceiling_tps": predicted_decode_ceiling,
            "achieved_roof_pct": achieved_roof_pct,
        },
        "results": {
            "sandrunes": {
                "pp_tps": sr_pp,
                "tg_tps": sr_tg,
                "ttft_ms": _finite_or_none(sandrunes_ttft_ms),
                "stddev_tg_tps": _finite_or_none(sandrunes_stddev_tg_tps),
                "peak_rss_gib": _finite_or_none(peak_rss_gib),
            },
            "stock_baseline": (
                {
                    "label": str(stock_label),
                    "pp_tps": st_pp,
                    "tg_tps": st_tg,
                    "ttft_ms": _finite_or_none(stock_ttft_ms),
                }
                if (st_pp is not None or st_tg is not None)
                else None
            ),
            # Losses remain visible: negative percentages are never clamped or hidden.
            "delta_pp_pct": _delta_pct(sr_pp, st_pp),
            "delta_tg_pct": _delta_pct(sr_tg, st_tg),
        },
        "correctness_verdict": verdict,
        "replay_command": " ".join(replay_parts),
    }

    _assert_no_leaks(receipt)
    receipt["receipt_sha256"] = _canonical_receipt_digest(receipt)
    return receipt


def validate_prove_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed validator for a sandrune.prove_receipt.v1 document."""
    if not isinstance(payload, dict):
        raise ValueError("prove receipt must be a JSON object")
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"unsupported prove receipt schema: {payload.get('schema')!r}")
    for key in ("hardware", "model", "workload", "roofline", "results", "correctness_verdict", "replay_command", "receipt_sha256"):
        if key not in payload:
            raise ValueError(f"prove receipt missing required field: {key}")
    if payload["correctness_verdict"] not in ("PASS", "FAIL", "UNVERIFIED"):
        raise ValueError(f"invalid correctness_verdict: {payload['correctness_verdict']!r}")
    _assert_no_leaks(payload)
    expected = _canonical_receipt_digest(payload)
    if str(payload.get("receipt_sha256", "")) != expected:
        raise ValueError("prove receipt SHA-256 integrity check failed")
    return payload


# ---------------------------------------------------------------------------
# Pure-stdlib PNG renderer (Pale Silica card, zero Pillow dependency)
# ---------------------------------------------------------------------------

def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_rgb_png(width: int, height: int, pixels: bytearray) -> bytes:
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        start = y * stride
        raw.extend(pixels[start : start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _png_chunk(b"IEND", b"")
    )


def _fill_rect(pixels: bytearray, w: int, h: int, x0: int, y0: int, rw: int, rh: int, rgb: tuple[int, int, int]) -> None:
    r, g, b = rgb
    x1 = min(w, max(0, x0 + rw))
    y1 = min(h, max(0, y0 + rh))
    x0c = max(0, x0)
    y0c = max(0, y0)
    for y in range(y0c, y1):
        row = y * w * 3
        for x in range(x0c, x1):
            idx = row + x * 3
            pixels[idx] = r
            pixels[idx + 1] = g
            pixels[idx + 2] = b


def _draw_text(
    pixels: bytearray,
    w: int,
    h: int,
    x: int,
    y: int,
    text: str,
    rgb: tuple[int, int, int],
    *,
    scale: int = 2,
) -> None:
    cx = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row_bits in enumerate(glyph):
            for gx, bit in enumerate(row_bits):
                if bit == "1":
                    _fill_rect(pixels, w, h, cx + gx * scale, y + gy * scale, scale, scale, rgb)
        cx += 6 * scale


def render_prove_card_png(receipt: dict[str, Any], out_path: str | Path) -> Path:
    """Render a deterministic 840x420 Pale Silica Silicon Receipt PNG card (pure stdlib)."""
    validated = validate_prove_receipt(receipt)
    w, h = 840, 420
    pixels = bytearray(w * h * 3)
    _fill_rect(pixels, w, h, 0, 0, w, h, _BG_SILICA)
    # Outer card panel + petrol top hairline
    _fill_rect(pixels, w, h, 24, 24, w - 48, h - 48, _CARD_SURFACE)
    _fill_rect(pixels, w, h, 24, 24, w - 48, 4, _PETROL)
    _fill_rect(pixels, w, h, 24, h - 26, w - 48, 2, _BORDER)

    hw = validated["hardware"]
    model = validated["model"]
    roof = validated["roofline"]
    res = validated["results"]
    sr = res["sandrunes"]
    verdict = validated["correctness_verdict"]

    _draw_text(pixels, w, h, 44, 44, "SANDRUNES SILICON RECEIPT", _INK, scale=3)
    badge_color = _CELADON if verdict == "PASS" else (_ALERT_RED if verdict == "FAIL" else _INK_MUTED)
    _fill_rect(pixels, w, h, 640, 42, 156, 28, badge_color)
    _draw_text(pixels, w, h, 654, 49, f"CHECK: {verdict[:6]}", _CARD_SURFACE, scale=2)

    hw_line = f"{hw.get('label', 'UNKNOWN')[:44]} | {','.join(hw.get('gpu_backend', []))[:16]}"
    model_line = f"MODEL: {model.get('name', '?')[:34]} ({model.get('quant', '?')}, {model.get('size_gib', 0)} GIB)"
    _draw_text(pixels, w, h, 44, 86, hw_line, _INK_MUTED, scale=2)
    _draw_text(pixels, w, h, 44, 114, model_line, _INK, scale=2)

    # Metrics band
    pp_txt = f"PP: {sr['pp_tps']:.1f} T/S" if sr.get("pp_tps") is not None else "PP: UNMEASURED"
    tg_txt = f"TG: {sr['tg_tps']:.1f} T/S" if sr.get("tg_tps") is not None else "TG: UNMEASURED"
    bw_tag = "MEASURED" if roof.get("bw_is_empirical") else "EST"
    roof_txt = f"BW: {roof.get('dram_bw_gbs', 0):.1f} GB/S ({bw_tag})"
    _draw_text(pixels, w, h, 44, 154, f"{pp_txt}   {tg_txt}", _PETROL, scale=3)
    _draw_text(pixels, w, h, 44, 194, roof_txt, _INK_MUTED, scale=2)

    # Roofline bar (achieved_roof_pct)
    bar_x, bar_y, bar_w, bar_h = 44, 224, 752, 24
    _fill_rect(pixels, w, h, bar_x, bar_y, bar_w, bar_h, _BG_SILICA)
    pct = roof.get("achieved_roof_pct")
    if isinstance(pct, (int, float)) and math.isfinite(pct) and pct > 0:
        fill_w = min(bar_w, max(6, int(bar_w * min(pct, 100.0) / 100.0)))
        bar_col = _CHARTREUSE if pct >= 70.0 else _PETROL
        _fill_rect(pixels, w, h, bar_x, bar_y, fill_w, bar_h, bar_col)
        pct_label = f"{pct:.1f}% OF DRAM ROOF" + (" (CACHE-ASSISTED)" if roof.get("cache_assisted") else "")
    else:
        pct_label = "ROOFLINE CEILING READY FOR LIVE BENCH"
    _draw_text(pixels, w, h, 44, 258, pct_label[:58], _INK, scale=2)

    # Stock delta line (losses visible in alert red, gains in celadon/chartreuse)
    d_pp = res.get("delta_pp_pct")
    d_tg = res.get("delta_tg_pct")
    if d_pp is not None or d_tg is not None:
        parts = []
        if d_pp is not None:
            parts.append(f"PP {d_pp:+.1f}% VS STOCK")
        if d_tg is not None:
            parts.append(f"TG {d_tg:+.1f}% VS STOCK")
        delta_col = _ALERT_RED if ((d_pp is not None and d_pp < 0) or (d_tg is not None and d_tg < 0)) else _CELADON
        _draw_text(pixels, w, h, 44, 290, " | ".join(parts)[:56], delta_col, scale=2)
    else:
        _draw_text(pixels, w, h, 44, 290, "BASELINE: RUN WITH --COMPARE-STOCK FOR MATCHED A/B", _INK_MUTED, scale=2)

    # Replay command + digest footer
    _draw_text(pixels, w, h, 44, 330, f"REPLAY: {validated['replay_command'][:54]}", _INK, scale=2)
    _draw_text(
        pixels, w, h, 44, 360,
        f"COMMIT {validated['build_commit'][:10]} | SHA256 {validated['receipt_sha256'][:16]}",
        _INK_MUTED,
        scale=2,
    )

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(_encode_rgb_png(w, h, pixels))
    return dest


def parse_llama_bench_json(raw_stdout: str) -> dict[str, float | None]:
    """Parse llama-bench -o json output into pp_tps, tg_tps, and stddev_tg_tps."""
    rows = json.loads(raw_stdout)
    if not isinstance(rows, list):
        raise ValueError("llama-bench JSON output must be a list")
    pp_tps = None
    tg_tps = None
    tg_std = None
    for row in rows:
        if not isinstance(row, dict):
            continue
        n_prompt = int(row.get("n_prompt", 0) or 0)
        n_gen = int(row.get("n_gen", 0) or 0)
        avg_ts = _finite_or_none(row.get("avg_ts"))
        std_ts = _finite_or_none(row.get("stddev_ts"))
        if n_prompt > 0 and n_gen == 0 and avg_ts is not None:
            pp_tps = avg_ts
        elif n_gen > 0 and n_prompt == 0 and avg_ts is not None:
            tg_tps = avg_ts
            tg_std = std_ts
    return {"pp_tps": pp_tps, "tg_tps": tg_tps, "stddev_tg_tps": tg_std}


def check_token_parity(candidate_text: str, reference_text: str) -> str:
    """Return PASS only on exact greedy output parity, FAIL on mismatch, UNVERIFIED when missing."""
    if not candidate_text or not reference_text:
        return "UNVERIFIED"
    return "PASS" if candidate_text.strip() == reference_text.strip() else "FAIL"


def benchmark_external_server(
    base_url: str,
    *,
    model: str,
    prompt: str = "Write a concise 4-line haiku about silicon bandwidth.",
    max_tokens: int = 64,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Measure live TTFT and decode tok/s against any local OpenAI or Ollama server URL."""
    clean = base_url.strip().rstrip("/")
    if not (
        clean.startswith("http://127.0.0.1:")
        or clean.startswith("http://localhost:")
        or clean.startswith("http://[::1]:")
    ):
        raise ValueError("--compare-url must target a loopback http:// server")
    url = f"{clean}/v1/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.monotonic()
    t_first: float | None = None
    chunks = 0
    text_parts: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except ValueError:
                continue
            choices = ev.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue
            delta = choices[0].get("delta") or {}
            tok = delta.get("content") or ""
            if tok:
                if t_first is None:
                    t_first = time.monotonic()
                chunks += 1
                text_parts.append(str(tok))
    t_end = time.monotonic()
    ttft_ms = round(((t_first or t_end) - t0) * 1000.0, 2)
    decode_s = max(1e-4, t_end - (t_first or t0))
    tg_tps = round((max(1, chunks - 1)) / decode_s, 2) if chunks > 1 else None
    return {
        "label": "external_server",
        "ttft_ms": ttft_ms,
        "tg_tps": tg_tps,
        "chunks": chunks,
        "text": "".join(text_parts),
    }


def run_prove_live(
    model_path: str | Path,
    *,
    bench_bin: str | Path,
    base_env: dict[str, str],
    pp_tokens: int = 512,
    tg_tokens: int = 64,
    reps: int = 3,
    compare_stock: bool = False,
) -> dict[str, Any]:
    """Execute live llama-bench (and optional stock baseline) and build a verified prove receipt."""
    mp = Path(model_path).expanduser().resolve()
    if not mp.is_file():
        raise FileNotFoundError(f"GGUF model not found: {mp}")

    cmd = [
        str(bench_bin),
        "-m", str(mp),
        "-p", str(int(pp_tokens)),
        "-n", str(int(tg_tokens)),
        "-r", str(int(reps)),
        "-o", "json",
    ]
    res = subprocess.run(cmd, env=base_env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"llama-bench failed (rc={res.returncode}): {res.stderr.strip()[:240]}")
    sr_metrics = parse_llama_bench_json(res.stdout)

    stock_metrics: dict[str, float | None] = {"pp_tps": None, "tg_tps": None}
    if compare_stock:
        stock_env = dict(base_env)
        stock_env["GGML_VK_DISABLE_AGX_TUNING"] = "1"
        stock_env["GGML_VK_DISABLE_COOPMAT"] = "1"
        stock_env["SANDRUNE_DISABLE_AUTOTUNE_DB"] = "1"
        sres = subprocess.run(cmd, env=stock_env, capture_output=True, text=True, check=False)
        if sres.returncode == 0:
            stock_metrics = parse_llama_bench_json(sres.stdout)

    import hub_cli  # noqa: E402
    quant = hub_cli._extract_quant_label(mp.name)
    return build_prove_receipt(
        model_name=mp.name,
        model_size_bytes=mp.stat().st_size,
        model_quant=quant,
        model_sha256_prefix=_file_sha256_prefix(mp),
        pp_tokens=pp_tokens,
        tg_tokens=tg_tokens,
        reps=reps,
        sandrunes_pp_tps=sr_metrics["pp_tps"],
        sandrunes_tg_tps=sr_metrics["tg_tps"],
        sandrunes_stddev_tg_tps=sr_metrics["stddev_tg_tps"],
        stock_pp_tps=stock_metrics["pp_tps"],
        stock_tg_tps=stock_metrics["tg_tps"],
        correctness_verdict="UNVERIFIED",
        compare_stock=compare_stock,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", nargs="?", default="dry-run-model.gguf")
    ap.add_argument("--pp", type=int, default=512)
    ap.add_argument("--tg", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--compare-stock", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-card", default=None)
    ap.add_argument("--verify", default=None, help="Verify an existing prove receipt JSON (fail-closed)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.verify:
        p = Path(args.verify)
        if p.is_symlink() or not p.is_file():
            raise SystemExit("ERROR: --verify path must be a regular non-symlink file")
        data = json.loads(p.read_text(encoding="utf-8"))
        validated = validate_prove_receipt(data)
        print(json.dumps({"valid": True, "schema": validated["schema"], "receipt_sha256": validated["receipt_sha256"]}, sort_keys=True))
        return 0

    receipt = build_prove_receipt(
        model_name=args.model,
        pp_tokens=args.pp,
        tg_tokens=args.tg,
        reps=args.reps,
        compare_stock=args.compare_stock,
    )
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_card:
        render_prove_card_png(receipt, args.out_card)
    print(json.dumps(receipt, sort_keys=True) if args.json else json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
