#!/usr/bin/env python3
"""Deterministic pure-stdlib SVG chart generator for SandRunes v1 benchmarks.

Reads live verified numbers from `site/benchmarks.json` (plus documented
empirical DRAM roofline and VRAM-delta constants from `README.md`,
`BENCHMARKS.md`, and `docs/sandrune/HARDWARE.md`) and emits four light/dark
Tufte-style pure-vector SVGs under `docs/sandrune/charts/`:

  1. v1-cross-silicon-speedup.svg
  2. v1-qwen35-7quant-pareto.svg
  3. v1-big-dense-and-vram.svg
  4. v1-dram-roofline-saturation.svg

Usage:
  python3 tools/sandrune/generate_benchmark_svgs.py          # write SVGs
  python3 tools/sandrune/generate_benchmark_svgs.py --check  # exit 1 on drift
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[2]
BENCHMARKS_JSON = REPO / "site" / "benchmarks.json"
OUT_DIR = REPO / "docs" / "sandrune" / "charts"

FONT_DISPLAY = '"JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace'
FONT_SANS = '"IBM Plex Sans", "Space Grotesk", "DejaVu Sans", sans-serif'
FONT_MONO = '"JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace'

_CHIP_DEFS = (
    '    <linearGradient id="srDichroic" x1="0" y1="0" x2="1" y2="0">',
    '      <stop offset="0%" stop-color="#EADBB8" stop-opacity="0.72"/>',
    '      <stop offset="28%" stop-color="#DFC896" stop-opacity="0.62"/>',
    '      <stop offset="52%" stop-color="#CBE84E" stop-opacity="0.58"/>',
    '      <stop offset="76%" stop-color="#56D6B4" stop-opacity="0.62"/>',
    '      <stop offset="100%" stop-color="#4BC2D6" stop-opacity="0.78"/>',
    '    </linearGradient>',
    '    <linearGradient id="srPinV" x1="0" y1="0" x2="1" y2="0">',
    '      <stop offset="0%" stop-color="#64748B"/><stop offset="32%" stop-color="#F1F5F9"/>',
    '      <stop offset="68%" stop-color="#CBD5E1"/><stop offset="100%" stop-color="#475569"/>',
    '    </linearGradient>',
    '    <linearGradient id="srPinH" x1="0" y1="0" x2="0" y2="1">',
    '      <stop offset="0%" stop-color="#64748B"/><stop offset="32%" stop-color="#F1F5F9"/>',
    '      <stop offset="68%" stop-color="#CBD5E1"/><stop offset="100%" stop-color="#475569"/>',
    '    </linearGradient>',
    '    <linearGradient id="srPkg" x1="0" y1="0" x2="1" y2="1">',
    '      <stop offset="0%" stop-color="#3B4552"/><stop offset="45%" stop-color="#20262E"/><stop offset="100%" stop-color="#11161D"/>',
    '    </linearGradient>',
    '    <radialGradient id="srGem" cx="46%" cy="46%" r="68%">',
    '      <stop offset="0%" stop-color="#FDE047"/><stop offset="34%" stop-color="#F59E0B"/>',
    '      <stop offset="74%" stop-color="#B45309"/><stop offset="100%" stop-color="#5C1D07"/>',
    '    </radialGradient>',
    '    <pattern id="hatchLight" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">',
    '      <rect width="8" height="8" fill="#EAE4D4"/>',
    '      <line class="hatch-line" x1="0" y1="0" x2="0" y2="8"/>',
    '    </pattern>',
    '    <pattern id="hatchDark" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">',
    '      <rect width="8" height="8" fill="#18202A"/>',
    '      <line class="hatch-line" x1="0" y1="0" x2="0" y2="8"/>',
    '    </pattern>',
)


def _chip_icon_svg(x: float, y: float, size: float = 20.0) -> str:
    scale = size / 64.0
    pins = []
    for pos in (15.5, 21.5, 27.5, 33.5, 39.5, 45.5):
        pins.append(f'<rect x="{pos - 1.6:.1f}" y="2.0" width="3.2" height="8.5" rx="0.9" fill="url(#srPinV)"/>')
        pins.append(f'<rect x="{pos - 1.6:.1f}" y="53.5" width="3.2" height="8.5" rx="0.9" fill="url(#srPinV)"/>')
        pins.append(f'<rect x="2.0" y="{pos - 1.6:.1f}" width="8.5" height="3.2" rx="0.9" fill="url(#srPinH)"/>')
        pins.append(f'<rect x="53.5" y="{pos - 1.6:.1f}" width="8.5" height="3.2" rx="0.9" fill="url(#srPinH)"/>')
    gems = []
    for gx, gy, v1, v2 in (
        (19.0, 19.0, "M20.2 29.8 L24.5 25.0 L27.6 26.2 L30.3 20.4", "M21.0 21.2 L24.8 25.0 L29.8 29.4"),
        (33.0, 19.0, "M34.2 29.5 L38.6 25.4 L42.0 26.8 L44.3 20.5", "M35.0 20.8 L39.2 24.8 L43.8 29.2"),
        (19.0, 33.0, "M20.5 43.8 L24.6 39.0 L27.8 40.4 L30.3 34.4", "M21.2 35.0 L25.4 39.2 L29.8 43.6"),
        (33.0, 33.0, "M34.4 43.8 L38.8 39.0 L41.8 40.1 L44.2 34.4", "M35.0 34.8 L39.4 39.2 L43.8 43.4"),
    ):
        gems.append(
            f'<rect x="{gx:.1f}" y="{gy:.1f}" width="12.0" height="12.0" rx="1.1" fill="url(#srGem)" stroke="#451A03" stroke-width="0.6"/>'
            f'<polygon points="{gx+0.5:.1f},{gy+0.5:.1f} {gx+11.5:.1f},{gy+0.5:.1f} {gx+6.0:.1f},{gy+6.0:.1f}" fill="#FEF08A" opacity="0.28"/>'
            f'<path d="{v1}" fill="none" stroke="#FDE047" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round" opacity="0.85"/>'
            f'<path d="{v1}" fill="none" stroke="#FFFBEB" stroke-width="0.65" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<path d="{v2}" fill="none" stroke="#FEF08A" stroke-width="0.7" stroke-linecap="round" opacity="0.75"/>'
        )
    return (
        f'  <g transform="translate({x:.1f}, {y:.1f}) scale({scale:.5f})" aria-hidden="true">'
        + "".join(pins)
        + '<path d="M14.5 9 L49.5 9 L55 14.5 L55 49.5 L49.5 55 L14.5 55 L9 49.5 L9 14.5 Z" fill="url(#srPkg)" stroke="#64748B" stroke-width="1.0"/>'
        + '<path d="M16 11.8 L48 11.8 L52.2 16 L52.2 48 L48 52.2 L16 52.2 L11.8 48 L11.8 16 Z" fill="none" stroke="#94A3B8" stroke-width="0.7" stroke-dasharray="2.1 1.6" opacity="0.62"/>'
        + '<rect x="17.0" y="17.0" width="30.0" height="30.0" rx="2.0" fill="#070A0D" stroke="#020617" stroke-width="0.8"/>'
        + "".join(gems)
        + '</g>'
    )

# Documented hardware constants cited directly from README.md, BENCHMARKS.md, and HARDWARE.md
# (values not stored as separate structured columns inside site/benchmarks.json rows).
VRAM_DELTAS_MIB: tuple[dict[str, Any], ...] = (
    {
        "label": "RTX PRO 6000 · Qwen3.8-27B Q8_0",
        "cand_mib": 26963,
        "ctrl_mib": 27335,
        "delta_mib": 372,
        "source": "BENCHMARKS.md Option B s3",
    },
    {
        "label": "2x Tesla T4 · Qwen3.8-27B UD-Q4_K_XL",
        "cand_mib": 16686,
        "ctrl_mib": 17058,
        "delta_mib": 372,
        "source": "BENCHMARKS.md Option B s3",
    },
    {
        "label": "RTX PRO 6000 · Muse-Glimmer-30B Q8_0",
        "cand_mib": 27715,
        "ctrl_mib": 27991,
        "delta_mib": 276,
        "source": "BENCHMARKS.md Option B s3",
    },
    {
        "label": "2x Tesla T4 · Muse-Glimmer-30B UD-Q4_K_XL",
        "cand_mib": 15078,
        "ctrl_mib": 15330,
        "delta_mib": 252,
        "source": "BENCHMARKS.md Option B s3",
    },
)

L40S_QWEN4_VRAM_GIB = {
    "sandrunes_gib": 23.4,
    "stock_gib": 44.5,
    "sandrunes_tg": 116.84,
    "source": "README.md Benchmarks",
}

FITQ2_FQ2_MIB = 2131.0
FITQ2_FQ2_RATIO = 2.148

DRAM_ROOF_ENTRIES: tuple[dict[str, Any], ...] = (
    {
        "label": "Apple M4 · q4_0 KV decode",
        "sublabel": "SLC/L2 cache-assisted (>100% cold roof)",
        "pct": 103.6,
        "band_low": None,
        "measured_gbs": 110.3,
        "roof_gbs": 106.5,
        "style": "cache",
        "detail": "103.6% of 106.5 GB/s",
    },
    {
        "label": "RTX 2060 Max-Q · Q5_K decode",
        "sublabel": "Turing Vulkan (0 spills)",
        "pct": 98.7,
        "band_low": None,
        "measured_gbs": 243.92,
        "roof_gbs": 247.12,
        "style": "cold",
        "detail": "98.7% (243.92 / 247.12 GB/s)",
    },
    {
        "label": "Steam Deck RDNA2 · 7-format peak",
        "sublabel": "RADV LPDDR5 (band: 95.4%-98.5%)",
        "pct": 98.5,
        "band_low": 95.4,
        "measured_gbs": 82.8,
        "roof_gbs": 84.11,
        "style": "cold_band",
        "detail": "95.4-98.5% of 84.11 GB/s",
    },
    {
        "label": "Apple M1 Pro 0x6f · Q8_0 decode",
        "sublabel": "Honeykrisp SB8 (0 spills)",
        "pct": 93.7,
        "band_low": None,
        "measured_gbs": 156.41,
        "roof_gbs": 167.0,
        "style": "cold",
        "detail": "93.7% (156.41 / 167.0 GB/s)",
    },
    {
        "label": "Apple M1 Pro 0x6f · Q4_K decode",
        "sublabel": "Honeykrisp SB8 (0 spills)",
        "pct": 81.6,
        "band_low": None,
        "measured_gbs": 136.2,
        "roof_gbs": 167.0,
        "style": "cold",
        "detail": "81.6% (136.2 / 167.0 GB/s)",
    },
)

QWEN35_QUANTS: tuple[tuple[str, str], ...] = (
    ("Q8_0 (f16 KV)", "Qwen3.5-4B-Q8_0-kv_f16"),
    ("Q6_K (f16 KV)", "Qwen3.5-4B-Q6_K-kv_f16"),
    ("Q5_K_M (f16 KV)", "Qwen3.5-4B-Q5_K_M-kv_f16"),
    ("Q4_K_M (f16 KV)", "Qwen3.5-4B-Q4_K_M-kv_f16"),
    ("Q4_K_M (q8_0 KV)", "Qwen3.5-4B-Q4_K_M-kv_q8_0"),
    ("IQ4_XS (f16 KV)", "Qwen3.5-4B-IQ4_XS-kv_f16"),
    ("Q3_K_M (f16 KV)", "Qwen3.5-4B-Q3_K_M-kv_f16"),
    ("UD-IQ3_XXS (f16)", "Qwen3.5-4B-UD-IQ3_XXS-kv_f16"),
)


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _fmt_p(p_val: float | None) -> str:
    if p_val is None:
        return "n/a"
    if p_val < 0.001:
        return f"pH={p_val:.4f}"
    return f"pH={p_val:.3f}"


def _lookup_row(
    rows: list[dict[str, Any]],
    arena: str,
    model: str,
    metric: str,
    control_label: str,
) -> dict[str, Any]:
    matches = [
        r for r in rows
        if r.get("arena") == arena
        and r.get("model") == model
        and r.get("metric") == metric
        and r.get("control_label") == control_label
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected 1 row for ({arena!r}, {model!r}, {metric!r}, {control_label!r}), found {len(matches)}"
        )
    return matches[0]


def _svg_header(width: int, height: int, title: str, desc: str, extra_css: str = "") -> list[str]:
    css = f"""
    .card {{ fill: #FAF8F1; stroke: #CFC6B2; stroke-width: 1; }}
    .title {{ fill: #12171D; font: 700 16.5px {FONT_DISPLAY}; }}
    .subtitle {{ fill: #3C4752; font: 400 12px {FONT_SANS}; }}
    .panel-title {{ fill: #12171D; font: 700 12.5px {FONT_DISPLAY}; }}
    .label {{ fill: #12171D; font: 600 11.5px {FONT_SANS}; }}
    .sublabel {{ fill: #3C4752; font: 400 10.5px {FONT_SANS}; }}
    .mono {{ fill: #12171D; font: 600 11px {FONT_MONO}; paint-order: stroke fill; stroke: #FAF8F1; stroke-width: 3.5px; stroke-linejoin: round; }}
    .mono-muted {{ fill: #3C4752; font: 400 10px {FONT_MONO}; }}
    .label-halo {{ fill: #12171D; font: 600 11.5px {FONT_SANS}; paint-order: stroke fill; stroke: #FAF8F1; stroke-width: 4px; stroke-linejoin: round; }}
    .footnote {{ fill: #3C4752; font: 400 10px {FONT_SANS}; }}
    .axis {{ stroke: #9C927E; stroke-width: 1; }}
    .grid {{ stroke: #EAE4D4; stroke-width: 1; }}
    .parity {{ stroke: #3C4752; stroke-width: 1.25; stroke-dasharray: 4,3; }}
    .bar-stock {{ fill: #09586B; }}
    .bar-scalar {{ fill: #08634B; }}
    .bar-v0103 {{ fill: #425900; }}
    .bar-base {{ fill: #9C927E; }}
    .bar-ctrl {{ fill: #3C4752; }}
    .bar-cache {{ fill: url(#hatchLight); stroke: #425900; stroke-width: 1.5; }}
    .dot-c1 {{ fill: #09586B; }}
    .dot-c2 {{ fill: #08634B; }}
    .dot-c3 {{ fill: #425900; }}
    .dot-stock {{ fill: #FAF8F1; stroke: #3C4752; stroke-width: 1.6; }}
    .dot-stock-alt {{ fill: #FAF8F1; stroke: #425900; stroke-width: 1.6; }}
    .stem {{ stroke: #CFC6B2; stroke-width: 1.5; }}
    .band {{ fill: #09586B; fill-opacity: 0.25; }}
    .band-cap {{ stroke: #09586B; stroke-width: 1.6; }}
    .hatch-line {{ stroke: #425900; stroke-width: 1.3; stroke-opacity: 0.65; }}
    .divider {{ stroke: #CFC6B2; stroke-width: 1; }}
    @media (prefers-color-scheme: dark) {{
      .card {{ fill: #0B0E12; stroke: #212C38; }}
      .title {{ fill: #F4EFE2; }}
      .subtitle {{ fill: #AAB6C2; }}
      .panel-title {{ fill: #F4EFE2; }}
      .label {{ fill: #F4EFE2; }}
      .sublabel {{ fill: #AAB6C2; }}
      .mono {{ fill: #F4EFE2; stroke: #0B0E12; }}
      .mono-muted {{ fill: #AAB6C2; }}
      .label-halo {{ fill: #F4EFE2; stroke: #0B0E12; }}
      .footnote {{ fill: #AAB6C2; }}
      .axis {{ stroke: #344659; }}
      .grid {{ stroke: #18202A; }}
      .parity {{ stroke: #AAB6C2; }}
      .bar-stock {{ fill: #4BC2D6; }}
      .bar-scalar {{ fill: #56D6B4; }}
      .bar-v0103 {{ fill: #DFC896; }}
      .bar-base {{ fill: #344659; }}
      .bar-ctrl {{ fill: #8E9CA9; }}
      .bar-cache {{ fill: url(#hatchDark); stroke: #DFC896; stroke-width: 1.5; }}
      .dot-c1 {{ fill: #4BC2D6; }}
      .dot-c2 {{ fill: #56D6B4; }}
      .dot-c3 {{ fill: #DFC896; }}
      .dot-stock {{ fill: #0B0E12; stroke: #AAB6C2; stroke-width: 1.6; }}
      .dot-stock-alt {{ fill: #0B0E12; stroke: #DFC896; stroke-width: 1.6; }}
      .stem {{ stroke: #212C38; }}
      .band {{ fill: #4BC2D6; fill-opacity: 0.25; }}
      .band-cap {{ stroke: #4BC2D6; stroke-width: 1.6; }}
      .hatch-line {{ stroke: #DFC896; stroke-width: 1.3; stroke-opacity: 0.65; }}
      .divider {{ stroke: #212C38; }}
    }}
    {extra_css}
    """.strip()
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="title desc">',
        f'  <title id="title">{_esc(title)}</title>',
        f'  <desc id="desc">{_esc(desc)}</desc>',
        "  <defs>",
        *_CHIP_DEFS,
        "  </defs>",
        "  <style>",
        *[f"    {line}" for line in css.splitlines()],
        "  </style>",
        f'  <rect class="card" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10"/>',
        f'  <rect x="10" y="0.75" width="{width - 20}" height="2" rx="1" fill="url(#srDichroic)"/>',
        _chip_icon_svg(width - 42, 16, 22.0),
    ]


def _svg_footer() -> list[str]:
    return ["</svg>", ""]


def build_cross_silicon_speedup(data: dict[str, Any]) -> str:
    rows = data["v1_rc_multivendor_mvssb"]["rows"]
    specs = (
        ("M1 8 GiB · KosmicKrisp", "Qwen3.5-4B Q4_K_M · pp512", "vs stock", "bar-stock",
         _lookup_row(rows, "m1_8g_kosmickrisp_vk", "Qwen3.5-4B-Q4_K_M", "pp512", "stock_525dba5")),
        ("RTX 2060 VK (_bcol)", "Bonsai-27B Q1_0 · tg64", "vs stock", "bar-stock",
         _lookup_row(rows, "rtx2060_vulkan_coopmat", "bonsai_27b_q1_0", "tg64", "upstream_stock")),
        ("M1 Pro 0x6f · Honeykrisp", "Cascade-3-30B-A3B · pp512", "vs 0x6f off", "bar-scalar",
         _lookup_row(rows, "m1pro_hk_2x2", "Cascade-3-30B-A3B-XS-IQ4NL-IQ2XS", "pp512", "scalar_0x6f_off")),
        ("M1 Pro 0x6f · Honeykrisp", "Qwen3.5-4B Q6_K · pp512", "vs stock", "bar-stock",
         _lookup_row(rows, "optb_m1pro_hk_coopmat_qwen35_sweep", "Qwen3.5-4B-Q6_K-kv_f16", "pp512", "upstream_stock")),
        ("M1 Pro 0x6f · Honeykrisp", "Qwen3.5-4B Q8_0 · tg128", "vs stock", "bar-stock",
         _lookup_row(rows, "optb_m1pro_hk_coopmat_qwen35_sweep", "Qwen3.5-4B-Q8_0-kv_f16", "tg128", "upstream_stock")),
        ("L40S 48 GiB · CUDA sm_89", "Inkling-2-Mini · pp2048", "vs v0.10.3", "bar-v0103",
         _lookup_row(rows, "l40s_sm89_post_fix", "Inkling-2-Mini", "pp2048", "v0.10.3")),
        ("RDNA2 14 GiB · RADV", "Qwen4-35B-A3B · pp512", "vs v0.10.3", "bar-v0103",
         _lookup_row(rows, "rdna2_iso_3arm", "qwen4_35b_a3b", "pp512", "v0.10.3")),
        ("RTX 2060 VK (_bcol)", "Bonsai-27B Q1_0 · pp512", "vs stock", "bar-stock",
         _lookup_row(rows, "rtx2060_vulkan_coopmat", "bonsai_27b_q1_0", "pp512", "upstream_stock")),
        ("RDNA2 14 GiB · RADV", "Inkling-2-Mini · tg64", "vs stock", "bar-stock",
         _lookup_row(rows, "rdna2_iso_3arm", "inkling2_mini", "tg64", "upstream_stock")),
    )
    items = sorted(specs, key=lambda x: float(x[4]["ratio"]), reverse=True)

    w, h = 960, 476
    x0, x1 = 355, 815
    y_top = 104
    row_h = 36
    max_x = 3.5

    def sx(val: float) -> float:
        return x0 + (val / max_x) * (x1 - x0)

    out = _svg_header(
        w,
        h,
        "SandRunes v1 Cross-Silicon Flagship Speedups",
        "Zero-baseline horizontal bar chart showing N=12 Holm-Bonferroni verified speedups across Apple M1, M1 Pro, AMD RDNA2, RTX 2060 Vulkan, and L40S CUDA.",
    )
    out.append('  <text class="title" x="28" y="34">Cross-Silicon Flagship Speedups (N=12 Cold ABCCBA, Holm-Bonferroni)</text>')
    out.append('  <text class="subtitle" x="28" y="54">Speedup ratio (higher is faster, zero baseline). Dashed line marks 1.0x parity; all 9 bars pass pH &lt;= 0.016.</text>')

    # Compact legend strip under subtitle
    leg = [
        (28, "bar-stock", "vs upstream stock"),
        (170, "bar-scalar", "vs scalar (0x6f off)"),
        (318, "bar-v0103", "vs v0.10.3"),
    ]
    for lx, cls, lbl in leg:
        out.append(f'  <rect class="{cls}" x="{lx}" y="68" width="12" height="10" rx="2"/>')
        out.append(f'  <text class="sublabel" x="{lx + 18}" y="77">{_esc(lbl)}</text>')

    # Grid ticks
    y_bot = y_top + len(items) * row_h - 4
    for tick in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        tx = sx(tick)
        if tick == 0.0:
            out.append(f'  <line class="axis" x1="{tx:.1f}" y1="{y_top - 10}" x2="{tx:.1f}" y2="{y_bot}"/>')
        elif tick == 1.0:
            out.append(f'  <line class="parity" x1="{tx:.1f}" y1="{y_top - 12}" x2="{tx:.1f}" y2="{y_bot}"/>')
            out.append(f'  <text class="mono" x="{tx:.1f}" y="{y_top - 16}" text-anchor="middle">1.0x parity</text>')
        else:
            out.append(f'  <line class="grid" x1="{tx:.1f}" y1="{y_top - 10}" x2="{tx:.1f}" y2="{y_bot}"/>')
        out.append(f'  <text class="mono-muted" x="{tx:.1f}" y="{y_bot + 16}" text-anchor="middle">{tick:.1f}x</text>')

    for idx, (hw, work, cmp_lbl, cls, row) in enumerate(items):
        y = y_top + idx * row_h
        ratio = float(row["ratio"])
        bw = sx(ratio) - x0
        ph = _fmt_p(row.get("p_holm"))
        out.append(f'  <text class="label" x="{x0 - 12}" y="{y + 11}" text-anchor="end">{_esc(hw)}</text>')
        out.append(f'  <text class="sublabel" x="{x0 - 12}" y="{y + 24}" text-anchor="end">{_esc(work)} ({_esc(cmp_lbl)})</text>')
        out.append(f'  <rect class="{cls}" x="{x0:.1f}" y="{y + 3}" width="{bw:.1f}" height="20" rx="2"/>')
        out.append(f'  <text class="mono" x="{x0 + bw + 7:.1f}" y="{y + 17}">{ratio:.2f}x * {ph}</text>')

    out.append(
        f'  <text class="footnote" x="28" y="{h - 14}">Source: site/benchmarks.json (v0.10.3 line, 46 receipts / 436 rows, 301/301 stored Holm reconciled). * = N=12 Holm WIN (pH &lt; 0.05). Note: RDNA2 Qwen4 vs stock is 1.02x tg / 1.00x pp.</text>'
    )
    out.extend(_svg_footer())
    return "\n".join(out)


def build_qwen35_7quant_pareto(data: dict[str, Any]) -> str:
    rows = data["v1_rc_multivendor_mvssb"]["rows"]
    w, h = 980, 580
    out = _svg_header(
        w,
        h,
        "Qwen3.5-4B 7-Quant + q8_0 KV Cross-Backend Pareto",
        "2x2 faceted Cleveland dot plot comparing Qwen3.5-4B pp512 and tg128 across 7 quants plus q8_0 KV on Apple M1 Pro Honeykrisp (0x6f vs Scalar vs stock) and RTX 2060 Max-Q (CUDA vs Vulkan vs stock).",
    )
    out.append('  <text class="title" x="28" y="34">Qwen3.5-4B: 7-Quant + q8_0 KV Sweep (pp512 &amp; tg128, N=12 Cold ABCCBA)</text>')
    out.append('  <text class="subtitle" x="28" y="54">Hollow markers show upstream stock; filled markers show c700721. q8_0 KV stays within ~1-3% of f16 KV at half the KV RAM.</text>')

    # Legend
    # M1 Pro shapes: circle=0x6f, diamond=scalar; RTX shapes: circle=CUDA, diamond=Vulkan
    leg_y = 74
    out.append(f'  <circle class="dot-c1" cx="34" cy="{leg_y}" r="4.5"/>')
    out.append(f'  <text class="sublabel" x="44" y="{leg_y + 3.5}">M1 Pro 0x6f / RTX CUDA (c700721)</text>')
    out.append(f'  <polygon class="dot-c2" points="266,{leg_y - 5} 271,{leg_y} 266,{leg_y + 5} 261,{leg_y}"/>')
    out.append(f'  <text class="sublabel" x="277" y="{leg_y + 3.5}">M1 Pro Scalar / RTX Vulkan (c700721)</text>')
    out.append(f'  <circle class="dot-stock" cx="515" cy="{leg_y}" r="4.2"/>')
    out.append(f'  <text class="sublabel" x="525" y="{leg_y + 3.5}">stock (0x6f / CUDA)</text>')
    out.append(f'  <polygon class="dot-stock-alt" points="658,{leg_y - 4.8} 662.8,{leg_y} 658,{leg_y + 4.8} 653.2,{leg_y}"/>')
    out.append(f'  <text class="sublabel" x="669" y="{leg_y + 3.5}">stock (Scalar / Vulkan)</text>')

    def draw_facet(
        px: int,
        py: int,
        pw: int,
        title: str,
        arena_a: str,
        arena_b: str,
        metric: str,
        max_val: float,
        ticks: tuple[float, ...],
        show_labels: bool,
    ) -> None:
        out.append(f'  <text class="panel-title" x="{px}" y="{py - 12}">{_esc(title)}</text>')
        y_start = py + 12
        row_step = 22
        y_end = y_start + (len(QWEN35_QUANTS) - 1) * row_step

        def sx(v: float) -> float:
            return px + (v / max_val) * pw

        for t in ticks:
            tx = sx(t)
            cls = "axis" if t == 0 else "grid"
            out.append(f'  <line class="{cls}" x1="{tx:.1f}" y1="{y_start - 10}" x2="{tx:.1f}" y2="{y_end + 10}"/>')
            lbl = f"{int(t)}" if float(t).is_integer() else f"{t:.0f}"
            out.append(f'  <text class="mono-muted" x="{tx:.1f}" y="{y_end + 24}" text-anchor="middle">{lbl}</text>')

        for i, (qlabel, mid) in enumerate(QWEN35_QUANTS):
            y = y_start + i * row_step
            ra = _lookup_row(rows, arena_a, mid, metric, "upstream_stock")
            rb = _lookup_row(rows, arena_b, mid, metric, "upstream_stock")
            va_cand, va_stock = float(ra["candidate"]), float(ra["control"])
            vb_cand, vb_stock = float(rb["candidate"]), float(rb["control"])
            lo = min(va_cand, va_stock, vb_cand, vb_stock)
            hi = max(va_cand, va_stock, vb_cand, vb_stock)

            if show_labels:
                out.append(f'  <text class="label" x="{px - 10}" y="{y + 4}" text-anchor="end">{_esc(qlabel)}</text>')

            out.append(f'  <line class="stem" x1="{sx(lo):.1f}" y1="{y}" x2="{sx(hi):.1f}" y2="{y}"/>')
            # Stock markers first (behind candidate)
            out.append(f'  <polygon class="dot-stock-alt" points="{sx(vb_stock):.1f},{y - 4.3} {sx(vb_stock) + 4.3:.1f},{y} {sx(vb_stock):.1f},{y + 4.3} {sx(vb_stock) - 4.3:.1f},{y}"/>')
            out.append(f'  <circle class="dot-stock" cx="{sx(va_stock):.1f}" cy="{y}" r="3.9"/>')
            # Candidate markers
            out.append(f'  <polygon class="dot-c2" points="{sx(vb_cand):.1f},{y - 4.8} {sx(vb_cand) + 4.8:.1f},{y} {sx(vb_cand):.1f},{y + 4.8} {sx(vb_cand) - 4.8:.1f},{y}"/>')
            out.append(f'  <circle class="dot-c1" cx="{sx(va_cand):.1f}" cy="{y}" r="4.4"/>')
            # Direct label for best candidate in row
            top_v = max(va_cand, vb_cand)
            top_fmt = f"{top_v:.0f}" if max_val >= 200 else f"{top_v:.1f}"
            out.append(f'  <text class="mono-muted" x="{sx(hi) + 7:.1f}" y="{y + 3.5}">{top_fmt}</text>')

    # Vertical column divider
    out.append('  <line class="divider" x1="556" y1="96" x2="556" y2="528"/>')

    # Left column: Apple M1 Pro (0x6f vs Scalar)
    draw_facet(
        158, 114, 344,
        "M1 Pro Honeykrisp · pp512 (tok/s)",
        "optb_m1pro_hk_coopmat_qwen35_sweep",
        "optb_m1pro_hk_qwen35_sweep",
        "pp512", 400.0, (0, 100, 200, 300, 400), True,
    )
    draw_facet(
        158, 346, 344,
        "M1 Pro Honeykrisp · tg128 (tok/s)",
        "optb_m1pro_hk_coopmat_qwen35_sweep",
        "optb_m1pro_hk_qwen35_sweep",
        "tg128", 35.0, (0, 10, 20, 30), True,
    )

    # Right column: RTX 2060 Max-Q (CUDA vs Vulkan)
    draw_facet(
        584, 114, 344,
        "RTX 2060 Max-Q · pp512 (tok/s)",
        "optb_rtx2060_cuda_qwen35_sweep",
        "optb_rtx2060_vk_qwen35_sweep",
        "pp512", 2000.0, (0, 500, 1000, 1500, 2000), False,
    )
    draw_facet(
        584, 346, 344,
        "RTX 2060 Max-Q · tg128 (tok/s)",
        "optb_rtx2060_cuda_qwen35_sweep",
        "optb_rtx2060_vk_qwen35_sweep",
        "tg128", 85.0, (0, 20, 40, 60, 80), False,
    )

    out.append(
        f'  <text class="footnote" x="28" y="{h - 26}">Source: site/benchmarks.json (c700721). Numeric end-label = highest candidate tok/s in each row.</text>'
    )
    out.append(
        f'  <text class="footnote" x="28" y="{h - 12}">RTX 2060 Vulkan pp512 trails stock -1.8%..-10.4% (global use_b_rm + wt_nv_l v1.1 follow-up); CUDA recovers +2.0%..+7.4% tg128 vs v0.10.3.</text>'
    )
    out.extend(_svg_footer())
    return "\n".join(out)


def build_big_dense_and_vram(data: dict[str, Any]) -> str:
    rows = data["v1_rc_multivendor_mvssb"]["rows"]
    w, h = 980, 538
    out = _svg_header(
        w,
        h,
        "27B-30B Big-Dense Throughput and VRAM Compression",
        "Three-panel Tufte chart showing Qwen3.8-27B and Muse-Glimmer-1.5-30B tg128 throughput on RTX PRO 6000 and 2x Tesla T4, exact MiB VRAM savings vs v0.10.3, and L40S Qwen4 plus FITQ 2.0 LFM3 VRAM compression.",
    )
    out.append('  <text class="title" x="28" y="34">27B-30B Big-Dense Throughput &amp; Verified VRAM Compression</text>')
    out.append('  <text class="subtitle" x="28" y="54">Top: paired N=12 decode throughput and peak VRAM savings vs v0.10.3. Bottom: zero-flag Qwen4 &amp; FITQ 2.0 footprint compression.</text>')

    # Top-left panel: tg128 grouped bars
    tg_specs = (
        ("RTX PRO 6000 · Qwen3.8-27B Q8_0", "optb_cloud_rtxpro6000_sm120_bigdense_q8", "Qwen3.8-27B-Q8_0-kv_f16"),
        ("RTX PRO 6000 · Muse-Glimmer-30B Q8_0", "optb_cloud_rtxpro6000_sm120_bigdense_q8", "Muse-Glimmer-1.5-30B-Q8_0-kv_f16"),
        ("2x Tesla T4 · Muse-Glimmer-30B Q4_K_XL", "optb_t4x2_sm75_bigdense", "Muse-Glimmer-1.5-30B-UD-Q4_K_XL-kv_f16"),
        ("2x Tesla T4 · Qwen3.8-27B Q4_K_XL", "optb_t4x2_sm75_bigdense", "Qwen3.8-27B-UD-Q4_K_XL-kv_f16"),
    )
    out.append('  <text class="panel-title" x="28" y="88">A. 27B-30B Decode Throughput (tg128, tok/s)</text>')
    # Mini legend
    out.append('  <rect class="bar-stock" x="28" y="98" width="10" height="8" rx="1.5"/>')
    out.append('  <text class="sublabel" x="42" y="106">c700721</text>')
    out.append('  <rect class="bar-v0103" x="102" y="98" width="10" height="8" rx="1.5"/>')
    out.append('  <text class="sublabel" x="116" y="106">v0.10.3</text>')
    out.append('  <rect class="bar-base" x="172" y="98" width="10" height="8" rx="1.5"/>')
    out.append('  <text class="sublabel" x="186" y="106">stock</text>')

    ax0, ax1 = 28, 520
    ay_top = 122
    group_h = 46
    max_tg = 60.0

    def sxtg(v: float) -> float:
        return ax0 + (v / max_tg) * (ax1 - ax0)

    ay_end = ay_top + len(tg_specs) * group_h - 4
    for t in (0, 15, 30, 45, 60):
        tx = sxtg(t)
        out.append(f'  <line class="{"axis" if t == 0 else "grid"}" x1="{tx:.1f}" y1="{ay_top - 4}" x2="{tx:.1f}" y2="{ay_end}"/>')
        out.append(f'  <text class="mono-muted" x="{tx:.1f}" y="{ay_end + 14}" text-anchor="middle">{t}</text>')

    for idx, (label, arena, model) in enumerate(tg_specs):
        r_v = _lookup_row(rows, arena, model, "tg128", "v0.10.3")
        r_s = _lookup_row(rows, arena, model, "tg128", "upstream_stock")
        r_pp = _lookup_row(rows, arena, model, "pp512", "v0.10.3")
        gy = ay_top + idx * group_h
        cand, v0103, stock = float(r_v["candidate"]), float(r_v["control"]), float(r_s["control"])
        pp_val = float(r_pp["candidate"])
        out.append(f'  <text class="label-halo" x="{ax0}" y="{gy + 9}">{_esc(label)}</text>')
        out.append(f'  <text class="mono-muted" x="{ax1 + 4}" y="{gy + 9}" text-anchor="end">pp512 {pp_val:.0f}</text>')
        for b_i, (val, cls) in enumerate(((cand, "bar-stock"), (v0103, "bar-v0103"), (stock, "bar-base"))):
            by = gy + 14 + b_i * 8
            bw = sxtg(val) - ax0
            out.append(f'  <rect class="{cls}" x="{ax0}" y="{by}" width="{bw:.1f}" height="6.5" rx="1"/>')
        out.append(f'  <text class="mono" x="{sxtg(cand) + 6:.1f}" y="{gy + 21}">{cand:.2f}</text>')

    # Vertical divider between A and B
    out.append('  <line class="divider" x1="560" y1="74" x2="560" y2="320"/>')

    # Top-right panel: Peak VRAM savings (MiB vs v0.10.3)
    out.append('  <text class="panel-title" x="582" y="88">B. Peak VRAM Saved vs v0.10.3 (MiB)</text>')
    out.append('  <text class="sublabel" x="582" y="106">Lower footprint on every 27B-30B target (M4 Qwen3.8: -148 MiB)</text>')
    bx0, bx1 = 582, 875
    by_top = 126
    b_step = 44
    max_mib = 420.0

    def sxm(v: float) -> float:
        return bx0 + (v / max_mib) * (bx1 - bx0)

    by_end = by_top + len(VRAM_DELTAS_MIB) * b_step - 8
    for t in (0, 100, 200, 300, 400):
        tx = sxm(t)
        out.append(f'  <line class="{"axis" if t == 0 else "grid"}" x1="{tx:.1f}" y1="{by_top - 4}" x2="{tx:.1f}" y2="{by_end}"/>')
        out.append(f'  <text class="mono-muted" x="{tx:.1f}" y="{by_end + 14}" text-anchor="middle">{t}</text>')

    for idx, entry in enumerate(VRAM_DELTAS_MIB):
        y = by_top + idx * b_step
        bw = sxm(float(entry["delta_mib"])) - bx0
        out.append(f'  <text class="label-halo" x="{bx0}" y="{y + 10}">{_esc(entry["label"])}</text>')
        out.append(f'  <rect class="bar-scalar" x="{bx0}" y="{y + 15}" width="{bw:.1f}" height="14" rx="2"/>')
        out.append(f'  <text class="mono" x="{bx0 + bw + 6:.1f}" y="{y + 26}">-{entry["delta_mib"]} MiB</text>')

    # Horizontal divider above Panel C
    out.append('  <line class="divider" x1="28" y1="334" x2="952" y2="334"/>')

    # Bottom panel C: Major VRAM compression receipts (GiB, zero baseline)
    fitq_row = _lookup_row(rows, "t4x2_sm75", "LFM3-1.7B-FITQ2", "vram_compression_fq4_fq2", "f16_ctrl_mib")
    f16_gib = float(fitq_row["control"]) / 1024.0
    fq4_gib = float(fitq_row["candidate"]) / 1024.0
    fq4_ratio = float(fitq_row["ratio"])
    fq2_gib = FITQ2_FQ2_MIB / 1024.0

    out.append('  <text class="panel-title" x="28" y="358">C. Major VRAM Footprint Compression (GiB, zero baseline)</text>')
    cx0, cx1 = 300, 815
    max_gib = 50.0

    def sxg(v: float) -> float:
        return cx0 + (v / max_gib) * (cx1 - cx0)

    c_top = 376
    c_bot = 482
    for t in (0, 10, 20, 30, 40, 50):
        tx = sxg(t)
        out.append(f'  <line class="{"axis" if t == 0 else "grid"}" x1="{tx:.1f}" y1="{c_top - 4}" x2="{tx:.1f}" y2="{c_bot}"/>')
        out.append(f'  <text class="mono-muted" x="{tx:.1f}" y="{c_bot + 15}" text-anchor="middle">{t} GiB</text>')

    # Row 1: L40S Qwen4-35B-A3B Q4_K_M (zero-flag)
    y1 = 382
    out.append(f'  <text class="label" x="{cx0 - 12}" y="{y1 + 12}" text-anchor="end">L40S sm_89 · Qwen4 Q4_K_M</text>')
    out.append(f'  <text class="sublabel" x="{cx0 - 12}" y="{y1 + 25}" text-anchor="end">Zero-flag ({L40S_QWEN4_VRAM_GIB["sandrunes_tg"]:.2f} tg)</text>')
    w_stock = sxg(L40S_QWEN4_VRAM_GIB["stock_gib"]) - cx0
    w_sr = sxg(L40S_QWEN4_VRAM_GIB["sandrunes_gib"]) - cx0
    out.append(f'  <rect class="bar-base" x="{cx0}" y="{y1 + 2}" width="{w_stock:.1f}" height="12" rx="1.5"/>')
    out.append(f'  <text class="mono-muted" x="{cx0 + w_stock + 7:.1f}" y="{y1 + 12}">{L40S_QWEN4_VRAM_GIB["stock_gib"]:.1f} GiB stock</text>')
    out.append(f'  <rect class="bar-stock" x="{cx0}" y="{y1 + 17}" width="{w_sr:.1f}" height="12" rx="1.5"/>')
    ratio_qwen = L40S_QWEN4_VRAM_GIB["stock_gib"] / L40S_QWEN4_VRAM_GIB["sandrunes_gib"]
    out.append(f'  <text class="mono" x="{cx0 + w_sr + 7:.1f}" y="{y1 + 27}">{L40S_QWEN4_VRAM_GIB["sandrunes_gib"]:.1f} GiB ({ratio_qwen:.2f}x smaller)</text>')

    # Row 2: FITQ 2.0 LFM3-1.7B on 2x T4 (scaled cleanly on same 0..50 axis OR labeled with inset ratio)
    y2 = 432
    out.append(f'  <text class="label" x="{cx0 - 12}" y="{y2 + 13}" text-anchor="end">2x T4 · LFM3-1.7B FITQ 2.0</text>')
    out.append(f'  <text class="sublabel" x="{cx0 - 12}" y="{y2 + 26}" text-anchor="end">vs F16 ctrl (decode trade-off)</text>')
    w_f16 = sxg(f16_gib) - cx0
    w_fq4 = sxg(fq4_gib) - cx0
    w_fq2 = sxg(fq2_gib) - cx0
    out.append(f'  <rect class="bar-base" x="{cx0}" y="{y2 + 2}" width="{w_f16:.1f}" height="10" rx="1.5"/>')
    out.append(f'  <text class="mono-muted" x="{cx0 + w_f16 + 7:.1f}" y="{y2 + 11}">{f16_gib:.2f} GiB F16 ctrl ({fitq_row["control"]:.0f} MiB)</text>')
    out.append(f'  <rect class="bar-scalar" x="{cx0}" y="{y2 + 15}" width="{w_fq4:.1f}" height="10" rx="1.5"/>')
    out.append(f'  <text class="mono" x="{cx0 + w_fq4 + 7:.1f}" y="{y2 + 24}">{fq4_gib:.2f} GiB fq4 ({fq4_ratio:.3f}x)</text>')
    out.append(f'  <rect class="bar-v0103" x="{cx0}" y="{y2 + 28}" width="{w_fq2:.1f}" height="10" rx="1.5"/>')
    out.append(f'  <text class="mono" x="{cx0 + w_fq2 + 7:.1f}" y="{y2 + 37}">{fq2_gib:.2f} GiB fq2 ({FITQ2_FQ2_RATIO:.3f}x)</text>')

    out.append(
        f'  <text class="footnote" x="28" y="{h - 25}">Sources: site/benchmarks.json (Panels A &amp; C FITQ 2.0), BENCHMARKS.md Option B s3 (Panel B MiB deltas), README.md (L40S Qwen4 23.4 vs 44.5 GiB).</text>'
    )
    out.append(
        f'  <text class="footnote" x="28" y="{h - 11}">FITQ 2.0 preserves PPL vs F16 ctrl at lower decode throughput than K-quants. M4 16 GiB standing-server-active run: -148 MiB on Qwen3.8-27B.</text>'
    )
    out.extend(_svg_footer())
    return "\n".join(out)


def build_dram_roofline_saturation(_data: dict[str, Any]) -> str:
    w, h = 960, 374
    x0, x1 = 290, 725
    y_top = 98
    row_h = 44
    max_pct = 115.0

    def sx(pct: float) -> float:
        return x0 + (pct / max_pct) * (x1 - x0)

    out = _svg_header(
        w,
        h,
        "Empirical DRAM Bandwidth Roof Saturation",
        "Zero-baseline horizontal bar chart showing measured decode bandwidth as a percentage of each GPU's empirical cold DRAM read/copy roof, with dashed 100% roof line and cache-assisted styling for Apple M4 q4_0 KV.",
    )
    out.append('  <text class="title" x="28" y="34">Empirical DRAM Bandwidth Roof Saturation (Decode Kernels)</text>')
    out.append('  <text class="subtitle" x="28" y="54">Share of measured cold read/copy DRAM roof (vk_roof_probe / STREAM). Hatched bar reflects SLC/L2 cache assist.</text>')

    y_bot = y_top + len(DRAM_ROOF_ENTRIES) * row_h - 6
    for t in (0, 25, 50, 75, 100):
        tx = sx(t)
        if t == 0:
            out.append(f'  <line class="axis" x1="{tx:.1f}" y1="{y_top - 10}" x2="{tx:.1f}" y2="{y_bot}"/>')
        elif t == 100:
            out.append(f'  <line class="parity" x1="{tx:.1f}" y1="{y_top - 14}" x2="{tx:.1f}" y2="{y_bot}"/>')
            out.append(f'  <text class="mono" x="{tx:.1f}" y="{y_top - 19}" text-anchor="middle">100% cold roof</text>')
        else:
            out.append(f'  <line class="grid" x1="{tx:.1f}" y1="{y_top - 10}" x2="{tx:.1f}" y2="{y_bot}"/>')
        out.append(f'  <text class="mono-muted" x="{tx:.1f}" y="{y_bot + 16}" text-anchor="middle">{t}%</text>')

    for idx, entry in enumerate(DRAM_ROOF_ENTRIES):
        y = y_top + idx * row_h
        pct = float(entry["pct"])
        bw = sx(pct) - x0
        out.append(f'  <text class="label" x="{x0 - 12}" y="{y + 13}" text-anchor="end">{_esc(entry["label"])}</text>')
        out.append(f'  <text class="sublabel" x="{x0 - 12}" y="{y + 26}" text-anchor="end">{_esc(entry["sublabel"])}</text>')
        bar_cls = "bar-cache" if entry["style"] == "cache" else "bar-stock"
        out.append(f'  <rect class="{bar_cls}" x="{x0:.1f}" y="{y + 5}" width="{bw:.1f}" height="22" rx="2"/>')
        if entry["band_low"] is not None:
            bx_lo = sx(float(entry["band_low"]))
            bx_hi = sx(pct)
            out.append(f'  <rect class="band" x="{bx_lo:.1f}" y="{y + 2}" width="{bx_hi - bx_lo:.1f}" height="28" rx="1"/>')
            out.append(f'  <line class="band-cap" x1="{bx_lo:.1f}" y1="{y + 2}" x2="{bx_lo:.1f}" y2="{y + 30}"/>')
        out.append(f'  <text class="mono" x="{x0 + bw + 8:.1f}" y="{y + 20}">{_esc(entry["detail"])}</text>')

    out.append(
        f'  <text class="footnote" x="28" y="{h - 25}">Sources: README.md, BENCHMARKS.md, and docs/sandrune/HARDWARE.md empirical hardware bandwidth receipts.</text>'
    )
    out.append(
        f'  <text class="footnote" x="28" y="{h - 11}">Cold DRAM saturation cannot exceed 100%; Apple M4 q4_0 KV exceeds cold roof via L2/SLC cache hits.</text>'
    )
    out.extend(_svg_footer())
    return "\n".join(out)


BUILDERS = (
    ("v1-cross-silicon-speedup.svg", build_cross_silicon_speedup),
    ("v1-qwen35-7quant-pareto.svg", build_qwen35_7quant_pareto),
    ("v1-big-dense-and-vram.svg", build_big_dense_and_vram),
    ("v1-dram-roofline-saturation.svg", build_dram_roofline_saturation),
)


def render_all(benchmarks_path: Path = BENCHMARKS_JSON) -> dict[str, str]:
    data = json.loads(benchmarks_path.read_text(encoding="utf-8"))
    return {name: fn(data) for name, fn in BUILDERS}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate deterministic SandRunes v1 benchmark SVGs")
    ap.add_argument("--check", action="store_true", help="Verify committed SVGs match generated output exactly")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory (default: docs/sandrune/charts)")
    ap.add_argument("--benchmarks-json", type=Path, default=BENCHMARKS_JSON, help="Path to site/benchmarks.json")
    args = ap.parse_args(argv)

    rendered = render_all(args.benchmarks_json)
    if args.check:
        drifted: list[str] = []
        for name, expected in rendered.items():
            path = args.out_dir / name
            if not path.is_file():
                drifted.append(f"MISSING {path}")
                continue
            actual = path.read_text(encoding="utf-8")
            if actual != expected:
                drifted.append(f"DRIFT {path}")
        if drifted:
            for line in drifted:
                print(line, file=sys.stderr)
            return 1
        print(f"OK: {len(rendered)} benchmark SVGs match generator output exactly.")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in rendered.items():
        path = args.out_dir / name
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"WROTE {path} ({len(content.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
