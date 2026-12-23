#!/usr/bin/env python3
"""
SandRunes Hardware-Aware Latest Model Recommender.

Given the live machine's detected GPU/CPU memory budget (including live free
VRAM/RAM headroom), effective memory bandwidth, and backend capabilities,
recommends the strongest latest-generation open-weights model + quantization +
KV cache configuration that runs at an interactive decode speed (default >= 15 t/s)
without OOM or swap thrashing.

Zero external dependencies (Python 3.10+ stdlib only).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import math
import os
import platform
from pathlib import Path
import re
from typing import Any

MAX_CTX_TOKENS = 1_048_576
MIN_CTX_TOKENS = 256
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
TRADEMARK_RE = re.compile(r"\((?:r|tm|c)\)", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")

# Sustained memory bandwidth lookup (GB/s).
# Apple Silicon entries require an Apple/Honeykrisp/MTL device context so NVIDIA
# SKUs such as "Tesla M40" never collide with "M4".
try:
    from .hardware import APPLE_SUSTAINED_BW_GBS as _HW_APPLE_SUSTAINED_BW_GBS
except ImportError:
    try:
        from hardware import APPLE_SUSTAINED_BW_GBS as _HW_APPLE_SUSTAINED_BW_GBS
    except ImportError:
        import importlib.util as _importlib_util
        import sys as _sys

        _hw_path = Path(__file__).resolve().parent / "hardware.py"
        if _hw_path.is_file():
            _hw_spec = _importlib_util.spec_from_file_location("_sandrune_model_rec_hardware", _hw_path)
            if _hw_spec is None or _hw_spec.loader is None:
                raise
            _hw_mod = _importlib_util.module_from_spec(_hw_spec)
            _sys.modules.setdefault("_sandrune_model_rec_hardware", _hw_mod)
            _hw_spec.loader.exec_module(_hw_mod)
            _HW_APPLE_SUSTAINED_BW_GBS = _hw_mod.APPLE_SUSTAINED_BW_GBS
        else:
            # Single-file hermetic fallback when packaged without sibling hardware.py.
            _HW_APPLE_SUSTAINED_BW_GBS = {
                "M5 Max": 465.0, "M5 Pro": 235.0, "M5": 130.0,
                "M4 Max": 464.0, "M4 Pro": 232.0, "M4": 106.5,
                "M3 Ultra": 680.0, "M3 Max": 340.0, "M3 Pro": 127.5, "M3": 85.0,
                "M2 Ultra": 680.0, "M2 Max": 340.0, "M2 Pro": 170.0, "M2": 85.0,
                "M1 Ultra": 680.0, "M1 Max": 340.0, "M1 Pro": 168.6, "M1": 58.0,
            }

APPLE_GPU_BANDWIDTH_GBS: dict[str, float] = dict(_HW_APPLE_SUSTAINED_BW_GBS)

NON_APPLE_GPU_BANDWIDTH_GBS: dict[str, float] = {
    # NVIDIA Blackwell / Ada / Ampere / Turing / Datacenter / Jetson
    "RTX 5090": 1520.0,
    "RTX 5080": 820.0,
    "RTX 5070 Ti": 760.0,
    "RTX 5070": 570.0,
    "RTX 5060 Ti": 380.0,
    "RTX 5060": 320.0,
    "RTX 4090": 860.0,
    "RTX 4080 SUPER": 630.0,
    "RTX 4080": 610.0,
    "RTX 4070 Ti SUPER": 570.0,
    "RTX 4070 Ti": 430.0,
    "RTX 4070 SUPER": 430.0,
    "RTX 4070": 430.0,
    "RTX 4060 Ti": 245.0,
    "RTX 4060": 230.0,
    "RTX 3090 Ti": 860.0,
    "RTX 3090": 790.0,
    "RTX 3080 Ti": 770.0,
    "RTX 3080": 650.0,
    "RTX 3070 Ti": 515.0,
    "RTX 3070": 380.0,
    "RTX 3060 Ti": 380.0,
    "RTX 3060": 305.0,
    "RTX 2080 Ti": 520.0,
    "RTX 2080": 380.0,
    "RTX 2070": 380.0,
    "RTX 2060": 264.0,
    "GTX 1660": 240.0,
    "H200": 4100.0,
    "H100": 2800.0,
    "B200": 6800.0,
    "A100": 1550.0,
    "L40S": 730.0,
    "L40": 730.0,
    "L4": 255.0,
    "Tesla T4": 270.0,
    "T4": 270.0,
    "Jetson AGX Orin": 175.0,
    "Jetson Orin Nano": 58.0,
    "Orin": 102.0,
    # AMD RDNA4 / RDNA3 / RDNA2 / APU / CDNA
    "RX 9070 XT": 545.0,
    "RX 9070": 545.0,
    "RX 7900 XTX": 815.0,
    "RX 7900 XT": 680.0,
    "RX 7900 GRE": 490.0,
    "RX 7800 XT": 530.0,
    "RX 7700 XT": 370.0,
    "RX 7600": 245.0,
    "RX 6950 XT": 490.0,
    "RX 6900 XT": 435.0,
    "RX 6800 XT": 435.0,
    "RX 6800": 435.0,
    "RX 6700 XT": 325.0,
    "RX 6600": 190.0,
    "Radeon 8060S": 215.0,
    "Radeon 8050S": 215.0,
    "Strix Halo": 215.0,
    "Radeon 890M": 90.0,
    "Radeon 880M": 85.0,
    "Radeon 780M": 85.0,
    "RADV VANGOGH": 88.0,
    "Custom GPU 0405": 88.0,
    "Steam Deck": 88.0,
    "MI300X": 4200.0,
    "MI325X": 5000.0,
    # Intel Arc / iGPU
    "Arc B580": 390.0,
    "Arc B570": 320.0,
    "Arc A770": 440.0,
    "Arc A750": 420.0,
    "Arc A580": 360.0,
    "Arc A380": 135.0,
    "Arc 140V": 105.0,
    "Arc 130V": 100.0,
    "Iris Xe": 55.0,
    "UHD Graphics 630": 32.0,
    "UHD Graphics": 32.0,
    "UHD 630": 32.0,
    # Mobile / Edge SoCs
    "Adreno 830": 65.0,
    "Adreno 750": 55.0,
    "Immortalis-G720": 50.0,
    "Mali": 35.0,
}

# Combined lookup exported for compatibility with existing callers/tests.
GPU_BANDWIDTH_GBS: dict[str, float] = {
    **APPLE_GPU_BANDWIDTH_GBS,
    **NON_APPLE_GPU_BANDWIDTH_GBS,
}

# Exact bytes per element for KV cache types (including block scale headers per ggml-common.h).
# block_sph3_kv = 2 + 32 + 16 = 50 B / 128 elems; block_sph2_kv = 2 + 32 = 34 B / 128 elems.
KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
    "sph3_kv": 50.0 / 128.0,
    "sph2_kv": 34.0 / 128.0,
}

# Minimum head_dim divisibility required by each KV quantization block layout.
KV_BLOCK_SIZE: dict[str, int] = {
    "f32": 1,
    "f16": 1,
    "bf16": 1,
    "q8_0": 32,
    "q5_1": 32,
    "q5_0": 32,
    "q4_1": 32,
    "q4_0": 32,
    "iq4_nl": 32,
    "sph3_kv": 128,
    "sph2_kv": 128,
}

KV_QUALITY_PENALTY: dict[str, float] = {
    "f32": 0.0,
    "f16": 0.0,
    "bf16": 0.0,
    "q8_0": 0.1,
    "q5_1": 0.3,
    "q5_0": 0.3,
    "q4_1": 0.6,
    "q4_0": 0.7,
    "iq4_nl": 0.5,
    "sph3_kv": 1.1,
    "sph2_kv": 2.4,
}

VALID_TASKS = ("general", "coding", "reasoning", "vision", "edge", "all")

QUANT_TAG_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:^|[^A-Z0-9])(Q1_?0|IQ1_?[SM])(?:$|[^A-Z0-9])"), "Q1_0"),
    (re.compile(r"(?:^|[^A-Z0-9])(IQ2_?(?:XXS|XS|S|M)|Q2_?[K0])(?:$|[^A-Z0-9])"), "IQ2_XXS"),
    (re.compile(r"(?:^|[^A-Z0-9])(IQ3_?(?:XXS|XS|S|M)|Q3_?K(?:_?[SML])?)(?:$|[^A-Z0-9])"), "IQ3_XXS"),
    (re.compile(r"(?:^|[^A-Z0-9])(IQ4_?(?:XS|NL))(?:$|[^A-Z0-9])"), "IQ4_XS"),
    (re.compile(r"(?:^|[^A-Z0-9])(Q4_?K(?:_?[SML])?|Q4_?[01]|MXFP4)(?:$|[^A-Z0-9])"), "Q4_K_M"),
    (re.compile(r"(?:^|[^A-Z0-9])(Q5_?K(?:_?[SML])?|Q5_?[01])(?:$|[^A-Z0-9])"), "Q5_K_M"),
    (re.compile(r"(?:^|[^A-Z0-9])(Q6_?K)(?:$|[^A-Z0-9])"), "Q6_K"),
    (re.compile(r"(?:^|[^A-Z0-9])(Q8_?0)(?:$|[^A-Z0-9])"), "Q8_0"),
    (re.compile(r"(?:^|[^A-Z0-9])(F16|BF16)(?:$|[^A-Z0-9])"), "F16"),
)


@dataclass(frozen=True)
class SamplingSpec:
    mode: str  # "thinking", "coding", "instruct", "default"
    temp: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repeat_penalty: float
    source: str
    notes: str = ""
    reasoning: str | None = None  # "on", "off", or None (family default)
    reasoning_budget_message: str | None = None

    def to_cli_flags(self) -> list[str]:
        """Exact llama-cli / llama-server flags enforcing official manufacturer sampling."""
        flags = [
            "--temp", f"{self.temp:g}",
            "--top-p", f"{self.top_p:g}",
            "--top-k", str(self.top_k),
            "--min-p", f"{self.min_p:g}",
            "--presence-penalty", f"{self.presence_penalty:g}",
            "--repeat-penalty", f"{self.repeat_penalty:g}",
        ]
        if self.reasoning in ("on", "off", "auto"):
            flags.extend(["--reasoning", self.reasoning])
        if self.reasoning_budget_message is not None:
            flags.extend(["--reasoning-budget-message", self.reasoning_budget_message])
        return flags


# Official manufacturer-recommended sampling presets (verified against HF model cards
# and generation_config.json). Explicit --min-p 0 overrides llama.cpp's 0.05 default.
FAMILY_SAMPLING_PROFILES: dict[str, dict[str, SamplingSpec]] = {
    "MuseGlimmer": {
        "thinking": SamplingSpec(
            mode="thinking", temp=1.0, top_p=0.95, top_k=64, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="meta-models/Muse-Glimmer-1.5-30B-GGUF README (Meta official)",
            notes="Official Meta Muse Glimmer 1.5 preset (xhigh reasoning effort for coding/agents)",
            reasoning="on",
        ),
        "default": SamplingSpec(
            mode="default", temp=1.0, top_p=0.95, top_k=64, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="meta-models/Muse-Glimmer-1.5-30B-GGUF README (Meta official)",
            notes="Official Meta Muse Glimmer 1.5 default sampling",
        ),
    },
    "Qwen4": {
        "thinking": SamplingSpec(
            mode="thinking", temp=1.0, top_p=0.95, top_k=20, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="unsloth/Qwen4-35B-A3B-GGUF README (Qwen official)",
            notes="Official Thinking mode; raise presence_penalty (0..2) only if loops occur",
            reasoning="on",
        ),
        "instruct": SamplingSpec(
            mode="instruct", temp=0.7, top_p=0.80, top_k=20, min_p=0.0,
            presence_penalty=1.5, repeat_penalty=1.0,
            source="unsloth/Qwen4-35B-A3B-GGUF README (Qwen official)",
            notes="Official Non-thinking mode; disables reasoning via --reasoning off",
            reasoning="off",
        ),
    },
    "Qwen3.5": {
        "thinking": SamplingSpec(
            mode="thinking", temp=1.0, top_p=0.95, top_k=20, min_p=0.0,
            presence_penalty=1.5, repeat_penalty=1.0,
            source="unsloth/Qwen3.5-*-GGUF README (Qwen official)",
            notes="Official Thinking mode for general tasks",
            reasoning="on",
        ),
        "coding": SamplingSpec(
            mode="coding", temp=0.6, top_p=0.95, top_k=20, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="unsloth/Qwen3.5-*-GGUF README (Qwen official)",
            notes="Official Thinking mode for precise coding tasks",
            reasoning="on",
        ),
        "instruct": SamplingSpec(
            mode="instruct", temp=0.7, top_p=0.80, top_k=20, min_p=0.0,
            presence_penalty=1.5, repeat_penalty=1.0,
            source="unsloth/Qwen3.5-*-GGUF README (Qwen official)",
            notes="Official Non-thinking / Instruct mode; disables reasoning via --reasoning off",
            reasoning="off",
        ),
    },
    "Gemma4": {
        "default": SamplingSpec(
            mode="default", temp=1.0, top_p=0.95, top_k=64, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="unsloth/gemma-4-*-it-GGUF README (Google official)",
            notes="Standardized Google Gemma 4 sampling across all tasks",
            reasoning=None,
        ),
    },
    "MiniCPM5": {
        "thinking": SamplingSpec(
            mode="thinking", temp=1.0, top_p=0.95, top_k=0, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="openbmb/MiniCPM5-15B-A2.5B-GGUF README (OpenBMB official)",
            notes="Official Thinking mode; --min-p 0 required to override llama.cpp 0.05 default",
            reasoning="on",
        ),
        "instruct": SamplingSpec(
            mode="instruct", temp=0.7, top_p=0.80, top_k=20, min_p=0.0,
            presence_penalty=1.5, repeat_penalty=1.0,
            source="openbmb/MiniCPM5-15B-A2.5B-GGUF README (OpenBMB official)",
            notes="Official Non-thinking mode; disables reasoning via --reasoning off",
            reasoning="off",
        ),
    },
    "Bonsai": {
        "default": SamplingSpec(
            mode="default", temp=0.7, top_p=0.95, top_k=20, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="prism-ml/Bonsai-27B-gguf README (PrismML official)",
            notes="Official PrismML Bonsai-27B Q1_0 sampling",
            reasoning=None,
        ),
    },
    "LFM3": {
        "default": SamplingSpec(
            mode="default", temp=0.1, top_p=1.0, top_k=50, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.1,
            source="LiquidAI/LFM3-1.7B generation_config.json & README (LiquidAI official)",
            notes="Official LiquidAI general sampling",
            reasoning=None,
        ),
        "thinking": SamplingSpec(
            mode="thinking", temp=1.0, top_p=0.95, top_k=20, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="LiquidAI/LFM3-1.7B-GGUF README (LiquidAI official)",
            notes="Official LiquidAI math & science reasoning sampling",
            reasoning="on",
        ),
    },
    "Cascade3": {
        "thinking": SamplingSpec(
            mode="thinking", temp=1.0, top_p=0.95, top_k=64, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="SandRunes fleet-verified Cascade-3-30B-A3B profile (top_k=64 avoids 131K-vocab CPU sort: +16.1% Apple M1 Pro Honeykrisp / +7.6% Steam Deck; pass --sampling official for NVIDIA raw top_k=0)",
            notes="Verified Thinking/SWE/Agentic mode; top_k=64 eliminates full-vocab top_p CPU sort",
            reasoning="on",
            reasoning_budget_message="I will now respond with the required tool call or final answer.",
        ),
        "official": SamplingSpec(
            mode="official", temp=1.0, top_p=0.95, top_k=0, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="nvidia/Nemotron-Labs-Cascade-3-30B-A3B README (NVIDIA official)",
            notes="Raw manufacturer Thinking/SWE/Agentic mode (--top-k 0 --min-p 0); slower on CPU-bound sampler hosts",
            reasoning="on",
            reasoning_budget_message="I will now respond with the required tool call or final answer.",
        ),
        "instruct": SamplingSpec(
            mode="instruct", temp=1.0, top_p=0.95, top_k=64, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="SandRunes fleet-verified Cascade-3-30B-A3B non-thinking profile",
            notes="Non-thinking mode with top_k=64 CPU-sort guard; disables reasoning via --reasoning off",
            reasoning="off",
        ),
    },
    "LFM2": {
        "default": SamplingSpec(
            mode="default", temp=0.1, top_p=1.0, top_k=50, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.1,
            source="LiquidAI LFM2-MoE family defaults (estimated; not yet fleet-verified)",
            notes="Conservative LiquidAI general sampling (estimated for LFM2-MoE)",
            reasoning=None,
        ),
        "thinking": SamplingSpec(
            mode="thinking", temp=1.0, top_p=0.95, top_k=20, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="LiquidAI LFM2-MoE family defaults (estimated; not yet fleet-verified)",
            notes="Estimated reasoning-mode sampling for LFM2-MoE",
            reasoning="on",
        ),
    },
    "Inkling2": {
        "default": SamplingSpec(
            mode="default", temp=0.7, top_p=0.95, top_k=40, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="thinkingmachines/Inkling-2-Mini card (estimated; not yet fleet-verified)",
            notes="Estimated Inkling2 default sampling",
            reasoning=None,
        ),
        "thinking": SamplingSpec(
            mode="thinking", temp=1.0, top_p=0.95, top_k=40, min_p=0.0,
            presence_penalty=0.0, repeat_penalty=1.0,
            source="thinkingmachines/Inkling-2-Mini card (estimated; not yet fleet-verified)",
            notes="Estimated Inkling2 thinking sampling",
            reasoning="on",
        ),
    },
}

VALID_SAMPLING_MODES = frozenset({"auto", "off", "thinking", "coding", "instruct", "official", "default"})


def _normalize_family_token(raw: str) -> str:
    return re.sub(r"[-_.\s]+", "", (raw or "").strip().lower())


def detect_sampling_family(family_or_name: str) -> str | None:
    """Detect canonical model family from a family label, GGUF filename, or architecture."""
    raw = (family_or_name or "").strip()
    if not raw:
        return None
    if raw in FAMILY_SAMPLING_PROFILES:
        return raw
    norm = _normalize_family_token(raw)
    if "bonsai" in norm:
        return "Bonsai"
    if "glimmer" in norm or "museglimmer" in norm:
        return "MuseGlimmer"
    if "qwen4" in norm:
        return "Qwen4"
    if "qwen35" in norm or "qwopus35" in norm:
        return "Qwen3.5"
    if "gemma4" in norm:
        return "Gemma4"
    if "minicpm5" in norm:
        return "MiniCPM5"
    if "lfm3" in norm:
        return "LFM3"
    if "lfm2" in norm:
        return "LFM2"
    if "inkling2" in norm:
        return "Inkling2"
    if "cascade3" in norm or "nemotroncascade" in norm:
        return "Cascade3"
    return None


def lookup_sampling_profile(
    family_or_name: str,
    *,
    task: str = "general",
    mode: str = "auto",
    strict_mode: bool = False,
) -> SamplingSpec | None:
    """Resolve official manufacturer SamplingSpec for a model family or GGUF filename."""
    mode_norm = (mode or "auto").strip().lower()
    if mode_norm == "off":
        return None
    if mode_norm not in VALID_SAMPLING_MODES:
        raise ValueError(
            f"Unsupported sampling mode {mode!r}; expected one of {sorted(VALID_SAMPLING_MODES)}"
        )
    family = detect_sampling_family(family_or_name)
    if family is None:
        return None
    presets = FAMILY_SAMPLING_PROFILES[family]
    if mode_norm != "auto":
        if mode_norm in presets:
            return presets[mode_norm]
        if strict_mode:
            raise ValueError(
                f"Sampling mode {mode_norm!r} is not defined for {family} "
                f"(supported: {', '.join(presets.keys())})"
            )
        if mode_norm in ("instruct", "thinking"):
            return presets.get("default") or next(iter(presets.values()))
        return presets.get("default") or presets.get("thinking") or next(iter(presets.values()))
    # Auto mode: pick task-matched official preset.
    if task == "coding" and "coding" in presets:
        return presets["coding"]
    if task == "reasoning" and "thinking" in presets:
        return presets["thinking"]
    if "default" in presets:
        return presets["default"]
    return presets.get("thinking") or next(iter(presets.values()))


def sampling_spec_to_dict(spec: SamplingSpec | None) -> dict[str, Any] | None:
    if spec is None:
        return None
    d = asdict(spec)
    d["flags"] = spec.to_cli_flags()
    return d


@dataclass(frozen=True)
class QuantVariant:
    quant: str
    size_gib: float
    active_gb: float
    quality_mult: float
    note: str = ""
    hf_hint: str | None = None


@dataclass(frozen=True)
class CatalogModel:
    id: str
    name: str
    family: str
    release_year: int
    arch: str  # "dense", "moe", "hybrid"
    total_params_b: float
    active_params_b: float
    n_layers: int
    full_attn_frac: float
    n_kv_heads: int
    head_dim: int
    tasks: tuple[str, ...]
    base_quality: float
    hf_hint: str
    summary: str
    quants: tuple[QuantVariant, ...]
    swa_window: int = 0
    release_date: str = ""
    evidence: str = "estimated"


CATALOG_JSON_PATH = Path(__file__).with_name("model_catalog.json")


def load_catalog_json(path: Path | None = None) -> dict[str, Any] | None:
    """Load the shipped JSON model catalog (returns None when absent or malformed)."""
    p = path if path is not None else CATALOG_JSON_PATH
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("schema_version") != 1:
        return None
    models = doc.get("models")
    if not isinstance(models, list) or not models:
        return None
    if not all(isinstance(m, dict) and isinstance(m.get("id"), str) for m in models):
        return None
    return doc


def _index_catalog_metadata(doc: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not doc:
        return {}
    return {m["id"]: m for m in doc["models"]}


CATALOG_DOC = load_catalog_json()
CATALOG_METADATA: dict[str, dict[str, Any]] = _index_catalog_metadata(CATALOG_DOC)

ACCELERATOR_CLASSES = (
    "apple_agx_m1",
    "apple_agx_m4",
    "amd_rdna2_steam_deck",
    "nvidia_turing_plus",
    "intel_gen9",
    "cpu",
)


def classify_accelerator(hw: HardwareProfile) -> str:
    """Map detected hardware onto the catalog's accelerator class tiers."""
    if hw.backend == "cpu":
        return "cpu"
    dev = _normalize_device_name(hw.device_name)
    if hw.backend in ("apple_linux_vk", "apple_metal"):
        if any(tok in dev for tok in ("m4", "m3", "m2")):
            return "apple_agx_m4"
        return "apple_agx_m1"
    if hw.backend == "nvidia_vk":
        return "nvidia_turing_plus"
    if hw.backend == "intel_vk":
        return "intel_gen9"
    if hw.backend == "amd_vk":
        return "amd_rdna2_steam_deck"
    return "amd_rdna2_steam_deck"


def catalog_metadata(model_id: str) -> dict[str, Any]:
    return CATALOG_METADATA.get(model_id, {})


def _expected_decode_tier(model_id: str, accelerator_class: str) -> float | None:
    meta = catalog_metadata(model_id)
    tiers = meta.get("expected_decode_tps")
    if not isinstance(tiers, dict):
        return None
    val = tiers.get(accelerator_class)
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


# Curated latest mid-December 2026 open-weights catalog (aligned with SandRunes modern model policy).
MODEL_CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel(
        id="muse-glimmer-1.5-30b",
        name="Muse-Glimmer-1.5-30B",
        family="MuseGlimmer",
        release_year=2026,
        arch="dense",
        total_params_b=29.6,
        active_params_b=27.8,
        n_layers=52,
        full_attn_frac=0.25,
        n_kv_heads=2,
        head_dim=128,
        tasks=("general", "coding", "reasoning"),
        base_quality=97.0,
        hf_hint="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        summary="Meta dense 27.8B+1.8B ViT agentic coder (16:1 GQA, 3:1 SWA-2048 tiny KV; prefer Unsloth UD-Q4_K_XL + Unsloth DFlash-2 drafter for 99.90%/99.92% QAT match)",
        release_date="2026-12-16",
        evidence="estimated",
        quants=(
            QuantVariant("Q8_0", 27.58, 27.58, 1.00, "near-lossless 8-bit", hf_hint="unsloth/Muse-Glimmer-1.5-30B-GGUF"),
            QuantVariant("Q4_K_M", 17.92, 17.92, 0.97, "standard 4-bit", hf_hint="ggml-org/Muse-Glimmer-1.5-30B-GGUF"),
            QuantVariant("UD-Q4_K_XL", 14.61, 14.61, 0.98, "Unsloth QAT-matched INT4 (99.90% QAT / 99.92% DFlash-2 match; 24 GiB fit)", hf_hint="unsloth/Muse-Glimmer-1.5-30B-GGUF"),
            QuantVariant("INT4-Q4_K", 14.61, 14.61, 0.96, "Meta INT4 Q4_K (96.59% QAT / 77.57% DFlash-2 match; 24 GiB fit)", hf_hint="meta-models/Muse-Glimmer-1.5-30B-GGUF"),
            QuantVariant("IQ3_S", 11.82, 11.82, 0.93, "compact 3-bit (16 GiB fit; pair with 1.48-1.75 GiB DFlash-2 drafter)"),
        ),
        swa_window=2048,
    ),
    CatalogModel(
        id="qwen4-35b-a3b",
        name="Qwen4-35B-A3B",
        family="Qwen4",
        release_year=2026,
        arch="moe",
        total_params_b=35.0,
        active_params_b=3.0,
        n_layers=40,
        full_attn_frac=0.25,
        n_kv_heads=2,
        head_dim=256,
        tasks=("general", "coding", "reasoning"),
        base_quality=96.0,
        hf_hint="unsloth/Qwen4-35B-A3B-GGUF",
        summary="Frontier sparse MoE (35B total, 3B active): elite coding/reasoning at small-model speed",
        release_date="2026-12-12",
        evidence="measured",
        quants=(
            QuantVariant("Q8_0", 36.8, 3.45, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q6_K", 28.6, 2.75, 0.99, "high precision 6-bit"),
            QuantVariant("Q4_K_M", 20.8, 2.25, 0.96, "balanced 4-bit"),
            QuantVariant("IQ4_XS", 18.8, 2.05, 0.95, "compact 4-bit imatrix"),
            QuantVariant("IQ3_XXS", 15.2, 1.75, 0.90, "tight-memory 3-bit"),
            QuantVariant(
                "IQ2_XXS",
                10.27,
                1.30,
                0.80,
                "16 GiB 192E pruned 2-bit (2 shards)",
                hf_hint="Jakevin/Qwen4-35B-A3B-12GB-IQ2XXS-192E-GGUF",
            ),
        ),
    ),
    CatalogModel(
        id="qwen35-27b",
        name="Qwen3.5-27B",
        family="Qwen3.5",
        release_year=2026,
        arch="dense",
        total_params_b=27.0,
        active_params_b=27.0,
        n_layers=64,
        full_attn_frac=0.25,
        n_kv_heads=4,
        head_dim=256,
        tasks=("general", "coding", "reasoning"),
        base_quality=95.0,
        hf_hint="unsloth/Qwen3.5-27B-GGUF",
        summary="Flagship 27B dense model for high-bandwidth GPUs (>= 340 GB/s)",
        release_date="2026-12-05",
        evidence="estimated",
        quants=(
            QuantVariant("Q8_0", 28.5, 28.5, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q6_K", 22.1, 22.1, 0.99, "high precision 6-bit"),
            QuantVariant("Q4_K_M", 16.5, 16.5, 0.96, "balanced 4-bit"),
            QuantVariant("IQ4_XS", 14.8, 14.8, 0.95, "compact 4-bit imatrix"),
        ),
    ),
    CatalogModel(
        id="gemma4-31b",
        name="Gemma4-31B",
        family="Gemma4",
        release_year=2026,
        arch="dense",
        total_params_b=31.0,
        active_params_b=31.0,
        n_layers=60,
        full_attn_frac=0.20,
        n_kv_heads=8,
        head_dim=256,
        swa_window=1024,
        tasks=("general", "reasoning", "vision"),
        base_quality=94.0,
        hf_hint="unsloth/gemma-4-31B-it-GGUF",
        summary="Flagship multimodal Gemma 4 dense 31B for high-bandwidth workstations",
        release_date="2026-12-03",
        evidence="estimated",
        quants=(
            QuantVariant("Q8_0", 32.5, 32.5, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q6_K", 25.2, 25.2, 0.99, "high precision 6-bit"),
            QuantVariant("Q4_K_M", 18.8, 18.8, 0.96, "balanced 4-bit"),
            QuantVariant("IQ4_XS", 16.8, 16.8, 0.95, "compact 4-bit imatrix"),
        ),
    ),
    CatalogModel(
        id="gemma4-26b-a4b",
        name="Gemma4-26B-A4B",
        family="Gemma4",
        release_year=2026,
        arch="moe",
        total_params_b=26.0,
        active_params_b=4.0,
        n_layers=48,
        full_attn_frac=0.20,
        n_kv_heads=8,
        head_dim=256,
        swa_window=1024,
        tasks=("general", "reasoning", "vision"),
        base_quality=91.5,
        hf_hint="unsloth/gemma-4-26B-A4B-it-GGUF",
        summary="Fast multimodal Gemma 4 MoE (26B total, 4B active): ideal for 16-24 GiB machines",
        release_date="2026-12-01",
        evidence="estimated",
        quants=(
            QuantVariant("Q8_0", 25.02, 4.50, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 15.78, 2.85, 0.96, "balanced 4-bit"),
            QuantVariant("IQ4_XS", 12.66, 2.60, 0.95, "compact 4-bit imatrix"),
            QuantVariant("IQ3_S", 10.51, 2.15, 0.90, "tight-memory 3-bit dynamic"),
            QuantVariant("IQ2_XXS", 9.24, 1.85, 0.81, "ultra-compact 2-bit dynamic"),
        ),
    ),
    CatalogModel(
        id="minicpm5-15b-a2.5b",
        name="MiniCPM5-15B-A2.5B",
        family="MiniCPM5",
        release_year=2026,
        arch="moe",
        total_params_b=15.0,
        active_params_b=2.5,
        n_layers=28,
        full_attn_frac=1.0,
        n_kv_heads=2,
        head_dim=128,
        tasks=("general", "coding", "reasoning"),
        base_quality=88.0,
        hf_hint="openbmb/MiniCPM5-15B-A2.5B-GGUF",
        summary="High-efficiency 15B MoE (2.5B active): sweet spot for 12-16 GiB laptops & Steam Deck",
        release_date="2026-11-25",
        evidence="measured",
        quants=(
            QuantVariant("Q8_0", 15.8, 2.85, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 9.1, 2.00, 0.96, "balanced 4-bit"),
            QuantVariant("IQ4_XS", 8.03, 1.85, 0.95, "compact 4-bit (~29 t/s on Steam Deck)"),
            QuantVariant("IQ3_XXS", 6.4, 1.55, 0.90, "tight-memory 3-bit"),
        ),
    ),
    CatalogModel(
        id="bonsai-27b-q1",
        name="Bonsai-27B",
        family="Bonsai",
        release_year=2026,
        arch="dense",
        total_params_b=27.0,
        active_params_b=27.0,
        n_layers=64,
        full_attn_frac=1.0,
        n_kv_heads=8,
        head_dim=128,
        tasks=("general", "coding", "reasoning"),
        base_quality=85.5,
        hf_hint="prism-ml/Bonsai-27B-gguf",
        summary="Native 1-bit Q1_0 27B accelerated by SandRunes zero-pcw bit-plane popcount (3.54 GiB)",
        release_date="2026-11-20",
        evidence="measured",
        quants=(
            QuantVariant("Q1_0", 3.54, 3.54, 0.96, "native 1-bit popcount (SB8)"),
        ),
    ),
    CatalogModel(
        id="qwen35-9b",
        name="Qwen3.5-9B",
        family="Qwen3.5",
        release_year=2026,
        arch="dense",
        total_params_b=9.0,
        active_params_b=9.0,
        n_layers=32,
        full_attn_frac=0.25,
        n_kv_heads=4,
        head_dim=256,
        tasks=("general", "coding", "reasoning"),
        base_quality=84.5,
        hf_hint="unsloth/Qwen3.5-9B-GGUF",
        summary="Strong 9B dense all-rounder with hybrid GDN attention and tiny KV footprint",
        release_date="2026-11-12",
        evidence="measured",
        quants=(
            QuantVariant("Q8_0", 9.6, 9.6, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 5.29, 5.29, 0.96, "balanced 4-bit"),
            QuantVariant("IQ4_XS", 4.81, 4.81, 0.95, "compact 4-bit"),
        ),
    ),
    CatalogModel(
        id="gemma4-e4b",
        name="Gemma4-E4B",
        family="Gemma4",
        release_year=2026,
        arch="dense",
        total_params_b=4.5,
        active_params_b=4.5,
        n_layers=34,
        full_attn_frac=0.20,
        n_kv_heads=4,
        head_dim=256,
        swa_window=512,
        tasks=("general", "vision", "edge"),
        base_quality=79.5,
        hf_hint="unsloth/gemma-4-E4B-it-GGUF",
        summary="Compact multimodal Gemma 4 E4B: crisp vision + text for 6-8 GiB GPUs & laptops",
        release_date="2026-11-08",
        evidence="measured",
        quants=(
            QuantVariant("Q8_0", 5.2, 5.2, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 4.64, 4.64, 0.96, "balanced 4-bit"),
            QuantVariant("IQ4_XS", 4.39, 4.39, 0.95, "compact 4-bit"),
        ),
    ),
    CatalogModel(
        id="qwen35-4b",
        name="Qwen3.5-4B",
        family="Qwen3.5",
        release_year=2026,
        arch="dense",
        total_params_b=4.0,
        active_params_b=4.0,
        n_layers=32,
        full_attn_frac=0.25,
        n_kv_heads=4,
        head_dim=256,
        tasks=("general", "coding", "edge"),
        base_quality=78.5,
        hf_hint="unsloth/Qwen3.5-4B-GGUF",
        summary="Fast 4B dense coder & assistant for 6-8 GiB GPUs, ultrabooks, and edge nodes",
        release_date="2026-11-05",
        evidence="measured",
        quants=(
            QuantVariant("Q8_0", 4.3, 4.3, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 2.55, 2.55, 0.96, "balanced 4-bit"),
            QuantVariant("IQ4_XS", 2.31, 2.31, 0.95, "compact 4-bit"),
        ),
    ),
    CatalogModel(
        id="gemma4-e2b",
        name="Gemma4-E2B",
        family="Gemma4",
        release_year=2026,
        arch="dense",
        total_params_b=2.3,
        active_params_b=2.3,
        n_layers=26,
        full_attn_frac=0.20,
        n_kv_heads=2,
        head_dim=256,
        swa_window=512,
        tasks=("general", "vision", "edge"),
        base_quality=72.5,
        hf_hint="unsloth/gemma-4-E2B-it-GGUF",
        summary="Ultra-portable multimodal Gemma 4 E2B for 4 GiB devices and CPU laptops",
        release_date="2026-10-22",
        evidence="estimated",
        quants=(
            QuantVariant("Q8_0", 2.7, 2.7, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 1.7, 1.7, 0.96, "balanced 4-bit"),
        ),
    ),
    CatalogModel(
        id="qwen35-2b",
        name="Qwen3.5-2B",
        family="Qwen3.5",
        release_year=2026,
        arch="dense",
        total_params_b=2.0,
        active_params_b=2.0,
        n_layers=24,
        full_attn_frac=0.25,
        n_kv_heads=2,
        head_dim=256,
        tasks=("general", "coding", "edge"),
        base_quality=70.5,
        hf_hint="unsloth/Qwen3.5-2B-GGUF",
        summary="Snappy 2B model with minimal KV footprint for low-RAM and CPU-only hosts",
        release_date="2026-10-15",
        evidence="estimated",
        quants=(
            QuantVariant("Q8_0", 2.15, 2.15, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 1.38, 1.38, 0.96, "balanced 4-bit"),
        ),
    ),
    CatalogModel(
        id="lfm3-1.7b",
        name="LFM3-1.7B",
        family="LFM3",
        release_year=2026,
        arch="hybrid",
        total_params_b=1.7,
        active_params_b=1.7,
        n_layers=24,
        full_attn_frac=0.33,
        n_kv_heads=4,
        head_dim=64,
        tasks=("general", "edge"),
        base_quality=69.5,
        hf_hint="LiquidAI/LFM3-1.7B-GGUF",
        summary="Ultra-fast hybrid conv+attention 1.7B for constrained SBCs, phones, and CPU fallback",
        release_date="2026-10-28",
        evidence="measured",
        quants=(
            QuantVariant("Q8_0", 1.85, 1.85, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 1.12, 1.12, 0.96, "balanced 4-bit"),
        ),
    ),
    CatalogModel(
        id="qwen35-0.8b",
        name="Qwen3.5-0.8B",
        family="Qwen3.5",
        release_year=2026,
        arch="dense",
        total_params_b=0.8,
        active_params_b=0.8,
        n_layers=24,
        full_attn_frac=0.25,
        n_kv_heads=2,
        head_dim=256,
        tasks=("general", "edge"),
        base_quality=58.0,
        hf_hint="unsloth/Qwen3.5-0.8B-GGUF",
        summary="Featherweight sub-1B model that runs smoothly on virtually any hardware",
        release_date="2026-10-08",
        evidence="estimated",
        quants=(
            QuantVariant("Q8_0", 0.90, 0.90, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 0.58, 0.58, 0.96, "balanced 4-bit"),
        ),
    ),
    CatalogModel(
        id="cascade-3-30b-a3b",
        name="Cascade-3-30B-A3B",
        family="Cascade3",
        release_year=2026,
        arch="moe",
        total_params_b=30.0,
        active_params_b=3.0,
        n_layers=48,
        full_attn_frac=0.25,
        n_kv_heads=2,
        head_dim=128,
        tasks=("general", "coding", "reasoning"),
        base_quality=91.0,
        hf_hint="nvidia/Nemotron-Labs-Cascade-3-30B-A3B-GGUF",
        summary="NVIDIA Cascade-3 sparse MoE (30B total, 3B active): SWE/agentic coder at small-model decode cost",
        release_date="2026-12-10",
        evidence="estimated",
        quants=(
            QuantVariant("Q8_0", 31.5, 3.20, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 18.2, 2.20, 0.96, "balanced 4-bit"),
            QuantVariant("IQ4_NL", 16.8, 2.05, 0.95, "compact 4-bit non-linear"),
            QuantVariant("IQ2_XS", 10.8, 1.35, 0.80, "tight-memory 2-bit"),
        ),
    ),
    CatalogModel(
        id="qwen4-8b",
        name="Qwen4-8B",
        family="Qwen4",
        release_year=2026,
        arch="dense",
        total_params_b=8.0,
        active_params_b=8.0,
        n_layers=36,
        full_attn_frac=0.25,
        n_kv_heads=4,
        head_dim=128,
        tasks=("general", "coding", "reasoning"),
        base_quality=88.0,
        hf_hint="unsloth/Qwen4-8B-GGUF",
        summary="Qwen4 8B dense sibling: strong coding/writing with a small KV footprint for 8-12 GiB GPUs",
        release_date="2026-12-08",
        evidence="estimated",
        quants=(
            QuantVariant("Q8_0", 8.6, 8.6, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 4.9, 4.9, 0.96, "balanced 4-bit"),
            QuantVariant("IQ4_XS", 4.4, 4.4, 0.95, "compact 4-bit imatrix"),
        ),
    ),
    CatalogModel(
        id="inkling-2-mini",
        name="Inkling-2-Mini",
        family="Inkling2",
        release_year=2026,
        arch="moe",
        total_params_b=26.4,
        active_params_b=3.4,
        n_layers=48,
        full_attn_frac=0.25,
        n_kv_heads=8,
        head_dim=128,
        tasks=("general", "coding", "reasoning"),
        base_quality=87.0,
        hf_hint="unsloth/Inkling-2-Mini-GGUF",
        summary="Thinking Machines Inkling-2-Mini looped sparse MoE (26.4B total, 3.4B unique / 5.4B looped active, 24 physical -> 48 logical layers)",
        release_date="2026-11-20",
        evidence="measured",
        quants=(
            QuantVariant("NVFP4", 16.42, 3.90, 1.00, "native training precision (24 GiB+ hosts)", hf_hint="ggml-org/Inkling-2-Mini-GGUF"),
            QuantVariant("Q2_K", 11.06, 3.20, 0.94, "zero-IQ-LUT 2-bit k-quant (16 GiB hosts)", hf_hint="bartowski/Inkling-2-Mini-GGUF"),
            QuantVariant("UD-Q2_K_XL", 8.51, 2.81, 0.93, "compact dynamic 2-bit quant (16 GiB hosts)", hf_hint="unsloth/Inkling-2-Mini-GGUF"),
        ),
    ),
    CatalogModel(
        id="lfm2-moe-24b-a2b",
        name="LFM2-MoE-24B-A2B",
        family="LFM2",
        release_year=2026,
        arch="moe",
        total_params_b=24.0,
        active_params_b=2.0,
        n_layers=32,
        full_attn_frac=0.25,
        n_kv_heads=4,
        head_dim=64,
        tasks=("general", "coding", "edge"),
        base_quality=81.0,
        hf_hint="LiquidAI/LFM2-MoE-24B-A2B-GGUF",
        summary="LiquidAI LFM2 sparse MoE (24B total, 2B active) hybrid conv+attention for 16-24 GiB laptops",
        release_date="2026-11-18",
        evidence="estimated",
        quants=(
            QuantVariant("Q8_0", 24.8, 2.30, 1.00, "near-lossless 8-bit"),
            QuantVariant("Q4_K_M", 14.5, 1.60, 0.96, "balanced 4-bit"),
            QuantVariant("IQ4_XS", 13.1, 1.45, 0.95, "compact 4-bit imatrix"),
            QuantVariant("IQ3_XXS", 10.6, 1.25, 0.90, "tight-memory 3-bit"),
        ),
    ),
)


@dataclass
class HardwareProfile:
    device_name: str
    backend: str  # "apple_linux_vk", "apple_metal", "nvidia_vk", "amd_vk", "intel_vk", "gpu_vk", "cpu"
    memory_kind: str  # "uma", "nvidia_vram", "amdgpu_ttm", "gpu_vram", "sys_ram", "override"
    total_mem_gib: float
    safe_budget_gib: float
    live_free_gib: float | None
    peak_bw_gbs: float
    eff_factor: float
    bw_source: str  # "table:<key>", "override", "estimated_cpu_*", "estimated_*_fallback"
    hardware_budget_gib: float | None = None
    live_constrained: bool = False
    selected_device: str | None = None
    coopmat: bool = False
    int_dot: bool | None = None
    is_apple_linux: bool = False
    coopmat_icd_ready: bool = False

    def __post_init__(self) -> None:
        if self.hardware_budget_gib is None:
            self.hardware_budget_gib = self.safe_budget_gib


@dataclass
class Recommendation:
    rank: int
    model_id: str
    name: str
    family: str
    release_year: int
    arch: str
    quant: str
    kv_type: str
    ctx: int
    weights_gib: float
    kv_gib: float
    total_footprint_gib: float
    active_gb: float
    est_tg_tps: float
    effective_quality: float
    score: float
    fit: str  # "FITS_CLEAN", "TIGHT_FIT", "BELOW_SPEED_FLOOR"
    meets_speed_floor: bool
    tasks: list[str]
    hf_hint: str
    summary: str
    flags: list[str]
    notes: str
    sampling: dict[str, Any] | None = None
    release_date: str = ""
    evidence: str = "estimated"
    accelerator_class: str = ""
    expected_decode_tps: float | None = None
    reason: str = ""
    download_hint: str = ""
    latest_rank: int = 0


def sanitize_display_text(text: Any) -> str:
    """Strip ASCII control chars so filesystem names never inject terminal escapes."""
    return CONTROL_CHAR_RE.sub("", str(text if text is not None else ""))


def _normalize_device_name(device_name: str) -> str:
    cleaned = TRADEMARK_RE.sub("", device_name or "")
    return WHITESPACE_RE.sub(" ", cleaned).strip().lower()


def _matches_sku_boundary(normalized_name: str, sku_key: str) -> bool:
    pat = rf"(?<![a-z0-9]){re.escape(sku_key.lower())}(?![a-z0-9])"
    return re.search(pat, normalized_name) is not None


def lookup_gpu_bandwidth(device_name: str, driver_name: str = "") -> tuple[float | None, str]:
    """Vendor-aware, token-boundary longest-key match against known sustained GPU bandwidths."""
    if not device_name:
        return None, "unknown"
    norm = _normalize_device_name(device_name)
    ctx_low = f"{norm} {_normalize_device_name(driver_name)}"
    is_apple_ctx = any(tok in ctx_low for tok in ("apple", "honeykrisp", "mtl"))

    if is_apple_ctx:
        for key in sorted(APPLE_GPU_BANDWIDTH_GBS.keys(), key=len, reverse=True):
            if _matches_sku_boundary(norm, key):
                return APPLE_GPU_BANDWIDTH_GBS[key], f"table:{key}"

    for key in sorted(NON_APPLE_GPU_BANDWIDTH_GBS.keys(), key=len, reverse=True):
        if _matches_sku_boundary(norm, key):
            return NON_APPLE_GPU_BANDWIDTH_GBS[key], f"table:{key}"

    return None, "unknown"


def detect_cpu_name() -> str:
    """Detect human-readable CPU model name without external dependencies."""
    try:
        p = Path("/proc/cpuinfo")
        if p.is_file():
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            for prefix in ("model name", "hardware"):
                for line in lines:
                    if line.lower().startswith(prefix):
                        parts = line.split(":", 1)
                        if len(parts) == 2 and parts[1].strip():
                            return sanitize_display_text(parts[1].strip())
    except OSError:
        pass
    proc = sanitize_display_text(platform.processor().strip())
    if proc:
        return proc
    mach = sanitize_display_text(platform.machine().strip())
    return f"CPU ({mach})" if mach else "CPU"


def estimate_cpu_bandwidth_gbs() -> tuple[float, str]:
    """Conservative sustained memory bandwidth estimate for CPU-only fallback."""
    mach = platform.machine().lower()
    if mach in ("arm64", "aarch64"):
        return 36.0, "estimated_cpu_arm64"
    cpu_cores = os.cpu_count() or 4
    if cpu_cores >= 24:
        return 60.0, "estimated_cpu_workstation"
    if cpu_cores >= 12:
        return 42.0, "estimated_cpu_ddr5"
    return 30.0, "estimated_cpu_ddr4"


def is_kv_type_compatible(kv_type: str, head_dim: int) -> bool:
    """Verify head_dim satisfies ggml KV cache block divisibility (e.g. 128 for SPH2/SPH3)."""
    blk = KV_BLOCK_SIZE.get(kv_type)
    if blk is None or head_dim <= 0:
        return False
    return (head_dim % blk) == 0


def estimate_kv_cache_gib(
    n_layers: int,
    full_attn_frac: float,
    n_kv_heads: int,
    head_dim: int,
    ctx: int,
    kv_type: str,
    *,
    swa_window: int = 0,
    ubatch: int = 512,
) -> float:
    """Compute exact KV cache footprint in GiB for given context length and KV type.

    For interleaved SWA architectures (swa_window > 0 and full_attn_frac < 1.0),
    models both global full-attention layers (ctx cells) and SWA local layers
    (min(ctx, swa_window + ubatch) cells padded to 256 per llama-kv-cache-iswa.cpp:73).
    """
    ctx_i = max(0, int(ctx))
    if ctx_i <= 0:
        return 0.0
    bpe = KV_BYTES_PER_ELEM.get(kv_type, 34.0 / 32.0)
    frac = max(0.05, min(1.0, full_attn_frac))
    if swa_window > 0 and frac < 1.0:
        n_global = max(1.0, float(n_layers) * frac)
        n_swa = max(0.0, float(n_layers) - n_global)
        raw_swa_cells = min(ctx_i, int(swa_window) + max(0, int(ubatch)))
        padded_swa_cells = ((raw_swa_cells + 255) // 256) * 256 if raw_swa_cells > 0 else 0
        eff_layer_tokens = n_global * float(ctx_i) + n_swa * float(padded_swa_cells)
    else:
        eff_layers = max(1.0, float(n_layers) * frac)
        eff_layer_tokens = eff_layers * float(ctx_i)
    total_bytes = 2.0 * eff_layer_tokens * float(n_kv_heads) * float(head_dim) * bpe
    return total_bytes / (1024.0 ** 3)


def estimate_decode_tps(
    hw: HardwareProfile,
    active_gb: float,
    kv_gib_full: float,
    quant: str,
) -> float:
    """Bandwidth-roofline decode tokens/sec estimate at mid-context (~50% KV fill)."""
    kv_read_gb = (kv_gib_full * 1.073741824) * 0.5
    read_gb = max(0.25, active_gb + kv_read_gb)
    eff = hw.eff_factor
    if quant == "Q1_0":
        eff *= 0.88 if hw.backend != "cpu" else 0.72
    elif quant in ("IQ2_XXS", "IQ3_XXS", "IQ4_XS") and hw.int_dot is False and hw.backend not in ("apple_linux_vk", "apple_metal"):
        eff *= 0.88
    return (hw.peak_bw_gbs * eff) / read_gb


def infer_quant_tag(filename: str) -> str:
    """Infer GGUF quantization class from filename (defaulting to Q4_K_M if absent)."""
    up = (filename or "").upper()
    for pat, tag in QUANT_TAG_PATTERNS:
        if pat.search(up):
            return tag
    return "Q4_K_M"


def build_hardware_profile(
    *,
    vk: dict[str, Any],
    mem: dict[str, float],
    vram_guard: dict[str, Any],
    platform_name: str,
    coopmat_icd_ready: bool = False,
    mem_gib_override: float | None = None,
    bw_gbs_override: float | None = None,
    cpu_only: bool = False,
    device_selector: str | None = None,
) -> HardwareProfile:
    """Synthesize a unified HardwareProfile across Apple, NVIDIA, AMD, Intel, and CPU-only hosts."""
    device_name = "CPU" if cpu_only else str(vk.get("device") or "unknown")
    driver_name = str(vk.get("driver") or "")
    selected_id = "CPU" if cpu_only else str(vk.get("selected_id") or "")
    if (
        not cpu_only
        and platform_name == "darwin"
        and device_name in ("unknown", "")
        and selected_id not in ("CPU", "BLAS")
        and platform.machine().lower() in ("arm64", "aarch64")
    ):
        try:
            import subprocess
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            brand = proc.stdout.strip()
            if brand.upper().startswith("APPLE M"):
                device_name = brand
                selected_id = selected_id or "MTL0"
        except (OSError, subprocess.SubprocessError, ValueError):
            device_name = device_name or ""
    dev_upper = f"{device_name} {driver_name} {selected_id}".upper()

    is_apple = (not cpu_only) and (
        ("APPLE M" in dev_upper)
        or ("APPLE" in dev_upper and "SILICON" in dev_upper)
        or ("HONEYKRISP" in dev_upper)
        or (selected_id.startswith("MTL") and platform_name == "darwin")
    )
    is_nvidia = (not cpu_only) and (not is_apple) and any(
        k in dev_upper for k in ("NVIDIA", "GEFORCE", "RTX", "GTX", "QUADRO", "TESLA", "ORIN")
    )
    is_amd = (not cpu_only) and (not is_apple) and (not is_nvidia) and any(
        k in dev_upper for k in ("AMD", "RADEON", "RADV", "VANGOGH", "CUSTOM GPU 0405", "MI300", "STRIX")
    )
    is_intel = (not cpu_only) and (not is_apple) and (not is_nvidia) and (not is_amd) and any(
        k in dev_upper for k in ("INTEL", "UHD", "IRIS", "ARC ")
    )
    is_cpu = (
        cpu_only
        or selected_id in ("CPU", "BLAS")
        or device_name in ("unknown", "CPU", "", "llvmpipe")
        or "LLVMPIPE" in dev_upper
    )

    if is_cpu:
        backend = "cpu"
        if device_name in ("unknown", "CPU", "") or "LLVMPIPE" in dev_upper:
            device_name = detect_cpu_name()
    elif is_apple and platform_name != "darwin":
        backend = "apple_linux_vk"
    elif is_apple:
        backend = "apple_metal"
    elif is_nvidia:
        backend = "nvidia_vk"
    elif is_amd:
        backend = "amd_vk"
    elif is_intel:
        backend = "intel_vk"
    else:
        backend = "gpu_vk"

    is_apple_linux = backend == "apple_linux_vk"

    sys_total = max(0.0, float(mem.get("total") or 0.0))
    sys_avail_raw = mem.get("available")
    sys_avail = max(0.0, float(sys_avail_raw)) if sys_avail_raw is not None and float(sys_avail_raw) >= 0.0 and sys_total > 0 else None

    live_headroom_gib = 0.5
    live_free_gib: float | None = None

    # Determine static hardware memory budget and live free headroom.
    if mem_gib_override is not None and math.isfinite(mem_gib_override) and mem_gib_override > 0:
        memory_kind = "override"
        total_mem_gib = float(mem_gib_override)
        hw_budget_gib = max(0.25, total_mem_gib * 0.85 if total_mem_gib <= 8.0 else total_mem_gib - 1.25)
        live_free_gib = None
    elif backend == "cpu":
        memory_kind = "sys_ram"
        total_mem_gib = sys_total if sys_total > 0 else 8.0
        hw_budget_gib = (
            max(0.5, min(total_mem_gib * 0.72, total_mem_gib - 3.0))
            if total_mem_gib >= 6.0
            else max(0.25, total_mem_gib * 0.65)
        )
        live_free_gib = sys_avail
        live_headroom_gib = 0.75
    elif is_nvidia and vram_guard.get("backend") == "nvidia_vram" and vram_guard.get("total_gib") is not None:
        memory_kind = "nvidia_vram"
        total_mem_gib = float(vram_guard["total_gib"])
        hw_budget_gib = max(0.5, total_mem_gib - (0.65 if total_mem_gib <= 8.0 else 0.90))
        if vram_guard.get("free_gib") is not None:
            live_free_gib = max(0.0, float(vram_guard["free_gib"]))
        live_headroom_gib = 0.35
    elif is_amd and vram_guard.get("backend") == "amdgpu_ttm" and vram_guard.get("total_gib") is not None:
        memory_kind = "amdgpu_ttm"
        gpu_tot = float(vram_guard["total_gib"])
        if sys_total > 0 and gpu_tot >= sys_total * 0.65:
            total_mem_gib = min(gpu_tot, sys_total)
            hw_budget_gib = max(0.75, min(gpu_tot - 1.0, sys_total - 3.5))
        else:
            total_mem_gib = gpu_tot
            hw_budget_gib = max(0.75, gpu_tot - 1.0)
        free_candidates: list[float] = []
        if vram_guard.get("free_gib") is not None:
            free_candidates.append(max(0.0, float(vram_guard["free_gib"])))
        if vram_guard.get("gtt_free_gib") is not None:
            # Guard against amdgpu ttm_global_swapout when GTT headroom is severely depleted.
            gtt_free = max(0.0, float(vram_guard["gtt_free_gib"]))
            if gtt_free < 1.0:
                free_candidates.append(gtt_free)
        if free_candidates:
            live_free_gib = min(free_candidates)
        live_headroom_gib = 0.50
    elif is_apple:
        memory_kind = "uma"
        total_mem_gib = sys_total if sys_total > 0 else 16.0
        if platform_name == "darwin":
            hw_budget_gib = max(0.75, total_mem_gib * 0.75)
        else:
            hw_budget_gib = (
                max(0.75, min(total_mem_gib * 0.80, total_mem_gib - 3.5))
                if total_mem_gib >= 12.0
                else max(0.5, total_mem_gib * 0.72)
            )
        live_free_gib = sys_avail
        live_headroom_gib = 1.0
    else:
        sel_dev = None
        for d in vk.get("all_devices", []) or []:
            if d.get("id") == selected_id:
                sel_dev = d
                break
        if sel_dev and sel_dev.get("total_mib", 0) > 0:
            gpu_tot = float(sel_dev["total_mib"]) / 1024.0
            is_uma_dev = bool(sel_dev.get("uma"))
            memory_kind = "uma" if is_uma_dev else "gpu_vram"
            total_mem_gib = gpu_tot
            hw_budget_gib = max(0.5, gpu_tot - (1.0 if is_uma_dev else 0.75))
            if is_uma_dev and sys_total > 0:
                hw_budget_gib = min(hw_budget_gib, max(0.5, sys_total - 3.5))
            if sel_dev.get("free_mib") is not None:
                live_free_gib = max(0.0, float(sel_dev["free_mib"]) / 1024.0)
            live_headroom_gib = 0.50
        else:
            memory_kind = "sys_ram"
            total_mem_gib = sys_total if sys_total > 0 else 8.0
            hw_budget_gib = (
                max(0.5, total_mem_gib - 4.0)
                if total_mem_gib > 6.0
                else max(0.25, total_mem_gib * 0.65)
            )
            live_free_gib = sys_avail
            live_headroom_gib = 0.75

    # Constrain safe budget by live free memory when co-resident workloads are occupying GPU/RAM.
    live_constrained = False
    safe_budget_gib = hw_budget_gib
    if live_free_gib is not None:
        live_usable = max(0.0, live_free_gib - live_headroom_gib)
        if live_usable < safe_budget_gib:
            safe_budget_gib = live_usable
            live_constrained = True

    # Determine sustained memory bandwidth & backend efficiency factor.
    if bw_gbs_override is not None and math.isfinite(bw_gbs_override) and bw_gbs_override > 0:
        peak_bw = float(bw_gbs_override)
        bw_source = "override"
    elif backend == "cpu":
        peak_bw, bw_source = estimate_cpu_bandwidth_gbs()
    else:
        matched_bw, matched_src = lookup_gpu_bandwidth(device_name, driver_name)
        if matched_bw is not None:
            peak_bw, bw_source = matched_bw, matched_src
        elif is_intel:
            peak_bw, bw_source = 48.0, "estimated_intel_igpu"
        elif is_nvidia:
            peak_bw, bw_source = 280.0, "estimated_nvidia_fallback"
        elif is_amd:
            peak_bw, bw_source = 160.0, "estimated_amd_fallback"
        else:
            peak_bw, bw_source = 60.0, "estimated_gpu_fallback"

    if backend == "cpu":
        eff_factor = 0.45
    elif backend == "intel_vk" and vk.get("int_dot") is False:
        eff_factor = 0.48
    elif backend in ("apple_linux_vk", "apple_metal", "nvidia_vk", "amd_vk"):
        eff_factor = 0.65
    else:
        eff_factor = 0.55

    eff_dev_sel = "CPU" if backend == "cpu" else (
        device_selector if (device_selector and device_selector != "auto") else (selected_id or None)
    )

    return HardwareProfile(
        device_name=sanitize_display_text(device_name),
        backend=backend,
        memory_kind=memory_kind,
        total_mem_gib=round(total_mem_gib, 2),
        safe_budget_gib=round(safe_budget_gib, 2),
        live_free_gib=round(live_free_gib, 2) if live_free_gib is not None else None,
        peak_bw_gbs=round(peak_bw, 1),
        eff_factor=eff_factor,
        bw_source=bw_source,
        hardware_budget_gib=round(hw_budget_gib, 2),
        live_constrained=live_constrained,
        selected_device=eff_dev_sel,
        coopmat=bool(vk.get("coopmat")),
        int_dot=vk.get("int_dot"),
        is_apple_linux=is_apple_linux,
        coopmat_icd_ready=coopmat_icd_ready,
    )


def _runtime_overhead_gib(weights_gib: float) -> float:
    return max(0.30, min(1.5, weights_gib * 0.05))


def _compatible_kv_candidates(
    head_dim: int,
    requested_kv: str,
    *,
    prefer_f16_tiny_kv: bool = False,
    is_metal: bool = False,
) -> tuple[str, ...]:
    if requested_kv != "auto":
        if is_metal and requested_kv in ("sph3_kv", "sph2_kv"):
            return ()
        return (requested_kv,) if is_kv_type_compatible(requested_kv, head_dim) else ()
    # Prefer lossless f16 KV first when the model's f16 KV footprint is tiny (<= 0.50 GiB),
    # avoiding quantized-KV FlashAttention overhead on sparse-KV / SWA / hybrid models.
    cands = ["f16", "q8_0", "iq4_nl"] if prefer_f16_tiny_kv else ["q8_0", "iq4_nl"]
    if not is_metal:
        if is_kv_type_compatible("sph3_kv", head_dim):
            cands.append("sph3_kv")
        if is_kv_type_compatible("sph2_kv", head_dim):
            cands.append("sph2_kv")
    return tuple(c for c in cands if is_kv_type_compatible(c, head_dim))


def _build_flags(
    hw: HardwareProfile,
    kv_type: str,
    ctx: int,
    fit: str,
) -> list[str]:
    flags: list[str] = []
    if hw.backend == "cpu":
        flags.extend(["--device", "CPU"])
    elif hw.selected_device and hw.selected_device != "auto":
        flags.extend(["--device", hw.selected_device])
    flags.extend(["--ctx", str(ctx), "--kv-type", kv_type])
    if hw.is_apple_linux and (hw.coopmat or hw.coopmat_icd_ready):
        flags.append("--coopmat")
    if fit == "TIGHT_FIT":
        flags.extend(["--profile", "auto"])
    return flags


def recommend_models(
    hw: HardwareProfile,
    *,
    task: str = "general",
    min_tps: float = 15.0,
    ctx: int = 8192,
    kv_type: str = "auto",
    top: int = 3,
) -> dict[str, Any]:
    """
    Rank and return the best latest open-weights models that run cleanly and fast
    on the given HardwareProfile.
    """
    task_norm = str(task).strip().lower()
    if task_norm not in VALID_TASKS:
        raise ValueError(f"unsupported task {task!r}; expected one of {', '.join(VALID_TASKS)}")
    if not isinstance(min_tps, (int, float)) or not math.isfinite(float(min_tps)) or float(min_tps) <= 0.0:
        raise ValueError("min_tps must be a finite number > 0")
    if not isinstance(ctx, int) or isinstance(ctx, bool) or ctx < MIN_CTX_TOKENS or ctx > MAX_CTX_TOKENS:
        raise ValueError(f"ctx must be an integer between {MIN_CTX_TOKENS} and {MAX_CTX_TOKENS}")
    if not isinstance(top, int) or isinstance(top, bool) or top < 1 or top > 50:
        raise ValueError("top must be an integer between 1 and 50")
    kv_norm = str(kv_type).strip().lower()
    if kv_norm != "auto" and kv_norm not in KV_BYTES_PER_ELEM:
        raise ValueError(f"unsupported kv_type {kv_type!r}")

    min_tps_f = float(min_tps)
    accel_class = classify_accelerator(hw)

    best_fast_per_model: list[Recommendation] = []
    best_slow_per_model: list[Recommendation] = []
    all_fast_variants: list[Recommendation] = []
    all_slow_variants: list[Recommendation] = []

    for model in MODEL_CATALOG:
        if task_norm not in ("general", "all") and task_norm not in model.tasks:
            continue

        f16_kv_probe = estimate_kv_cache_gib(
            model.n_layers, model.full_attn_frac, model.n_kv_heads, model.head_dim, ctx, "f16"
        )
        kv_cands = _compatible_kv_candidates(
            model.head_dim,
            kv_norm,
            prefer_f16_tiny_kv=(f16_kv_probe <= 0.60),
            is_metal=(hw.backend == "metal"),
        )
        if not kv_cands:
            continue

        best_fast_for_model: Recommendation | None = None
        best_slow_for_model: Recommendation | None = None

        for qv in model.quants:
            overhead = _runtime_overhead_gib(qv.size_gib)
            for chosen_kv in kv_cands:
                kv_gib = estimate_kv_cache_gib(
                    model.n_layers,
                    model.full_attn_frac,
                    model.n_kv_heads,
                    model.head_dim,
                    ctx,
                    chosen_kv,
                    swa_window=model.swa_window,
                )
                total_gib = qv.size_gib + kv_gib + overhead
                if total_gib > hw.safe_budget_gib:
                    continue
                fit_tag = "FITS_CLEAN" if total_gib <= hw.safe_budget_gib * 0.88 else "TIGHT_FIT"
                est_tps = estimate_decode_tps(hw, qv.active_gb, kv_gib, qv.quant)
                eff_q = model.base_quality * qv.quality_mult - KV_QUALITY_PENALTY.get(chosen_kv, 0.0)
                task_bonus = 2.0 if (task_norm not in ("general", "all") and task_norm in model.tasks) else 0.0
                meta = catalog_metadata(model.id)
                tier_tps = _expected_decode_tier(model.id, accel_class)
                meets = est_tps >= min_tps_f
                if meets:
                    speed_bonus = min(4.5, 2.0 * math.log2(max(1.0, est_tps / min_tps_f)))
                    fit_bonus = 0.6 if fit_tag == "FITS_CLEAN" else 0.0
                    score = eff_q + task_bonus + speed_bonus + fit_bonus
                    final_fit = fit_tag
                else:
                    ratio = max(0.05, est_tps / min_tps_f)
                    score = eff_q * (0.5 + 0.5 * ratio) + task_bonus
                    final_fit = "BELOW_SPEED_FLOOR"

                note_parts = [p for p in (qv.note, f"KV={chosen_kv}") if p]
                if model.arch == "moe":
                    note_parts.append(f"{model.active_params_b:g}B active")
                if hw.live_constrained:
                    note_parts.append(f"live-free capped at {hw.safe_budget_gib:.1f} GiB")

                spec = lookup_sampling_profile(model.family, task=task_norm)
                release_date = str(meta.get("release_date") or model.release_date or "")
                evidence = str(meta.get("evidence") or model.evidence or "estimated")
                hf_hint = qv.hf_hint or model.hf_hint
                download_hint = (
                    f"hf download {hf_hint} --include '*{qv.quant}*' --local-dir ~/models/{model.id}"
                )
                tier_desc = (
                    f"est ~{est_tps:.0f} t/s, catalog tier ~{tier_tps:.0f} t/s on {accel_class}"
                    if tier_tps is not None
                    else f"est ~{est_tps:.0f} t/s on {hw.peak_bw_gbs:.0f} GB/s"
                )
                reason = (
                    f"{release_date or model.release_year} {model.arch} "
                    f"{model.total_params_b:g}B/{model.active_params_b:g}B active, "
                    f"{qv.quant} fits {total_gib:.1f}/{hw.safe_budget_gib:.1f} GiB, "
                    f"{tier_desc} [{evidence}]"
                )
                rec = Recommendation(
                    rank=0,
                    model_id=model.id,
                    name=model.name,
                    family=model.family,
                    release_year=model.release_year,
                    arch=model.arch,
                    quant=qv.quant,
                    kv_type=chosen_kv,
                    ctx=ctx,
                    weights_gib=round(qv.size_gib, 2),
                    kv_gib=round(kv_gib, 2),
                    total_footprint_gib=round(total_gib, 2),
                    active_gb=round(qv.active_gb, 2),
                    est_tg_tps=round(est_tps, 1),
                    effective_quality=round(eff_q, 1),
                    score=round(score, 2),
                    fit=final_fit,
                    meets_speed_floor=meets,
                    tasks=list(model.tasks),
                    hf_hint=hf_hint,
                    summary=model.summary,
                    flags=_build_flags(hw, chosen_kv, ctx, fit_tag),
                    notes=", ".join(note_parts),
                    sampling=sampling_spec_to_dict(spec),
                    release_date=release_date,
                    evidence=evidence,
                    accelerator_class=accel_class,
                    expected_decode_tps=tier_tps,
                    reason=reason,
                    download_hint=download_hint,
                )
                if meets:
                    all_fast_variants.append(rec)
                    if best_fast_for_model is None or rec.score > best_fast_for_model.score:
                        best_fast_for_model = rec
                else:
                    all_slow_variants.append(rec)
                    if best_slow_for_model is None or rec.score > best_slow_for_model.score:
                        best_slow_for_model = rec

        if best_fast_for_model is not None:
            best_fast_per_model.append(best_fast_for_model)
        elif best_slow_for_model is not None:
            best_slow_per_model.append(best_slow_for_model)

    best_fast_per_model.sort(key=lambda r: (-r.score, -r.est_tg_tps, r.weights_gib))
    best_slow_per_model.sort(key=lambda r: (-r.est_tg_tps, -r.score))

    speed_floor_relaxed = False
    no_fit_reason: str | None = None
    if best_fast_per_model:
        ranked = best_fast_per_model[:top]
    elif best_slow_per_model:
        speed_floor_relaxed = True
        ranked = best_slow_per_model[:top]
    else:
        ranked = []
        speed_floor_relaxed = True
        if hw.live_constrained:
            no_fit_reason = (
                f"No {task_norm} model with kv={kv_norm} fits within current live free budget "
                f"(~{hw.safe_budget_gib:.2f} GiB usable; hardware capacity ~{hw.hardware_budget_gib:.1f} GiB). "
                "Stop co-resident GPU workloads, lower --ctx, or relax --kv-type."
            )
        else:
            no_fit_reason = (
                f"No {task_norm} model with kv={kv_norm} fits within safe budget (~{hw.safe_budget_gib:.2f} GiB) "
                f"at ctx={ctx}. Lower --ctx, switch --task, or use partial CPU offload (-ngl)."
            )

    for idx, rec in enumerate(ranked, start=1):
        rec.rank = idx

    # Newest-first shortlist among fitting models using the same speed-floor predicate as recommendations.
    latest_pool = [r for r in best_fast_per_model if r.meets_speed_floor] if best_fast_per_model else []
    latest_sorted = sorted(
        latest_pool,
        key=lambda r: (r.release_date or f"{r.release_year}-01-01", r.score, r.est_tg_tps),
        reverse=True,
    )
    latest_picks = [
        replace(rec, latest_rank=idx) for idx, rec in enumerate(latest_sorted[:top], start=1)
    ]

    speed_pick: Recommendation | None = None
    if ranked and all_fast_variants:
        top1_id = ranked[0].model_id
        fast_cands = [r for r in all_fast_variants if r.model_id != top1_id and r.effective_quality >= 70.0]
        if fast_cands:
            fastest = max(fast_cands, key=lambda r: (r.est_tg_tps, r.effective_quality))
            if fastest.est_tg_tps > ranked[0].est_tg_tps * 1.15:
                speed_pick = fastest

    quality_alt: Recommendation | None = None
    if ranked and best_fast_per_model and all_slow_variants:
        top1_q = ranked[0].effective_quality
        smarter = [
            r for r in all_slow_variants
            if r.effective_quality >= top1_q + 4.0 and r.est_tg_tps >= min_tps_f * 0.50
        ]
        if smarter:
            quality_alt = max(smarter, key=lambda r: (r.effective_quality, r.est_tg_tps))

    return {
        "hardware": asdict(hw),
        "constraints": {
            "task": task_norm,
            "min_tps": min_tps_f,
            "ctx": ctx,
            "kv_type": kv_norm,
            "speed_floor_relaxed": speed_floor_relaxed,
            "no_fit_reason": no_fit_reason,
        },
        "best": asdict(ranked[0]) if ranked else None,
        "recommendations": [asdict(r) for r in ranked],
        "latest_picks": [asdict(r) for r in latest_picks],
        "accelerator_class": accel_class,
        "speed_pick": asdict(speed_pick) if speed_pick is not None else None,
        "quality_alt": asdict(quality_alt) if quality_alt is not None else None,
        "catalog_year": 2026,
        "catalog_count": len(MODEL_CATALOG),
    }


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if isinstance(val, bool) or val is None:
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def rank_local_models(
    local_entries: list[dict[str, Any]],
    hw: HardwareProfile,
    *,
    min_tps: float = 15.0,
    ctx: int = 8192,
    kv_type: str = "auto",
) -> dict[str, Any] | None:
    """
    Evaluate already-downloaded local GGUF models on disk and pick the best one
    that fits this machine's safe memory budget at interactive speed.
    """
    kv_norm = (kv_type or "auto").strip().lower()
    if kv_norm != "auto" and kv_norm not in KV_BYTES_PER_ELEM:
        raise ValueError(
            f"Unsupported kv_type '{kv_type}'; expected 'auto' or one of {sorted(KV_BYTES_PER_ELEM)}"
        )

    best_meeting: dict[str, Any] | None = None
    best_slow: dict[str, Any] | None = None

    for entry in local_entries:
        try:
            size_gib = float(entry.get("size_gib") or 0.0)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(size_gib) or size_gib <= 0.05:
            continue

        n_layers = _safe_int(entry.get("n_layers"), 32)
        n_kv_heads = _safe_int(entry.get("n_kv_heads"), 4)
        head_dim = _safe_int(entry.get("head_dim"), 128)
        if n_layers <= 0:
            n_layers = 32
        if n_kv_heads <= 0:
            n_kv_heads = 4
        if head_dim <= 0:
            head_dim = 128

        kv_cands = _compatible_kv_candidates(head_dim, kv_norm)
        if not kv_cands:
            continue

        overhead = _runtime_overhead_gib(size_gib)
        chosen_kv = None
        chosen_kv_gib = 0.0
        for cand_kv in kv_cands:
            kv_g = estimate_kv_cache_gib(n_layers, 1.0, n_kv_heads, head_dim, ctx, cand_kv)
            if size_gib + overhead + kv_g <= hw.safe_budget_gib:
                chosen_kv = cand_kv
                chosen_kv_gib = kv_g
                break
        if chosen_kv is None:
            continue

        n_exp = _safe_int(entry.get("n_experts"), 0)
        k_used = _safe_int(entry.get("k_used"), 0)
        active_frac = (min(1.0, (k_used / n_exp) * 1.35 + 0.12) if (n_exp > 1 and k_used > 0) else 1.0)
        active_gb = (size_gib * 1.073741824) * active_frac
        name_clean = sanitize_display_text(entry.get("name") or Path(str(entry.get("path", ""))).name)
        path_clean = sanitize_display_text(entry.get("path", ""))
        quant_tag = infer_quant_tag(name_clean)
        est_tps = estimate_decode_tps(hw, active_gb, chosen_kv_gib, quant_tag)
        meets = est_tps >= min_tps

        cap_proxy = math.log2(max(0.5, size_gib)) * 12.0 + (10.0 if n_exp > 1 else 0.0)
        score = cap_proxy + (min(6.0, 2.0 * math.log2(max(1.0, est_tps / min_tps))) if meets else est_tps * 0.5)
        local_spec = lookup_sampling_profile(name_clean)
        cand = {
            "path": path_clean,
            "name": name_clean,
            "quant": quant_tag,
            "kv_type": chosen_kv,
            "size_gib": round(size_gib, 2),
            "kv_gib": round(chosen_kv_gib, 2),
            "est_tg_tps": round(est_tps, 1),
            "meets_speed_floor": meets,
            "is_moe": n_exp > 1,
            "score": round(score, 2),
            "sampling": sampling_spec_to_dict(local_spec),
        }
        if meets:
            if best_meeting is None or (cand["score"], cand["est_tg_tps"]) > (best_meeting["score"], best_meeting["est_tg_tps"]):
                best_meeting = cand
        else:
            if best_slow is None or (cand["est_tg_tps"], cand["score"]) > (best_slow["est_tg_tps"], best_slow["score"]):
                best_slow = cand

    return best_meeting if best_meeting is not None else best_slow


def format_recommendations_text(
    result: dict[str, Any],
    local_best: dict[str, Any] | None = None,
) -> str:
    """Format a crisp, terminal-friendly recommendation summary."""
    hw = result["hardware"]
    cons = result["constraints"]
    recs = result["recommendations"]
    speed_pick = result.get("speed_pick")
    quality_alt = result.get("quality_alt")

    lines: list[str] = []
    lines.append("=== SANDRUNES MODEL RECOMMENDER (2026 CATALOG) ===")
    free_s = f", {hw['live_free_gib']:.1f} GiB free now" if hw.get("live_free_gib") is not None else ""
    cap_s = (
        f" [capped by live free; hw budget ~{hw['hardware_budget_gib']:.1f} GiB]"
        if hw.get("live_constrained") and hw.get("hardware_budget_gib") is not None
        else ""
    )
    lines.append(
        f"Hardware     : {sanitize_display_text(hw['device_name'])} [{hw['backend']}] | "
        f"~{hw['peak_bw_gbs']:.0f} GB/s ({hw['bw_source']})"
    )
    lines.append(
        f"Memory Budget: ~{hw['safe_budget_gib']:.1f} GiB safe "
        f"({hw['total_mem_gib']:.1f} GiB {hw['memory_kind']}{free_s}){cap_s}"
    )
    lines.append(
        f"Target       : task={cons['task']} | min_speed>={cons['min_tps']:.0f} t/s | "
        f"ctx={cons['ctx']} | kv={cons['kv_type']}"
    )
    if cons.get("no_fit_reason"):
        lines.append(f"No Fit       : {cons['no_fit_reason']}")
    elif cons.get("speed_floor_relaxed"):
        lines.append(
            f"Speed Notice : No model reached >={cons['min_tps']:.0f} t/s on ~{hw['peak_bw_gbs']:.0f} GB/s; "
            "showing fastest fitting latest model(s)."
        )

    if recs:
        lines.append("")
    for rec in recs:
        badge = "BEST PICK" if rec["rank"] == 1 else f"OPTION #{rec['rank']}"
        lines.append(
            f"[{badge}] {rec['name']} ({rec['quant']}) -- ~{rec['est_tg_tps']:.0f} t/s decode | "
            f"{rec['total_footprint_gib']:.1f} GiB total ({rec['weights_gib']:.1f}G weights + "
            f"{rec['kv_gib']:.2f}G {rec['kv_type']} KV) | {rec['fit']}"
        )
        lines.append(f"  Why   : {rec['summary']}")
        lines.append(f"  Source: {rec['hf_hint']}  ({rec['notes']})")
        samp = rec.get("sampling")
        if isinstance(samp, dict) and samp.get("flags"):
            s_flags = " ".join(samp["flags"])
            lines.append(f"  Sample: [{samp.get('mode', 'default')}] {s_flags}")
        flag_str = " ".join(rec["flags"])
        alias = re.sub(r"[^a-z0-9._-]+", "-", rec["model_id"].lower())
        lines.append(f"  Run   : sandrune serve <path-to-gguf> --alias {alias} {flag_str}")

    if speed_pick is not None:
        lines.append("")
        lines.append(
            f"[SPEED PICK] {speed_pick['name']} ({speed_pick['quant']}) -- ~{speed_pick['est_tg_tps']:.0f} t/s | "
            f"{speed_pick['total_footprint_gib']:.1f} GiB total | {speed_pick['hf_hint']}"
        )

    if quality_alt is not None:
        lines.append("")
        lines.append(
            f"[SMARTER ALT] {quality_alt['name']} ({quality_alt['quant']}) -- ~{quality_alt['est_tg_tps']:.1f} t/s "
            f"(below {cons['min_tps']:.0f} t/s floor) | {quality_alt['total_footprint_gib']:.1f} GiB total | "
            f"{quality_alt['hf_hint']}"
        )

    if local_best is not None:
        lines.append("")
        lines.append(
            f"[ALREADY ON DISK] {sanitize_display_text(local_best['name'])} "
            f"({local_best['size_gib']:.2f} GiB, {local_best.get('quant', '?')}, KV={local_best.get('kv_type', '?')}, "
            f"~{local_best['est_tg_tps']:.0f} t/s est) -> {sanitize_display_text(local_best['path'])}"
        )

    latest_picks = result.get("latest_picks") or []
    if latest_picks:
        lines.append("")
        lines.append("=== LATEST PICKS (newest-first, fits + speed floor) ===")
        for rec in latest_picks:
            alias = re.sub(r"[^a-z0-9._-]+", "-", str(rec["model_id"]).lower())
            flag_str = " ".join(rec.get("flags") or [])
            lines.append(
                f"#{rec.get('latest_rank', 0)} {rec['name']} ({rec['quant']}, "
                f"{rec.get('release_date') or rec['release_year']}, {rec.get('evidence', 'estimated')}) "
                f"-- ~{rec['est_tg_tps']:.0f} t/s | {rec['total_footprint_gib']:.1f} GiB"
            )
            lines.append(f"   Why     : {sanitize_display_text(rec.get('reason') or rec['summary'])}")
            lines.append(
                f"   Download: {rec.get('download_hint') or ('hf download ' + rec['hf_hint'] + ' --local-dir ~/models/' + alias)}"
            )
            lines.append(f"   Serve   : sandrune serve <path-to-gguf> --alias {alias} {flag_str}".rstrip())

    return "\n".join(lines)
