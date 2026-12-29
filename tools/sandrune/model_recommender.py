#!/usr/bin/env python3
"""SandRunes Hardware-Aware Latest Model Recommender (Python 3.10+ stdlib only)."""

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

# Apple Silicon entries require an Apple/Honeykrisp/MTL context so "Tesla M40" never matches "M4".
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
            _HW_APPLE_SUSTAINED_BW_GBS = {
                "M5 Max": 465.0, "M5 Pro": 235.0, "M5": 130.0,
                "M4 Max": 464.0, "M4 Pro": 232.0, "M4": 106.5,
                "M3 Ultra": 680.0, "M3 Max": 340.0, "M3 Pro": 127.5, "M3": 85.0,
                "M2 Ultra": 680.0, "M2 Max": 340.0, "M2 Pro": 170.0, "M2": 85.0,
                "M1 Ultra": 680.0, "M1 Max": 340.0, "M1 Pro": 168.6, "M1": 58.0,
            }

APPLE_GPU_BANDWIDTH_GBS: dict[str, float] = dict(_HW_APPLE_SUSTAINED_BW_GBS)
NON_APPLE_GPU_BANDWIDTH_GBS: dict[str, float] = {
    'RTX 5090': 1520.0, 'RTX 5080': 820.0, 'RTX 5070 Ti': 760.0, 'RTX 5070': 570.0,
    'RTX 5060 Ti': 380.0, 'RTX 5060': 320.0, 'RTX 4090': 860.0, 'RTX 4080 SUPER': 630.0,
    'RTX 4080': 610.0, 'RTX 4070 Ti SUPER': 570.0, 'RTX 4070 Ti': 430.0, 'RTX 4070 SUPER': 430.0,
    'RTX 4070': 430.0, 'RTX 4060 Ti': 245.0, 'RTX 4060': 230.0, 'RTX 3090 Ti': 860.0,
    'RTX 3090': 790.0, 'RTX 3080 Ti': 770.0, 'RTX 3080': 650.0, 'RTX 3070 Ti': 515.0,
    'RTX 3070': 380.0, 'RTX 3060 Ti': 380.0, 'RTX 3060': 305.0, 'RTX 2080 Ti': 520.0,
    'RTX 2080': 380.0, 'RTX 2070': 380.0, 'RTX 2060': 264.0, 'GTX 1660': 240.0,
    'H200': 4100.0, 'H100': 2800.0, 'B200': 6800.0, 'A100': 1550.0,
    'L40S': 730.0, 'L40': 730.0, 'L4': 255.0, 'Tesla T4': 270.0,
    'T4': 270.0, 'Jetson AGX Orin': 175.0, 'Jetson Orin Nano': 58.0, 'Orin': 102.0,
    'RX 9070 XT': 545.0, 'RX 9070': 545.0, 'RX 7900 XTX': 815.0, 'RX 7900 XT': 680.0,
    'RX 7900 GRE': 490.0, 'RX 7800 XT': 530.0, 'RX 7700 XT': 370.0, 'RX 7600': 245.0,
    'RX 6950 XT': 490.0, 'RX 6900 XT': 435.0, 'RX 6800 XT': 435.0, 'RX 6800': 435.0,
    'RX 6700 XT': 325.0, 'RX 6600': 190.0, 'Radeon 8060S': 215.0, 'Radeon 8050S': 215.0,
    'Strix Halo': 215.0, 'Radeon 890M': 90.0, 'Radeon 880M': 85.0, 'Radeon 780M': 85.0,
    'RADV VANGOGH': 88.0, 'Custom GPU 0405': 88.0, 'Steam Deck': 88.0, 'MI300X': 4200.0,
    'MI325X': 5000.0, 'Arc B580': 390.0, 'Arc B570': 320.0, 'Arc A770': 440.0,
    'Arc A750': 420.0, 'Arc A580': 360.0, 'Arc A380': 135.0, 'Arc 140V': 105.0,
    'Arc 130V': 100.0, 'Iris Xe': 55.0, 'UHD Graphics 630': 32.0, 'UHD Graphics': 32.0,
    'UHD 630': 32.0, 'Adreno 830': 65.0, 'Adreno 750': 55.0, 'Immortalis-G720': 50.0,
    'Mali': 35.0,
}
GPU_BANDWIDTH_GBS: dict[str, float] = {**APPLE_GPU_BANDWIDTH_GBS, **NON_APPLE_GPU_BANDWIDTH_GBS}
KV_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0, "q5_0": 22.0 / 32.0, "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0, "iq4_nl": 18.0 / 32.0,
    "sph3_kv": 50.0 / 128.0, "sph2_kv": 34.0 / 128.0,
}
KV_BLOCK_SIZE: dict[str, int] = {'f32': 1, 'f16': 1, 'bf16': 1, 'q8_0': 32, 'q5_1': 32, 'q5_0': 32, 'q4_1': 32, 'q4_0': 32, 'iq4_nl': 32, 'sph3_kv': 128, 'sph2_kv': 128}
KV_QUALITY_PENALTY: dict[str, float] = {'f32': 0.0, 'f16': 0.0, 'bf16': 0.0, 'q8_0': 0.1, 'q5_1': 0.3, 'q5_0': 0.3, 'q4_1': 0.6, 'q4_0': 0.7, 'iq4_nl': 0.5, 'sph3_kv': 1.1, 'sph2_kv': 2.4}
VALID_TASKS = ("general", "coding", "reasoning", "vision", "edge", "all")
QUANT_TAG_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile('(?:^|[^A-Z0-9])(Q1_?0|IQ1_?[SM])(?:$|[^A-Z0-9])'), 'Q1_0'),
    (re.compile('(?:^|[^A-Z0-9])(IQ2_?(?:XXS|XS|S|M)|Q2_?[K0])(?:$|[^A-Z0-9])'), 'IQ2_XXS'),
    (re.compile('(?:^|[^A-Z0-9])(IQ3_?(?:XXS|XS|S|M)|Q3_?K(?:_?[SML])?)(?:$|[^A-Z0-9])'), 'IQ3_XXS'),
    (re.compile('(?:^|[^A-Z0-9])(IQ4_?(?:XS|NL))(?:$|[^A-Z0-9])'), 'IQ4_XS'),
    (re.compile('(?:^|[^A-Z0-9])(Q4_?K(?:_?[SML])?|Q4_?[01]|MXFP4)(?:$|[^A-Z0-9])'), 'Q4_K_M'),
    (re.compile('(?:^|[^A-Z0-9])(Q5_?K(?:_?[SML])?|Q5_?[01])(?:$|[^A-Z0-9])'), 'Q5_K_M'),
    (re.compile('(?:^|[^A-Z0-9])(Q6_?K)(?:$|[^A-Z0-9])'), 'Q6_K'),
    (re.compile('(?:^|[^A-Z0-9])(Q8_?0)(?:$|[^A-Z0-9])'), 'Q8_0'),
    (re.compile('(?:^|[^A-Z0-9])(F16|BF16)(?:$|[^A-Z0-9])'), 'F16'),
)


@dataclass(frozen=True)
class SamplingSpec:
    mode: str
    temp: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repeat_penalty: float
    source: str
    notes: str = ""
    reasoning: str | None = None
    reasoning_budget_message: str | None = None

    def to_cli_flags(self) -> list[str]:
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


FAMILY_SAMPLING_PROFILES: dict[str, dict[str, SamplingSpec]] = {
    'MuseGlimmer': {
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=0.95, top_k=64, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='meta-models/Muse-Glimmer-1.5-30B-GGUF README (Meta official)', notes='Official Meta Muse Glimmer 1.5 preset (xhigh reasoning effort for coding/agents)', reasoning='on'),
        'default': SamplingSpec(mode='default', temp=1.0, top_p=0.95, top_k=64, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='meta-models/Muse-Glimmer-1.5-30B-GGUF README (Meta official)', notes='Official Meta Muse Glimmer 1.5 default sampling'),
    },
    'Qwen4': {
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='unsloth/Qwen4-35B-A3B-GGUF README (Qwen official)', notes='Official Thinking mode; raise presence_penalty (0..2) only if loops occur', reasoning='on'),
        'instruct': SamplingSpec(mode='instruct', temp=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repeat_penalty=1.0, source='unsloth/Qwen4-35B-A3B-GGUF README (Qwen official)', notes='Official Non-thinking mode; disables reasoning via --reasoning off', reasoning='off'),
    },
    'Qwen3.5': {
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repeat_penalty=1.0, source='unsloth/Qwen3.5-*-GGUF README (Qwen official)', notes='Official Thinking mode for general tasks', reasoning='on'),
        'coding': SamplingSpec(mode='coding', temp=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='unsloth/Qwen3.5-*-GGUF README (Qwen official)', notes='Official Thinking mode for precise coding tasks', reasoning='on'),
        'instruct': SamplingSpec(mode='instruct', temp=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repeat_penalty=1.0, source='unsloth/Qwen3.5-*-GGUF README (Qwen official)', notes='Official Non-thinking / Instruct mode; disables reasoning via --reasoning off', reasoning='off'),
    },
    'Gemma4': {
        'default': SamplingSpec(mode='default', temp=1.0, top_p=0.95, top_k=64, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='unsloth/gemma-4-*-it-GGUF README (Google official)', notes='Standardized Google Gemma 4 sampling across all tasks'),
    },
    'MiniCPM5': {
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=0.95, top_k=0, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='openbmb/MiniCPM5-15B-A2.5B-GGUF README (OpenBMB official)', notes='Official Thinking mode; --min-p 0 required to override llama.cpp 0.05 default', reasoning='on'),
        'instruct': SamplingSpec(mode='instruct', temp=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repeat_penalty=1.0, source='openbmb/MiniCPM5-15B-A2.5B-GGUF README (OpenBMB official)', notes='Official Non-thinking mode; disables reasoning via --reasoning off', reasoning='off'),
    },
    'MiniCPM': {
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='openbmb/MiniCPM-o-5_5-gguf README (OpenBMB official)', notes='Official Thinking mode for MiniCPM-o 5.5 (qwen35moe 35B-A3B); --min-p 0 overrides llama.cpp default', reasoning='on'),
        'instruct': SamplingSpec(mode='instruct', temp=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repeat_penalty=1.0, source='openbmb/MiniCPM-o-5_5-gguf README (OpenBMB official)', notes='Official Non-thinking / omnimodal mode; disables reasoning via --reasoning off', reasoning='off'),
    },
    'Bonsai': {
        'default': SamplingSpec(mode='default', temp=0.7, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='prism-ml/Bonsai-27B-gguf README (PrismML official)', notes='Official PrismML Bonsai-27B Q1_0 sampling'),
    },
    'LFM3': {
        'default': SamplingSpec(mode='default', temp=0.1, top_p=1.0, top_k=50, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.1, source='LiquidAI/LFM3-1.7B generation_config.json & README (LiquidAI official)', notes='Official LiquidAI general sampling'),
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='LiquidAI/LFM3-1.7B-GGUF README (LiquidAI official)', notes='Official LiquidAI math & science reasoning sampling', reasoning='on'),
    },
    'Cascade3': {
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=0.95, top_k=64, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='SandRunes fleet-verified Cascade-3-30B-A3B profile (top_k=64 avoids 131K-vocab CPU sort: +16.1% Apple M1 Pro Honeykrisp / +7.6% Steam Deck; pass --sampling official for NVIDIA raw top_k=0)', notes='Verified Thinking/SWE/Agentic mode; top_k=64 eliminates full-vocab top_p CPU sort', reasoning='on', reasoning_budget_message='I will now respond with the required tool call or final answer.'),
        'official': SamplingSpec(mode='official', temp=1.0, top_p=0.95, top_k=0, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='nvidia/Nemotron-Labs-Cascade-3-30B-A3B README (NVIDIA official)', notes='Raw manufacturer Thinking/SWE/Agentic mode (--top-k 0 --min-p 0); slower on CPU-bound sampler hosts', reasoning='on', reasoning_budget_message='I will now respond with the required tool call or final answer.'),
        'instruct': SamplingSpec(mode='instruct', temp=1.0, top_p=0.95, top_k=64, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='SandRunes fleet-verified Cascade-3-30B-A3B non-thinking profile', notes='Non-thinking mode with top_k=64 CPU-sort guard; disables reasoning via --reasoning off', reasoning='off'),
    },
    'LFM2': {
        'default': SamplingSpec(mode='default', temp=0.1, top_p=1.0, top_k=50, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.1, source='LiquidAI LFM2-MoE family defaults (estimated; not yet fleet-verified)', notes='Conservative LiquidAI general sampling (estimated for LFM2-MoE)'),
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='LiquidAI LFM2-MoE family defaults (estimated; not yet fleet-verified)', notes='Estimated reasoning-mode sampling for LFM2-MoE', reasoning='on'),
    },
    'Inkling2': {
        'default': SamplingSpec(mode='default', temp=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='thinkingmachines/Inkling-2-Mini generation_config.json & Unsloth guide (Thinking Machines official)', notes='Official Thinking Machines Inkling-2-Mini sampling (--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0)'),
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='thinkingmachines/Inkling-2-Mini generation_config.json & Unsloth guide (Thinking Machines official)', notes='Official Thinking Machines Inkling-2-Mini reasoning sampling', reasoning='on'),
    },
    'Dory2': {
        'default': SamplingSpec(mode='default', temp=0.7, top_p=0.95, top_k=40, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 card (estimated; not yet fleet-verified)', notes='Estimated Dory 2.0 default sampling (configure loop depth via dory2.num_loops)'),
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=0.95, top_k=40, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 card (estimated; not yet fleet-verified)', notes='Estimated Dory 2.0 reasoning sampling', reasoning='on'),
    },
    'NemoChonk': {
        'default': SamplingSpec(mode='default', temp=0.7, top_p=0.95, top_k=40, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF card (estimated; not yet fleet-verified)', notes='Estimated NemoChonk default sampling'),
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=0.95, top_k=40, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF card (estimated; not yet fleet-verified)', notes='Estimated NemoChonk reasoning sampling', reasoning='on'),
    },
    'GLM': {
        'default': SamplingSpec(mode='default', temp=0.7, top_p=0.95, top_k=40, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='zai-org/GLM-5.4 card (estimated; not yet fleet-verified)', notes='Estimated GLM-5.4 default sampling'),
        'thinking': SamplingSpec(mode='thinking', temp=1.0, top_p=0.95, top_k=40, min_p=0.0, presence_penalty=0.0, repeat_penalty=1.0, source='zai-org/GLM-5.4 card (estimated; not yet fleet-verified)', notes='Estimated GLM-5.4 reasoning sampling', reasoning='on'),
    },
}
VALID_SAMPLING_MODES = frozenset({"auto", "off", "thinking", "coding", "instruct", "official", "default"})

_FAMILY_MATCHERS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("bonsai",), "Bonsai"),
    (("selfforge12b",), "Gemma4"),
    (("selfforge30b", "glimmer", "museglimmer"), "MuseGlimmer"),
    (("qwen4", "selfforge"), "Qwen4"),
    (("qwen35", "qwopus35"), "Qwen3.5"),
    (("gemma4",), "Gemma4"),
    (("minicpm5",), "MiniCPM5"),
    (("minicpmo", "minicpm"), "MiniCPM"),
    (("lfm3",), "LFM3"),
    (("lfm2",), "LFM2"),
    (("inkling2",), "Inkling2"),
    (("cascade3", "nemotroncascade"), "Cascade3"),
    (("dory2",), "Dory2"),
    (("nemochonk",), "NemoChonk"),
    (("glm5", "glm"), "GLM"),
)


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
    for tokens, family in _FAMILY_MATCHERS:
        if any(tok in norm for tok in tokens):
            return family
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
    if task == "coding" and "coding" in presets:
        return presets["coding"]
    if task == "reasoning" and "thinking" in presets:
        return presets["thinking"]
    return presets.get("default") or presets.get("thinking") or next(iter(presets.values()))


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
    arch: str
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
    return {m["id"]: m for m in doc["models"]} if doc else {}


CATALOG_DOC = load_catalog_json()
CATALOG_METADATA: dict[str, dict[str, Any]] = _index_catalog_metadata(CATALOG_DOC)
ACCELERATOR_CLASSES: tuple[str, ...] = ('apple_agx_m1', 'apple_agx_m4', 'amd_rdna2_steam_deck', 'nvidia_turing_plus', 'intel_gen9', 'cpu')

_BACKEND_TO_ACCEL = {
    "cpu": "cpu",
    "nvidia_vk": "nvidia_turing_plus",
    "intel_vk": "intel_gen9",
    "amd_vk": "amd_rdna2_steam_deck",
}


def classify_accelerator(hw: HardwareProfile) -> str:
    """Map detected hardware onto the catalog's accelerator class tiers."""
    dev = _normalize_device_name(hw.device_name)
    if hw.backend in ("apple_linux_vk", "apple_metal"):
        return "apple_agx_m4" if any(tok in dev for tok in ("m4", "m3", "m2")) else "apple_agx_m1"
    return _BACKEND_TO_ACCEL.get(hw.backend, "amd_rdna2_steam_deck")


def catalog_metadata(model_id: str) -> dict[str, Any]:
    return CATALOG_METADATA.get(model_id, {})


def _expected_decode_tier(model_id: str, accelerator_class: str) -> float | None:
    tiers = catalog_metadata(model_id).get("expected_decode_tps")
    if not isinstance(tiers, dict):
        return None
    val = tiers.get(accelerator_class)
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


MODEL_CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel('muse-glimmer-1.5-30b', 'Muse-Glimmer-1.5-30B', 'MuseGlimmer', 2026, 'dense', 29.6, 27.8, 52, 0.25, 2, 128, ('general', 'coding', 'reasoning'), 97.0, 'unsloth/Muse-Glimmer-1.5-30B-GGUF', 'Meta dense 27.8B+1.8B ViT agentic coder (16:1 GQA, 3:1 SWA-2048 tiny KV; prefer Unsloth UD-Q4_K_XL + Unsloth DFlash-2 drafter for 99.90%/99.92% QAT match)', (QuantVariant('Q8_0', 27.58, 27.58, 1.0, 'near-lossless 8-bit', hf_hint='unsloth/Muse-Glimmer-1.5-30B-GGUF'), QuantVariant('UD-Q6_K_XL', 24.44, 24.44, 0.99, 'Unsloth dynamic 6-bit (mixed-precision)', hf_hint='unsloth/Muse-Glimmer-1.5-30B-GGUF'), QuantVariant('UD-Q5_K_M', 17.88, 17.88, 0.98, 'Unsloth dynamic 5-bit (mixed-precision)', hf_hint='unsloth/Muse-Glimmer-1.5-30B-GGUF'), QuantVariant('NVFP4', 15.24, 15.24, 0.97, 'native FP4 checkpoint quant', hf_hint='unsloth/Muse-Glimmer-1.5-30B-GGUF'), QuantVariant('UD-Q4_K_XL', 14.61, 14.61, 0.98, 'Unsloth QAT-matched INT4 (99.90% QAT / 99.92% DFlash-2 match; 24 GiB fit)', hf_hint='unsloth/Muse-Glimmer-1.5-30B-GGUF'), QuantVariant('UD-IQ4_XS', 14.6, 14.6, 0.96, 'Unsloth dynamic compact 4-bit imatrix', hf_hint='unsloth/Muse-Glimmer-1.5-30B-GGUF'), QuantVariant('UD-Q3_K_XL', 13.15, 13.15, 0.94, 'Unsloth dynamic 3-bit (16 GiB fit; pair with DFlash-2 drafter)', hf_hint='unsloth/Muse-Glimmer-1.5-30B-GGUF'), QuantVariant('UD-IQ3_XXS', 12.22, 12.22, 0.92, 'Unsloth dynamic compact 3-bit (iq3xxs_grid LUT)', hf_hint='unsloth/Muse-Glimmer-1.5-30B-GGUF'), QuantVariant('UD-IQ2_XS', 10.72, 10.72, 0.85, 'tight-memory 2-bit dynamic (>=27B under 12-16 GiB ceiling only)', hf_hint='unsloth/Muse-Glimmer-1.5-30B-GGUF'),), swa_window=2048, release_date='2026-12-16'),
    CatalogModel('qwen4-35b-a3b', 'Qwen4-35B-A3B', 'Qwen4', 2026, 'moe', 35.0, 3.0, 40, 0.25, 2, 256, ('general', 'coding', 'reasoning'), 96.0, 'unsloth/Qwen4-35B-A3B-GGUF', 'Frontier sparse MoE (35B total, 3B active): elite coding/reasoning at small-model speed', (QuantVariant('Q8_0', 36.8, 3.45, 1.0, 'near-lossless 8-bit'), QuantVariant('Q6_K', 28.6, 2.75, 0.99, 'high precision 6-bit'), QuantVariant('Q4_K_M', 20.8, 2.25, 0.96, 'balanced 4-bit'), QuantVariant('IQ4_XS', 18.8, 2.05, 0.95, 'compact 4-bit imatrix'), QuantVariant('IQ3_XXS', 15.2, 1.75, 0.9, 'tight-memory 3-bit'), QuantVariant('IQ2_XXS', 10.27, 1.3, 0.8, '16 GiB 192E pruned 2-bit (2 shards)', hf_hint='Jakevin/Qwen4-35B-A3B-12GB-IQ2XXS-192E-GGUF'),), release_date='2026-12-12', evidence='measured'),
    CatalogModel('qwen35-27b', 'Qwen3.5-27B', 'Qwen3.5', 2026, 'dense', 27.0, 27.0, 64, 0.25, 4, 256, ('general', 'coding', 'reasoning'), 95.0, 'unsloth/Qwen3.5-27B-GGUF', 'Flagship 27B dense model for high-bandwidth GPUs (>= 340 GB/s)', (QuantVariant('Q8_0', 28.5, 28.5, 1.0, 'near-lossless 8-bit'), QuantVariant('Q6_K', 22.1, 22.1, 0.99, 'high precision 6-bit'), QuantVariant('Q4_K_M', 16.5, 16.5, 0.96, 'balanced 4-bit'), QuantVariant('IQ4_XS', 14.8, 14.8, 0.95, 'compact 4-bit imatrix'),), release_date='2026-12-05'),
    CatalogModel('gemma4-31b', 'Gemma4-31B', 'Gemma4', 2026, 'dense', 31.0, 31.0, 60, 0.2, 8, 256, ('general', 'reasoning', 'vision'), 94.0, 'unsloth/gemma-4-31B-it-GGUF', 'Flagship multimodal Gemma 4 dense 31B for high-bandwidth workstations', (QuantVariant('Q8_0', 32.5, 32.5, 1.0, 'near-lossless 8-bit'), QuantVariant('Q6_K', 25.2, 25.2, 0.99, 'high precision 6-bit'), QuantVariant('Q4_K_M', 18.8, 18.8, 0.96, 'balanced 4-bit'), QuantVariant('IQ4_XS', 16.8, 16.8, 0.95, 'compact 4-bit imatrix'),), swa_window=1024, release_date='2026-12-03'),
    CatalogModel('gemma4-26b-a4b', 'Gemma4-26B-A4B', 'Gemma4', 2026, 'moe', 26.0, 4.0, 48, 0.2, 8, 256, ('general', 'reasoning', 'vision'), 91.5, 'unsloth/gemma-4-26B-A4B-it-GGUF', 'Fast multimodal Gemma 4 MoE (26B total, 4B active): ideal for 16-24 GiB machines', (QuantVariant('Q8_0', 25.02, 4.5, 1.0, 'near-lossless 8-bit'), QuantVariant('Q4_K_M', 15.78, 2.85, 0.96, 'balanced 4-bit'), QuantVariant('IQ4_XS', 12.66, 2.6, 0.95, 'compact 4-bit imatrix'), QuantVariant('IQ3_S', 10.51, 2.15, 0.9, 'tight-memory 3-bit dynamic'), QuantVariant('IQ2_XXS', 9.24, 1.85, 0.81, 'ultra-compact 2-bit dynamic'),), swa_window=1024, release_date='2026-12-01'),
    CatalogModel('minicpm5-15b-a2.5b', 'MiniCPM5-15B-A2.5B', 'MiniCPM5', 2026, 'moe', 15.0, 2.5, 28, 1.0, 2, 128, ('general', 'coding', 'reasoning'), 88.0, 'openbmb/MiniCPM5-15B-A2.5B-GGUF', 'High-efficiency 15B MoE (2.5B active): sweet spot for 12-16 GiB laptops & Steam Deck', (QuantVariant('Q8_0', 15.8, 2.85, 1.0, 'near-lossless 8-bit'), QuantVariant('Q4_K_M', 9.1, 2.0, 0.96, 'balanced 4-bit'), QuantVariant('IQ4_XS', 8.03, 1.85, 0.95, 'compact 4-bit (~29 t/s on Steam Deck)'), QuantVariant('IQ3_XXS', 6.4, 1.55, 0.9, 'tight-memory 3-bit'),), release_date='2026-11-25', evidence='measured'),
    CatalogModel('bonsai-27b-q1', 'Bonsai-27B', 'Bonsai', 2026, 'dense', 27.0, 27.0, 64, 1.0, 8, 128, ('general', 'coding', 'reasoning'), 85.5, 'prism-ml/Bonsai-27B-gguf', 'Native 1-bit Q1_0 27B accelerated by SandRunes zero-pcw bit-plane popcount (3.54 GiB)', (QuantVariant('Q1_0', 3.54, 3.54, 0.96, 'native 1-bit popcount (SB8)'),), release_date='2026-11-20', evidence='measured'),
    CatalogModel('qwen35-9b', 'Qwen3.5-9B', 'Qwen3.5', 2026, 'dense', 9.0, 9.0, 32, 0.25, 4, 256, ('general', 'coding', 'reasoning'), 84.5, 'unsloth/Qwen3.5-9B-GGUF', 'Strong 9B dense all-rounder with hybrid GDN attention and tiny KV footprint', (QuantVariant('Q8_0', 9.6, 9.6, 1.0, 'near-lossless 8-bit'), QuantVariant('Q4_K_M', 5.29, 5.29, 0.96, 'balanced 4-bit'), QuantVariant('IQ4_XS', 4.81, 4.81, 0.95, 'compact 4-bit'),), release_date='2026-11-12', evidence='measured'),
    CatalogModel('gemma4-e4b', 'Gemma4-E4B', 'Gemma4', 2026, 'dense', 4.5, 4.5, 34, 0.2, 4, 256, ('general', 'vision', 'edge'), 79.5, 'unsloth/gemma-4-E4B-it-GGUF', 'Compact multimodal Gemma 4 E4B: crisp vision + text for 6-8 GiB GPUs & laptops', (QuantVariant('Q8_0', 5.2, 5.2, 1.0, 'near-lossless 8-bit'), QuantVariant('Q4_K_M', 4.64, 4.64, 0.96, 'balanced 4-bit'), QuantVariant('IQ4_XS', 4.39, 4.39, 0.95, 'compact 4-bit'),), swa_window=512, release_date='2026-11-08', evidence='measured'),
    CatalogModel('qwen35-4b', 'Qwen3.5-4B', 'Qwen3.5', 2026, 'dense', 4.0, 4.0, 32, 0.25, 4, 256, ('general', 'coding', 'edge'), 78.5, 'unsloth/Qwen3.5-4B-GGUF', 'Fast 4B dense coder & assistant for 6-8 GiB GPUs, ultrabooks, and edge nodes', (QuantVariant('Q8_0', 4.3, 4.3, 1.0, 'near-lossless 8-bit'), QuantVariant('Q4_K_M', 2.55, 2.55, 0.96, 'balanced 4-bit'), QuantVariant('IQ4_XS', 2.31, 2.31, 0.95, 'compact 4-bit'),), release_date='2026-11-05', evidence='measured'),
    CatalogModel('gemma4-e2b', 'Gemma4-E2B', 'Gemma4', 2026, 'dense', 2.3, 2.3, 26, 0.2, 2, 256, ('general', 'vision', 'edge'), 72.5, 'unsloth/gemma-4-E2B-it-GGUF', 'Ultra-portable multimodal Gemma 4 E2B for 4 GiB devices and CPU laptops', (QuantVariant('Q8_0', 2.7, 2.7, 1.0, 'near-lossless 8-bit'), QuantVariant('Q4_K_M', 1.7, 1.7, 0.96, 'balanced 4-bit'),), swa_window=512, release_date='2026-10-22'),
    CatalogModel('qwen35-2b', 'Qwen3.5-2B', 'Qwen3.5', 2026, 'dense', 2.0, 2.0, 24, 0.25, 2, 256, ('general', 'coding', 'edge'), 70.5, 'unsloth/Qwen3.5-2B-GGUF', 'Snappy 2B model with minimal KV footprint for low-RAM and CPU-only hosts', (QuantVariant('Q8_0', 2.15, 2.15, 1.0, 'near-lossless 8-bit'), QuantVariant('Q4_K_M', 1.38, 1.38, 0.96, 'balanced 4-bit'),), release_date='2026-10-15'),
    CatalogModel('lfm3-1.7b', 'LFM3-1.7B', 'LFM3', 2026, 'hybrid', 1.7, 1.7, 24, 0.33, 4, 64, ('general', 'edge'), 69.5, 'LiquidAI/LFM3-1.7B-GGUF', 'Ultra-fast hybrid conv+attention 1.7B for constrained SBCs, phones, and CPU fallback', (QuantVariant('Q8_0', 1.85, 1.85, 1.0, 'near-lossless 8-bit'), QuantVariant('Q4_K_M', 1.12, 1.12, 0.96, 'balanced 4-bit'),), release_date='2026-10-28', evidence='measured'),
    CatalogModel('qwen35-0.8b', 'Qwen3.5-0.8B', 'Qwen3.5', 2026, 'dense', 0.8, 0.8, 24, 0.25, 2, 256, ('general', 'edge'), 58.0, 'unsloth/Qwen3.5-0.8B-GGUF', 'Featherweight sub-1B model that runs smoothly on virtually any hardware', (QuantVariant('Q8_0', 0.9, 0.9, 1.0, 'near-lossless 8-bit'), QuantVariant('Q4_K_M', 0.58, 0.58, 0.96, 'balanced 4-bit'),), release_date='2026-10-08'),
    CatalogModel('cascade-3-30b-a3b', 'Cascade-3-30B-A3B', 'Cascade3', 2026, 'moe', 30.0, 3.0, 48, 0.25, 2, 128, ('general', 'coding', 'reasoning'), 91.0, 'bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF', 'NVIDIA Cascade-3 sparse MoE (30B total, 3B active): SWE/agentic coder at small-model decode cost', (QuantVariant('Q8_0', 31.5, 3.2, 1.0, 'near-lossless 8-bit'), QuantVariant('Q4_K_M', 18.2, 2.2, 0.96, 'balanced 4-bit'), QuantVariant('IQ4_NL', 16.8, 2.05, 0.95, 'compact 4-bit non-linear'), QuantVariant('IQ2_XS', 10.8, 1.35, 0.8, 'tight-memory 2-bit'),), release_date='2026-12-10'),
    CatalogModel('qwen38-27b', 'Qwen3.8-27B', 'Qwen3.5', 2026, 'dense', 27.0, 27.0, 64, 0.25, 4, 256, ('general', 'coding', 'reasoning'), 95.5, 'unsloth/Qwen3.8-27B-GGUF', 'Flagship Qwen 3.8 dense 27B hybrid GDN (qwen3_5 arch, 3:1 linear/full attn, optional MTP-Q4_0 1.28 GiB drafter)', (QuantVariant('Q8_0', 27.05, 27.05, 1.0, 'near-lossless 8-bit', hf_hint='unsloth/Qwen3.8-27B-GGUF'), QuantVariant('UD-Q6_K_XL', 23.56, 23.56, 0.99, 'Unsloth dynamic 6-bit (mixed-precision)', hf_hint='unsloth/Qwen3.8-27B-GGUF'), QuantVariant('UD-Q5_K_M', 18.51, 18.51, 0.98, 'Unsloth dynamic 5-bit (mixed-precision)', hf_hint='unsloth/Qwen3.8-27B-GGUF'), QuantVariant('UD-Q4_K_XL', 16.45, 16.45, 0.97, 'Unsloth dynamic 4-bit (mixed-precision)', hf_hint='unsloth/Qwen3.8-27B-GGUF'), QuantVariant('UD-Q4_K_M', 15.43, 15.43, 0.96, 'Unsloth dynamic Q4_K_M', hf_hint='unsloth/Qwen3.8-27B-GGUF'), QuantVariant('UD-IQ4_XS', 13.37, 13.37, 0.95, 'compact 4-bit imatrix', hf_hint='unsloth/Qwen3.8-27B-GGUF'), QuantVariant('UD-Q3_K_XL', 12.24, 12.24, 0.92, 'Unsloth dynamic 3-bit', hf_hint='unsloth/Qwen3.8-27B-GGUF'), QuantVariant('UD-IQ3_XXS', 10.18, 10.18, 0.9, 'compact 3-bit (12-16 GiB UMA fit; iq3xxs_grid LUT)', hf_hint='unsloth/Qwen3.8-27B-GGUF'),), release_date='2026-08-13'),
    CatalogModel('inkling-2-mini', 'Inkling-2-Mini', 'Inkling2', 2026, 'moe', 26.4, 3.4, 48, 0.25, 8, 128, ('general', 'coding', 'reasoning'), 87.0, 'unsloth/Inkling-2-Mini-GGUF', 'Thinking Machines Inkling-2-Mini looped sparse MoE (26.4B total, 3.4B unique / 5.4B looped active, 24 physical -> 48 logical layers)', (QuantVariant('NVFP4', 16.42, 3.9, 1.0, 'native training precision (24 GiB+ hosts)', hf_hint='ggml-org/Inkling-2-Mini-GGUF'), QuantVariant('Q2_K', 11.06, 3.2, 0.94, 'zero-IQ-LUT 2-bit k-quant (16 GiB hosts)', hf_hint='bartowski/Inkling-2-Mini-GGUF'), QuantVariant('UD-Q2_K_XL', 8.51, 2.81, 0.93, 'compact dynamic 2-bit quant (16 GiB hosts)', hf_hint='unsloth/Inkling-2-Mini-GGUF'),), release_date='2026-11-20', evidence='measured'),
    CatalogModel('lfm2-moe-24b-a2b', 'LFM2-MoE-24B-A2B', 'LFM2', 2026, 'moe', 24.0, 2.0, 32, 0.25, 4, 64, ('general', 'coding', 'edge'), 81.0, 'LiquidAI/LFM2.5-24B-A2B-GGUF', 'LiquidAI LFM2 sparse MoE (24B total, 2B active) hybrid conv+attention for 16-24 GiB laptops', (QuantVariant('Q8_0', 24.8, 2.3, 1.0, 'near-lossless 8-bit'), QuantVariant('Q4_K_M', 14.5, 1.6, 0.96, 'balanced 4-bit'), QuantVariant('IQ4_XS', 13.1, 1.45, 0.95, 'compact 4-bit imatrix'), QuantVariant('IQ3_XXS', 10.6, 1.25, 0.9, 'tight-memory 3-bit'),), release_date='2026-11-18'),
    CatalogModel('dory-2.0-4b', 'Dory 2.0-4B', 'Dory2', 2026, 'dense', 4.0, 4.0, 52, 0.25, 4, 128, ('general', 'reasoning', 'edge'), 83.0, 'nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF', 'NVIDIA Nemotron Labs looped hybrid decoder (14+24x1..4+14 nominal 52 layers, GDP recurrence + NoPE attention + squared-ReLU; 256K ctx)', (QuantVariant('BF16', 7.68, 7.68, 1.0, 'official NVIDIA BF16 GGUF', hf_hint='nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF'), QuantVariant('Q8_0', 4.09, 4.09, 1.0, 'near-lossless 8-bit', hf_hint='Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF'), QuantVariant('Q6_K', 3.16, 3.16, 0.99, 'high-accuracy 6-bit', hf_hint='Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF'), QuantVariant('Q5_K_M', 2.82, 2.82, 0.98, 'balanced 5-bit', hf_hint='Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF'), QuantVariant('Q4_K_M', 2.45, 2.45, 0.96, 'compact 4-bit', hf_hint='Xylolabs/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF'),), release_date='2026-12-19'),
    CatalogModel('nemochonk-nano-95b-a7b', 'NemoChonk-Nano-95B-A7B-Preview', 'NemoChonk', 2026, 'moe', 95.2, 6.7, 48, 0.25, 2, 128, ('general', 'coding', 'reasoning', 'vision'), 95.0, 'unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF', 'Mistral AI + NVIDIA Nemotron Coalition multimodal hybrid MoE (95.2B total, 6.7B active, 1M ctx, sparse indexer top-k MQA + GDP recurrence, optional mmproj/MTP)', (QuantVariant('UD-Q8_K_XL', 54.04, 7.0, 1.0, 'near-lossless Unsloth Dynamic v3.1 (2 shards, 54.04 GiB)', hf_hint='unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF'), QuantVariant('UD-Q4_K_XL', 49.72, 4.8, 0.97, 'balanced Unsloth Dynamic v3.1 4-bit (2 shards, 49.72 GiB)', hf_hint='unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF'), QuantVariant('UD-Q2_K_XL', 35.69, 3.4, 0.91, 'compact Unsloth Dynamic v3.1 2-bit (35.69 GiB, 48+ GiB systems)', hf_hint='unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF'), QuantVariant('UD-IQ2_XXS', 24.92, 2.8, 0.88, 'ultra-compact 2-bit (24.92 GiB, 32-48 GiB systems)', hf_hint='unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF'),), release_date='2026-12-19'),
    CatalogModel('selfforge-35b-gen8.1', 'SelfForge-35B-Gen8.2', 'Qwen4', 2026, 'moe', 56.4, 3.0, 40, 0.25, 2, 128, ('coding', 'reasoning'), 93.5, 'joshuaswarren/SelfForge-35B', 'Qwen4-35B-A3B GPU-kernel coding specialist: pair Qwen4-35B-A3B UD-IQ1_S / IQ2_XXS (~10.3 GiB) with SelfForge-35B-Gen8.2-F16-LoRA.gguf (0.01 GiB; 9.78 GiB RSS on 16 GiB UMA, N=12 ABBA measured 16.98 tok/s decode, 13.75 tok/s effective +67.0% vs stock, 1,619 ms vs 5,004 ms 3.09x TTFT on Apple M1 Pro 0x6f)', (QuantVariant('Q4_K_M', 33.59, 2.8, 0.96, 'standard 4-bit incl. n-gram PLE table (+0.01 GiB SelfForge-35B-Gen8.2-F16-LoRA.gguf)', hf_hint='joshuaswarren/SelfForge-35B'), QuantVariant('IQ2_XXS', 10.3, 1.31, 0.8, '16 GiB UMA fit (Qwen4-35B-A3B IQ2_XXS + 0.01 GiB SelfForge-35B-Gen8.2-F16-LoRA.gguf; 9.78 GiB RSS)', hf_hint='joshuaswarren/SelfForge-35B'), QuantVariant('UD-IQ1_S', 10.28, 1.3, 0.79, '16 GiB UMA fit (Qwen4-35B-A3B UD-IQ1_S + 0.01 GiB SelfForge-35B-Gen8.2-F16-LoRA.gguf; 9.78 GiB RSS)', hf_hint='joshuaswarren/SelfForge-35B'),), release_date='2026-12-29', evidence='measured'),
    CatalogModel('selfforge-30b-dense', 'SelfForge-30B-Dense-Gen8.2', 'MuseGlimmer', 2026, 'dense', 30.0, 27.8, 52, 0.25, 2, 128, ('coding', 'reasoning', 'general'), 96.5, 'joshuaswarren/SelfForge-30B-Dense', 'MuseGlimmer 30B dense systems/GPU-kernel coding specialist (pair base MuseGlimmer 30B GGUF with --lora SelfForge-30B-Dense-Gen8.2-F16-LoRA.gguf; IQ3_XXS 10.38 GiB fits 16 GiB UMA, Q4_K_M 15.77 GiB fits 24+ GiB)', (QuantVariant('Q4_K_M', 15.77, 15.77, 0.96, 'balanced 4-bit (+0.01 GiB SelfForge-30B-Dense-Gen8.2-F16-LoRA.gguf; 24 GiB fit)', hf_hint='joshuaswarren/SelfForge-30B-Dense'), QuantVariant('IQ3_XXS', 10.38, 10.38, 0.91, '16 GiB UMA fit (+0.01 GiB SelfForge-30B-Dense-Gen8.2-F16-LoRA.gguf)', hf_hint='joshuaswarren/SelfForge-30B-Dense'),), swa_window=2048, release_date='2026-12-29'),
    CatalogModel('selfforge-12b-dense', 'SelfForge-12B-Dense-Gen8.2', 'Gemma4', 2026, 'dense', 12.2, 12.2, 48, 0.1667, 8, 256, ('coding', 'reasoning', 'general'), 89.5, 'unsloth/gemma-4-12B-it-GGUF', 'Apache-2.0 systems/GPU-kernel coding LoRA (133/157 OptBench, 48/50 Apple Silicon coding canary): pair base unsloth/gemma-4-12B-it-GGUF with --lora SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf from joshuaswarren/SelfForge-12B-Dense (and optional MTP/mtp-gemma-4-12b-it-Q8_0.gguf 0.43 GiB native MTP drafter when validated against LoRA)', (QuantVariant('Q8_0', 11.81, 11.81, 1.0, 'near-lossless 8-bit (+0.01 GiB SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf)', hf_hint='unsloth/gemma-4-12B-it-GGUF'), QuantVariant('UD-Q6_K_XL', 9.96, 9.96, 0.99, 'Unsloth dynamic 6-bit (+0.01 GiB SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf)', hf_hint='unsloth/gemma-4-12B-it-GGUF'), QuantVariant('UD-Q5_K_XL', 8.02, 8.02, 0.98, 'Unsloth dynamic 5-bit (+0.01 GiB SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf)', hf_hint='unsloth/gemma-4-12B-it-GGUF'), QuantVariant('UD-Q4_K_XL', 6.87, 6.87, 0.97, '16 GiB UMA sweet spot (+0.01 GiB SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf)', hf_hint='unsloth/gemma-4-12B-it-GGUF'), QuantVariant('Q4_K_M', 6.64, 6.64, 0.96, 'balanced 4-bit (+0.01 GiB SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf)', hf_hint='unsloth/gemma-4-12B-it-GGUF'), QuantVariant('IQ4_XS', 5.95, 5.95, 0.95, '8-12 GiB GPU fit (+0.01 GiB SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf)', hf_hint='unsloth/gemma-4-12B-it-GGUF'), QuantVariant('UD-Q3_K_XL', 5.62, 5.62, 0.93, '6-8 GiB VRAM fit (+0.01 GiB SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf)', hf_hint='unsloth/gemma-4-12B-it-GGUF'), QuantVariant('UD-IQ3_XXS', 4.33, 4.33, 0.9, 'compact 3-bit dynamic (+0.01 GiB SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf)', hf_hint='unsloth/gemma-4-12B-it-GGUF'), QuantVariant('UD-IQ2_M', 3.93, 3.93, 0.84, '6-8 GiB tight-memory fit (+0.01 GiB SelfForge-12B-Dense-Gen8.2-F16-LoRA.gguf)', hf_hint='unsloth/gemma-4-12B-it-GGUF'),), swa_window=1024, release_date='2026-12-29'),
    CatalogModel('minicpm-o-5.5', 'MiniCPM-o-5.5', 'MiniCPM', 2026, 'moe', 35.0, 3.0, 40, 0.25, 2, 256, ('general', 'vision', 'coding', 'reasoning'), 92.0, 'openbmb/MiniCPM-o-5_5-gguf', 'OpenBMB Apache-2.0 35B-A3B MoE native full-duplex omnimodal (vision/voice/TTS) agent (qwen35moe 256x2.6B, 3:1 GDN + full attn, 256K ctx; Q4_K_M fits 24-32 GiB directly or 16 GiB UMA / 6-12 GiB dGPU via --moe-cache-fit)', (QuantVariant('Q8_0', 34.37, 3.1, 1.0, 'official MiniCPM-o-5_5-Q8_0.gguf (near-lossless 8-bit, ~3.1 GB active)', hf_hint='openbmb/MiniCPM-o-5_5-gguf'), QuantVariant('Q4_K_M', 19.71, 1.8, 0.96, 'official MiniCPM-o-5_5-Q4_K_M.gguf (~1.8 GB active; fits 24-32 GiB directly or 16 GiB UMA / 6-12 GiB dGPU via --moe-cache-fit)', hf_hint='openbmb/MiniCPM-o-5_5-gguf'), QuantVariant('IQ3_XXS', 13.6, 1.45, 0.9, 'estimated 3-bit MoE tier quantized from BF16 via sandrune quantize (16-24 GiB fit)', hf_hint='openbmb/MiniCPM-o-5_5'), QuantVariant('IQ2_XXS', 10.3, 1.15, 0.8, 'estimated 2-bit MoE tier quantized from BF16 via sandrune quantize (16 GiB UMA fit alongside vision 1.03 GiB / audio 0.59 GiB / TTS 0.78 GiB encoders)', hf_hint='openbmb/MiniCPM-o-5_5'),), release_date='2026-12-29'),
    CatalogModel('glm-5.4-754b-a42b', 'GLM-5.4', 'GLM', 2026, 'moe', 754.0, 42.0, 78, 1.0, 1, 512, ('general', 'coding', 'reasoning', 'vision'), 98.5, 'zai-org/GLM-5.4', 'Z.ai Loop Transformer MoE (754B total, ~42B active physical, 78 disk layers / 106 effective passes via 28x2 looped middle block, MLA+DSA, 1M ctx; multi-node/cluster scale)', (QuantVariant('IQ2_XXS', 180.0, 16.0, 0.91, 'extreme 2-bit cluster quant', hf_hint='zai-org/GLM-5.4'), QuantVariant('IQ3_XXS', 265.0, 22.0, 0.94, 'compact 3-bit cluster quant', hf_hint='zai-org/GLM-5.4'),), release_date='2026-12-22'),
)


@dataclass
class HardwareProfile:
    device_name: str
    backend: str
    memory_kind: str
    total_mem_gib: float
    safe_budget_gib: float
    live_free_gib: float | None
    peak_bw_gbs: float
    eff_factor: float
    bw_source: str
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
    fit: str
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
    return WHITESPACE_RE.sub(" ", TRADEMARK_RE.sub("", device_name or "")).strip().lower()


def _matches_sku_boundary(normalized_name: str, sku_key: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(sku_key.lower())}(?![a-z0-9])", normalized_name) is not None


def lookup_gpu_bandwidth(device_name: str, driver_name: str = "") -> tuple[float | None, str]:
    """Vendor-aware, token-boundary longest-key match against known sustained GPU bandwidths."""
    if not device_name:
        return None, "unknown"
    norm = _normalize_device_name(device_name)
    ctx_low = f"{norm} {_normalize_device_name(driver_name)}"
    tables: list[dict[str, float]] = [NON_APPLE_GPU_BANDWIDTH_GBS]
    if any(tok in ctx_low for tok in ("apple", "honeykrisp", "mtl")):
        tables.insert(0, APPLE_GPU_BANDWIDTH_GBS)
    for table in tables:
        for key in sorted(table, key=len, reverse=True):
            if _matches_sku_boundary(norm, key):
                return table[key], f"table:{key}"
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
    if platform.machine().lower() in ("arm64", "aarch64"):
        return 36.0, "estimated_cpu_arm64"
    cores = os.cpu_count() or 4
    if cores >= 24:
        return 60.0, "estimated_cpu_workstation"
    if cores >= 12:
        return 42.0, "estimated_cpu_ddr5"
    return 30.0, "estimated_cpu_ddr4"


def is_kv_type_compatible(kv_type: str, head_dim: int) -> bool:
    """Verify head_dim satisfies ggml KV cache block divisibility."""
    blk = KV_BLOCK_SIZE.get(kv_type)
    return blk is not None and head_dim > 0 and (head_dim % blk) == 0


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
    """Compute exact KV cache footprint in GiB, modeling interleaved SWA layers when present."""
    ctx_i = max(0, int(ctx))
    if ctx_i <= 0:
        return 0.0
    bpe = KV_BYTES_PER_ELEM.get(kv_type, 34.0 / 32.0)
    frac = max(0.05, min(1.0, full_attn_frac))
    if swa_window > 0 and frac < 1.0:
        n_global = max(1.0, float(n_layers) * frac)
        n_swa = max(0.0, float(n_layers) - n_global)
        raw_swa = min(ctx_i, int(swa_window) + max(0, int(ubatch)))
        padded_swa = ((raw_swa + 255) // 256) * 256 if raw_swa > 0 else 0
        eff_layer_tokens = n_global * float(ctx_i) + n_swa * float(padded_swa)
    else:
        eff_layer_tokens = max(1.0, float(n_layers) * frac) * float(ctx_i)
    return (2.0 * eff_layer_tokens * float(n_kv_heads) * float(head_dim) * bpe) / (1024.0 ** 3)


def estimate_decode_tps(
    hw: HardwareProfile,
    active_gb: float,
    kv_gib_full: float,
    quant: str,
) -> float:
    """Bandwidth-roofline decode tokens/sec estimate at mid-context (~50% KV fill)."""
    read_gb = max(0.25, active_gb + (kv_gib_full * 1.073741824) * 0.5)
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


_VENDOR_TOKENS = (
    ("nvidia", ("NVIDIA", "GEFORCE", "RTX", "GTX", "QUADRO", "TESLA", "ORIN")),
    ("amd", ("AMD", "RADEON", "RADV", "VANGOGH", "CUSTOM GPU 0405", "MI300", "STRIX")),
    ("intel", ("INTEL", "UHD", "IRIS", "ARC ")),
)
_FALLBACK_BW = {
    "intel_vk": (48.0, "estimated_intel_igpu"),
    "nvidia_vk": (280.0, "estimated_nvidia_fallback"),
    "amd_vk": (160.0, "estimated_amd_fallback"),
}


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
            brand = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=2, check=False,
            ).stdout.strip()
            if brand.upper().startswith("APPLE M"):
                device_name, selected_id = brand, (selected_id or "MTL0")
        except (OSError, subprocess.SubprocessError, ValueError):
            device_name = device_name or ""

    dev_upper = f"{device_name} {driver_name} {selected_id}".upper()
    is_apple = (not cpu_only) and (
        "APPLE M" in dev_upper
        or ("APPLE" in dev_upper and "SILICON" in dev_upper)
        or "HONEYKRISP" in dev_upper
        or (selected_id.startswith("MTL") and platform_name == "darwin")
    )
    vendor = None
    if not cpu_only and not is_apple:
        for name, tokens in _VENDOR_TOKENS:
            if any(k in dev_upper for k in tokens):
                vendor = name
                break
    is_nvidia, is_amd = vendor == "nvidia", vendor == "amd"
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
    elif is_apple:
        backend = "apple_linux_vk" if platform_name != "darwin" else "apple_metal"
    elif vendor is not None:
        backend = f"{vendor}_vk"
    else:
        backend = "gpu_vk"

    sys_total = max(0.0, float(mem.get("total") or 0.0))
    sys_avail_raw = mem.get("available")
    sys_avail = (
        max(0.0, float(sys_avail_raw))
        if sys_avail_raw is not None and float(sys_avail_raw) >= 0.0 and sys_total > 0
        else None
    )
    live_headroom_gib = 0.5
    live_free_gib: float | None = None

    if mem_gib_override is not None and math.isfinite(mem_gib_override) and mem_gib_override > 0:
        memory_kind = "override"
        total_mem_gib = float(mem_gib_override)
        hw_budget_gib = max(0.25, total_mem_gib * 0.85 if total_mem_gib <= 8.0 else total_mem_gib - 1.25)
    elif backend == "cpu":
        memory_kind = "sys_ram"
        total_mem_gib = sys_total if sys_total > 0 else 8.0
        hw_budget_gib = (
            max(0.5, min(total_mem_gib * 0.72, total_mem_gib - 3.0))
            if total_mem_gib >= 6.0
            else max(0.25, total_mem_gib * 0.65)
        )
        live_free_gib, live_headroom_gib = sys_avail, 0.75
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
            total_mem_gib, hw_budget_gib = gpu_tot, max(0.75, gpu_tot - 1.0)
        free_cands: list[float] = []
        if vram_guard.get("free_gib") is not None:
            free_cands.append(max(0.0, float(vram_guard["free_gib"])))
        if vram_guard.get("gtt_free_gib") is not None and float(vram_guard["gtt_free_gib"]) < 1.0:
            free_cands.append(max(0.0, float(vram_guard["gtt_free_gib"])))
        live_free_gib = min(free_cands) if free_cands else None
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
        live_free_gib, live_headroom_gib = sys_avail, 1.0
    else:
        sel_dev = next((d for d in (vk.get("all_devices") or []) if d.get("id") == selected_id), None)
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
        else:
            memory_kind = "sys_ram"
            total_mem_gib = sys_total if sys_total > 0 else 8.0
            hw_budget_gib = max(0.5, total_mem_gib - 4.0) if total_mem_gib > 6.0 else max(0.25, total_mem_gib * 0.65)
            live_free_gib, live_headroom_gib = sys_avail, 0.75

    live_constrained = False
    safe_budget_gib = hw_budget_gib
    if live_free_gib is not None:
        live_usable = max(0.0, live_free_gib - live_headroom_gib)
        if live_usable < safe_budget_gib:
            safe_budget_gib, live_constrained = live_usable, True

    if bw_gbs_override is not None and math.isfinite(bw_gbs_override) and bw_gbs_override > 0:
        peak_bw, bw_source = float(bw_gbs_override), "override"
    elif backend == "cpu":
        peak_bw, bw_source = estimate_cpu_bandwidth_gbs()
    else:
        matched_bw, matched_src = lookup_gpu_bandwidth(device_name, driver_name)
        if matched_bw is not None:
            peak_bw, bw_source = matched_bw, matched_src
        else:
            peak_bw, bw_source = _FALLBACK_BW.get(backend, (60.0, "estimated_gpu_fallback"))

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
        is_apple_linux=backend == "apple_linux_vk",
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
    cands = ["f16", "q8_0", "iq4_nl"] if prefer_f16_tiny_kv else ["q8_0", "iq4_nl"]
    if not is_metal:
        cands.extend(kv for kv in ("sph3_kv", "sph2_kv") if is_kv_type_compatible(kv, head_dim))
    return tuple(c for c in cands if is_kv_type_compatible(c, head_dim))


def _build_flags(hw: HardwareProfile, kv_type: str, ctx: int, fit: str) -> list[str]:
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
    """Rank and return the best latest open-weights models for the given HardwareProfile."""
    task_norm = str(task).strip().lower()
    if task_norm not in VALID_TASKS:
        raise ValueError(f"unsupported task {task!r}; expected one of {', '.join(VALID_TASKS)}")
    if not isinstance(min_tps, (int, float)) or isinstance(min_tps, bool) or not math.isfinite(float(min_tps)) or float(min_tps) <= 0.0:
        raise ValueError("min_tps must be a finite number > 0")
    if not isinstance(ctx, int) or isinstance(ctx, bool) or ctx < MIN_CTX_TOKENS or ctx > MAX_CTX_TOKENS:
        raise ValueError(f"ctx must be an integer between {MIN_CTX_TOKENS} and {MAX_CTX_TOKENS}")
    if not isinstance(top, int) or isinstance(top, bool) or top < 1 or top > 50:
        raise ValueError("top must be an integer between 1 and 50")
    min_tps_f = float(min_tps)
    kv_norm = str(kv_type).strip().lower()
    if kv_norm != "auto" and kv_norm not in KV_BYTES_PER_ELEM:
        raise ValueError(f"unsupported kv_type {kv_type!r}")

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
            model.head_dim, kv_norm, prefer_f16_tiny_kv=(f16_kv_probe <= 0.60), is_metal=(hw.backend == "metal")
        )
        if not kv_cands:
            continue

        best_fast_for_model: Recommendation | None = None
        best_slow_for_model: Recommendation | None = None
        meta = catalog_metadata(model.id)
        release_date = str(meta.get("release_date") or model.release_date or "")
        evidence = str(meta.get("evidence") or model.evidence or "estimated")
        tier_tps = _expected_decode_tier(model.id, accel_class)
        spec = lookup_sampling_profile(model.family, task=task_norm)
        sampling_dict = sampling_spec_to_dict(spec)
        task_bonus = 2.0 if (task_norm not in ("general", "all") and task_norm in model.tasks) else 0.0

        for qv in model.quants:
            overhead = _runtime_overhead_gib(qv.size_gib)
            hf_hint = qv.hf_hint or model.hf_hint
            download_hint = f"hf download {hf_hint} --include '*{qv.quant}*' --local-dir ~/models/{model.id}"
            for chosen_kv in kv_cands:
                kv_gib = estimate_kv_cache_gib(
                    model.n_layers, model.full_attn_frac, model.n_kv_heads, model.head_dim,
                    ctx, chosen_kv, swa_window=model.swa_window,
                )
                total_gib = qv.size_gib + kv_gib + overhead
                if total_gib > hw.safe_budget_gib:
                    continue
                fit_tag = "FITS_CLEAN" if total_gib <= hw.safe_budget_gib * 0.88 else "TIGHT_FIT"
                est_tps = estimate_decode_tps(hw, qv.active_gb, kv_gib, qv.quant)
                eff_q = model.base_quality * qv.quality_mult - KV_QUALITY_PENALTY.get(chosen_kv, 0.0)
                meets = est_tps >= min_tps_f
                if meets:
                    speed_bonus = min(4.5, 2.0 * math.log2(max(1.0, est_tps / min_tps_f)))
                    score = eff_q + task_bonus + speed_bonus + (0.6 if fit_tag == "FITS_CLEAN" else 0.0)
                    final_fit = fit_tag
                else:
                    score = eff_q * (0.5 + 0.5 * max(0.05, est_tps / min_tps_f)) + task_bonus
                    final_fit = "BELOW_SPEED_FLOOR"

                note_parts = [p for p in (qv.note, f"KV={chosen_kv}") if p]
                if model.arch == "moe":
                    note_parts.append(f"{model.active_params_b:g}B active")
                if hw.live_constrained:
                    note_parts.append(f"live-free capped at {hw.safe_budget_gib:.1f} GiB")

                tier_desc = (
                    f"est ~{est_tps:.0f} t/s, catalog tier ~{tier_tps:.0f} t/s on {accel_class}"
                    if tier_tps is not None
                    else f"est ~{est_tps:.0f} t/s on {hw.peak_bw_gbs:.0f} GB/s"
                )
                rec = Recommendation(
                    rank=0, model_id=model.id, name=model.name, family=model.family,
                    release_year=model.release_year, arch=model.arch, quant=qv.quant,
                    kv_type=chosen_kv, ctx=ctx, weights_gib=round(qv.size_gib, 2),
                    kv_gib=round(kv_gib, 2), total_footprint_gib=round(total_gib, 2),
                    active_gb=round(qv.active_gb, 2), est_tg_tps=round(est_tps, 1),
                    effective_quality=round(eff_q, 1), score=round(score, 2), fit=final_fit,
                    meets_speed_floor=meets, tasks=list(model.tasks), hf_hint=hf_hint,
                    summary=model.summary, flags=_build_flags(hw, chosen_kv, ctx, fit_tag),
                    notes=", ".join(note_parts), sampling=sampling_dict,
                    release_date=release_date, evidence=evidence, accelerator_class=accel_class,
                    expected_decode_tps=tier_tps,
                    reason=(
                        f"{release_date or model.release_year} {model.arch} "
                        f"{model.total_params_b:g}B/{model.active_params_b:g}B active, "
                        f"{qv.quant} fits {total_gib:.1f}/{hw.safe_budget_gib:.1f} GiB, "
                        f"{tier_desc} [{evidence}]"
                    ),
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
        speed_floor_relaxed, ranked = True, best_slow_per_model[:top]
    else:
        ranked, speed_floor_relaxed = [], True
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

    latest_sorted = sorted(
        (r for r in best_fast_per_model if r.meets_speed_floor),
        key=lambda r: (r.release_date or f"{r.release_year}-01-01", r.score, r.est_tg_tps),
        reverse=True,
    )
    latest_picks = [replace(rec, latest_rank=idx) for idx, rec in enumerate(latest_sorted[:top], start=1)]

    speed_pick: Recommendation | None = None
    if ranked and all_fast_variants:
        fast_cands = [r for r in all_fast_variants if r.model_id != ranked[0].model_id and r.effective_quality >= 70.0]
        if fast_cands:
            fastest = max(fast_cands, key=lambda r: (r.est_tg_tps, r.effective_quality))
            if fastest.est_tg_tps > ranked[0].est_tg_tps * 1.15:
                speed_pick = fastest

    quality_alt: Recommendation | None = None
    if ranked and best_fast_per_model and all_slow_variants:
        smarter = [
            r for r in all_slow_variants
            if r.effective_quality >= ranked[0].effective_quality + 4.0 and r.est_tg_tps >= min_tps_f * 0.50
        ]
        if smarter:
            quality_alt = max(smarter, key=lambda r: (r.effective_quality, r.est_tg_tps))

    return {
        "hardware": asdict(hw),
        "constraints": {
            "task": task_norm, "min_tps": min_tps_f, "ctx": ctx, "kv_type": kv_norm,
            "speed_floor_relaxed": speed_floor_relaxed, "no_fit_reason": no_fit_reason,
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
        return default if (isinstance(val, bool) or val is None) else int(val)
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
    """Evaluate local GGUF models on disk and pick the best fitting one."""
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
        n_layers = _safe_int(entry.get("n_layers"), 32) or 32
        n_kv_heads = _safe_int(entry.get("n_kv_heads"), 4) or 4
        head_dim = _safe_int(entry.get("head_dim"), 128) or 128
        n_layers = 32 if n_layers <= 0 else n_layers
        n_kv_heads = 4 if n_kv_heads <= 0 else n_kv_heads
        head_dim = 128 if head_dim <= 0 else head_dim

        kv_cands = _compatible_kv_candidates(head_dim, kv_norm)
        if not kv_cands:
            continue
        overhead = _runtime_overhead_gib(size_gib)
        chosen_kv = None
        chosen_kv_gib = 0.0
        for cand_kv in kv_cands:
            kv_g = estimate_kv_cache_gib(n_layers, 1.0, n_kv_heads, head_dim, ctx, cand_kv)
            if size_gib + overhead + kv_g <= hw.safe_budget_gib:
                chosen_kv, chosen_kv_gib = cand_kv, kv_g
                break
        if chosen_kv is None:
            continue

        n_exp = _safe_int(entry.get("n_experts"), 0)
        k_used = _safe_int(entry.get("k_used"), 0)
        active_frac = min(1.0, (k_used / n_exp) * 1.35 + 0.12) if (n_exp > 1 and k_used > 0) else 1.0
        active_gb = (size_gib * 1.073741824) * active_frac
        name_clean = sanitize_display_text(entry.get("name") or Path(str(entry.get("path", ""))).name)
        quant_tag = infer_quant_tag(name_clean)
        est_tps = estimate_decode_tps(hw, active_gb, chosen_kv_gib, quant_tag)
        meets = est_tps >= min_tps
        cap_proxy = math.log2(max(0.5, size_gib)) * 12.0 + (10.0 if n_exp > 1 else 0.0)
        score = cap_proxy + (min(6.0, 2.0 * math.log2(max(1.0, est_tps / min_tps))) if meets else est_tps * 0.5)
        cand = {
            "path": sanitize_display_text(entry.get("path", "")),
            "name": name_clean,
            "quant": quant_tag,
            "kv_type": chosen_kv,
            "size_gib": round(size_gib, 2),
            "kv_gib": round(chosen_kv_gib, 2),
            "est_tg_tps": round(est_tps, 1),
            "meets_speed_floor": meets,
            "is_moe": n_exp > 1,
            "score": round(score, 2),
            "sampling": sampling_spec_to_dict(lookup_sampling_profile(name_clean)),
        }
        if meets:
            if best_meeting is None or (cand["score"], cand["est_tg_tps"]) > (best_meeting["score"], best_meeting["est_tg_tps"]):
                best_meeting = cand
        elif best_slow is None or (cand["est_tg_tps"], cand["score"]) > (best_slow["est_tg_tps"], best_slow["score"]):
            best_slow = cand

    return best_meeting if best_meeting is not None else best_slow


def format_recommendations_text(
    result: dict[str, Any],
    local_best: dict[str, Any] | None = None,
) -> str:
    """Format a crisp, terminal-friendly recommendation summary."""
    hw, cons, recs = result["hardware"], result["constraints"], result["recommendations"]
    speed_pick, quality_alt = result.get("speed_pick"), result.get("quality_alt")

    free_s = f", {hw['live_free_gib']:.1f} GiB free now" if hw.get("live_free_gib") is not None else ""
    cap_s = (
        f" [capped by live free; hw budget ~{hw['hardware_budget_gib']:.1f} GiB]"
        if hw.get("live_constrained") and hw.get("hardware_budget_gib") is not None
        else ""
    )
    lines = [
        "=== SANDRUNES MODEL RECOMMENDER (2026 CATALOG) ===",
        f"Hardware     : {sanitize_display_text(hw['device_name'])} [{hw['backend']}] | ~{hw['peak_bw_gbs']:.0f} GB/s ({hw['bw_source']})",
        f"Memory Budget: ~{hw['safe_budget_gib']:.1f} GiB safe ({hw['total_mem_gib']:.1f} GiB {hw['memory_kind']}{free_s}){cap_s}",
        f"Target       : task={cons['task']} | min_speed>={cons['min_tps']:.0f} t/s | ctx={cons['ctx']} | kv={cons['kv_type']}",
    ]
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
        alias = re.sub(r"[^a-z0-9._-]+", "-", rec["model_id"].lower())
        lines.extend([
            f"[{badge}] {rec['name']} ({rec['quant']}) -- ~{rec['est_tg_tps']:.0f} t/s decode | "
            f"{rec['total_footprint_gib']:.1f} GiB total ({rec['weights_gib']:.1f}G weights + "
            f"{rec['kv_gib']:.2f}G {rec['kv_type']} KV) | {rec['fit']}",
            f"  Why   : {rec['summary']}",
            f"  Source: {rec['hf_hint']}  ({rec['notes']})",
        ])
        samp = rec.get("sampling")
        if isinstance(samp, dict) and samp.get("flags"):
            lines.append(f"  Sample: [{samp.get('mode', 'default')}] {' '.join(samp['flags'])}")
        lines.append(f"  Run   : sandrune serve <path-to-gguf> --alias {alias} {' '.join(rec['flags'])}")

    if speed_pick is not None:
        lines.extend(["", f"[SPEED PICK] {speed_pick['name']} ({speed_pick['quant']}) -- ~{speed_pick['est_tg_tps']:.0f} t/s | {speed_pick['total_footprint_gib']:.1f} GiB total | {speed_pick['hf_hint']}"])
    if quality_alt is not None:
        lines.extend(["", f"[SMARTER ALT] {quality_alt['name']} ({quality_alt['quant']}) -- ~{quality_alt['est_tg_tps']:.1f} t/s (below {cons['min_tps']:.0f} t/s floor) | {quality_alt['total_footprint_gib']:.1f} GiB total | {quality_alt['hf_hint']}"])
    if local_best is not None:
        lines.extend([
            "",
            f"[ALREADY ON DISK] {sanitize_display_text(local_best['name'])} "
            f"({local_best['size_gib']:.2f} GiB, {local_best.get('quant', '?')}, KV={local_best.get('kv_type', '?')}, "
            f"~{local_best['est_tg_tps']:.0f} t/s est) -> {sanitize_display_text(local_best['path'])}",
        ])

    latest_picks = result.get("latest_picks") or []
    if latest_picks:
        lines.extend(["", "=== LATEST PICKS (newest-first, fits + speed floor) ==="])
        for rec in latest_picks:
            alias = re.sub(r"[^a-z0-9._-]+", "-", str(rec["model_id"]).lower())
            flag_str = " ".join(rec.get("flags") or [])
            lines.extend([
                f"#{rec.get('latest_rank', 0)} {rec['name']} ({rec['quant']}, "
                f"{rec.get('release_date') or rec['release_year']}, {rec.get('evidence', 'estimated')}) "
                f"-- ~{rec['est_tg_tps']:.0f} t/s | {rec['total_footprint_gib']:.1f} GiB",
                f"   Why     : {sanitize_display_text(rec.get('reason') or rec['summary'])}",
                f"   Download: {rec.get('download_hint') or ('hf download ' + rec['hf_hint'] + ' --local-dir ~/models/' + alias)}",
                f"   Serve   : sandrune serve <path-to-gguf> --alias {alias} {flag_str}".rstrip(),
            ])

    return "\n".join(lines)
