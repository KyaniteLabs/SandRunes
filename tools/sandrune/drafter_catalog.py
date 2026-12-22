#!/usr/bin/env python3
"""
SP-08 turnkey speculative-drafter catalog, sidecar detection, fit planner, and
conversion/quantization plan builder for SandRunes.

One pure-stdlib module answers the four questions that block every turnkey
speculative-decoding deployment:

  1. Which drafter families (`--spec-type draft-*`) are verified against which
     target models, and what flags turn them on?            -> CATALOG_ENTRIES / list
  2. Which drafter sidecar GGUFs already sit next to a target? -> detect_sidecar_drafters
  3. Does target + drafter fit the VRAM budget, and what net decode t/s and
     speedup does the accept-rate model predict per task class? -> estimate_drafter_fit
  4. How do I build/quantize the sidecar from source?          -> build_conversion_plan

The catalog is data, not inference: compatibility entries are the verified
(drafter family, target model) pairs shipped with SandRunes; accept rates,
sizes, and draft-cost ratios are clearly-labeled estimates keyed by task class
(`code`, `json`, `chat`) and are refined by ABBA receipts over time. Nothing in
this module executes a binary, reads model weights into RAM, or shells out:
sidecar detection is a strictly read-only path scan, GGUF introspection (when
`roofline_ceiling` is importable) parses headers only, and the conversion plan
is a plain argv list meant for `subprocess` with `shell=False`.

The speedup model is the standard first-order speculative-decoding estimator:
each round drafts `n_max` tokens, verifies them together with the anchor token
on the target, and nets the expected accepted tokens

    tokens_per_pass = 1 + sum(alpha^k for k in 1..n_max)
    net_tps         = tokens_per_pass * target_tps
                      / (VERIFY_OVERHEAD + n_max * draft_cost_ratio)

where `alpha` is the per-token acceptance rate for the task class and
`draft_cost_ratio` is the drafter's per-token decode cost relative to the
target. Decode is memory-bandwidth-bound and batch-insensitive, so a batched
(1+n)-token verify costs about VERIFY_OVERHEAD (=1.15) single-token decode
steps rather than (1+n) of them; the drafter still pays n * draft_cost_ratio.
The model assumes constant per-token draft cost and no batch interference;
treat outputs as conservative planner estimates, not receipts.

Schema: `sandrune.drafter_catalog_sp08.v1`.

Usage:
  python3 -m tools.sandrune.drafter_catalog list [--family draft-eagle3] [--target Qwen3-8B] [--json]
  python3 -m tools.sandrune.drafter_catalog match <TARGET> [--search-dir DIR ...] [--json]
  python3 -m tools.sandrune.drafter_catalog plan <TARGET> [--task code] [--vram 16] [--json]
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import json
import math
import re
import shlex
import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

try:
    # Optional read-only dependency: GGUF header introspection (no weight loads).
    import roofline_ceiling as rc  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - catalog/fit/plan stay stdlib-only without it
    rc = None

SCHEMA = "sandrune.drafter_catalog_sp08.v1"

DRAFTER_FAMILIES: tuple[str, ...] = (
    "draft-eagle3",
    "draft-dflash",
    "draft-dflash2",
    "draft-dspark",
    "draft-lilicorr",
    "draft-mtp",
    "draft-simple",
)

TASK_CLASSES: tuple[str, ...] = ("code", "json", "chat")

# Drafter per-token decode cost relative to one target decode token (planner
# estimate; MTP/eagle3 reuse the target trunk, standalone drafter models are
# cheapest per token only because they are small dense models).
DRAFT_COST_RATIO: dict[str, float] = {
    "draft-dflash2": 0.10,
    "draft-dflash": 0.11,
    "draft-mtp": 0.12,
    "draft-dspark": 0.12,
    "draft-simple": 0.10,
    "draft-lilicorr": 0.14,
    "draft-eagle3": 0.15,
}

# Batched (1+n)-token verify costs ~VERIFY_OVERHEAD single-token decode steps
# on a bandwidth-bound decode path (vs (1+n) steps for unbatched decoding).
VERIFY_OVERHEAD = 1.15

# Drafter families that honor the lossless runtime LM-head vocab cap
# (--draft-vocab-limit / SANDRUNE_DRAFT_VOCAB_LIMIT / QWEN4_MTP_VOCAB_LIMIT).
VOCAB_CAP_FAMILIES: frozenset[str] = frozenset({"draft-eagle3", "draft-dflash2", "draft-mtp"})

# Drafter architectures a sidecar GGUF can carry in general.architecture (used
# to resolve bare "<target>.draft.gguf" sidecars and validate named sidecars).
# In llama.cpp, draft-dflash, draft-dflash2, and draft-dspark all share
# general.architecture == "dflash" and are distinguished by dflash.* metadata.
DRAFTER_ARCH_TO_FAMILY: dict[str, str] = {
    "eagle3": "draft-eagle3",
    "dflash": "draft-dflash",
    "dflash2": "draft-dflash2",
    "dspark": "draft-dspark",
    "lilicorr": "draft-lilicorr",
}
DRAFTER_ARCH_COMPATIBLE_FAMILIES: dict[str, frozenset[str]] = {
    "eagle3": frozenset({"draft-eagle3"}),
    "dflash": frozenset({"draft-dflash", "draft-dflash2", "draft-dspark"}),
    "dflash2": frozenset({"draft-dflash2"}),
    "dspark": frozenset({"draft-dspark"}),
    "lilicorr": frozenset({"draft-lilicorr"}),
}

KNOWN_QUANTS: frozenset[str] = frozenset({
    "q4_0", "q4_K", "q4_K_M", "q4_K_S", "q5_0", "q5_K", "q5_K_M", "q6_K",
    "q8_0", "iq2_xxs", "iq3_xxs", "iq3_s", "iq4_xs", "f16",
})

DEFAULT_VRAM_BUDGET_GIB = 16.0
DEFAULT_TARGET_TPS = 8.0
DEFAULT_OUT_QUANT = "q8_0"
CONVERT_SCRIPT = "convert_hf_to_gguf.py"
QUANTIZE_BIN = "./build-sandrune/bin/llama-quantize"

_UNRESOLVED = "draft"
_SHARD_SUFFIX_RE = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_QUANT_TOKEN_RE = re.compile(
    r"^(?:q[2-8]_(?:0|1|k(?:_[sml])?)|iq(?:1_[sm]|2_(?:xxs|xs|s)|3_(?:xxs|xs|s)|4_(?:nl|xs))|f16|bf16|mxfp4)$"
)
DRAFTER_ALIASES_SHORT: frozenset[str] = frozenset({
    "eagle", "eagle3", "dflash", "dflash2", "dspark", "lilicorr", "mtp", "simple",
})
_DRAFTER_ALIASES: dict[str, str] = {
    "eagle": "draft-eagle3",
    "eagle3": "draft-eagle3",
    "dflash": "draft-dflash",
    "dflash2": "draft-dflash2",
    "dspark": "draft-dspark",
    "lilicorr": "draft-lilicorr",
    "mtp": "draft-mtp",
    "simple": "draft-simple",
}


class DrafterCatalogError(ValueError):
    """Fail-closed error for invalid catalog queries, fits, or conversion plans."""


@dataclass(frozen=True)
class TargetModel:
    """A verified target model in the SP-08 compatibility fleet."""

    name: str
    arch: str
    vocab_size: int
    ref_quant: str
    ref_size_gib: float
    params_b: float
    source: str


TARGET_MODELS: dict[str, TargetModel] = {
    t.name: t
    for t in (
        TargetModel("Qwen4-35B-A3B", "qwen4exp", 151936, "IQ2_XXS-192E", 10.26, 35.0,
                    "ABBA receipt (10.26 GiB IQ2_XXS-192E row)"),
        TargetModel("Qwen3-4B", "qwen3", 151936, "q4_K_M", 2.51, 4.0, "estimated"),
        TargetModel("Qwen3-8B", "qwen3", 151936, "q4_K_M", 4.95, 8.2, "estimated"),
        TargetModel("Qwen3-32B", "qwen3", 151936, "q4_K_M", 19.35, 32.8, "estimated"),
        TargetModel("Llama-3.1-8B", "llama", 128256, "q4_K_M", 4.92, 8.0, "estimated"),
        TargetModel("Cascade-3-30B-A3B", "afmoe", 151936, "q4_K_M", 17.90, 30.5, "estimated"),
        TargetModel("MiniCPM5-15B-A2.5B", "minicpm5_moe", 122753, "IQ4_XS", 8.03, 15.5,
                    "receipt (8.03 GiB IQ4_XS row)"),
        TargetModel("Inkling-2-Mini", "inkling2_loop", 201024, "UD-Q2_K_XL", 8.50, 26.1,
                    "receipt (8.50 GiB UD-Q2_K_XL Steam Deck baseline)"),
    )
}

_REQUIRED_TARGETS: tuple[str, ...] = (
    "Qwen4-35B-A3B", "Qwen3-4B", "Qwen3-8B", "Qwen3-32B",
    "Llama-3.1-8B", "Cascade-3-30B-A3B", "MiniCPM5-15B-A2.5B",
)


@dataclass(frozen=True)
class DrafterEntry:
    """One verified (drafter family, target model) compatibility entry."""

    drafter_id: str
    spec_type: str
    target_model: str
    target_arch: str
    target_vocab_size: int
    vocab_size: int
    recommended_quant: str
    est_size_gib: float
    expected_accept_rate: dict[str, float]
    recommended_n_max: int
    supports_vocab_cap: bool
    draft_cost_ratio: float
    recommended_flags: tuple[str, ...]
    sidecar_filename: str
    receipt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "drafter_id": self.drafter_id,
            "spec_type": self.spec_type,
            "target_model": self.target_model,
            "target_arch": self.target_arch,
            "target_vocab_size": self.target_vocab_size,
            "vocab_size": self.vocab_size,
            "recommended_quant": self.recommended_quant,
            "est_size_gib": self.est_size_gib,
            "expected_accept_rate": dict(self.expected_accept_rate),
            "recommended_n_max": self.recommended_n_max,
            "supports_vocab_cap": self.supports_vocab_cap,
            "draft_cost_ratio": self.draft_cost_ratio,
            "recommended_flags": list(self.recommended_flags),
            "sidecar_filename": self.sidecar_filename,
            "receipt": self.receipt,
        }


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _sidecar_filename(target_model: str, spec_type: str, quant: str) -> str:
    return f"{_slug(target_model)}.{spec_type.removeprefix('draft-')}.{quant}.gguf"


def _flags_for(spec_type: str, sidecar: str, n_max: int, vocab_cap: bool) -> tuple[str, ...]:
    flags = ["--draft-model", sidecar, "--spec-type", spec_type, "--spec-draft-n-max", str(n_max)]
    if spec_type in ("draft-dflash2", "draft-dspark", "draft-lilicorr"):
        flags += ["--spec-draft-p-min", "0.35"]
    if vocab_cap:
        flags += ["--draft-vocab-limit", "32768"]
    return tuple(flags)


def _build_entry(
    *,
    drafter_id: str,
    target_model: str,
    vocab_size: int,
    recommended_quant: str,
    est_size_gib: float,
    accept: tuple[float, float, float],
    recommended_n_max: int,
    supports_vocab_cap: bool,
) -> DrafterEntry:
    target = TARGET_MODELS[target_model]
    sidecar = _sidecar_filename(target_model, drafter_id, recommended_quant)
    return DrafterEntry(
        drafter_id=drafter_id,
        spec_type=drafter_id,
        target_model=target_model,
        target_arch=target.arch,
        target_vocab_size=target.vocab_size,
        vocab_size=vocab_size,
        recommended_quant=recommended_quant,
        est_size_gib=est_size_gib,
        expected_accept_rate={"code": accept[0], "json": accept[1], "chat": accept[2]},
        recommended_n_max=recommended_n_max,
        supports_vocab_cap=supports_vocab_cap,
        draft_cost_ratio=DRAFT_COST_RATIO[drafter_id],
        recommended_flags=_flags_for(drafter_id, sidecar, recommended_n_max, supports_vocab_cap),
        sidecar_filename=sidecar,
        receipt=target.source,
    )


CATALOG_ENTRIES: tuple[DrafterEntry, ...] = tuple([
    _build_entry(
        drafter_id="draft-eagle3",
        target_model="Qwen3-8B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.62,
        accept=(0.68, 0.64, 0.58),
        recommended_n_max=8,
        supports_vocab_cap=True,
    ),
    _build_entry(
        drafter_id="draft-eagle3",
        target_model="Qwen3-32B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.94,
        accept=(0.66, 0.62, 0.57),
        recommended_n_max=8,
        supports_vocab_cap=True,
    ),
    _build_entry(
        drafter_id="draft-eagle3",
        target_model="Llama-3.1-8B",
        vocab_size=128256,
        recommended_quant="q8_0",
        est_size_gib=0.58,
        accept=(0.67, 0.63, 0.57),
        recommended_n_max=8,
        supports_vocab_cap=True,
    ),
    _build_entry(
        drafter_id="draft-dflash",
        target_model="Cascade-3-30B-A3B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.71,
        accept=(0.60, 0.58, 0.50),
        recommended_n_max=6,
        supports_vocab_cap=False,
    ),
    _build_entry(
        drafter_id="draft-dflash",
        target_model="Qwen4-35B-A3B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.66,
        accept=(0.60, 0.58, 0.50),
        recommended_n_max=6,
        supports_vocab_cap=False,
    ),
    _build_entry(
        drafter_id="draft-dflash2",
        target_model="Cascade-3-30B-A3B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.78,
        accept=(0.64, 0.62, 0.54),
        recommended_n_max=8,
        supports_vocab_cap=True,
    ),
    _build_entry(
        drafter_id="draft-dflash2",
        target_model="Qwen4-35B-A3B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.72,
        accept=(0.64, 0.62, 0.54),
        recommended_n_max=8,
        supports_vocab_cap=True,
    ),
    _build_entry(
        drafter_id="draft-dspark",
        target_model="Cascade-3-30B-A3B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.69,
        accept=(0.58, 0.55, 0.49),
        recommended_n_max=6,
        supports_vocab_cap=False,
    ),
    _build_entry(
        drafter_id="draft-dspark",
        target_model="Qwen3-8B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.55,
        accept=(0.58, 0.55, 0.49),
        recommended_n_max=6,
        supports_vocab_cap=False,
    ),
    _build_entry(
        drafter_id="draft-dspark",
        target_model="Inkling-2-Mini",
        vocab_size=201024,
        recommended_quant="q8_0",
        est_size_gib=0.38,
        accept=(0.58, 0.55, 0.49),
        recommended_n_max=4,
        supports_vocab_cap=False,
    ),
    _build_entry(
        drafter_id="draft-lilicorr",
        target_model="Qwen3-32B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.61,
        accept=(0.62, 0.66, 0.53),
        recommended_n_max=6,
        supports_vocab_cap=False,
    ),
    _build_entry(
        drafter_id="draft-lilicorr",
        target_model="Llama-3.1-8B",
        vocab_size=128256,
        recommended_quant="q8_0",
        est_size_gib=0.48,
        accept=(0.61, 0.65, 0.52),
        recommended_n_max=6,
        supports_vocab_cap=False,
    ),
    _build_entry(
        drafter_id="draft-mtp",
        target_model="Qwen4-35B-A3B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.51,
        accept=(0.55, 0.52, 0.48),
        recommended_n_max=4,
        supports_vocab_cap=True,
    ),
    _build_entry(
        drafter_id="draft-mtp",
        target_model="MiniCPM5-15B-A2.5B",
        vocab_size=122753,
        recommended_quant="q8_0",
        est_size_gib=0.43,
        accept=(0.55, 0.52, 0.48),
        recommended_n_max=4,
        supports_vocab_cap=True,
    ),
    _build_entry(
        drafter_id="draft-simple",
        target_model="Qwen3-4B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.60,
        accept=(0.45, 0.42, 0.40),
        recommended_n_max=4,
        supports_vocab_cap=False,
    ),
    _build_entry(
        drafter_id="draft-simple",
        target_model="Qwen3-8B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.62,
        accept=(0.45, 0.42, 0.40),
        recommended_n_max=4,
        supports_vocab_cap=False,
    ),
    _build_entry(
        drafter_id="draft-simple",
        target_model="Llama-3.1-8B",
        vocab_size=128256,
        recommended_quant="q8_0",
        est_size_gib=0.66,
        accept=(0.44, 0.42, 0.40),
        recommended_n_max=4,
        supports_vocab_cap=False,
    ),
    _build_entry(
        drafter_id="draft-simple",
        target_model="Qwen3-32B",
        vocab_size=151936,
        recommended_quant="q8_0",
        est_size_gib=0.68,
        accept=(0.44, 0.42, 0.40),
        recommended_n_max=4,
        supports_vocab_cap=False,
    ),
])


def _validate_catalog() -> None:
    seen: set[tuple[str, str]] = set()
    for entry in CATALOG_ENTRIES:
        key = (entry.drafter_id, entry.target_model)
        if key in seen:
            raise DrafterCatalogError(f"duplicate catalog entry {key}")
        seen.add(key)
        if entry.drafter_id not in DRAFTER_FAMILIES or entry.spec_type != entry.drafter_id:
            raise DrafterCatalogError(f"bad family id in entry {key}")
        if entry.target_model not in TARGET_MODELS:
            raise DrafterCatalogError(f"unknown target model in entry {key}")
        if entry.target_arch != TARGET_MODELS[entry.target_model].arch:
            raise DrafterCatalogError(f"arch mismatch in entry {key}")
        if entry.recommended_quant not in KNOWN_QUANTS:
            raise DrafterCatalogError(f"unknown quant {entry.recommended_quant!r} in entry {key}")
        if set(entry.expected_accept_rate) != set(TASK_CLASSES):
            raise DrafterCatalogError(f"accept-rate keys must be {TASK_CLASSES} in entry {key}")
        for task, alpha in entry.expected_accept_rate.items():
            if not isinstance(alpha, float) or not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
                raise DrafterCatalogError(f"accept rate {task}={alpha!r} out of (0,1) in entry {key}")
        if entry.recommended_n_max < 1:
            raise DrafterCatalogError(f"n_max must be >= 1 in entry {key}")
        if entry.vocab_size <= 0 or entry.vocab_size > entry.target_vocab_size:
            raise DrafterCatalogError(f"drafter vocab out of range in entry {key}")
        if not math.isfinite(entry.est_size_gib) or entry.est_size_gib <= 0.0:
            raise DrafterCatalogError(f"est_size_gib invalid in entry {key}")
        if not math.isfinite(entry.draft_cost_ratio) or entry.draft_cost_ratio <= 0.0:
            raise DrafterCatalogError(f"draft_cost_ratio invalid in entry {key}")
        flags = entry.recommended_flags
        if not flags or len(flags) % 2 != 0 or any(
            not isinstance(f, str) or not f.startswith("-") for f in flags[0::2]
        ):
            raise DrafterCatalogError(f"recommended_flags must be flag/value pairs in entry {key}")
        if entry.supports_vocab_cap != (entry.drafter_id in VOCAB_CAP_FAMILIES):
            raise DrafterCatalogError(f"vocab-cap flag mismatch in entry {key}")
    for name in _REQUIRED_TARGETS:
        if name not in TARGET_MODELS:
            raise DrafterCatalogError(f"required SP-08 target model missing: {name}")
        if not any(e.target_model == name for e in CATALOG_ENTRIES):
            raise DrafterCatalogError(f"required SP-08 target has no drafter entry: {name}")
    for family in DRAFTER_FAMILIES:
        if not any(e.drafter_id == family for e in CATALOG_ENTRIES):
            raise DrafterCatalogError(f"drafter family has no entry: {family}")


_validate_catalog()


# ---------------------------------------------------------------------------
# Catalog queries
# ---------------------------------------------------------------------------

def catalog_entries_for(target_query: str) -> list[DrafterEntry]:
    """All entries compatible with a target model name (exact or case-insensitive substring)."""
    if not isinstance(target_query, str) or not target_query.strip():
        raise DrafterCatalogError("target_query must be a nonempty string")
    q = target_query.strip().lower()
    return [e for e in CATALOG_ENTRIES if q in e.target_model.lower()]


def entries_for_family(family: str | None = None) -> list[DrafterEntry]:
    """All entries, optionally restricted to one drafter family."""
    if family is not None and family not in DRAFTER_FAMILIES:
        raise DrafterCatalogError(f"unknown drafter family {family!r}; expected one of {DRAFTER_FAMILIES}")
    return [e for e in CATALOG_ENTRIES if family is None or e.drafter_id == family]


def best_entry_for(target_query: str, task_class: str = "code") -> DrafterEntry:
    """Entry with the highest predicted speedup for the task class (deterministic tie-break)."""
    entries = catalog_entries_for(target_query)
    if not entries:
        raise DrafterCatalogError(f"no catalog entry matches target {target_query!r}")
    if task_class not in TASK_CLASSES:
        raise DrafterCatalogError(f"task_class must be one of {TASK_CLASSES}")

    def score(e: DrafterEntry) -> float:
        alpha = e.expected_accept_rate[task_class]
        n = e.recommended_n_max
        c = e.draft_cost_ratio
        tokens_per_pass = 1.0 + sum(alpha ** k for k in range(1, n + 1))
        return tokens_per_pass / (VERIFY_OVERHEAD + n * c)

    return max(entries, key=lambda e: (score(e), e.drafter_id))


# ---------------------------------------------------------------------------
# Sidecar detection (strictly read-only path scan; never executes anything)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SidecarMatch:
    path: Path
    drafter_id: str | None
    spec_type: str | None
    resolved: bool
    size_gib: float
    source: str  # "name" or "gguf-header"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "drafter_id": self.drafter_id,
            "spec_type": self.spec_type,
            "resolved": self.resolved,
            "size_gib": self.size_gib,
            "source": self.source,
        }


def _is_forbidden_control_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        cp < 32
        or 0x7F <= cp <= 0x9F
        or 0x202A <= cp <= 0x202E
        or 0x2066 <= cp <= 0x2069
    )


def _reject_control_chars(value: str, label: str) -> None:
    if any(_is_forbidden_control_char(ch) for ch in value):
        raise DrafterCatalogError(f"{label} contains control characters: {value!r}")


def _resolve_sidecar_token(token: str) -> str | None:
    """Map the filename suffix after the target stem to a drafter family.

    Returns the family id, the "draft" sentinel for an unresolved bare-draft
    sidecar, or None when the suffix does not name a drafter.
    """
    token = token.lower()
    parts = re.split(r"[-.]", token)
    if not parts or any(not p for p in parts):
        return None
    if len(parts) == 1 and "_" in parts[0]:
        sub = parts[0].split("_")
        if len(sub) == 2 and all(sub) and "draft" in sub:
            parts = sub
    start = 0
    has_leading_draft = False
    if parts[0] == "draft":
        if len(parts) == 1:
            return _UNRESOLVED
        if len(parts) == 2 and _QUANT_TOKEN_RE.fullmatch(parts[1]):
            return _UNRESOLVED
        has_leading_draft = True
        start = 1
    family = _DRAFTER_ALIASES.get(parts[start])
    if family is None:
        return None
    rest = parts[start + 1:]
    if not rest:
        return family
    if has_leading_draft:
        return family if (len(rest) == 1 and _QUANT_TOKEN_RE.fullmatch(rest[0])) else None
    if rest == ["draft"]:
        return family
    if len(rest) == 1 and _QUANT_TOKEN_RE.fullmatch(rest[0]):
        return family
    if len(rest) == 2 and "draft" in rest:
        other = rest[0] if rest[1] == "draft" else rest[1]
        if _QUANT_TOKEN_RE.fullmatch(other):
            return family
    return None


def _target_base_stem(target_gguf_path: Path) -> str:
    return _SHARD_SUFFIX_RE.sub("", target_gguf_path.stem)


def _header_drafter_info(path: Path) -> tuple[str | None, str | None, frozenset[str]]:
    """Return (arch, inferred_family, compatible_families) from a GGUF header."""
    if rc is None:
        return None, None, frozenset()
    try:
        meta, _tensors = rc.read_gguf_header_and_tensors(path)
    except (OSError, ValueError, KeyError, RuntimeError):
        return None, None, frozenset()
    raw_arch = meta.get("general.architecture")
    arch = raw_arch.lower() if isinstance(raw_arch, str) else None
    if arch is None:
        return None, None, frozenset()
    compat = DRAFTER_ARCH_COMPATIBLE_FAMILIES.get(arch, frozenset())
    inferred = DRAFTER_ARCH_TO_FAMILY.get(arch)
    if arch == "dflash":
        if "dflash.selector_top_k" in meta:
            inferred = "draft-dflash2"
        elif any(
            k in meta
            for k in ("dflash.has_markov_context", "dflash.sample_from_anchor", "dflash.has_confidence_head")
        ):
            inferred = "draft-dspark"
        else:
            inferred = "draft-dflash"
    return arch, inferred, compat


def _header_arch(path: Path) -> str | None:
    arch, _inferred, _compat = _header_drafter_info(path)
    return arch


def _match_prefix_sidecar(cand_stem: str, base_stem: str) -> str | None:
    """Match `<family>-<target-family-prefix>[-<quant>]` (e.g. `dflash2-qwen4-35b-a3b-q8_0`)."""
    c_parts = [p for p in re.split(r"[-._]+", cand_stem) if p]
    b_parts = [p for p in re.split(r"[-._]+", base_stem) if p]
    if len(c_parts) < 3 or len(b_parts) < 2:
        return None
    family = _DRAFTER_ALIASES.get(c_parts[0])
    if family is None:
        return None
    # Strip optional trailing quant token(s) such as q8_0 or q4_k_m (which split on `_`).
    rejoined_rest = cand_stem[len(c_parts[0]) + 1:]
    # Match trailing quant suffix separated by `-` or `.`
    m_q = re.match(r"^(.+?)[-._]([a-z0-9_]+)$", rejoined_rest)
    model_part = rejoined_rest
    if m_q and _QUANT_TOKEN_RE.fullmatch(m_q.group(2)):
        model_part = m_q.group(1)
    m_parts = [p for p in re.split(r"[-._]+", model_part) if p]
    # Require >= 2 leading family tokens to match target stem (e.g. qwen4 + 35b)
    # so an unrelated model size in the same folder is never attached.
    if len(m_parts) < 2 or len(b_parts) < len(m_parts):
        return None
    if b_parts[:len(m_parts)] == m_parts:
        return family
    return None


def detect_sidecar_drafters(
    target_gguf_path: Path,
    search_dirs: list[Path] | None = None,
) -> list[SidecarMatch]:
    """Scan sibling/configured directories for drafter sidecar GGUFs of a target.

    Matching is by file-naming conventions against the (shard-stripped) target
    stem: `<target>.draft-<family>.gguf`, `<target>-<family>-draft.gguf`,
    `<target>.<family>.<quant>.gguf`, or a bare `<target>.draft.gguf` whose
    family is resolved from the sidecar GGUF header architecture when
    `roofline_ceiling` is importable. Purely read-only: directories are listed,
    files are stat-ed, nothing is executed and no weights are read. Missing or
    unreadable search directories are skipped gracefully.
    """
    if not isinstance(target_gguf_path, Path):
        raise DrafterCatalogError(f"target_gguf_path must be a pathlib.Path, got {type(target_gguf_path).__name__}")
    if not target_gguf_path.name:
        raise DrafterCatalogError("target_gguf_path must have a file name")
    _reject_control_chars(str(target_gguf_path), "target_gguf_path")

    dirs = [target_gguf_path.parent] if search_dirs is None else list(search_dirs)
    for d in dirs:
        if not isinstance(d, Path):
            raise DrafterCatalogError(f"search_dirs entries must be pathlib.Path, got {d!r}")
        _reject_control_chars(str(d), "search_dir")

    base_stem = _target_base_stem(target_gguf_path).lower()
    if not base_stem:
        return []
    try:
        target_real = target_gguf_path.resolve()
    except OSError:
        target_real = None

    matches: dict[str, SidecarMatch] = {}
    for d in dirs:
        try:
            if not d.is_dir():
                continue
            candidates = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")
        except OSError:
            continue
        for cand in candidates:
            try:
                cand_real = str(cand.resolve())
            except OSError:
                continue
            if target_real is not None and cand_real == str(target_real):
                continue
            cand_stem = _SHARD_SUFFIX_RE.sub("", cand.stem).lower()
            family: str | None = None
            if cand_stem.startswith(base_stem):
                rem = cand_stem[len(base_stem):]
                if rem and rem[0] in "-._":
                    family = _resolve_sidecar_token(rem[1:])
            if family is None:
                family = _match_prefix_sidecar(cand_stem, base_stem)
            if family is None:
                continue
            drafter_id: str | None = family if family != _UNRESOLVED else None
            source = "name"
            arch, inferred_family, compat_families = _header_drafter_info(cand)
            if drafter_id is None:
                if inferred_family is not None:
                    drafter_id = inferred_family
                    source = "gguf-header"
            elif arch is not None:
                # If the GGUF header parses cleanly to a known architecture string, reject
                # sidecars whose architecture contradicts the filename-claimed drafter family.
                # Note: general.architecture == "dflash" serves dflash, dflash2, and dspark.
                if compat_families:
                    if drafter_id not in compat_families:
                        continue
                elif drafter_id != "draft-simple":
                    continue
            try:
                size_gib = cand.stat().st_size / (1024 ** 3)
            except OSError:
                size_gib = 0.0
            matches[cand_real] = SidecarMatch(
                path=cand,
                drafter_id=drafter_id,
                spec_type=drafter_id,
                resolved=drafter_id is not None,
                size_gib=round(size_gib, 6),
                source=source,
            )
    return sorted(matches.values(), key=lambda m: (str(m.path), m.drafter_id or ""))


# ---------------------------------------------------------------------------
# VRAM fit + speedup estimator (fail-closed on invalid inputs)
# ---------------------------------------------------------------------------

def _positive_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DrafterCatalogError(f"{label} must be a real number (bools rejected), got {value!r}")
    try:
        v = float(value)
    except OverflowError as exc:
        raise DrafterCatalogError(f"{label} overflows float, got {value!r}") from exc
    if not math.isfinite(v):
        raise DrafterCatalogError(f"{label} must be finite (NaN/Inf rejected), got {value!r}")
    if v <= 0.0:
        raise DrafterCatalogError(f"{label} must be positive, got {value!r}")
    return v


def estimate_drafter_fit(
    target_size_gib: float,
    target_tps: float,
    vram_budget_gib: float,
    drafter_entry: DrafterEntry,
    task_class: str = "code",
) -> dict[str, Any]:
    """VRAM fit + first-order speedup estimate for one catalog drafter entry.

    Fail-closed: raises DrafterCatalogError (a ValueError) on NaN/Inf/bool/
    non-positive numeric inputs, non-DrafterEntry entries, or unknown task
    classes. The fit gate is exact: target + drafter <= vram_budget_gib.
    """
    tgt = _positive_finite(target_size_gib, "target_size_gib")
    tps = _positive_finite(target_tps, "target_tps")
    budget = _positive_finite(vram_budget_gib, "vram_budget_gib")
    if not isinstance(drafter_entry, DrafterEntry):
        raise DrafterCatalogError(
            f"drafter_entry must be a DrafterEntry, got {type(drafter_entry).__name__}"
        )
    if task_class not in TASK_CLASSES:
        raise DrafterCatalogError(f"task_class must be one of {TASK_CLASSES}, got {task_class!r}")
    draft = _positive_finite(drafter_entry.est_size_gib, "drafter_entry.est_size_gib")
    cost = _positive_finite(drafter_entry.draft_cost_ratio, "drafter_entry.draft_cost_ratio")

    if (
        not isinstance(drafter_entry.expected_accept_rate, dict)
        or task_class not in drafter_entry.expected_accept_rate
    ):
        raise DrafterCatalogError(
            f"drafter_entry.expected_accept_rate missing task_class {task_class!r}"
        )
    alpha = _positive_finite(
        drafter_entry.expected_accept_rate[task_class],
        f"drafter_entry.expected_accept_rate[{task_class!r}]",
    )
    if not alpha < 1.0:
        raise DrafterCatalogError(
            f"drafter_entry.expected_accept_rate[{task_class!r}] must be < 1, got {alpha!r}"
        )

    n = drafter_entry.recommended_n_max
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise DrafterCatalogError(
            f"drafter_entry.recommended_n_max must be an int >= 1, got {n!r}"
        )

    try:
        tokens_per_pass = (
            1.0 + sum(alpha ** k for k in range(1, n + 1))
            if n <= 1024
            else 1.0 + alpha * (1.0 - alpha ** n) / (1.0 - alpha)
        )
        net_tps = tokens_per_pass * tps / (VERIFY_OVERHEAD + n * cost)
        speedup = net_tps / tps
        total_vram = tgt + draft
        vram_headroom = budget - total_vram
    except OverflowError as exc:
        raise DrafterCatalogError(f"fit calculation overflowed: {exc}") from exc

    for metric_name, metric_val in (
        ("tokens_per_pass", tokens_per_pass),
        ("net_tps", net_tps),
        ("speedup", speedup),
        ("total_vram_gib", total_vram),
        ("vram_headroom_gib", vram_headroom),
    ):
        if not math.isfinite(metric_val):
            raise DrafterCatalogError(f"computed {metric_name} is non-finite: {metric_val!r}")

    return {
        "schema": SCHEMA,
        "drafter_id": drafter_entry.drafter_id,
        "target_model": drafter_entry.target_model,
        "task_class": task_class,
        "target_size_gib": tgt,
        "target_tps": tps,
        "vram_budget_gib": budget,
        "draft_vram_gib": draft,
        "total_vram_gib": total_vram,
        "vram_headroom_gib": vram_headroom,
        "fits": total_vram <= budget,
        "accept_rate": alpha,
        "n_max": n,
        "draft_cost_ratio": cost,
        "tokens_per_pass": tokens_per_pass,
        "net_tps": net_tps,
        "speedup": speedup,
        "recommended_flags": list(drafter_entry.recommended_flags),
    }


# ---------------------------------------------------------------------------
# Conversion / quantization plan builder (plain argv, never shell=True)
# ---------------------------------------------------------------------------

def _sanitize_base_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-") or "drafter"


def _canonical_source_stem(source: str) -> str:
    """Strip trailing family/quant/precision segments from a GGUF stem so the
    quantize output lands on the canonical `<slug>.<family>.<quant>.gguf` name."""
    segments = Path(source).stem.split(".")
    drop = set(DRAFTER_ALIASES_SHORT) | {q.lower() for q in KNOWN_QUANTS} | {"f16", "bf16", "draft"}
    while len(segments) > 1 and segments[-1].lower() in drop:
        segments.pop()
    return _sanitize_base_name(".".join(segments))


def _same_path(a: Path, b: Path) -> bool:
    if a == b or str(a) == str(b):
        return True
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def _validate_source(source: str | Path) -> tuple[str, str]:
    if isinstance(source, Path):
        s = str(source)
    elif isinstance(source, str):
        s = source
    else:
        raise DrafterCatalogError(f"source must be a str or pathlib.Path, got {type(source).__name__}")
    if not s.strip():
        raise DrafterCatalogError("source must be a nonempty path or HF repo id")
    _reject_control_chars(s, "source")
    if "\x00" in s or "\\" in s:
        raise DrafterCatalogError(f"source must be a POSIX path or HF repo id, got {s!r}")
    components = s.split("/")
    for i, comp in enumerate(components):
        if comp in ("..", "."):
            raise DrafterCatalogError(f"source path traversal component {comp!r} rejected: {s!r}")
        if comp == "" and i != 0:
            raise DrafterCatalogError(f"source contains an empty path component: {s!r}")
        if comp.startswith("-"):
            raise DrafterCatalogError(f"source component must not start with '-': {s!r}")
    if s.lower().endswith(".gguf"):
        kind = "gguf"
    elif len(components) >= 2 and components[0] and Path(s).is_dir():
        kind = "hf_dir"
    elif len(components) >= 2 and components[0]:
        kind = "hf_repo"
    else:
        raise DrafterCatalogError(
            f"ambiguous source {s!r}: expected an HF repo id (org/model), "
            "a local HF directory, or a .gguf path"
        )
    return s, kind


def build_conversion_plan(
    source_repo_or_path: str | Path,
    spec_type: str,
    out_quant: str = DEFAULT_OUT_QUANT,
) -> dict[str, Any]:
    """Deterministic, safe argv steps to convert/quantize a drafter sidecar.

    Returns a plan dict whose `steps` are plain argv lists (run with
    subprocess shell=False); shell metacharacters, control characters, and
    `..` path traversal components are rejected, and nothing is executed here.
    """
    if not isinstance(spec_type, str) or spec_type not in DRAFTER_FAMILIES:
        raise DrafterCatalogError(f"spec_type must be one of {DRAFTER_FAMILIES}, got {spec_type!r}")
    if not isinstance(out_quant, str) or out_quant not in KNOWN_QUANTS:
        raise DrafterCatalogError(f"out_quant must be one of {sorted(KNOWN_QUANTS)}, got {out_quant!r}")
    source, kind = _validate_source(source_repo_or_path)

    short = spec_type.removeprefix("draft-")
    steps: list[list[str]]
    staged_f16: str | None = None
    if kind == "gguf":
        base = _canonical_source_stem(source)
        out_dir = Path(source).parent
        out_path = out_dir / f"{base}.{short}.{out_quant}.gguf"
        if _same_path(out_path, Path(source)):
            raise DrafterCatalogError(
                f"refusing conversion plan that overwrites source file in place: {source!r}"
            )
        steps = [[QUANTIZE_BIN, source, str(out_path), out_quant]]
    else:
        base = _sanitize_base_name(source.rstrip("/").split("/")[-1])
        out_dir = Path(".") if kind == "hf_repo" else Path(source).parent
        staged_f16 = str(out_dir / f"{base}.{short}.f16.gguf")
        out_path = out_dir / f"{base}.{short}.{out_quant}.gguf"
        if _same_path(Path(staged_f16), out_path):
            raise DrafterCatalogError(
                f"refusing conversion plan where out_quant={out_quant!r} overwrites staged f16 path: {staged_f16!r}"
            )
        steps = [
            ["python3", CONVERT_SCRIPT, source, "--outfile", staged_f16],
            [QUANTIZE_BIN, staged_f16, str(out_path), out_quant],
        ]
    return {
        "schema": SCHEMA,
        "spec_type": spec_type,
        "source": source,
        "source_kind": kind,
        "out_quant": out_quant,
        "staged_f16_path": staged_f16,
        "out_path": steps[-1][2],
        "steps": steps,
        "argv_style": "plain argv lists for subprocess shell=False",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _resolve_cli_target(query: str) -> tuple[list[DrafterEntry], Path | None]:
    path = Path(query) if Path(query).is_file() else None
    entries = catalog_entries_for(query)
    if entries:
        return entries, path
    if path is not None:
        arch = _header_arch(path)
        if arch is not None:
            by_arch = [e for e in CATALOG_ENTRIES if e.target_arch == arch]
            if by_arch:
                return by_arch, path
    return [], path


def _fit_for_entry(args: argparse.Namespace, entry: DrafterEntry) -> dict[str, Any]:
    target_size = (
        args.target_size
        if args.target_size is not None
        else TARGET_MODELS[entry.target_model].ref_size_gib
    )
    return estimate_drafter_fit(target_size, args.target_tps, args.vram, entry, args.task)


def _cmd_list(args: argparse.Namespace) -> int:
    entries = entries_for_family(args.family)
    if args.target:
        wanted = {e.target_model for e in catalog_entries_for(args.target)}
        entries = [e for e in entries if e.target_model in wanted]
    if not entries:
        print("ERROR: no catalog entries match the given filters", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({
            "schema": SCHEMA,
            "families": list(DRAFTER_FAMILIES),
            "entries": [e.to_dict() for e in entries],
        }, indent=2, sort_keys=True, allow_nan=False))
        return 0
    for e in entries:
        rates = ", ".join(f"{t}={e.expected_accept_rate[t]:.2f}" for t in TASK_CLASSES)
        cap = "yes" if e.supports_vocab_cap else "no"
        print(f"{e.drafter_id}  target={e.target_model}  arch={e.target_arch}  "
              f"vocab={e.vocab_size}  quant={e.recommended_quant}  size={e.est_size_gib:.2f} GiB  "
              f"n_max={e.recommended_n_max}  vocab_cap={cap}")
        print(f"    accept[{rates}]  flags: {shlex.join(e.recommended_flags)}")
    return 0


def _cmd_match(args: argparse.Namespace) -> int:
    entries, path = _resolve_cli_target(args.target)
    if not entries:
        print(f"ERROR: no catalog entry matches target {args.target!r}", file=sys.stderr)
        return 1
    search_dirs = [Path(d) for d in args.search_dir] if args.search_dir else None
    sidecars = detect_sidecar_drafters(path, search_dirs) if path is not None else []
    fits = {f"{e.drafter_id}|{e.target_model}": _fit_for_entry(args, e) for e in entries}
    if args.json:
        print(json.dumps({
            "schema": SCHEMA,
            "target": args.target,
            "resolved_path": str(path) if path is not None else None,
            "entries": [e.to_dict() for e in entries],
            "sidecars": [s.to_dict() for s in sidecars],
            "fits": fits,
        }, indent=2, sort_keys=True, allow_nan=False))
        return 0
    for e in entries:
        fit = fits[f"{e.drafter_id}|{e.target_model}"]
        verdict = "FITS" if fit["fits"] else "OVER BUDGET"
        print(f"{e.drafter_id} x {e.target_model}: {verdict} "
              f"({fit['total_vram_gib']:.2f}/{fit['vram_budget_gib']:.2f} GiB, "
              f"~{fit['net_tps']:.2f} t/s, {fit['speedup']:.2f}x at alpha={fit['accept_rate']:.2f})")
    for s in sidecars:
        state = s.drafter_id if s.resolved else "unresolved drafter family"
        print(f"sidecar: {s.path.name} -> {state} ({s.size_gib:.2f} GiB, via {s.source})")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    entries, _path = _resolve_cli_target(args.target)
    if not entries:
        print(f"ERROR: no catalog entry matches target {args.target!r}", file=sys.stderr)
        return 1
    if args.spec_type is not None:
        compatible = [e for e in entries if e.drafter_id == args.spec_type]
        if not compatible:
            fams = sorted({e.drafter_id for e in entries})
            print(f"ERROR: {args.spec_type!r} is not verified for {args.target!r}; "
                  f"verified families: {fams}", file=sys.stderr)
            return 1
        entry = compatible[0]
    else:
        targets = sorted({e.target_model for e in entries})
        if len(targets) > 1:
            print(f"ERROR: {args.target!r} matches multiple targets {targets}; "
                  "narrow the name or pass --spec-type", file=sys.stderr)
            return 1
        entry = best_entry_for(targets[0], args.task)
    fit = _fit_for_entry(args, entry)
    quant_suffix = f".{entry.recommended_quant}.gguf"
    default_source = (
        entry.sidecar_filename[: -len(quant_suffix)] + ".f16.gguf"
        if entry.sidecar_filename.endswith(quant_suffix) else entry.sidecar_filename
    )
    source = args.source if args.source is not None else default_source
    plan = build_conversion_plan(source, entry.drafter_id, args.out_quant)
    if args.json:
        print(json.dumps({
            "schema": SCHEMA,
            "target": args.target,
            "entry": entry.to_dict(),
            "fit": fit,
            "conversion": plan,
        }, indent=2, sort_keys=True, allow_nan=False))
        return 0
    print(f"plan: {entry.drafter_id} x {entry.target_model} [{args.task}]")
    print(f"  fit:    {'FITS' if fit['fits'] else 'OVER BUDGET'} "
          f"{fit['total_vram_gib']:.2f}/{fit['vram_budget_gib']:.2f} GiB "
          f"(target {fit['target_size_gib']:.2f} + draft {fit['draft_vram_gib']:.2f})")
    print(f"  speed:  {fit['tokens_per_pass']:.3f} tokens/pass at alpha={fit['accept_rate']:.2f}, "
          f"n_max={fit['n_max']} -> ~{fit['net_tps']:.2f} t/s ({fit['speedup']:.2f}x vs {fit['target_tps']:.2f} t/s)")
    print(f"  flags:  {shlex.join(fit['recommended_flags'])}")
    print(f"  build:  {plan['source_kind']} source -> {plan['out_path']} [{plan['out_quant']}]")
    for step in plan["steps"]:
        print(f"    $ {shlex.join(step)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="drafter_catalog",
        description="SP-08 turnkey drafter catalog, sidecar detection, fit planner, conversion plans",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list catalog entries")
    p_list.add_argument("--family", choices=DRAFTER_FAMILIES, default=None)
    p_list.add_argument("--target", default=None, help="filter by target model name substring")
    p_list.set_defaults(func=_cmd_list)

    p_match = sub.add_parser("match", help="match a target against the catalog and local sidecars")
    p_match.add_argument("target", help="target model name, or path to a target GGUF")
    p_match.add_argument("--search-dir", action="append", default=None, help="extra sidecar search dir")
    p_match.add_argument("--task", choices=TASK_CLASSES, default="code")
    p_match.add_argument("--vram", type=float, default=DEFAULT_VRAM_BUDGET_GIB)
    p_match.add_argument("--target-tps", type=float, default=DEFAULT_TARGET_TPS)
    p_match.add_argument("--target-size", type=float, default=None)
    p_match.set_defaults(func=_cmd_match)

    p_plan = sub.add_parser("plan", help="plan drafter fit + conversion for one target")
    p_plan.add_argument("target", help="target model name, or path to a target GGUF")
    p_plan.add_argument("--task", choices=TASK_CLASSES, default="code")
    p_plan.add_argument("--vram", type=float, default=DEFAULT_VRAM_BUDGET_GIB)
    p_plan.add_argument("--target-tps", type=float, default=DEFAULT_TARGET_TPS)
    p_plan.add_argument("--target-size", type=float, default=None)
    p_plan.add_argument("--spec-type", choices=DRAFTER_FAMILIES, default=None)
    p_plan.add_argument("--out-quant", default=DEFAULT_OUT_QUANT)
    p_plan.add_argument("--source", default=None, help="HF repo id, HF dir, or .gguf drafter source")
    p_plan.set_defaults(func=_cmd_plan)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (DrafterCatalogError, ValueError, OverflowError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
